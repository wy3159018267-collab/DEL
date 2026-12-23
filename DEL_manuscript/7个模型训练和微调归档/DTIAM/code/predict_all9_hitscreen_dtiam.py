import argparse
import hashlib
import os
import pickle
import sqlite3
from pathlib import Path

import dill
import esm
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
ALL9_DIR = Path('/share/home/u25511/wangyan/GraphBAN/Data/HitScreen_DEL_finetune_graphban_20260612')
CACHE_DB = ROOT / 'data' / 'hitscreen' / 'feature_cache.sqlite'
BERMOL_MODEL = ROOT / 'models' / 'BerMolModel_base.pkl'
OUT_DIR = ROOT / 'results' / 'all9_hitscreen_dtiam_pretrain_screen'
MODEL_DIRS = {
    'data_target': ROOT / 'results' / 'hitscreen_pretrain' / 'data_target' / 'autogluon_model',
    'cold_v4': ROOT / 'results' / 'hitscreen_pretrain' / 'cold_v4' / 'autogluon_model',
}
TARGETS = ['AuroraA', 'BRD4', 'CAIX', 'CK1a', 'CK1d', 'DDR1', 'MAPK14', 'PARP2', 'sEH']


def conn():
    c = sqlite3.connect(CACHE_DB)
    c.execute('CREATE TABLE IF NOT EXISTS compound (smi TEXT PRIMARY KEY, dim INTEGER, vec BLOB)')
    c.execute('CREATE TABLE IF NOT EXISTS protein (seq TEXT PRIMARY KEY, dim INTEGER, vec BLOB)')
    c.commit()
    return c


def arr_to_blob(arr):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    return int(arr.shape[0]), arr.tobytes()


def blob_to_arr(blob, dim):
    return np.frombuffer(blob, dtype=np.float32, count=dim).copy()


def collect_all9():
    smiles, proteins = set(), set()
    rows = []
    for target in TARGETS:
        p = ALL9_DIR / target / 'test_CHEMBL10.csv'
        df = pd.read_csv(p, usecols=['SMILES', 'Protein', 'Y'])
        smiles.update(df['SMILES'].astype(str))
        proteins.update(df['Protein'].astype(str))
        rows.append({'target': target, 'rows': len(df), 'pos': int(df['Y'].sum()), 'unique_smiles': df['SMILES'].nunique(), 'unique_proteins': df['Protein'].nunique()})
    return sorted(smiles), sorted(proteins), pd.DataFrame(rows)


def extract_missing(device='cuda', esm_model='t33'):
    smiles, proteins, summary = collect_all9()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary.to_csv(OUT_DIR / 'all9_input_summary.csv', index=False)
    c = conn()
    have_s = {r[0] for r in c.execute('SELECT smi FROM compound')}
    have_p = {r[0] for r in c.execute('SELECT seq FROM protein')}
    miss_s = [s for s in smiles if s not in have_s]
    miss_p = [p for p in proteins if p not in have_p]
    print(f'all9 unique_smiles={len(smiles)} missing_smiles={len(miss_s)} unique_proteins={len(proteins)} missing_proteins={len(miss_p)}')

    if miss_p:
        if esm_model == 't33':
            model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
        else:
            model, alphabet = esm.pretrained.esm2_t30_150M_UR50D()
        model = model.to(device)
        model.eval()
        batch_converter = alphabet.get_batch_converter()
        repr_layer = model.num_layers
        cur = c.cursor()
        with torch.no_grad():
            for seq in tqdm(miss_p, desc='all9 proteins'):
                _, _, tokens = batch_converter([('protein', seq[:1022])])
                tokens = tokens.to(device)
                res = model(tokens, repr_layers=[repr_layer])
                vec = res['representations'][repr_layer][0, 1:].mean(0)
                dim, blob = arr_to_blob(vec.detach().cpu().numpy())
                cur.execute('INSERT OR REPLACE INTO protein (seq, dim, vec) VALUES (?, ?, ?)', (seq, dim, sqlite3.Binary(blob)))
        c.commit()
        del model
        torch.cuda.empty_cache()

    if miss_s:
        with open(BERMOL_MODEL, 'rb') as f:
            bm = dill.load(f)
        bm.model.to(device)
        bm.model.eval()
        cur = c.cursor()
        with torch.no_grad():
            for i, smi in enumerate(tqdm(miss_s, desc='all9 compounds'), 1):
                _, pooled = bm.transform(smi, device)
                dim, blob = arr_to_blob(pooled.detach().cpu().numpy())
                cur.execute('INSERT OR REPLACE INTO compound (smi, dim, vec) VALUES (?, ?, ?)', (smi, dim, sqlite3.Binary(blob)))
                if i % 500 == 0:
                    c.commit()
        c.commit()
    print('extract_missing completed')


def fetch_compound_map(c, smiles):
    out, missing = {}, []
    for smi in smiles:
        row = c.execute('SELECT dim, vec FROM compound WHERE smi=?', (smi,)).fetchone()
        if row is None:
            missing.append(smi)
        else:
            out[smi] = blob_to_arr(row[1], row[0])
    if missing:
        raise RuntimeError(f'missing compound features: {len(missing)}')
    return out


def fetch_protein_map(c, seqs):
    out, missing = {}, []
    for seq in seqs:
        row = c.execute('SELECT dim, vec FROM protein WHERE seq=?', (seq,)).fetchone()
        if row is None:
            missing.append(seq[:30])
        else:
            out[seq] = blob_to_arr(row[1], row[0])
    if missing:
        raise RuntimeError(f'missing protein features: {len(missing)} {missing[:3]}')
    return out


def ef_at(y, score, frac):
    y = np.asarray(y).astype(int)
    score = np.asarray(score)
    n = len(y)
    pos = y.sum()
    if n == 0 or pos == 0:
        return np.nan
    k = max(1, int(np.ceil(n * frac)))
    idx = np.argsort(-score)[:k]
    return float(y[idx].sum() / k / (pos / n))


def make_feature_df(df, comp, prot):
    n = len(df)
    smi_list = df['SMILES'].astype(str).tolist()
    seq_list = df['Protein'].astype(str).tolist()
    first = comp[smi_list[0]]
    second = prot[seq_list[0]]
    x = np.empty((n, len(first) + len(second)), dtype=np.float32)
    for i, (smi, seq) in enumerate(zip(smi_list, seq_list)):
        x[i, :len(first)] = comp[smi]
        x[i, len(first):] = prot[seq]
    return pd.DataFrame(x)


def predict_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    c = conn()
    predictors = {name: TabularPredictor.load(str(path)) for name, path in MODEL_DIRS.items()}
    summaries = []
    for target in TARGETS:
        in_path = ALL9_DIR / target / 'test_CHEMBL10.csv'
        df = pd.read_csv(in_path, usecols=['SMILES', 'Protein', 'Y'])
        comp = fetch_compound_map(c, sorted(df['SMILES'].astype(str).unique()))
        prot = fetch_protein_map(c, sorted(df['Protein'].astype(str).unique()))
        x = make_feature_df(df, comp, prot)
        y = df['Y'].astype(int).to_numpy()
        target_dir = OUT_DIR / target
        target_dir.mkdir(parents=True, exist_ok=True)
        for model_name, predictor in predictors.items():
            probs = predictor.predict_proba(x)
            score = np.asarray(probs.iloc[:, 1])
            out = df.copy()
            out['DTIAM_score'] = score
            out['model'] = model_name
            pred_path = target_dir / f'{target}_DTIAM_{model_name}_predictions.csv'
            out.to_csv(pred_path, index=False)
            metrics = {
                'target': target,
                'model': model_name,
                'rows': len(df),
                'positives': int(y.sum()),
                'AUROC': roc_auc_score(y, score) if len(set(y)) > 1 else np.nan,
                'AUPR': average_precision_score(y, score) if len(set(y)) > 1 else np.nan,
                'EF0.5%': ef_at(y, score, 0.005),
                'EF1%': ef_at(y, score, 0.01),
                'EF2%': ef_at(y, score, 0.02),
                'EF5%': ef_at(y, score, 0.05),
                'EF10%': ef_at(y, score, 0.10),
                'prediction_file': str(pred_path),
            }
            pd.DataFrame([metrics]).to_csv(target_dir / f'{target}_DTIAM_{model_name}_metrics.csv', index=False)
            summaries.append(metrics)
            print(metrics)
    pd.DataFrame(summaries).to_csv(OUT_DIR / 'all9_dtiam_prediction_summary.csv', index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', choices=['extract_missing', 'predict_all'], required=True)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--esm-model', choices=['t30', 't33'], default='t33')
    args = ap.parse_args()
    if args.stage == 'extract_missing':
        extract_missing(args.device, args.esm_model)
    else:
        predict_all()

if __name__ == '__main__':
    main()
