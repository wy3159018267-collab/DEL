import argparse
import pickle
import sqlite3
from pathlib import Path

import dill
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
HITSCREEN_ROOT = Path("/share/home/u25511/wangyan/HitScreen/data/finetune_DEL_samples_filtered")
CACHE_DB = ROOT / "data" / "hitscreen" / "feature_cache.sqlite"
BERMOL_MODEL = ROOT / "models" / "BerMolModel_base.pkl"
COLD_V4_MODEL = ROOT / "results" / "hitscreen_pretrain" / "cold_v4" / "autogluon_model"
OUT_DIR = ROOT / "results" / "all9_dtiam_zincneg_1to10_coldv4_frozen_head_ft_lr5e6_ep10"

TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]


def connect():
    con = sqlite3.connect(CACHE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS compound (smi TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")
    con.execute("CREATE TABLE IF NOT EXISTS protein (seq TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")
    con.commit()
    return con


def arr_to_blob(arr):
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    return int(arr.shape[0]), arr.tobytes()


def blob_to_arr(blob, dim):
    return np.frombuffer(blob, dtype=np.float32, count=dim).copy()


def read_target_csv(target, split):
    path = HITSCREEN_ROOT / f"{target}_ZINC_1to10" / f"{split}.csv"
    df = pd.read_csv(path, low_memory=False)
    if "Protein" not in df.columns and "Target Sequence" in df.columns:
        df = df.rename(columns={"Target Sequence": "Protein"})
    if "Y" not in df.columns and "Label" in df.columns:
        df = df.rename(columns={"Label": "Y"})
    missing = [col for col in ["SMILES", "Protein", "Y"] if col not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = df[["SMILES", "Protein", "Y"]].dropna().copy()
    out["SMILES"] = out["SMILES"].astype(str)
    out["Protein"] = out["Protein"].astype(str)
    out["Y"] = pd.to_numeric(out["Y"], errors="raise").astype(int)
    return out.drop_duplicates(["SMILES", "Protein", "Y"]).reset_index(drop=True)


def collect_smiles_proteins(targets):
    smiles, proteins = set(), set()
    rows = []
    for target in targets:
        for split in ["train", "val"]:
            df = read_target_csv(target, split)
            smiles.update(df["SMILES"].astype(str))
            proteins.update(df["Protein"].astype(str))
            rows.append(
                {
                    "target": target,
                    "split": split,
                    "rows": len(df),
                    "positives": int(df["Y"].sum()),
                    "negatives": int((df["Y"] == 0).sum()),
                    "unique_smiles": df["SMILES"].nunique(),
                    "unique_proteins": df["Protein"].nunique(),
                }
            )
    return sorted(smiles), sorted(proteins), pd.DataFrame(rows)


def extract_missing_compounds(targets, device="cuda"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smiles, proteins, summary = collect_smiles_proteins(targets)
    summary.to_csv(OUT_DIR / "all9_zincneg_dtiam_ft_input_summary.csv", index=False)
    con = connect()
    have_s = {r[0] for r in con.execute("SELECT smi FROM compound")}
    have_p = {r[0] for r in con.execute("SELECT seq FROM protein")}
    miss_s = [s for s in smiles if s not in have_s]
    miss_p = [p for p in proteins if p not in have_p]
    print(
        f"targets={targets} unique_smiles={len(smiles)} missing_smiles={len(miss_s)} "
        f"unique_proteins={len(proteins)} missing_proteins={len(miss_p)}",
        flush=True,
    )
    if miss_p:
        raise RuntimeError(f"protein features should already exist, missing={len(miss_p)}")
    if not miss_s:
        print("no missing compound features", flush=True)
        return
    with open(BERMOL_MODEL, "rb") as f:
        bm = dill.load(f)
    bm.model.to(device)
    bm.model.eval()
    cur = con.cursor()
    with torch.no_grad():
        for i, smi in enumerate(tqdm(miss_s, desc="zincneg ft compounds"), 1):
            _, pooled = bm.transform(smi, device)
            dim, blob = arr_to_blob(pooled.detach().cpu().numpy())
            cur.execute(
                "INSERT OR REPLACE INTO compound (smi, dim, vec) VALUES (?, ?, ?)",
                (smi, dim, sqlite3.Binary(blob)),
            )
            if i % 500 == 0:
                con.commit()
    con.commit()
    print("extract_missing_zincneg_ft completed", flush=True)


def fetch_feature(con, table, key_col, key):
    row = con.execute(f"SELECT dim, vec FROM {table} WHERE {key_col}=?", (key,)).fetchone()
    if row is None:
        raise KeyError(f"missing {table} feature: {str(key)[:50]}")
    return blob_to_arr(row[1], row[0])


def make_x(df, con):
    smi_list = df["SMILES"].astype(str).tolist()
    seq_list = df["Protein"].astype(str).tolist()
    comp_cache, prot_cache = {}, {}
    first_comp = fetch_feature(con, "compound", "smi", smi_list[0])
    first_prot = fetch_feature(con, "protein", "seq", seq_list[0])
    x = np.empty((len(df), len(first_comp) + len(first_prot)), dtype=np.float32)
    for i, (smi, seq) in enumerate(zip(smi_list, seq_list)):
        if smi not in comp_cache:
            comp_cache[smi] = fetch_feature(con, "compound", "smi", smi)
        if seq not in prot_cache:
            prot_cache[seq] = fetch_feature(con, "protein", "seq", seq)
        x[i, : len(first_comp)] = comp_cache[smi]
        x[i, len(first_comp) :] = prot_cache[seq]
    return x


def cold_v4_score(predictor, x):
    probs = predictor.predict_proba(pd.DataFrame(x))
    return np.asarray(probs.iloc[:, 1], dtype=np.float32)


def ef_at(y, score, frac):
    y = np.asarray(y).astype(int)
    score = np.asarray(score)
    if len(y) == 0 or y.sum() == 0:
        return np.nan
    k = max(1, int(np.ceil(len(y) * frac)))
    idx = np.argsort(-score)[:k]
    return float(y[idx].sum() / k / (y.sum() / len(y)))


def metrics_dict(target, model, y, score, pred_path):
    y = np.asarray(y).astype(int)
    return {
        "target": target,
        "ratio": "1to10",
        "model": model,
        "rows": int(len(y)),
        "positives": int(y.sum()),
        "AUROC": roc_auc_score(y, score) if len(set(y)) > 1 else np.nan,
        "AUPR": average_precision_score(y, score) if len(set(y)) > 1 else np.nan,
        "EF0.5%": ef_at(y, score, 0.005),
        "EF1%": ef_at(y, score, 0.01),
        "EF2%": ef_at(y, score, 0.02),
        "EF5%": ef_at(y, score, 0.05),
        "EF10%": ef_at(y, score, 0.10),
        "prediction_file": str(pred_path),
    }


def train_predict_targets(targets):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    cold_predictor = TabularPredictor.load(str(COLD_V4_MODEL))
    summaries = []

    for target in targets:
        print(f"=== {target} ZINCneg 1to10 ===", flush=True)
        target_dir = OUT_DIR / target
        target_dir.mkdir(parents=True, exist_ok=True)
        train_df = read_target_csv(target, "train")
        valid_df = read_target_csv(target, "val")

        x_train = make_x(train_df, con)
        x_valid = make_x(valid_df, con)
        s_train = cold_v4_score(cold_predictor, x_train)
        s_valid = cold_v4_score(cold_predictor, x_valid)

        xh_train = np.column_stack([x_train, s_train]).astype(np.float32, copy=False)
        xh_valid = np.column_stack([x_valid, s_valid]).astype(np.float32, copy=False)
        y_train = train_df["Y"].astype(int).to_numpy()
        y_valid = valid_df["Y"].astype(int).to_numpy()

        clf = lgb.LGBMClassifier(
            objective="binary",
            n_estimators=500,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=4,
            min_child_samples=10,
            subsample=0.9,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=12,
            n_jobs=7,
        )
        clf.fit(
            xh_train,
            y_train,
            eval_set=[(xh_valid, y_valid)],
            eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )

        valid_score = clf.predict_proba(xh_valid)[:, 1]
        model_name = "cold_v4_frozen_head_ft_zincneg_1to10"
        model_path = target_dir / f"{target}_DTIAM_{model_name}.joblib"
        joblib.dump(clf, model_path)

        out = valid_df.copy()
        out["DTIAM_score"] = valid_score
        out["cold_v4_base_score"] = s_valid
        out["model"] = model_name
        pred_path = target_dir / f"{target}_DTIAM_{model_name}_valid_predictions.csv"
        out.to_csv(pred_path, index=False)

        metrics = metrics_dict(target, model_name + "_valid", y_valid, valid_score, pred_path)
        metrics["model_file"] = str(model_path)
        pd.DataFrame([metrics]).to_csv(
            target_dir / f"{target}_DTIAM_{model_name}_valid_metrics.csv", index=False
        )
        summaries.append(metrics)
        print(metrics, flush=True)

    pd.DataFrame(summaries).to_csv(
        OUT_DIR / "all9_dtiam_zincneg_1to10_coldv4_frozen_head_ft_valid_summary.csv",
        index=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract_missing", "train_predict"], required=True)
    parser.add_argument("--targets", nargs="+", default=TARGETS)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    unknown = sorted(set(args.targets) - set(TARGETS))
    if unknown:
        raise ValueError(f"Unsupported targets: {unknown}")
    if args.stage == "extract_missing":
        extract_missing_compounds(args.targets, args.device)
    else:
        train_predict_targets(args.targets)


if __name__ == "__main__":
    main()
