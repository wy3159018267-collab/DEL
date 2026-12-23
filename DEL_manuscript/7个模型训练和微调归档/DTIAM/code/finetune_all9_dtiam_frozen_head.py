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
RATIO_DIR = Path("/share/home/u25511/wangyan/GraphBAN/Data/HitScreen_DEL_finetune_graphban_20260612_ratios")
CACHE_DB = ROOT / "data" / "hitscreen" / "feature_cache.sqlite"
BERMOL_MODEL = ROOT / "models" / "BerMolModel_base.pkl"
PRETRAIN_SCREEN_DIR = ROOT / "results" / "all9_hitscreen_dtiam_pretrain_screen"
COLD_V4_MODEL = ROOT / "results" / "hitscreen_pretrain" / "cold_v4" / "autogluon_model"
OUT_DIR = ROOT / "results" / "all9_dtiam_coldv4_frozen_head_ft_lr5e6_ep10_screen"

TARGETS = ["AuroraA", "BRD4", "CAIX", "CK1a", "CK1d", "DDR1", "MAPK14", "PARP2", "sEH"]
RATIOS = ["1to1", "1to5", "1to10"]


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


def read_ratio_csv(target, ratio, split):
    p = RATIO_DIR / target / f"ratio_{ratio}" / f"{split}.csv"
    if not p.exists() and split == "test_CHEMBL10":
        p = Path("/share/home/u25511/wangyan/GraphBAN/Data/HitScreen_DEL_finetune_graphban_20260612") / target / "test_CHEMBL10.csv"
    df = pd.read_csv(p)
    if "Protein" not in df.columns and "Target Sequence" in df.columns:
        df = df.rename(columns={"Target Sequence": "Protein"})
    if "Y" not in df.columns and "Label" in df.columns:
        df = df.rename(columns={"Label": "Y"})
    return df[["SMILES", "Protein", "Y"]].copy()


def collect_ratio_smiles_proteins():
    smiles, proteins = set(), set()
    rows = []
    for target in TARGETS:
        for ratio in RATIOS:
            for split in ["train", "val", "test_CHEMBL10"]:
                df = read_ratio_csv(target, ratio, split)
                smiles.update(df["SMILES"].astype(str))
                proteins.update(df["Protein"].astype(str))
                rows.append(
                    {
                        "target": target,
                        "ratio": ratio,
                        "split": split,
                        "rows": len(df),
                        "positives": int(df["Y"].sum()),
                        "negatives": int((df["Y"] == 0).sum()),
                        "unique_smiles": df["SMILES"].nunique(),
                        "unique_proteins": df["Protein"].nunique(),
                    }
                )
    return sorted(smiles), sorted(proteins), pd.DataFrame(rows)


def extract_missing_compounds(device="cuda"):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smiles, proteins, summary = collect_ratio_smiles_proteins()
    summary.to_csv(OUT_DIR / "all9_dtiam_ft_input_summary.csv", index=False)
    con = connect()
    have_s = {r[0] for r in con.execute("SELECT smi FROM compound")}
    have_p = {r[0] for r in con.execute("SELECT seq FROM protein")}
    miss_s = [s for s in smiles if s not in have_s]
    miss_p = [p for p in proteins if p not in have_p]
    print(
        f"ft unique_smiles={len(smiles)} missing_smiles={len(miss_s)} "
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
        for i, smi in enumerate(tqdm(miss_s, desc="ft compounds"), 1):
            _, pooled = bm.transform(smi, device)
            dim, blob = arr_to_blob(pooled.detach().cpu().numpy())
            cur.execute(
                "INSERT OR REPLACE INTO compound (smi, dim, vec) VALUES (?, ?, ?)",
                (smi, dim, sqlite3.Binary(blob)),
            )
            if i % 500 == 0:
                con.commit()
    con.commit()
    print("extract_missing_ft completed", flush=True)


def fetch_feature(con, table, key_col, key):
    row = con.execute(f"SELECT dim, vec FROM {table} WHERE {key_col}=?", (key,)).fetchone()
    if row is None:
        raise KeyError(f"missing {table} feature: {str(key)[:50]}")
    return blob_to_arr(row[1], row[0])


def make_x(df, con):
    smi_list = df["SMILES"].astype(str).tolist()
    seq_list = df["Protein"].astype(str).tolist()
    comp_cache, prot_cache = {}, {}
    first_smi, first_seq = smi_list[0], seq_list[0]
    first_comp = fetch_feature(con, "compound", "smi", first_smi)
    first_prot = fetch_feature(con, "protein", "seq", first_seq)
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


def metrics_dict(target, ratio, model, y, score, pred_path):
    y = np.asarray(y).astype(int)
    return {
        "target": target,
        "ratio": ratio,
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


def train_predict_all():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    cold_predictor = TabularPredictor.load(str(COLD_V4_MODEL))
    summaries = []

    for target in TARGETS:
        target_dir = OUT_DIR / target
        target_dir.mkdir(parents=True, exist_ok=True)
        for ratio in RATIOS:
            print(f"=== {target} {ratio} ===", flush=True)
            train_df = read_ratio_csv(target, ratio, "train")
            valid_df = read_ratio_csv(target, ratio, "val")
            test_df = read_ratio_csv(target, ratio, "test_CHEMBL10")

            x_train = make_x(train_df, con)
            x_valid = make_x(valid_df, con)
            x_test = make_x(test_df, con)

            s_train = cold_v4_score(cold_predictor, x_train)
            s_valid = cold_v4_score(cold_predictor, x_valid)
            s_test = cold_v4_score(cold_predictor, x_test)

            xh_train = np.column_stack([x_train, s_train]).astype(np.float32, copy=False)
            xh_valid = np.column_stack([x_valid, s_valid]).astype(np.float32, copy=False)
            xh_test = np.column_stack([x_test, s_test]).astype(np.float32, copy=False)

            y_train = train_df["Y"].astype(int).to_numpy()
            y_valid = valid_df["Y"].astype(int).to_numpy()
            y_test = test_df["Y"].astype(int).to_numpy()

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
                n_jobs=8,
            )
            clf.fit(
                xh_train,
                y_train,
                eval_set=[(xh_valid, y_valid)],
                eval_metric="auc",
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )

            valid_score = clf.predict_proba(xh_valid)[:, 1]
            test_score = clf.predict_proba(xh_test)[:, 1]

            model_name = f"cold_v4_frozen_head_ft_ratio_{ratio}"
            model_path = target_dir / f"{target}_DTIAM_{model_name}.joblib"
            joblib.dump(clf, model_path)

            valid_metrics = metrics_dict(target, ratio, model_name + "_valid", y_valid, valid_score, "")
            valid_metrics["model_file"] = str(model_path)
            pd.DataFrame([valid_metrics]).to_csv(
                target_dir / f"{target}_DTIAM_{model_name}_valid_metrics.csv", index=False
            )

            out = test_df.copy()
            out["DTIAM_score"] = test_score
            out["cold_v4_base_score"] = s_test
            out["model"] = model_name
            pred_path = target_dir / f"{target}_DTIAM_{model_name}_predictions.csv"
            out.to_csv(pred_path, index=False)

            test_metrics = metrics_dict(target, ratio, model_name, y_test, test_score, pred_path)
            test_metrics["model_file"] = str(model_path)
            pd.DataFrame([test_metrics]).to_csv(
                target_dir / f"{target}_DTIAM_{model_name}_metrics.csv", index=False
            )
            summaries.append(test_metrics)
            print(test_metrics, flush=True)

    ft_summary = pd.DataFrame(summaries)
    ft_summary.to_csv(OUT_DIR / "all9_dtiam_coldv4_frozen_head_ft_summary.csv", index=False)

    pretrain_path = PRETRAIN_SCREEN_DIR / "all9_dtiam_prediction_summary.csv"
    if pretrain_path.exists():
        pre = pd.read_csv(pretrain_path)
        pre = pre.copy()
        pre["ratio"] = "pretrain"
        common_cols = [
            "target",
            "ratio",
            "model",
            "rows",
            "positives",
            "AUROC",
            "AUPR",
            "EF0.5%",
            "EF1%",
            "EF2%",
            "EF5%",
            "EF10%",
            "prediction_file",
        ]
        combined = pd.concat([pre[common_cols], ft_summary[common_cols]], ignore_index=True)
        combined.to_csv(OUT_DIR / "all9_dtiam_pretrain_and_coldv4_frozen_head_ft_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract_missing", "train_predict"], required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.stage == "extract_missing":
        extract_missing_compounds(args.device)
    else:
        train_predict_all()


if __name__ == "__main__":
    main()
