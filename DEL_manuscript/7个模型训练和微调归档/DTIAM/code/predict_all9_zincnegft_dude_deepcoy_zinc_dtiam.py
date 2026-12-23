#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sqlite3
from pathlib import Path

import dill
import joblib
import numpy as np
import pandas as pd
import torch
from autogluon.tabular import TabularPredictor
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm

try:
    from rdkit.ML.Scoring import Scoring
except Exception:
    Scoring = None

from finetune_all9_zincneg_1to10_dtiam_frozen_head import (
    BERMOL_MODEL,
    CACHE_DB,
    COLD_V4_MODEL,
    arr_to_blob,
    make_x,
)
from finetune_auroraa_ddr1_mapk14_deepcoy_best_ratio_dtiam_frozen_head import read_csv


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/share/home/u25511/wangyan")
CSV_BASE = BASE / "CHEMBL_with_DUDE_csv_20260715"
MODEL_ROOT = ROOT / "results/all9_dtiam_zincneg_1to10_coldv4_frozen_head_ft_lr5e6_ep10"
OUT_DIR = ROOT / "results/all9_zincnegft_DUDE_DeepCoy_ZINC_test_dtiam"

TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]
TESTSETS = ["DUDE", "DeepCoy", "ZINC"]


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(CACHE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS compound (smi TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")
    con.execute("CREATE TABLE IF NOT EXISTS protein (seq TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")
    con.commit()
    return con


def dude_source(target: str) -> Path:
    if target == "BRD4":
        return CSV_BASE / "BRD4_CHEMBL10_with_DUDE.csv"
    if target == "AuroraA":
        return CSV_BASE / "Aurora_A_CHEMBL_with_DUDE.csv"
    return CSV_BASE / f"{target}_CHEMBL_with_DUDE.csv"


def test_source(target: str, testset: str) -> Path:
    if testset == "DUDE":
        return dude_source(target)
    if testset == "DeepCoy":
        return (
            CSV_BASE
            / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10"
            / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10.csv"
        )
    if testset == "ZINC":
        return (
            CSV_BASE
            / f"{target}_CHEMBL10_ZINC_random_MWLogPmatched_1to10"
            / f"{target}_CHEMBL10_ZINC_random_MWLogPmatched_1to10.csv"
        )
    raise ValueError(f"unknown test set: {testset}")


def model_path(target: str) -> Path:
    return MODEL_ROOT / target / f"{target}_DTIAM_cold_v4_frozen_head_ft_zincneg_1to10.joblib"


def collect_tests() -> tuple[list[str], list[str], pd.DataFrame]:
    smiles: set[str] = set()
    proteins: set[str] = set()
    rows = []
    for target in TARGETS:
        for testset in TESTSETS:
            src = test_source(target, testset)
            df = read_csv(src)
            smiles.update(df["SMILES"].astype(str))
            proteins.update(df["Protein"].astype(str))
            vc = df["Y"].value_counts().to_dict()
            rows.append(
                {
                    "target": target,
                    "test_set": testset,
                    "source": str(src),
                    "rows": int(len(df)),
                    "positives": int(vc.get(1, 0)),
                    "negatives": int(vc.get(0, 0)),
                    "unique_smiles": int(df["SMILES"].nunique()),
                    "unique_proteins": int(df["Protein"].nunique()),
                }
            )
    return sorted(smiles), sorted(proteins), pd.DataFrame(rows)


def extract_missing(device: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    smiles, proteins, input_summary = collect_tests()
    input_summary.to_csv(OUT_DIR / "all9_DTIAM_ZINCnegFT_test_input_summary.csv", index=False)
    con = connect()
    have_s = {r[0] for r in con.execute("SELECT smi FROM compound")}
    have_p = {r[0] for r in con.execute("SELECT seq FROM protein")}
    miss_s = [s for s in smiles if s not in have_s]
    miss_p = [p for p in proteins if p not in have_p]
    pd.DataFrame(
        [
            {
                "unique_smiles": len(smiles),
                "missing_smiles": len(miss_s),
                "unique_proteins": len(proteins),
                "missing_proteins": len(miss_p),
            }
        ]
    ).to_csv(OUT_DIR / "all9_DTIAM_ZINCnegFT_feature_missing_summary.csv", index=False)
    print(f"unique_smiles={len(smiles)} missing_smiles={len(miss_s)}", flush=True)
    print(f"unique_proteins={len(proteins)} missing_proteins={len(miss_p)}", flush=True)
    if miss_p:
        raise RuntimeError(f"Protein features should already exist, missing={len(miss_p)}")
    if not miss_s:
        print("No missing compound features.", flush=True)
        return

    with open(BERMOL_MODEL, "rb") as f:
        bm = dill.load(f)
    bm.model.to(device)
    bm.model.eval()
    cur = con.cursor()
    with torch.no_grad():
        for i, smi in enumerate(tqdm(miss_s, desc="all9 DTIAM ZINCnegFT test compounds"), 1):
            _, pooled = bm.transform(smi, device)
            dim, blob = arr_to_blob(pooled.detach().cpu().numpy())
            cur.execute(
                "INSERT OR REPLACE INTO compound (smi, dim, vec) VALUES (?, ?, ?)",
                (smi, dim, sqlite3.Binary(blob)),
            )
            if i % 500 == 0:
                con.commit()
    con.commit()


def ef_at(y_true: np.ndarray, y_score: np.ndarray, frac: float) -> float:
    if len(y_true) == 0 or y_true.sum() == 0:
        return np.nan
    k = max(1, int(math.ceil(len(y_true) * frac)))
    idx = np.argsort(-y_score)[:k]
    return float(y_true[idx].sum() / k / (y_true.sum() / len(y_true)))


def metric_row(target: str, testset: str, y_true: np.ndarray, score: np.ndarray, pred_path: Path) -> dict:
    y_true = np.asarray(y_true).astype(int)
    row = {
        "target": target,
        "test_set": testset,
        "model": "DTIAM",
        "state": "ZINCneg FT",
        "ratio": "1to10",
        "rows": int(len(y_true)),
        "positives": int(y_true.sum()),
        "negatives": int((y_true == 0).sum()),
        "AUROC": roc_auc_score(y_true, score) if len(set(y_true)) > 1 else np.nan,
        "AUPRC": average_precision_score(y_true, score) if len(set(y_true)) > 1 else np.nan,
        "EF0.5%": ef_at(y_true, score, 0.005),
        "EF1%": ef_at(y_true, score, 0.01),
        "EF2%": ef_at(y_true, score, 0.02),
        "EF5%": ef_at(y_true, score, 0.05),
        "EF10%": ef_at(y_true, score, 0.10),
        "model_file": str(model_path(target)),
        "source_file": str(test_source(target, testset)),
        "prediction_file": str(pred_path),
    }
    if Scoring is not None and len(set(y_true)) > 1:
        row["BEDROC"] = float(
            Scoring.CalcBEDROC(
                [[float(s), int(y)] for s, y in zip(score, y_true)],
                1,
                80.5,
            )
        )
    else:
        row["BEDROC"] = np.nan
    return row


def predict_one_task(task_index: int) -> dict:
    target = TARGETS[task_index // len(TESTSETS)]
    testset = TESTSETS[task_index % len(TESTSETS)]
    src = test_source(target, testset)
    clf_path = model_path(target)
    for path in [src, clf_path, COLD_V4_MODEL]:
        if not path.exists():
            raise FileNotFoundError(path)

    print(f"===== DTIAM ZINCnegFT {target} / {testset} =====", flush=True)
    print(f"source={src}", flush=True)
    print(f"model={clf_path}", flush=True)
    con = connect()
    df = read_csv(src)
    x = make_x(df, con)
    cold_predictor = TabularPredictor.load(str(COLD_V4_MODEL))
    base_score = np.asarray(cold_predictor.predict_proba(pd.DataFrame(x)).iloc[:, 1], dtype=np.float32)
    xh = np.column_stack([x, base_score]).astype(np.float32, copy=False)
    clf = joblib.load(clf_path)
    score = np.asarray(clf.predict_proba(xh)[:, 1], dtype=np.float32)

    out = df.copy()
    out["DTIAM_score"] = score
    out["cold_v4_base_score"] = base_score
    out = out.sort_values("DTIAM_score", ascending=False).reset_index(drop=True)
    out.insert(0, "rank", np.arange(1, len(out) + 1))

    target_dir = OUT_DIR / target / testset
    target_dir.mkdir(parents=True, exist_ok=True)
    pred_path = target_dir / f"{target}_{testset}_DTIAM_ZINCnegFT_1to10_predictions.csv"
    out.to_csv(pred_path, index=False)
    row = metric_row(target, testset, df["Y"].to_numpy(), score, pred_path)
    pd.DataFrame([row]).to_csv(target_dir / f"{target}_{testset}_DTIAM_ZINCnegFT_1to10_metrics.csv", index=False)
    print(row, flush=True)
    return row


def aggregate_existing() -> Path:
    frames = []
    for target in TARGETS:
        for testset in TESTSETS:
            path = OUT_DIR / target / testset / f"{target}_{testset}_DTIAM_ZINCnegFT_1to10_metrics.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
    out_path = OUT_DIR / "all9_DTIAM_ZINCnegFT_DUDE_DeepCoy_ZINC_summary.csv"
    if frames:
        pd.concat(frames, ignore_index=True).to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract_missing", "predict", "aggregate"], required=True)
    parser.add_argument("--task-index", type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "extract_missing":
        extract_missing(args.device)
    elif args.stage == "aggregate":
        print(f"Wrote {aggregate_existing()}")
    else:
        if args.task_index is None:
            raise ValueError("--task-index is required for --stage predict")
        max_index = len(TARGETS) * len(TESTSETS) - 1
        if not 0 <= args.task_index <= max_index:
            raise ValueError(f"--task-index must be between 0 and {max_index}")
        predict_one_task(args.task_index)
        print(f"Updated aggregate candidate: {aggregate_existing()}")


if __name__ == "__main__":
    main()
