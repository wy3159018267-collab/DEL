#!/usr/bin/env python3
from __future__ import annotations

import argparse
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

from finetune_auroraa_ddr1_mapk14_deepcoy_best_ratio_dtiam_frozen_head import (
    BERMOL_MODEL,
    CACHE_DB,
    COLD_V4_MODEL,
    arr_to_blob,
    ef_at,
    make_x,
    read_csv,
)


ROOT = Path(__file__).resolve().parents[1]
BASE = Path("/share/home/u25511/wangyan")
OUT_DIR = ROOT / "results" / "All9_DeepCoyGlobalTest_dtiam_publiccontrolft"
TARGETS = ["AuroraA", "BRD4", "CAIX", "CK1a", "CK1d", "DDR1", "MAPK14", "PARP2", "sEH"]

TESTS = {
    target: BASE
    / "CHEMBL_with_DUDE_csv_20260715"
    / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10"
    / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10.csv"
    for target in TARGETS
}

MODELS = {
    "AuroraA": ROOT / "results/auroraa_dtiam_publiccontrol_pubchem_1to10_coldv4_frozen_head_ft_lr5e6_ep10/AuroraA/AuroraA_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "BRD4": ROOT / "results/brd4_dtiam_publiccontrol_1to10_coldv4_frozen_head_ft_lr5e6_ep10/BRD4/BRD4_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "CAIX": ROOT / "results/caix_dtiam_publiccontrol_1to10_coldv4_frozen_head_ft_lr5e6_ep10/CAIX/CAIX_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "CK1a": ROOT / "results/ck1a_dtiam_publiccontrol_pubchem_1to10_coldv4_frozen_head_ft_lr5e6_ep10/CK1a/CK1a_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "CK1d": ROOT / "results/ck1d_dtiam_publiccontrol_pubchem_1to10_coldv4_frozen_head_ft_lr5e6_ep10/CK1d/CK1d_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "DDR1": ROOT / "results/ddr1_dtiam_publiccontrol_pubchem_1to10_coldv4_frozen_head_ft_lr5e6_ep10/DDR1/DDR1_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "MAPK14": ROOT / "results/mapk14_dtiam_publiccontrol_1to10_coldv4_frozen_head_ft_lr5e6_ep10/MAPK14/MAPK14_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "PARP2": ROOT / "results/parp2_dtiam_publiccontrol_pubchem_1to10_coldv4_frozen_head_ft_lr5e6_ep10/PARP2/PARP2_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
    "sEH": ROOT / "results/seh_dtiam_publiccontrol_pubchem_1to10_coldv4_frozen_head_ft_lr5e6_ep10/sEH/sEH_DTIAM_cold_v4_frozen_head_ft_publiccontrol_1to10.joblib",
}


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(CACHE_DB)
    con.execute("CREATE TABLE IF NOT EXISTS compound (smi TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")
    con.execute("CREATE TABLE IF NOT EXISTS protein (seq TEXT PRIMARY KEY, dim INTEGER, vec BLOB)")
    con.commit()
    return con


def extract_missing(targets: list[str], device: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    frames = [read_csv(TESTS[target]) for target in targets]
    smiles = sorted(set(pd.concat([df["SMILES"] for df in frames]).astype(str)))
    proteins = sorted(set(pd.concat([df["Protein"] for df in frames]).astype(str)))
    con = connect()
    have_s = {r[0] for r in con.execute("SELECT smi FROM compound")}
    have_p = {r[0] for r in con.execute("SELECT seq FROM protein")}
    miss_s = [s for s in smiles if s not in have_s]
    miss_p = [p for p in proteins if p not in have_p]
    pd.DataFrame([{"targets": ",".join(targets), "unique_smiles": len(smiles), "missing_smiles": len(miss_s), "unique_proteins": len(proteins), "missing_proteins": len(miss_p)}]).to_csv(
        OUT_DIR / "DTIAM_all9_publiccontrolft_DeepCoyGlobalTest_feature_missing_summary.csv",
        index=False,
    )
    print(f"missing_smiles={len(miss_s)} missing_proteins={len(miss_p)}", flush=True)
    if miss_p:
        raise RuntimeError(f"Missing protein features: {len(miss_p)}")
    if not miss_s:
        return
    with open(BERMOL_MODEL, "rb") as f:
        bm = dill.load(f)
    bm.model.to(device)
    bm.model.eval()
    cur = con.cursor()
    with torch.no_grad():
        for i, smi in enumerate(tqdm(miss_s, desc="all9 publiccontrolft DeepCoyGlobalTest DTIAM compounds"), 1):
            _, pooled = bm.transform(smi, device)
            dim, blob = arr_to_blob(pooled.detach().cpu().numpy())
            cur.execute("INSERT OR REPLACE INTO compound (smi, dim, vec) VALUES (?, ?, ?)", (smi, dim, sqlite3.Binary(blob)))
            if i % 500 == 0:
                con.commit()
    con.commit()


def predict(targets: list[str]) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    con = connect()
    cold_predictor = TabularPredictor.load(str(COLD_V4_MODEL))
    rows = []
    for target in targets:
        model_path = MODELS[target]
        if not model_path.exists():
            raise FileNotFoundError(model_path)
        df = read_csv(TESTS[target])
        x = make_x(df, con)
        base_score = np.asarray(cold_predictor.predict_proba(pd.DataFrame(x)).iloc[:, 1], dtype=np.float32)
        xh = np.column_stack([x, base_score]).astype(np.float32, copy=False)
        clf = joblib.load(model_path)
        score = clf.predict_proba(xh)[:, 1]
        y = df["Y"].to_numpy().astype(int)
        target_dir = OUT_DIR / target
        target_dir.mkdir(parents=True, exist_ok=True)
        out = df.copy()
        out["DTIAM_score"] = score
        out["cold_v4_base_score"] = base_score
        out = out.sort_values("DTIAM_score", ascending=False).reset_index(drop=True)
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        pred_path = target_dir / f"{target}_DeepCoyGlobalTest_DTIAM_publiccontrolft_predictions.csv"
        out.to_csv(pred_path, index=False)
        row = {
            "target": target,
            "test_set": "DeepCoy_global_MWmatched_1to10",
            "model": "DTIAM",
            "stage": "publiccontrolft_1to10",
            "rows": int(len(y)),
            "positives": int(y.sum()),
            "negatives": int((y == 0).sum()),
            "AUROC": roc_auc_score(y, score) if len(set(y)) > 1 else np.nan,
            "AUPRC": average_precision_score(y, score) if len(set(y)) > 1 else np.nan,
            "EF0.5%": ef_at(y, score, 0.005),
            "EF1%": ef_at(y, score, 0.01),
            "EF2%": ef_at(y, score, 0.02),
            "EF5%": ef_at(y, score, 0.05),
            "EF10%": ef_at(y, score, 0.10),
            "model_file": str(model_path),
            "prediction_file": str(pred_path),
        }
        pd.DataFrame([row]).to_csv(target_dir / f"{target}_DeepCoyGlobalTest_DTIAM_publiccontrolft_summary.csv", index=False)
        rows.append(row)
        print(row, flush=True)
    pd.DataFrame(rows).to_csv(OUT_DIR / "DTIAM_all9_DeepCoyGlobalTest_publiccontrolft_summary.csv", index=False)


def parse_targets(raw: list[str] | None) -> list[str]:
    targets = raw or TARGETS
    unknown = [target for target in targets if target not in TARGETS]
    if unknown:
        raise ValueError(f"Unsupported targets: {unknown}")
    return targets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["extract_missing", "predict"], required=True)
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    targets = parse_targets(args.targets)
    if args.stage == "extract_missing":
        extract_missing(targets, args.device)
    else:
        predict(targets)


if __name__ == "__main__":
    main()
