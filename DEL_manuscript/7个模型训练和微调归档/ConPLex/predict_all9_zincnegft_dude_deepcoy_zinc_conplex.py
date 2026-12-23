#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from predict_all9_hitscreen_conplex import predict_one_model, summarize_predictions


BASE = Path("/share/home/u25511/wangyan")
CSV_BASE = BASE / "CHEMBL_with_DUDE_csv_20260715"
DATA_ROOT = BASE / "ConPLex/datasets_hs_conplex/all9_ZINCnegFT_DUDE_DeepCoy_ZINC_test"
OUT_DIR = BASE / "ConPLex/results/all9_zincnegft_DUDE_DeepCoy_ZINC_test_conplex"

TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]
TESTSETS = ["DUDE", "DeepCoy", "ZINC"]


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
        name = f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10"
    elif testset == "ZINC":
        name = f"{target}_CHEMBL10_ZINC_random_MWLogPmatched_1to10"
    else:
        raise ValueError(f"Unknown testset: {testset}")
    return CSV_BASE / name / f"{name}.csv"


def model_path(target: str) -> Path:
    run_id = f"conplex_{target}_ZINCneg_1to10_coldv4_mlp_head_ep50_lr5e5_ep10"
    return (
        BASE
        / "ConPLex"
        / f"best_models_hitscreen_finetune_{target}_ZINCneg_1to10_mlp_head"
        / run_id
        / f"{run_id}_best_model.pt"
    )


def task_table() -> list[dict[str, str | int]]:
    tasks = []
    for target in TARGETS:
        for testset in TESTSETS:
            tasks.append({"task_index": len(tasks), "target": target, "test_set": testset})
    return tasks


def prepare_test_csv(target: str, testset: str, src: Path) -> tuple[pd.DataFrame, Path]:
    df = pd.read_csv(src, low_memory=False)
    required = {"SMILES", "Protein", "Y"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{src} missing columns: {sorted(missing)}")

    keep_cols = [c for c in ["ID", "Drug_ID", "SMILES", "Protein", "Y"] if c in df.columns]
    out = df[keep_cols].copy()
    out = out.rename(columns={"Protein": "Target Sequence", "Y": "Label"})
    out["Label"] = pd.to_numeric(out["Label"], errors="raise").astype(int)
    if "ID" not in out.columns:
        out.insert(0, "ID", [f"{target}_{testset}_{i}" for i in range(len(out))])

    data_dir = DATA_ROOT / target / testset / "ratio_1to10" / "DAVIS"
    data_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(data_dir / "test.csv")
    return out, data_dir


def maybe_bedroc(y_true: np.ndarray, y_score: np.ndarray, alpha: float = 20.0) -> float:
    try:
        from rdkit.ML.Scoring import Scoring
    except Exception:
        return np.nan
    try:
        scores = sorted(zip(y_score, y_true), key=lambda x: x[0], reverse=True)
        rdkit_scores = [[float(score), int(label)] for score, label in scores]
        return float(Scoring.CalcBEDROC(rdkit_scores, 1, alpha))
    except Exception:
        return np.nan


def run_one(task: dict[str, str | int], batch_size: int, device_arg: str) -> dict:
    target = str(task["target"])
    testset = str(task["test_set"])
    src = test_source(target, testset)
    ckpt = model_path(target)
    if not src.exists():
        raise FileNotFoundError(src)
    if not ckpt.exists():
        raise FileNotFoundError(ckpt)

    test_df, data_dir = prepare_test_csv(target, testset, src)
    y_true = test_df["Label"].to_numpy(dtype=int)
    if device_arg == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device(f"cuda:{device_arg}" if torch.cuda.is_available() else "cpu")

    print(f"Task {task['task_index']}: {target} {testset}", flush=True)
    print(f"source={src}", flush=True)
    print(f"checkpoint={ckpt}", flush=True)
    print(f"device={device}", flush=True)

    preds = predict_one_model(
        ckpt,
        test_df,
        data_dir,
        "SimpleCoembeddingSigmoidMLPHead",
        batch_size,
        device,
    )

    out_dir = OUT_DIR / target / testset
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_df = test_df.copy()
    pred_df["score"] = preds
    pred_df = pred_df.sort_values("score", ascending=False).reset_index(drop=True)
    pred_df.insert(0, "rank", np.arange(1, len(pred_df) + 1))
    pred_path = out_dir / f"{target}_{testset}_ConPLex_ZINCnegFT_1to10_ranked_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    summary = {
        "target": target,
        "test_set": testset,
        "model": "ConPLex",
        "stage": "ZINCneg FT",
        "ratio": "1to10",
        "architecture": "SimpleCoembeddingSigmoidMLPHead",
        "source_file": str(src),
        "model_path": str(ckpt),
        "prediction_path": str(pred_path),
    }
    summary.update(summarize_predictions(y_true, preds))
    summary["BEDROC"] = maybe_bedroc(y_true, preds)
    summary_path = out_dir / f"{target}_{testset}_ConPLex_ZINCnegFT_1to10_summary.csv"
    pd.DataFrame([summary]).to_csv(summary_path, index=False)
    print(pd.DataFrame([summary])[["target", "test_set", "AUROC", "AUPRC", "BEDROC", "top1pct_EF", "top5pct_EF"]].to_string(index=False), flush=True)
    return summary


def aggregate() -> Path:
    rows = []
    for path in sorted(OUT_DIR.glob("*/*/*_summary.csv")):
        rows.append(pd.read_csv(path))
    if not rows:
        raise FileNotFoundError(f"No summary files under {OUT_DIR}")
    combined = pd.concat(rows, ignore_index=True)
    combined = combined.sort_values(["target", "test_set"]).reset_index(drop=True)
    out_path = OUT_DIR / "all9_ConPLex_ZINCnegFT_DUDE_DeepCoy_ZINC_test_summary.csv"
    combined.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-index", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="0")
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        print(f"Wrote combined summary: {aggregate()}", flush=True)
        return

    tasks = task_table()
    if args.task_index is None:
        rows = [run_one(task, args.batch_size, args.device) for task in tasks]
        pd.DataFrame(rows).to_csv(OUT_DIR / "all9_ConPLex_ZINCnegFT_DUDE_DeepCoy_ZINC_test_summary.csv", index=False)
        return
    if args.task_index < 0 or args.task_index >= len(tasks):
        raise IndexError(f"--task-index must be in [0, {len(tasks) - 1}]")
    run_one(tasks[args.task_index], args.batch_size, args.device)


if __name__ == "__main__":
    main()
