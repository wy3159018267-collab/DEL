#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from predict_all9_hitscreen_mmf import predict_one

try:
    from rdkit.ML.Scoring import Scoring
except Exception:  # pragma: no cover - keeps prediction usable if RDKit scoring is unavailable.
    Scoring = None


BASE = Path("/share/home/u25511/wangyan")
CSV_BASE = BASE / "CHEMBL_with_DUDE_csv_20260715"
CONFIG_DIR = BASE / "MMF_DTI/config/finetune_all9_zincneg_1to10_coldv4_lr5e6_ep10"
WEIGHT_ROOT = BASE / "MMF_DTI/weights"
OUT_DIR = BASE / "MMF_DTI/results/all9_zincnegft_DUDE_DeepCoy_ZINC_test_mmf"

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
    raise ValueError(f"unknown testset: {testset}")


def zincneg_model_paths(target: str) -> tuple[Path, Path, str]:
    dataset = f"HITSCREEN_MMF_FT_COLDV4_{target}_ZINCneg_1to10_lr5e6_ep10"
    config = CONFIG_DIR / f"{dataset}.yaml"
    ckpt_dir = (
        WEIGHT_ROOT
        / f"Dataset-{dataset}_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No"
    )
    ckpts = sorted(ckpt_dir.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    return config, ckpts[-1], dataset


def load_raw_test(src: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = pd.read_csv(src, low_memory=False)
    required = ["ID", "SMILES", "Y", "Protein"]
    missing = [col for col in required if col not in raw.columns]
    if missing:
        raise ValueError(f"{src} missing columns: {missing}")
    raw = raw.copy()
    raw["Y"] = pd.to_numeric(raw["Y"], errors="raise").astype(int)
    mmf_df = raw.rename(columns={"Protein": "Target Sequence", "Y": "Label"})
    mmf_df = mmf_df[["SMILES", "Target Sequence", "Label"]].copy()
    return raw, mmf_df


def ef_metrics(y_true: np.ndarray, y_score: np.ndarray, pcts=(0.1, 0.5, 1.0, 5.0)) -> dict:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    active_rate = float(y_true.mean()) if len(y_true) else np.nan
    out = {}
    for pct in pcts:
        k = max(1, int(math.ceil(len(y_true) * pct / 100.0)))
        hits = int(y_sorted[:k].sum())
        ef = (hits / k) / active_rate if active_rate > 0 else np.nan
        out[f"EF{pct:g}%"] = float(ef)
        out[f"hits{pct:g}%"] = hits
        out[f"top_k{pct:g}%"] = k
    return out


def summarize(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    row = {
        "n": int(len(y_true)),
        "actives": int(y_true.sum()),
        "decoys": int((1 - y_true).sum()),
        "score_min": float(np.min(y_score)),
        "score_median": float(np.median(y_score)),
        "score_max": float(np.max(y_score)),
        "score_std": float(np.std(y_score)),
        "unique_scores": int(pd.Series(y_score).nunique()),
    }
    if len(np.unique(y_true)) == 2 and row["unique_scores"] > 1:
        row["AUROC"] = float(roc_auc_score(y_true, y_score))
        row["AUPRC"] = float(average_precision_score(y_true, y_score))
        if Scoring is not None:
            row["BEDROC"] = float(
                Scoring.CalcBEDROC(
                    [[float(score), int(truth)] for score, truth in zip(y_score, y_true)],
                    1,
                    80.5,
                )
            )
        else:
            row["BEDROC"] = np.nan
    else:
        row["AUROC"] = np.nan
        row["AUPRC"] = np.nan
        row["BEDROC"] = np.nan
    row.update(ef_metrics(y_true, y_score))
    return row


def run_one(task_index: int, batch_size: int, num_workers: int, device: int) -> dict:
    target = TARGETS[task_index // len(TESTSETS)]
    testset = TESTSETS[task_index % len(TESTSETS)]
    src = test_source(target, testset)
    config, ckpt, d_mode = zincneg_model_paths(target)
    for path in [src, config, ckpt]:
        if not path.exists():
            raise FileNotFoundError(path)

    raw_df, mmf_df = load_raw_test(src)
    y_true = raw_df["Y"].to_numpy(dtype=int)
    print(f"===== MMF-DTI ZINCnegFT {target} / {testset} =====", flush=True)
    print(f"source={src}", flush=True)
    print(f"n={len(raw_df)} positives={int(y_true.sum())} negatives={int((1 - y_true).sum())}", flush=True)
    print(f"ckpt={ckpt}", flush=True)
    print(f"config={config}", flush=True)

    score = predict_one(
        ckpt,
        config,
        mmf_df,
        batch_size=batch_size,
        num_workers=num_workers,
        device_no=device,
        d_mode=d_mode,
    )
    ranked = raw_df.copy()
    ranked["score"] = score
    ranked = ranked.sort_values("score", ascending=False).reset_index(drop=True)
    ranked.insert(0, "rank", np.arange(1, len(ranked) + 1))

    out_subdir = OUT_DIR / target / testset
    out_subdir.mkdir(parents=True, exist_ok=True)
    pred_path = out_subdir / f"{target}_{testset}_MMF_DTI_ZINCnegFT_1to10_ranked_predictions.csv"
    ranked.to_csv(pred_path, index=False)

    row = {
        "target": target,
        "test_set": testset,
        "model": "MMF-DTI",
        "state": "ZINCneg FT",
        "ratio": "1to10",
        "model_path": str(ckpt),
        "config_path": str(config),
        "source_file": str(src),
        "prediction_path": str(pred_path),
    }
    row.update(summarize(y_true, score))
    summary_path = out_subdir / f"{target}_{testset}_MMF_DTI_ZINCnegFT_1to10_summary.csv"
    pd.DataFrame([row]).to_csv(summary_path, index=False)
    print(json.dumps(row, ensure_ascii=False), flush=True)
    return row


def aggregate_existing() -> Path:
    rows = []
    for target in TARGETS:
        for testset in TESTSETS:
            path = OUT_DIR / target / testset / f"{target}_{testset}_MMF_DTI_ZINCnegFT_1to10_summary.csv"
            if path.exists():
                rows.append(pd.read_csv(path))
    out_path = OUT_DIR / "all9_MMF_DTI_ZINCnegFT_DUDE_DeepCoy_ZINC_summary.csv"
    if rows:
        pd.concat(rows, ignore_index=True).to_csv(out_path, index=False)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-index", type=int, default=None, help="0-26 maps 9 targets x 3 test sets.")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=7)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--aggregate-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.aggregate_only:
        print(f"Wrote {aggregate_existing()}")
        return

    if args.task_index is None:
        rows = [
            run_one(i, args.batch_size, args.num_workers, args.device)
            for i in range(len(TARGETS) * len(TESTSETS))
        ]
        out_path = OUT_DIR / "all9_MMF_DTI_ZINCnegFT_DUDE_DeepCoy_ZINC_summary.csv"
        pd.DataFrame(rows).to_csv(out_path, index=False)
        print(f"Wrote {out_path}")
        return

    max_index = len(TARGETS) * len(TESTSETS) - 1
    if not 0 <= args.task_index <= max_index:
        raise ValueError(f"--task-index must be between 0 and {max_index}")
    run_one(args.task_index, args.batch_size, args.num_workers, args.device)
    print(f"Updated aggregate candidate: {aggregate_existing()}")


if __name__ == "__main__":
    main()
