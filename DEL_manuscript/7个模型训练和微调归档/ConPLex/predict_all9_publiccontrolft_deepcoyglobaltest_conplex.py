#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from predict_all9_hitscreen_conplex import predict_one_model, summarize_predictions


BASE = Path("/share/home/u25511/wangyan")
DATA_ROOT = BASE / "ConPLex/datasets_hs_conplex/all9_PublicControlFT_DeepCoyGlobalTest_1to10"
OUT_DIR = BASE / "ConPLex/results/All9_DeepCoyGlobalTest_ConPLex_publiccontrolft"
TARGETS = ["AuroraA", "BRD4", "CAIX", "CK1a", "CK1d", "DDR1", "MAPK14", "PARP2", "sEH"]

TESTS = {
    target: BASE
    / "CHEMBL_with_DUDE_csv_20260715"
    / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10"
    / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10.csv"
    for target in TARGETS
}

MODELS = {
    "AuroraA": BASE / "ConPLex/best_models_hitscreen_finetune_AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_mlp_head/conplex_AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "BRD4": BASE / "ConPLex/best_models_hitscreen_finetune_BRD4_PublicControl_DUDEall_1to10_mlp_head/conplex_BRD4_PublicControl_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_BRD4_PublicControl_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "CAIX": BASE / "ConPLex/best_models_hitscreen_finetune_CAIX_PublicControl_DUDEall_1to10_mlp_head/conplex_CAIX_PublicControl_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_CAIX_PublicControl_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "CK1a": BASE / "ConPLex/best_models_hitscreen_finetune_CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_mlp_head/conplex_CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "CK1d": BASE / "ConPLex/best_models_hitscreen_finetune_CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_mlp_head/conplex_CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "DDR1": BASE / "ConPLex/best_models_hitscreen_finetune_DDR1_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_mlp_head/conplex_DDR1_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_DDR1_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "MAPK14": BASE / "ConPLex/best_models_hitscreen_finetune_MAPK14_PublicControl_DUDEall_1to10_mlp_head/conplex_MAPK14_PublicControl_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_MAPK14_PublicControl_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "PARP2": BASE / "ConPLex/best_models_hitscreen_finetune_PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_mlp_head/conplex_PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
    "sEH": BASE / "ConPLex/best_models_hitscreen_finetune_sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_mlp_head/conplex_sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10/conplex_sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_coldv4_mlp_head_ep50_lr5e5_ep10_best_model.pt",
}


def prepare_test(target: str, src: Path) -> tuple[pd.DataFrame, Path]:
    df = pd.read_csv(src, low_memory=False)
    missing = {"SMILES", "Protein", "Y"} - set(df.columns)
    if missing:
        raise ValueError(f"{src} missing columns: {sorted(missing)}")
    out = df[["SMILES", "Protein", "Y"]].rename(columns={"Protein": "Target Sequence", "Y": "Label"})
    out["Label"] = pd.to_numeric(out["Label"], errors="raise").astype(int)
    data_dir = DATA_ROOT / target / "ratio_1to10" / "DAVIS"
    data_dir.mkdir(parents=True, exist_ok=True)
    out.to_csv(data_dir / "test.csv")
    return out, data_dir


def run_target(target: str, batch_size: int, device: torch.device) -> dict:
    model_path = MODELS[target]
    test_path = TESTS[target]
    if not model_path.exists():
        raise FileNotFoundError(model_path)
    if not test_path.exists():
        raise FileNotFoundError(test_path)
    test_df, data_dir = prepare_test(target, test_path)
    y_true = test_df["Label"].to_numpy(dtype=int)
    preds = predict_one_model(model_path, test_df, data_dir, "SimpleCoembeddingSigmoidMLPHead", batch_size, device)
    target_dir = OUT_DIR / target
    target_dir.mkdir(parents=True, exist_ok=True)
    pred_df = test_df.copy()
    pred_df["score"] = preds
    pred_df = pred_df.sort_values("score", ascending=False).reset_index(drop=True)
    pred_df.insert(0, "rank", np.arange(1, len(pred_df) + 1))
    pred_path = target_dir / f"{target}_DeepCoyGlobalTest_ConPLex_publiccontrolft_ranked_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    row = {
        "target": target,
        "test_set": "DeepCoy_global_MWmatched_1to10",
        "model": "ConPLex",
        "stage": "publiccontrolft_1to10",
        "model_path": str(model_path),
        "test_path": str(test_path),
        "prediction_path": str(pred_path),
    }
    row.update(summarize_predictions(y_true, preds))
    pd.DataFrame([row]).to_csv(target_dir / f"{target}_DeepCoyGlobalTest_ConPLex_publiccontrolft_summary.csv", index=False)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-index", type=int)
    parser.add_argument("--targets", nargs="*", default=TARGETS)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="0")
    args = parser.parse_args()
    selected = args.targets
    if args.target_index is not None:
        selected = [selected[args.target_index]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    rows = []
    for target in selected:
        row = run_target(target, args.batch_size, device)
        rows.append(row)
        print(row, flush=True)
    suffix = selected[0] if len(selected) == 1 else "combined"
    pd.DataFrame(rows).to_csv(OUT_DIR / f"ConPLex_DeepCoyGlobalTest_publiccontrolft_{suffix}_summary.csv", index=False)


if __name__ == "__main__":
    main()
