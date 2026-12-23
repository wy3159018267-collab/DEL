#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from predict_all9_hitscreen_mmf import load_screen_df, predict_one, summarize


BASE = Path("/share/home/u25511/wangyan")
DATA_ROOT = BASE / "ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen"
OUT_DIR = BASE / "MMF_DTI/results/All9_DeepCoyGlobalTest_MMF-DTI_publiccontrolft"

TARGETS = ["AuroraA", "BRD4", "CAIX", "CK1a", "CK1d", "DDR1", "MAPK14", "PARP2", "sEH"]

INFO = {
    "AuroraA": {
        "config": BASE / "MMF_DTI/config/finetune_auroraa_publiccontrol_pubchem_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=008-valid_loss=0.1519-valid_auroc=0.9377-valid_auprc=0.7375.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10",
    },
    "BRD4": {
        "config": BASE / "MMF_DTI/config/finetune_brd4_publiccontrol_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_BRD4_PublicControl_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_BRD4_PublicControl_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=007-valid_loss=0.0053-valid_auroc=0.9999-valid_auprc=0.9994.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_BRD4_PublicControl_DUDEall_1to10_lr5e6_ep10",
    },
    "CAIX": {
        "config": BASE / "MMF_DTI/config/finetune_caix_publiccontrol_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_CAIX_PublicControl_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_CAIX_PublicControl_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=009-valid_loss=0.0785-valid_auroc=0.9783-valid_auprc=0.9322.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_CAIX_PublicControl_DUDEall_1to10_lr5e6_ep10",
    },
    "CK1a": {
        "config": BASE / "MMF_DTI/config/finetune_ck1a_publiccontrol_pubchem_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=007-valid_loss=0.1708-valid_auroc=0.9312-valid_auprc=0.6462.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10",
    },
    "CK1d": {
        "config": BASE / "MMF_DTI/config/finetune_ck1d_publiccontrol_pubchem_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=009-valid_loss=0.1311-valid_auroc=0.9566-valid_auprc=0.8053.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10",
    },
    "DDR1": {
        "config": BASE / "MMF_DTI/config/finetune_ddr1_publiccontrol_pubchem_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_DDR1_PublicControl_ChEMBL_BindingDB_PubChem_p4p5_30uM_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_DDR1_PublicControl_ChEMBL_BindingDB_PubChem_p4p5_30uM_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=009-valid_loss=0.0828-valid_auroc=0.9740-valid_auprc=0.9214.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_DDR1_PublicControl_ChEMBL_BindingDB_PubChem_p4p5_30uM_DUDEall_1to10_lr5e6_ep10",
    },
    "MAPK14": {
        "config": BASE / "MMF_DTI/config/finetune_mapk14_publiccontrol_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_MAPK14_PublicControl_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_MAPK14_PublicControl_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=008-valid_loss=0.0007-valid_auroc=1.0000-valid_auprc=1.0000.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_MAPK14_PublicControl_DUDEall_1to10_lr5e6_ep10",
    },
    "PARP2": {
        "config": BASE / "MMF_DTI/config/finetune_parp2_publiccontrol_pubchem_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=009-valid_loss=0.0972-valid_auroc=0.9798-valid_auprc=0.8625.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10",
    },
    "sEH": {
        "config": BASE / "MMF_DTI/config/finetune_seh_publiccontrol_pubchem_1to10_coldv4_lr5e6_ep10/HITSCREEN_MMF_FT_COLDV4_sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10.yaml",
        "ckpt": BASE / "MMF_DTI/weights/Dataset-HITSCREEN_MMF_FT_COLDV4_sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=009-valid_loss=0.1729-valid_auroc=0.9090-valid_auprc=0.6956.ckpt",
        "d_mode": "HITSCREEN_MMF_FT_COLDV4_sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_1to10_lr5e6_ep10",
    },
}


def load_deepcoy_screen(target: str) -> pd.DataFrame:
    if target == "BRD4":
        return load_screen_df(BASE / "ColdstartCPI/Datasets/HitScreen_BRD4_DeepCoyGlobalTest_screen", target)
    if target == "CAIX":
        return load_screen_df(BASE / "ColdstartCPI/Datasets/HitScreen_CAIX_DeepCoyGlobalTest_screen", target)
    return load_screen_df(DATA_ROOT, target)


def run_one(target: str, batch_size: int, num_workers: int, device_no: int) -> dict:
    info = INFO[target]
    for key in ["config", "ckpt"]:
        if not info[key].exists():
            raise FileNotFoundError(info[key])
    test_df = load_deepcoy_screen(target)
    y_true = test_df["Label"].to_numpy(dtype=int)
    score = predict_one(
        info["ckpt"],
        info["config"],
        test_df,
        batch_size=batch_size,
        num_workers=num_workers,
        device_no=device_no,
        d_mode=info["d_mode"],
    )
    pred_df = test_df.copy()
    pred_df["score"] = score
    pred_df = pred_df.sort_values("score", ascending=False).reset_index(drop=True)
    pred_df.insert(0, "rank", np.arange(1, len(pred_df) + 1))
    target_dir = OUT_DIR / target
    target_dir.mkdir(parents=True, exist_ok=True)
    pred_path = target_dir / f"{target}_DeepCoyGlobalTest_MMF-DTI_publiccontrolft_ranked_predictions.csv"
    pred_df.to_csv(pred_path, index=False)
    row = {
        "target": target,
        "test_set": "DeepCoy_global_MWmatched_1to10",
        "model": "MMF-DTI",
        "stage": "publiccontrolft_1to10",
        "model_path": str(info["ckpt"]),
        "config_path": str(info["config"]),
        "prediction_path": str(pred_path),
    }
    row.update(summarize(y_true, score))
    summary_path = target_dir / f"{target}_DeepCoyGlobalTest_MMF-DTI_publiccontrolft_summary.csv"
    pd.DataFrame([row]).to_csv(summary_path, index=False)
    print(pd.DataFrame([row])[["target", "AUROC", "AUPRC", "top1pct_EF", "top5pct_EF"]].to_string(index=False), flush=True)
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target-index", type=int)
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    targets = args.targets or TARGETS
    if args.target_index is not None:
        targets = [targets[args.target_index]]
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [run_one(target, args.batch_size, args.num_workers, args.device) for target in targets]
    suffix = targets[0] if len(targets) == 1 else "combined"
    pd.DataFrame(rows).to_csv(OUT_DIR / f"MMF-DTI_DeepCoyGlobalTest_publiccontrolft_{suffix}_summary.csv", index=False)


if __name__ == "__main__":
    main()
