#!/usr/bin/env python3
import argparse
import os
from pathlib import Path

import pandas as pd


BASE = Path("/share/home/u25511/wangyan")
HITSCREEN_FT = BASE / "HitScreen" / "data" / "finetune_DEL_samples_filtered"
PSICHIC_DATA = BASE / "PSICHIC" / "dataset"

TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]

PROTEIN_SOURCES = {
    "BRD4": "BRD4_DEL_finetune",
    "CAIX": "CAIX_DeepCoy_MWmatched_finetune_ratio_1to1",
    "sEH": "sEH_DeepCoy_MWmatched_finetune_ratio_1to5",
    "AuroraA": "AuroraA_DeepCoy_MWmatched_finetune_ratio_1to10",
    "DDR1": "DDR1_DeepCoy_MWmatched_finetune_ratio_1to10",
    "MAPK14": "MAPK14_DeepCoy_MWmatched_finetune_ratio_1to1",
    "CK1a": "CK1a_DEL_finetune",
    "CK1d": "CK1d_DEL_finetune",
    "PARP2": "PARP2_DeepCoy_MWmatched_finetune_ratio_1to10",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--targets", nargs="+", default=TARGETS)
    return parser.parse_args()


def convert(df: pd.DataFrame, path: Path, prefix: str) -> pd.DataFrame:
    rename = {"SMILES": "Ligand", "Y": "classification_label"}
    missing = [column for column in ["SMILES", "Y", "Protein"] if column not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")

    out = df.copy()
    if "ID" not in out.columns:
        out.insert(0, "ID", [f"{prefix}_{i}" for i in range(len(out))])
    if "target_cluster" not in out.columns:
        out["target_cluster"] = 999

    out = out[["ID", "SMILES", "Y", "Protein", "target_cluster"]].rename(columns=rename)
    out["classification_label"] = out["classification_label"].astype(int)
    return out


def link_protein(target: str, out_dir: Path) -> bool:
    src_dir = PSICHIC_DATA / PROTEIN_SOURCES[target]
    src = src_dir / "protein.pt"
    dst = out_dir / "protein.pt"
    if not src.exists():
        return False
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    rel_src = os.path.relpath(src, start=out_dir)
    dst.symlink_to(rel_src)
    return True


def main() -> None:
    args = parse_args()
    rows = []

    for target in args.targets:
        if target not in TARGETS:
            raise ValueError(f"Unknown target: {target}")

        source_dir = HITSCREEN_FT / f"{target}_ZINC_1to10"
        train_path = source_dir / "train.csv"
        valid_path = source_dir / "val.csv"
        if not train_path.exists() or not valid_path.exists():
            raise FileNotFoundError(f"Missing ZINCneg train/val for {target}: {source_dir}")

        out_dir = PSICHIC_DATA / f"{target}_ZINCneg_finetune_ratio_1to10"
        out_dir.mkdir(parents=True, exist_ok=True)

        train = convert(pd.read_csv(train_path), train_path, f"{target}_ZINCneg_train")
        valid = convert(pd.read_csv(valid_path), valid_path, f"{target}_ZINCneg_valid")

        train.to_csv(out_dir / "train.csv", index=False)
        valid.to_csv(out_dir / "valid.csv", index=False)
        valid.to_csv(out_dir / "test.csv", index=False)

        stale_ligand = out_dir / "ligand.pt"
        if stale_ligand.exists() or stale_ligand.is_symlink():
            stale_ligand.unlink()

        protein_linked = link_protein(target, out_dir)

        train_counts = train["classification_label"].value_counts().sort_index().to_dict()
        valid_counts = valid["classification_label"].value_counts().sort_index().to_dict()
        row = {
            "target": target,
            "source_train": str(train_path),
            "source_valid": str(valid_path),
            "out_dir": str(out_dir),
            "train_rows": len(train),
            "train_positives": int(train_counts.get(1, 0)),
            "train_negatives": int(train_counts.get(0, 0)),
            "valid_rows": len(valid),
            "valid_positives": int(valid_counts.get(1, 0)),
            "valid_negatives": int(valid_counts.get(0, 0)),
            "protein_pt_linked": protein_linked,
            "ligand_pt_policy": "recompute",
        }
        rows.append(row)
        print(
            f"{target}: train pos={row['train_positives']} neg={row['train_negatives']}; "
            f"valid pos={row['valid_positives']} neg={row['valid_negatives']}; "
            f"protein_pt_linked={protein_linked}; out={out_dir}"
        )

    summary = pd.DataFrame(rows)
    summary_path = PSICHIC_DATA / "all9_zincneg_psichic_finetune_summary.csv"
    if summary_path.exists():
        old = pd.read_csv(summary_path)
        old = old[~old["target"].isin(summary["target"])]
        summary = pd.concat([old, summary], ignore_index=True)
    summary.to_csv(summary_path, index=False)
    print(f"summary saved={summary_path}")


if __name__ == "__main__":
    main()
