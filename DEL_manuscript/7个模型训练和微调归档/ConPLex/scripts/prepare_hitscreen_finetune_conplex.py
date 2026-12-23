#!/usr/bin/env python3
"""Prepare 9-protein HitScreen DEL fine-tuning datasets for ConPLex.

Input files are the GraphBAN-format HitScreen DEL splits:

    GraphBAN/Data/HitScreen_DEL_finetune_graphban_20260612_ratios/<target>/<ratio>/
        train.csv, val.csv, test_CHEMBL10.csv

ConPLex's stock DTIDataModule expects:

    <output-root>/<target>/<ratio>/DAVIS/train.csv
    <output-root>/<target>/<ratio>/DAVIS/val.csv
    <output-root>/<target>/<ratio>/DAVIS/test.csv

with columns `SMILES`, `Target Sequence`, `Label` and an index column.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


TARGETS = ["AuroraA", "BRD4", "CAIX", "CK1a", "CK1d", "DDR1", "MAPK14", "PARP2", "sEH"]
RATIOS = ["ratio_1to1", "ratio_1to5", "ratio_1to10"]


def convert_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = {"SMILES", "Protein", "Y"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    out = pd.DataFrame(
        {
            "SMILES": df["SMILES"].astype(str),
            "Target Sequence": df["Protein"].astype(str),
            "Label": pd.to_numeric(df["Y"], errors="raise").astype(int),
        }
    )
    return out.drop_duplicates(["SMILES", "Target Sequence", "Label"]).reset_index(drop=True)


def summarize(df: pd.DataFrame) -> dict:
    counts = df["Label"].value_counts().to_dict()
    return {
        "rows": int(len(df)),
        "positives": int(counts.get(1, 0)),
        "negatives": int(counts.get(0, 0)),
        "unique_smiles": int(df["SMILES"].nunique()),
        "unique_proteins": int(df["Target Sequence"].nunique()),
    }


def write_split(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=True)


def prepare_one(input_root: Path, output_root: Path, target: str, ratio: str) -> dict:
    source_dir = input_root / target / ratio
    out_dir = output_root / target / ratio / "DAVIS"
    meta_dir = output_root / target / ratio / "metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    splits = {
        "train": convert_split(source_dir / "train.csv"),
        "val": convert_split(source_dir / "val.csv"),
        "test": convert_split(source_dir / "test_CHEMBL10.csv"),
    }
    for split_name, df in splits.items():
        write_split(df, out_dir / f"{split_name}.csv")
        df.to_csv(meta_dir / f"{split_name}_converted.csv", index=False)

    summary = {
        "target": target,
        "ratio": ratio,
        "source_dir": str(source_dir),
        "output_davis_dir": str(out_dir),
        "splits": {name: summarize(df) for name, df in splits.items()},
    }
    with open(output_root / target / ratio / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path(
            "/share/home/u25511/wangyan/GraphBAN/Data/"
            "HitScreen_DEL_finetune_graphban_20260612_ratios"
        ),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(
            "/share/home/u25511/wangyan/ConPLex/datasets_hs_conplex/"
            "finetune_9protein_ratios"
        ),
    )
    parser.add_argument("--targets", nargs="*", default=TARGETS)
    parser.add_argument("--ratios", nargs="*", default=RATIOS)
    args = parser.parse_args()

    args.output_root.mkdir(parents=True, exist_ok=True)
    summaries = []
    for target in args.targets:
        for ratio in args.ratios:
            summaries.append(prepare_one(args.input_root, args.output_root, target, ratio))

    summary_path = args.output_root / "summary_all.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(summaries, fh, indent=2, ensure_ascii=False)
    print(f"Wrote {len(summaries)} ConPLex fine-tune datasets to {args.output_root}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
