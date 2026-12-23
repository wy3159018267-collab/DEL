#!/usr/bin/env python3
"""Prepare all-9 ZINC-negative fine-tuning datasets for ColdstartCPI."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


BASE = Path("/share/home/u25511/wangyan")
SRC_BASE = BASE / "HitScreen/data/finetune_DEL_samples_filtered"
OUT_BASE = BASE / "ColdstartCPI/Datasets"

TARGET_DIRS = {
    "BRD4": "BRD4_ZINC_1to10",
    "CAIX": "CAIX_ZINC_1to10",
    "sEH": "sEH_ZINC_1to10",
    "AuroraA": "AuroraA_ZINC_1to10",
    "DDR1": "DDR1_ZINC_1to10",
    "MAPK14": "MAPK14_ZINC_1to10",
    "CK1a": "CK1a_ZINC_1to10",
    "CK1d": "CK1d_ZINC_1to10",
    "PARP2": "PARP2_ZINC_1to10",
}


def read_split(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    required = ["SMILES", "Protein", "Y"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = df[required].dropna(subset=required).copy()
    out["SMILES"] = out["SMILES"].astype(str)
    out["Protein"] = out["Protein"].astype(str)
    out["Y"] = out["Y"].astype(int)
    return out


def make_maps(train: pd.DataFrame, val: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    smiles = sorted(pd.concat([train["SMILES"], val["SMILES"]]).unique())
    proteins = sorted(pd.concat([train["Protein"], val["Protein"]]).unique())
    return (
        {smi: f"Drug:{i}" for i, smi in enumerate(smiles)},
        {seq: f"Protein:{i}" for i, seq in enumerate(proteins)},
    )


def convert(df: pd.DataFrame, drug_map: dict[str, str], prot_map: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SMILES": df["SMILES"],
            "Protein": df["Protein"],
            "Y": df["Y"].astype(int),
            "head": df["SMILES"].map(drug_map),
            "tail": df["Protein"].map(prot_map),
            "label": df["Y"].astype(int),
        }
    )


def write_feature_lists(out_dir: Path, drug_map: dict[str, str], prot_map: dict[str, str]) -> None:
    feature_dir = out_dir / "feature"
    feature_dir.mkdir(parents=True, exist_ok=True)
    with open(feature_dir / "drug_list.txt", "w") as fh:
        for smi, drug_id in sorted(drug_map.items(), key=lambda x: int(x[1].split(":")[1])):
            fh.write(f"{drug_id} {smi}\n")
    with open(feature_dir / "protein_list.txt", "w") as fh:
        for seq, protein_id in sorted(prot_map.items(), key=lambda x: int(x[1].split(":")[1])):
            fh.write(f"{protein_id} {seq}\n")


def summarize(dataset: str, target: str, split: str, pairs: pd.DataFrame) -> dict:
    labels = pairs["label"].value_counts().to_dict()
    pos = int(labels.get(1, 0))
    neg = int(labels.get(0, 0))
    return {
        "dataset": dataset,
        "target": target,
        "split": split,
        "rows": int(len(pairs)),
        "positives": pos,
        "negatives": neg,
        "neg_per_pos": float(neg) / pos if pos else None,
        "unique_drugs": int(pairs["head"].nunique()),
        "unique_proteins": int(pairs["tail"].nunique()),
    }


def prepare_one(target: str) -> list[dict]:
    src_dir = SRC_BASE / TARGET_DIRS[target]
    dataset = f"HitScreen_DELFT_{target}_ZINC_1to10"
    out_dir = OUT_BASE / dataset
    scenario = out_dir / "warm_start"
    scenario.mkdir(parents=True, exist_ok=True)

    train = read_split(src_dir / "train.csv")
    val = read_split(src_dir / "val.csv")
    drug_map, prot_map = make_maps(train, val)

    train_pairs = convert(train, drug_map, prot_map)
    val_pairs = convert(val, drug_map, prot_map)
    full_pairs = pd.concat([train_pairs, val_pairs], ignore_index=True)

    train_pairs.to_csv(scenario / "train_set0.csv", index=False)
    val_pairs.to_csv(scenario / "valid_set0.csv", index=False)
    val_pairs.to_csv(scenario / "test_set0.csv", index=False)
    full_pairs.to_csv(out_dir / "full_pair.csv", index=False)
    write_feature_lists(out_dir, drug_map, prot_map)

    pd.DataFrame([{"head": v, "SMILES": k} for k, v in drug_map.items()]).to_csv(
        out_dir / "drug_id_map.csv", index=False
    )
    pd.DataFrame([{"tail": v, "Protein": k} for k, v in prot_map.items()]).to_csv(
        out_dir / "protein_id_map.csv", index=False
    )

    records = [
        summarize(dataset, target, "train_set0", train_pairs),
        summarize(dataset, target, "valid_set0", val_pairs),
        summarize(dataset, target, "test_set0_placeholder_from_val", val_pairs),
        summarize(dataset, target, "full_pair", full_pairs),
    ]
    pd.DataFrame(records).to_csv(out_dir / "prepare_summary.csv", index=False)
    (out_dir / "prepare_summary.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=sorted(TARGET_DIRS))
    args = parser.parse_args()

    targets = [args.target] if args.target else list(TARGET_DIRS)
    records = []
    for target in targets:
        print(f"Preparing {target}")
        records.extend(prepare_one(target))

    summary = pd.DataFrame(records)
    out = OUT_BASE / "hitscreen_all9_zincneg_1to10_prepare_summary.csv"
    if args.target:
        old = pd.read_csv(out) if out.exists() else pd.DataFrame()
        old = old[old["target"].ne(args.target)] if not old.empty and "target" in old.columns else old
        summary = pd.concat([old, summary], ignore_index=True)
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"Saved summary: {out}")


if __name__ == "__main__":
    main()
