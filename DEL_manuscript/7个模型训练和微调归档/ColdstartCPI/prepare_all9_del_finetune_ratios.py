#!/usr/bin/env python3
"""Prepare all-9 HitScreen DEL fine-tuning datasets for ColdstartCPI.

Each output dataset contains one target and one positive:negative ratio:

    Datasets/HitScreen_DELFT_<target>_ratio_1to<r>/warm_start/{train,valid,test}_set0.csv

The source files are the already filtered HitScreen DEL train/val CSVs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


BASE = Path("/share/home/u25511/wangyan")
HITSCREEN_DEL = BASE / "HitScreen" / "data" / "finetune_DEL_samples_filtered"
OUT_BASE = BASE / "ColdstartCPI" / "Datasets"

TARGET_DIRS = {
    "AuroraA": "AuroraA",
    "BRD4": "BDR4",
    "CAIX": "CAIX",
    "CK1a": "CK1a",
    "CK1d": "CK1δ",
    "DDR1": "DDR1",
    "MAPK14": "MAPK14",
    "PARP2": "PARP2",
    "sEH": "sEH",
}


def read_hitscreen_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    missing = [c for c in ["SMILES", "Protein", "Y"] if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing required columns: {missing}")
    out = df[["SMILES", "Protein", "Y"]].dropna(subset=["SMILES", "Protein", "Y"]).copy()
    out["SMILES"] = out["SMILES"].astype(str)
    out["Protein"] = out["Protein"].astype(str)
    out["label"] = out["Y"].astype(int)
    return out[["SMILES", "Protein", "label"]]


def sample_ratio(df: pd.DataFrame, neg_per_pos: int, seed: int) -> pd.DataFrame:
    pos = df[df["label"] == 1]
    neg = df[df["label"] == 0]
    n_neg = min(len(neg), len(pos) * neg_per_pos)
    sampled_neg = neg.sample(n=n_neg, random_state=seed) if n_neg < len(neg) else neg
    sampled = pd.concat([pos, sampled_neg], ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_maps(train: pd.DataFrame, val: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    all_smiles = sorted(pd.concat([train["SMILES"], val["SMILES"]]).unique())
    all_proteins = sorted(pd.concat([train["Protein"], val["Protein"]]).unique())
    drug_map = {smi: f"Drug:{i}" for i, smi in enumerate(all_smiles)}
    protein_map = {seq: f"Protein:{i}" for i, seq in enumerate(all_proteins)}
    return drug_map, protein_map


def convert_pairs(df: pd.DataFrame, drug_map: dict[str, str], protein_map: dict[str, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SMILES": df["SMILES"],
            "Protein": df["Protein"],
            "Y": df["label"].astype(int),
            "head": df["SMILES"].map(drug_map),
            "tail": df["Protein"].map(protein_map),
            "label": df["label"].astype(int),
        }
    )


def write_feature_lists(out_dir: Path, drug_map: dict[str, str], protein_map: dict[str, str]) -> None:
    feature_dir = out_dir / "feature"
    feature_dir.mkdir(parents=True, exist_ok=True)
    with open(feature_dir / "drug_list.txt", "w") as f:
        for smiles, drug_id in sorted(drug_map.items(), key=lambda x: int(x[1].split(":")[1])):
            f.write(f"{drug_id} {smiles}\n")
    with open(feature_dir / "protein_list.txt", "w") as f:
        for protein, protein_id in sorted(protein_map.items(), key=lambda x: int(x[1].split(":")[1])):
            f.write(f"{protein_id} {protein}\n")


def summarize(dataset: str, target: str, ratio: str, split: str, pairs: pd.DataFrame) -> dict:
    labels = pairs["label"].value_counts().sort_index().to_dict()
    return {
        "dataset": dataset,
        "target": target,
        "ratio": ratio,
        "split": split,
        "rows": int(len(pairs)),
        "positives": int(labels.get(1, 0)),
        "negatives": int(labels.get(0, 0)),
        "unique_drugs": int(pairs["head"].nunique()),
        "unique_proteins": int(pairs["tail"].nunique()),
    }


def prepare_one(target: str, neg_per_pos: int, seed: int) -> list[dict]:
    src_dir = HITSCREEN_DEL / TARGET_DIRS[target]
    raw_train = read_hitscreen_csv(src_dir / "train.csv")
    raw_val = read_hitscreen_csv(src_dir / "val.csv")
    train = sample_ratio(raw_train, neg_per_pos, seed)
    val = sample_ratio(raw_val, neg_per_pos, seed + 1000)
    drug_map, protein_map = make_maps(train, val)

    ratio_name = f"1to{neg_per_pos}"
    dataset = f"HitScreen_DELFT_{target}_ratio_{ratio_name}"
    out_dir = OUT_BASE / dataset
    scenario_dir = out_dir / "warm_start"
    scenario_dir.mkdir(parents=True, exist_ok=True)

    train_pairs = convert_pairs(train, drug_map, protein_map)
    val_pairs = convert_pairs(val, drug_map, protein_map)
    full_pairs = pd.concat([train_pairs, val_pairs], ignore_index=True)

    train_pairs.to_csv(scenario_dir / "train_set0.csv", index=False)
    val_pairs.to_csv(scenario_dir / "valid_set0.csv", index=False)
    val_pairs.to_csv(scenario_dir / "test_set0.csv", index=False)
    full_pairs.to_csv(out_dir / "full_pair.csv", index=False)
    write_feature_lists(out_dir, drug_map, protein_map)

    pd.DataFrame(
        [{"head": drug_id, "SMILES": smiles} for smiles, drug_id in drug_map.items()]
    ).to_csv(out_dir / "drug_id_map.csv", index=False)
    pd.DataFrame(
        [{"tail": protein_id, "Protein": protein} for protein, protein_id in protein_map.items()]
    ).to_csv(out_dir / "protein_id_map.csv", index=False)

    records = [
        summarize(dataset, target, ratio_name, "train_set0", train_pairs),
        summarize(dataset, target, ratio_name, "valid_set0", val_pairs),
        summarize(dataset, target, ratio_name, "test_set0_placeholder_from_val", val_pairs),
        summarize(dataset, target, ratio_name, "full_pair", full_pairs),
    ]
    pd.DataFrame(records).to_csv(out_dir / "prepare_summary.csv", index=False)
    with open(out_dir / "prepare_summary.json", "w") as f:
        json.dump(records, f, indent=2)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ratios", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--seed", type=int, default=20260626)
    args = parser.parse_args()

    records = []
    for target in TARGET_DIRS:
        for ratio in args.ratios:
            print(f"Preparing {target} 1:{ratio}")
            records.extend(prepare_one(target, ratio, args.seed))

    summary = pd.DataFrame(records)
    out = OUT_BASE / "hitscreen_all9_delft_ratio_prepare_summary.csv"
    summary.to_csv(out, index=False)
    print(summary.to_string(index=False))
    print(f"Saved summary: {out}")


if __name__ == "__main__":
    main()
