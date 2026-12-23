#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


BASE = Path("/share/home/u25511/wangyan")
CSV_BASE = BASE / "CHEMBL_with_DUDE_csv_20260715"
OUT_ROOT = BASE / "ColdstartCPI/Datasets/HitScreen_all9_ZINCnegFT_DUDE_DeepCoy_ZINC_screen"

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


def make_map(values: pd.Series, prefix: str) -> dict[str, str]:
    return {value: f"{prefix}:{i}" for i, value in enumerate(sorted(values.unique()))}


def write_feature_lists(out_dir: Path, drug_map: dict[str, str], protein_map: dict[str, str]) -> None:
    feature_dir = out_dir / "feature"
    feature_dir.mkdir(parents=True, exist_ok=True)
    with open(feature_dir / "drug_list.txt", "w") as f:
        for smiles, drug_id in sorted(drug_map.items(), key=lambda item: int(item[1].split(":")[1])):
            f.write(f"{drug_id} {smiles}\n")
    with open(feature_dir / "protein_list.txt", "w") as f:
        for protein, protein_id in sorted(protein_map.items(), key=lambda item: int(item[1].split(":")[1])):
            f.write(f"{protein_id} {protein}\n")


def prepare_one(target: str, testset: str) -> dict:
    src = test_source(target, testset)
    if not src.exists():
        raise FileNotFoundError(src)
    df = pd.read_csv(src, low_memory=False)
    required = {"SMILES", "Protein", "Y"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{src} missing columns: {sorted(missing)}")
    df = df.dropna(subset=["SMILES", "Protein", "Y"]).copy()
    df["SMILES"] = df["SMILES"].astype(str)
    df["Protein"] = df["Protein"].astype(str)
    df["Y"] = pd.to_numeric(df["Y"], errors="raise").astype(int)

    drug_map = make_map(df["SMILES"], "Drug")
    protein_map = make_map(df["Protein"], "Protein")
    dataset_name = f"HitScreen_all9_ZINCnegFT_DUDE_DeepCoy_ZINC_screen/{target}_{testset}"
    out_dir = OUT_ROOT / f"{target}_{testset}"
    out_dir.mkdir(parents=True, exist_ok=True)
    write_feature_lists(out_dir, drug_map, protein_map)

    pairs = pd.DataFrame(
        {
            "head": df["SMILES"].map(drug_map),
            "tail": df["Protein"].map(protein_map),
            "label": df["Y"],
            "SMILES": df["SMILES"],
            "Protein": df["Protein"],
            "Y": df["Y"],
        }
    )
    pairs.to_csv(out_dir / "pairs.csv", index=False)
    pd.DataFrame([{"head": drug_id, "SMILES": smiles} for smiles, drug_id in drug_map.items()]).to_csv(
        out_dir / "drug_id_map.csv", index=False
    )
    pd.DataFrame([{"tail": protein_id, "Protein": protein} for protein, protein_id in protein_map.items()]).to_csv(
        out_dir / "protein_id_map.csv", index=False
    )
    return {
        "target": target,
        "test_set": testset,
        "dataset_name": dataset_name,
        "source_file": str(src),
        "dataset_dir": str(out_dir),
        "rows": int(len(pairs)),
        "positives": int(pairs["label"].sum()),
        "negatives": int((pairs["label"] == 0).sum()),
        "unique_drugs": int(pairs["head"].nunique()),
        "unique_proteins": int(pairs["tail"].nunique()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=TARGETS)
    parser.add_argument("--test-set", choices=TESTSETS)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if args.all:
        records = [prepare_one(target, testset) for target in TARGETS for testset in TESTSETS]
    else:
        if not args.target or not args.test_set:
            raise SystemExit("Use --all or provide both --target and --test-set")
        records = [prepare_one(args.target, args.test_set)]

    summary = pd.DataFrame(records).sort_values(["target", "test_set"]).reset_index(drop=True)
    if args.all:
        summary_path = OUT_ROOT / "all9_ZINCnegFT_DUDE_DeepCoy_ZINC_coldstartcpi_prepare_summary.csv"
    else:
        record = records[0]
        summary_path = OUT_ROOT / f"{record['target']}_{record['test_set']}_prepare_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
