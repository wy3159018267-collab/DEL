#!/usr/bin/env python3
from pathlib import Path

import pandas as pd


BASE = Path("/share/home/u25511/wangyan")
CSV_BASE = BASE / "CHEMBL_with_DUDE_csv_20260715"
OUT_DIR = BASE / "PSICHIC" / "dataset" / "all9_DUDE_DeepCoy_ZINC_1to10_screen"
TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]


def dude_source(target: str) -> Path:
    if target == "BRD4":
        return CSV_BASE / "BRD4_CHEMBL10_with_DUDE.csv"
    if target == "AuroraA":
        return CSV_BASE / "Aurora_A_CHEMBL_with_DUDE.csv"
    return CSV_BASE / f"{target}_CHEMBL_with_DUDE.csv"


def test_sources(target: str) -> dict[str, Path]:
    return {
        "DUDE": dude_source(target),
        "DeepCoy": CSV_BASE
        / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10"
        / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10.csv",
        "ZINC": CSV_BASE
        / f"{target}_CHEMBL10_ZINC_random_MWLogPmatched_1to10"
        / f"{target}_CHEMBL10_ZINC_random_MWLogPmatched_1to10.csv",
    }


def convert(target: str, testset: str, src: Path) -> dict:
    df = pd.read_csv(src, low_memory=False)
    required = ["ID", "SMILES", "Y", "Protein", "target_cluster"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{src} missing columns: {missing}")
    out = df[required].rename(columns={"SMILES": "Ligand", "Y": "classification_label"})
    out["classification_label"] = out["classification_label"].astype(int)
    out_path = OUT_DIR / f"{target}_{testset}_screen.csv"
    out.to_csv(out_path, index=False)
    counts = out["classification_label"].value_counts().sort_index().to_dict()
    return {
        "target": target,
        "testset": testset,
        "source": str(src),
        "screen": str(out_path),
        "rows": int(len(out)),
        "negatives": int(counts.get(0, 0)),
        "positives": int(counts.get(1, 0)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for target in TARGETS:
        for testset, src in test_sources(target).items():
            rows.append(convert(target, testset, src))
    summary = pd.DataFrame(rows)
    summary_path = OUT_DIR / "all9_DUDE_DeepCoy_ZINC_psichic_screen_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary.to_string(index=False))
    print(f"summary saved={summary_path}")


if __name__ == "__main__":
    main()
