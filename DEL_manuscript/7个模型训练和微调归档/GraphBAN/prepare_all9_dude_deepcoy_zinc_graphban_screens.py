#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from rdkit import Chem
    from rdkit import RDLogger

    RDLogger.DisableLog("rdApp.*")
except Exception:
    Chem = None


BASE = Path("/share/home/u25511/wangyan")
CSV_BASE = BASE / "CHEMBL_with_DUDE_csv_20260715"
OUT_ROOT = BASE / "GraphBAN/Data/all9_DUDE_DeepCoy_ZINC_1to10_screen_graphban"
TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]
TESTSETS = ["DUDE", "DeepCoy", "ZINC"]
MAX_ATOMS = 290


def dude_source(target: str) -> Path:
    if target == "BRD4":
        return CSV_BASE / "BRD4_CHEMBL10_with_DUDE.csv"
    if target == "AuroraA":
        return CSV_BASE / "Aurora_A_CHEMBL_with_DUDE.csv"
    return CSV_BASE / f"{target}_CHEMBL_with_DUDE.csv"


def source_path(target: str, testset: str) -> Path:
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


def smiles_status(smiles: object, strict: bool) -> tuple[bool, str]:
    if not isinstance(smiles, str) or not smiles.strip():
        return False, "empty_smiles"
    if not strict:
        return True, "not_checked"
    if Chem is None:
        return True, "not_checked"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "invalid_smiles"
    if mol.GetNumAtoms() > MAX_ATOMS:
        return False, "too_many_atoms"
    return True, "ok"


def convert(target: str, testset: str, strict_rdkit: bool) -> dict:
    src = source_path(target, testset)
    df = pd.read_csv(src, low_memory=False)
    required = ["SMILES", "Protein", "Y"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{src} missing columns: {missing}")

    out = df[["SMILES", "Protein", "Y"]].copy()
    out["Y"] = pd.to_numeric(out["Y"], errors="raise").astype(int)
    labels_before = out["Y"].value_counts().sort_index().to_dict()

    checks = out["SMILES"].map(lambda smiles: smiles_status(smiles, strict_rdkit))
    out["graphban_valid_smiles"] = [ok for ok, _ in checks]
    out["graphban_filter_reason"] = [reason for _, reason in checks]
    invalid = out.loc[~out["graphban_valid_smiles"]].copy()
    clean = out.loc[out["graphban_valid_smiles"], ["SMILES", "Protein", "Y"]].reset_index(drop=True)

    target_dir = OUT_ROOT / target
    target_dir.mkdir(parents=True, exist_ok=True)
    dst = target_dir / f"{target}_{testset}_test.csv"
    clean.to_csv(dst, index=False)
    if len(invalid):
        invalid.to_csv(target_dir / f"{target}_{testset}_filtered_out.csv", index=False)

    labels_after = clean["Y"].value_counts().sort_index().to_dict()
    return {
        "target": target,
        "test_set": testset,
        "source": str(src),
        "graphban_test": str(dst),
        "rows_before": int(len(out)),
        "rows_after": int(len(clean)),
        "filtered_out": int(len(invalid)),
        "negatives_after": int(labels_after.get(0, 0)),
        "positives_after": int(labels_after.get(1, 0)),
        "labels_before": json.dumps({str(k): int(v) for k, v in labels_before.items()}, sort_keys=True),
        "labels_after": json.dumps({str(k): int(v) for k, v in labels_after.items()}, sort_keys=True),
        "filter_reasons": json.dumps(
            {str(k): int(v) for k, v in out["graphban_filter_reason"].value_counts().sort_index().items()},
            sort_keys=True,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strict-rdkit", action="store_true", help="Validate molecules and filter invalid or >290 atom SMILES.")
    args = parser.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = [convert(target, testset, args.strict_rdkit) for target in TARGETS for testset in TESTSETS]
    summary = pd.DataFrame(rows)
    summary_path = OUT_ROOT / "all9_DUDE_DeepCoy_ZINC_graphban_screen_summary.csv"
    summary.to_csv(summary_path, index=False)
    print(summary[["target", "test_set", "rows_before", "rows_after", "filtered_out", "positives_after", "negatives_after"]].to_string(index=False))
    print(f"summary saved={summary_path}")


if __name__ == "__main__":
    main()
