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
SRC_BASE = BASE / "HitScreen/data/finetune_DEL_samples_filtered"
GRAPHBAN_DATA = BASE / "GraphBAN/Data"
MAX_ATOMS = 290

TARGETS = {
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


def smiles_ok(smiles):
    if not isinstance(smiles, str) or not smiles.strip():
        return False, "empty_smiles"
    if Chem is None:
        return True, "not_checked"
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False, "invalid_smiles"
    if mol.GetNumAtoms() > MAX_ATOMS:
        return False, "too_many_atoms"
    return True, "ok"


def convert_csv(src, dst):
    df = pd.read_csv(src, low_memory=False)
    missing = [col for col in ["SMILES", "Protein", "Y"] if col not in df.columns]
    if missing:
        raise ValueError(f"{src} missing required columns: {missing}")

    out = df[["SMILES", "Protein", "Y"]].copy()
    out["Y"] = pd.to_numeric(out["Y"], errors="raise").astype(int)
    before_labels = out["Y"].value_counts().sort_index().to_dict()

    checks = out["SMILES"].map(smiles_ok)
    out["graphban_valid_smiles"] = [ok for ok, _ in checks]
    out["graphban_filter_reason"] = [reason for _, reason in checks]
    invalid = out.loc[~out["graphban_valid_smiles"]].copy()
    clean = out.loc[out["graphban_valid_smiles"], ["SMILES", "Protein", "Y"]].reset_index(drop=True)

    dst.parent.mkdir(parents=True, exist_ok=True)
    clean.to_csv(dst, index=False)
    if len(invalid):
        invalid.to_csv(dst.with_name(dst.stem + "_filtered_out.csv"), index=False)

    after_labels = clean["Y"].value_counts().sort_index().to_dict()
    return {
        "source": str(src),
        "output": str(dst),
        "rows_before": int(len(out)),
        "rows_after": int(len(clean)),
        "filtered_out": int(len(invalid)),
        "labels_before": {str(k): int(v) for k, v in before_labels.items()},
        "labels_after": {str(k): int(v) for k, v in after_labels.items()},
        "filter_reasons": {
            str(k): int(v)
            for k, v in out["graphban_filter_reason"].value_counts().sort_index().items()
        },
    }


def prepare_target(target):
    src_dir = SRC_BASE / TARGETS[target]
    test_src = GRAPHBAN_DATA / f"{target}_CHEMBL10_DeepCoy_global_MWmatched_1to10_graphban/test.csv"
    out_dir = GRAPHBAN_DATA / f"{target}_ZINCneg_1to10_graphban"

    for path in [src_dir / "train.csv", src_dir / "val.csv", test_src]:
        if not path.exists():
            raise FileNotFoundError(path)

    records = [
        convert_csv(src_dir / "train.csv", out_dir / "train.csv"),
        convert_csv(src_dir / "val.csv", out_dir / "val.csv"),
        convert_csv(test_src, out_dir / "test_CHEMBL10.csv"),
    ]

    summary = pd.DataFrame(records)
    summary.to_csv(out_dir / "summary.csv", index=False)
    with open(out_dir / "summary.json", "w") as f:
        json.dump(records, f, indent=2)

    print(f"Saved GraphBAN {target} ZINC-negative dataset to: {out_dir}")
    print(
        summary[
            ["output", "rows_before", "rows_after", "filtered_out", "labels_after"]
        ].to_string(index=False)
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=sorted(TARGETS), required=True)
    args = parser.parse_args()
    prepare_target(args.target)


if __name__ == "__main__":
    main()
