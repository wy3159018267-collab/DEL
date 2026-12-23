#!/usr/bin/env python3
"""Extract all positive DEL rows from the canonical nine-target fine-tuning sets."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


TARGET_DIRS = {
    "AuroraA": "AuroraA",
    "BRD4": "BDR4",  # The existing source directory is named BDR4.
    "CAIX": "CAIX",
    "CK1a": "CK1a",
    "CK1d": "CK1δ",
    "DDR1": "DDR1",
    "MAPK14": "MAPK14",
    "PARP2": "PARP2",
    "sEH": "sEH",
}

SOURCE_COLUMNS = ["ID", "SMILES", "Y", "Protein", "target_cluster"]
OUTPUT_COLUMNS = ["target", "split", "source_file", *SOURCE_COLUMNS]


def positive_rows(source: Path, target: str, split: str, root: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with source.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != SOURCE_COLUMNS:
            raise ValueError(
                f"Unexpected columns in {source}: {reader.fieldnames}; expected {SOURCE_COLUMNS}"
            )
        for row in reader:
            if row["Y"].strip() == "1":
                rows.append(
                    {
                        "target": target,
                        "split": split,
                        "source_file": str(source.relative_to(root)),
                        **row,
                    }
                )
    return rows


def write_csv(path: Path, rows: list[dict[str, str]], columns: list[str]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp_path.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_root = Path(__file__).resolve().parent / "data" / "finetune_DEL_samples_filtered"
    parser.add_argument("--input-root", type=Path, default=default_root)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=default_root / "positive_DEL_all9",
    )
    args = parser.parse_args()

    input_root = args.input_root.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, str]] = []
    summary: list[dict[str, str | int]] = []

    for target, directory in TARGET_DIRS.items():
        target_rows: list[dict[str, str]] = []
        split_counts: dict[str, int] = {}
        for split in ("train", "val"):
            source = input_root / directory / f"{split}.csv"
            if not source.is_file():
                raise FileNotFoundError(source)
            rows = positive_rows(source, target, split, input_root)
            split_counts[split] = len(rows)
            target_rows.extend(rows)

        smiles_counts = Counter(row["SMILES"] for row in target_rows)
        write_csv(output_dir / f"{target}_positive_DEL.csv", target_rows, OUTPUT_COLUMNS)
        all_rows.extend(target_rows)
        summary.append(
            {
                "target": target,
                "source_directory": directory,
                "train_positive": split_counts["train"],
                "val_positive": split_counts["val"],
                "total_positive_rows": len(target_rows),
                "unique_positive_smiles": len(smiles_counts),
                "duplicate_rows_by_smiles": len(target_rows) - len(smiles_counts),
            }
        )

    write_csv(output_dir / "all9_positive_DEL.csv", all_rows, OUTPUT_COLUMNS)
    summary_columns = [
        "target",
        "source_directory",
        "train_positive",
        "val_positive",
        "total_positive_rows",
        "unique_positive_smiles",
        "duplicate_rows_by_smiles",
    ]
    write_csv(output_dir / "all9_positive_DEL_summary.csv", summary, summary_columns)

    if len(TARGET_DIRS) != 9 or any(row["Y"] != "1" for row in all_rows):
        raise RuntimeError("Output validation failed")

    print(f"Output directory: {output_dir}")
    print(f"Targets: {len(TARGET_DIRS)}")
    print(f"Positive rows: {len(all_rows)}")


if __name__ == "__main__":
    main()
