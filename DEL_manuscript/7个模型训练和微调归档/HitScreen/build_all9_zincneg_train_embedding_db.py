#!/usr/bin/env python3
from __future__ import annotations

import io
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd


BASE = Path("/share/home/u25511/wangyan/HitScreen")
FT_DIR = BASE / "data" / "finetune_DEL_samples_filtered"
OUT_DB = FT_DIR / "finetune_DEL_all9_ZINCneg_1to10_molecule_embeddings.db"
OUT_SUMMARY = FT_DIR / "finetune_DEL_all9_ZINCneg_1to10_embedding_db_summary.csv"
OUT_SOURCES = FT_DIR / "finetune_DEL_all9_ZINCneg_1to10_embedding_db_copy_sources.csv"
OUT_MISSING = FT_DIR / "finetune_DEL_all9_ZINCneg_1to10_missing_embedding_smiles.txt"

TARGETS = ["BRD4", "CAIX", "sEH", "AuroraA", "DDR1", "MAPK14", "CK1a", "CK1d", "PARP2"]

SOURCE_DBS = [
    BASE / "data" / "data_v4_without_CHEMBL_DUDE_targets_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_BRD4_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_CAIX_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_sEH_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_AuroraA_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_DDR1_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_MAPK14_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_CK1a_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_CK1δ_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_PARP2_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "BRD4_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "CAIX_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "sEH_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "AuroraA_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "DDR1_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "MAPK14_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "CK1a_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "CK1d_CHEMBL10_ZINC_random_molecule_embeddings.db",
    BASE / "CHEMBL_with_DUDE" / "PARP2_CHEMBL10_ZINC_random_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_BRD4_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_CAIX_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_sEH_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_AuroraA_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_DDR1_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_MAPK14_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_CK1a_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_CK1d_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_PARP2_DeepCoy_MWmatched_molecule_embeddings.db",
    FT_DIR / "finetune_DEL_PARP2_DUDE_molecule_embeddings.db",
    FT_DIR / "LML_molecule_embeddings.db",
]


def create_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        "CREATE TABLE IF NOT EXISTS molecule_atomic_embeddings "
        "(smiles TEXT PRIMARY KEY, embedding BLOB, atomic_embedding BLOB)"
    )
    conn.commit()


def existing(conn: sqlite3.Connection) -> set[str]:
    return {row[0] for row in conn.execute("SELECT smiles FROM molecule_atomic_embeddings")}


def to_blob(array) -> bytes:
    buf = io.BytesIO()
    np.save(buf, np.asarray(array))
    return buf.getvalue()


def load_required_smiles() -> tuple[set[str], list[dict]]:
    all_smiles: set[str] = set()
    rows = []
    for target in TARGETS:
        target_dir = FT_DIR / f"{target}_ZINC_1to10"
        target_smiles: set[str] = set()
        for split in ["train", "val"]:
            path = target_dir / f"{split}.csv"
            df = pd.read_csv(path, low_memory=False)
            smiles = set(df["SMILES"].dropna().astype(str))
            target_smiles.update(smiles)
            rows.append({"target": target, "split": split, "path": str(path), "unique_smiles": len(smiles)})
        all_smiles.update(target_smiles)
        print(f"{target}: required unique train+val SMILES={len(target_smiles)}", flush=True)
    print(f"All targets required unique SMILES={len(all_smiles)}", flush=True)
    return all_smiles, rows


def copy_from_sources(conn: sqlite3.Connection, required: set[str]) -> list[dict]:
    rows = []
    remaining = required - existing(conn)
    for source_db in SOURCE_DBS:
        copied = 0
        if source_db.exists() and remaining:
            values = sorted(remaining)
            with sqlite3.connect(source_db) as src:
                for start in range(0, len(values), 500):
                    batch = values[start : start + 500]
                    placeholders = ",".join("?" for _ in batch)
                    found = src.execute(
                        "SELECT smiles, embedding, atomic_embedding FROM molecule_atomic_embeddings "
                        f"WHERE smiles IN ({placeholders})",
                        batch,
                    ).fetchall()
                    if found:
                        conn.executemany(
                            "INSERT OR IGNORE INTO molecule_atomic_embeddings "
                            "(smiles, embedding, atomic_embedding) VALUES (?, ?, ?)",
                            found,
                        )
                        copied += len(found)
                conn.commit()
        remaining = required - existing(conn)
        rows.append(
            {
                "source_db": str(source_db),
                "source_exists": source_db.exists(),
                "copied": copied,
                "remaining_after": len(remaining),
            }
        )
        print(f"Copied {copied} from {source_db}; remaining={len(remaining)}", flush=True)
    return rows


def generate_missing(conn: sqlite3.Connection, smiles: list[str]) -> int:
    if not smiles:
        return 0
    sys.path.append(str(BASE / "Uni-Mol-main" / "unimol_tools"))
    from unimol_tools import UniMolRepr

    model = UniMolRepr(data_type="molecule", remove_hs=True, use_gpu=True)
    done = 0
    for start in range(0, len(smiles), 500):
        batch = smiles[start : start + 500]
        reps = model.get_repr(batch, return_atomic_reprs=True)
        rows = [
            (
                smi,
                sqlite3.Binary(to_blob(reps["cls_repr"][idx])),
                sqlite3.Binary(to_blob(reps["atomic_reprs"][idx])),
            )
            for idx, smi in enumerate(batch)
        ]
        conn.executemany(
            "INSERT OR REPLACE INTO molecule_atomic_embeddings "
            "(smiles, embedding, atomic_embedding) VALUES (?, ?, ?)",
            rows,
        )
        conn.commit()
        done += len(batch)
        print(f"Generated {done}/{len(smiles)} missing embeddings", flush=True)
    return done


def main() -> None:
    required, split_rows = load_required_smiles()
    OUT_DB.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(OUT_DB) as conn:
        create_table(conn)
        before = existing(conn)
        source_rows = copy_from_sources(conn, required)
        after_copy = existing(conn)
        missing = sorted(required - after_copy)
        generated = generate_missing(conn, missing)
        final = existing(conn)

    missing_final = sorted(required - final)
    summary = {
        "out_db": str(OUT_DB),
        "required_unique_smiles": len(required),
        "initial_covered": len(before & required),
        "covered_after_copy": len(after_copy & required),
        "generated": generated,
        "final_covered": len(final & required),
        "final_missing": len(missing_final),
    }
    pd.DataFrame([summary]).to_csv(OUT_SUMMARY, index=False)
    pd.DataFrame(split_rows).to_csv(OUT_SUMMARY.with_name("finetune_DEL_all9_ZINCneg_1to10_required_by_split.csv"), index=False)
    pd.DataFrame(source_rows).to_csv(OUT_SOURCES, index=False)
    if missing_final:
        OUT_MISSING.write_text("\n".join(missing_final) + "\n")
        raise RuntimeError(f"Still missing {len(missing_final)} required embeddings")
    if OUT_MISSING.exists():
        OUT_MISSING.unlink()
    print(summary, flush=True)


if __name__ == "__main__":
    main()
