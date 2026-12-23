import argparse
import hashlib
import io
import os
import pickle
import sqlite3
from pathlib import Path

import dill
import esm
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[1]
MMF_DATA = Path("/share/home/u25511/wangyan/MMF_DTI/data")
OUT_ROOT = ROOT / "data" / "hitscreen"
CACHE_DB = OUT_ROOT / "feature_cache.sqlite"
BERMOL_MODEL = ROOT / "models" / "BerMolModel_base.pkl"

DATASETS = {
    "data_target": "HITSCREEN_DATA_TARGET",
    "cold_v4": "HITSCREEN_COLD_V4",
}


def stable_id(prefix: str, text: str) -> str:
    return prefix + hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def dataset_dir(dataset: str) -> Path:
    return OUT_ROOT / dataset


def load_split(prefix: str, split: str) -> pd.DataFrame:
    path = MMF_DATA / f"{prefix}_{split}.csv"
    df = pd.read_csv(path, usecols=["SMILES", "Target Sequence", "Label"])
    df = df.rename(
        columns={"SMILES": "smi", "Target Sequence": "seq", "Label": "label"}
    )
    df["smi"] = df["smi"].astype(str)
    df["seq"] = df["seq"].astype(str)
    df["label"] = df["label"].astype(int)
    return df


def prepare_dataset(dataset: str) -> None:
    prefix = DATASETS[dataset]
    out = dataset_dir(dataset)
    fold = out / "data_folds" / "warm_start"
    fold.mkdir(parents=True, exist_ok=True)

    frames = {split: load_split(prefix, split) for split in ["train", "valid", "test"]}
    all_df = pd.concat(frames.values(), ignore_index=True)

    smiles = pd.DataFrame({"smi": sorted(all_df["smi"].drop_duplicates())})
    smiles["cid"] = smiles["smi"].map(lambda x: stable_id("C", x))
    proteins = pd.DataFrame({"seq": sorted(all_df["seq"].drop_duplicates())})
    proteins["pid"] = proteins["seq"].map(lambda x: stable_id("P", x))

    smi_to_cid = dict(zip(smiles["smi"], smiles["cid"]))
    seq_to_pid = dict(zip(proteins["seq"], proteins["pid"]))

    smiles[["cid", "smi"]].to_csv(out / "molecules.csv", index=False)
    proteins[["pid", "seq"]].to_csv(out / "proteins.csv", index=False)

    for split, df in frames.items():
        packed = pd.DataFrame(
            {
                "cid": df["smi"].map(smi_to_cid),
                "pid": df["seq"].map(seq_to_pid),
                "label": df["label"],
            }
        )
        if split == "train":
            packed.to_csv(fold / "train_fold_0.csv", index=False)
        elif split == "valid":
            packed.to_csv(fold / "valid_fold_0.csv", index=False)
            packed.to_csv(fold / "test_fold_0.csv", index=False)
        else:
            packed.to_csv(fold / "screen_fold_0.csv", index=False)

    summary = {
        "dataset": dataset,
        "train_rows": len(frames["train"]),
        "valid_rows": len(frames["valid"]),
        "test_rows": len(frames["test"]),
        "unique_smiles": len(smiles),
        "unique_proteins": len(proteins),
    }
    pd.DataFrame([summary]).to_csv(out / "summary.csv", index=False)
    print(summary)


def connect_cache() -> sqlite3.Connection:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(CACHE_DB)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS compound (smi TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS protein (seq TEXT PRIMARY KEY, dim INTEGER, vec BLOB)"
    )
    conn.commit()
    return conn


def arr_to_blob(arr: np.ndarray) -> tuple:
    arr = np.asarray(arr, dtype=np.float32).reshape(-1)
    return int(arr.shape[0]), arr.tobytes()


def blob_to_arr(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim).copy()


def cached_keys(conn: sqlite3.Connection, table: str) -> set:
    return {row[0] for row in conn.execute(f"SELECT {table[:3] if table == 'smi' else 'seq'} FROM {table}")}


def extract_compounds(dataset: str, device: str, limit: int = 0, commit_every: int = 500) -> None:
    out = dataset_dir(dataset)
    mols = pd.read_csv(out / "molecules.csv")
    conn = connect_cache()
    have = {row[0] for row in conn.execute("SELECT smi FROM compound")}
    todo = [s for s in mols["smi"].astype(str).tolist() if s not in have]
    if limit:
        todo = todo[:limit]
    print(f"{dataset}: compound todo={len(todo)} cached={len(have)}")
    if not todo:
        export_dataset_features(dataset)
        return

    with open(BERMOL_MODEL, "rb") as f:
        model = dill.load(f)
    model.model.to(device)
    model.model.eval()

    cur = conn.cursor()
    with torch.no_grad():
        for i, smi in enumerate(tqdm(todo, desc=f"{dataset} compounds"), 1):
            _, pooled = model.transform(smi, device)
            dim, blob = arr_to_blob(pooled.detach().cpu().numpy())
            cur.execute(
                "INSERT OR REPLACE INTO compound (smi, dim, vec) VALUES (?, ?, ?)",
                (smi, dim, sqlite3.Binary(blob)),
            )
            if i % commit_every == 0:
                conn.commit()
        conn.commit()
    export_dataset_features(dataset)


def load_esm_model(name: str):
    if name == "t30":
        return esm.pretrained.esm2_t30_150M_UR50D()
    if name == "t33":
        return esm.pretrained.esm2_t33_650M_UR50D()
    raise ValueError("esm_model must be t30 or t33")


def extract_proteins(dataset: str, device: str, esm_model: str, limit: int = 0, commit_every: int = 100) -> None:
    out = dataset_dir(dataset)
    prots = pd.read_csv(out / "proteins.csv")
    conn = connect_cache()
    have = {row[0] for row in conn.execute("SELECT seq FROM protein")}
    todo = [s for s in prots["seq"].astype(str).tolist() if s not in have]
    if limit:
        todo = todo[:limit]
    print(f"{dataset}: protein todo={len(todo)} cached={len(have)} esm={esm_model}")
    if not todo:
        export_dataset_features(dataset)
        return

    model, alphabet = load_esm_model(esm_model)
    model = model.to(device)
    model.eval()
    batch_converter = alphabet.get_batch_converter()
    repr_layer = model.num_layers

    cur = conn.cursor()
    with torch.no_grad():
        for i, seq in enumerate(tqdm(todo, desc=f"{dataset} proteins"), 1):
            seq_trim = seq[:1022]
            _, _, tokens = batch_converter([("protein", seq_trim)])
            tokens = tokens.to(device)
            results = model(tokens, repr_layers=[repr_layer])
            vec = results["representations"][repr_layer][0, 1:].mean(0)
            dim, blob = arr_to_blob(vec.detach().cpu().numpy())
            cur.execute(
                "INSERT OR REPLACE INTO protein (seq, dim, vec) VALUES (?, ?, ?)",
                (seq, dim, sqlite3.Binary(blob)),
            )
            if i % commit_every == 0:
                conn.commit()
        conn.commit()
    export_dataset_features(dataset)


def export_dataset_features(dataset: str) -> None:
    out = dataset_dir(dataset)
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    mols = pd.read_csv(out / "molecules.csv")
    prots = pd.read_csv(out / "proteins.csv")
    conn = connect_cache()

    comp = {}
    missing = 0
    for cid, smi in mols[["cid", "smi"]].itertuples(index=False):
        row = conn.execute("SELECT dim, vec FROM compound WHERE smi=?", (smi,)).fetchone()
        if row is None:
            missing += 1
        else:
            comp[str(cid)] = blob_to_arr(row[1], row[0])

    prot = {}
    missing_p = 0
    for pid, seq in prots[["pid", "seq"]].itertuples(index=False):
        row = conn.execute("SELECT dim, vec FROM protein WHERE seq=?", (seq,)).fetchone()
        if row is None:
            missing_p += 1
        else:
            prot[str(pid)] = blob_to_arr(row[1], row[0])

    with open(feat_dir / "compound_features.pkl", "wb") as f:
        pickle.dump(comp, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(feat_dir / "protein_features.pkl", "wb") as f:
        pickle.dump(prot, f, protocol=pickle.HIGHEST_PROTOCOL)

    print(
        f"exported {dataset}: compounds={len(comp)} missing={missing}; "
        f"proteins={len(prot)} missing={missing_p}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument(
        "--stage",
        choices=["prepare", "extract_compounds", "extract_proteins", "export"],
        required=True,
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--esm-model", choices=["t30", "t33"], default="t33")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.stage == "prepare":
        prepare_dataset(args.dataset)
    elif args.stage == "extract_compounds":
        extract_compounds(args.dataset, args.device, args.limit)
    elif args.stage == "extract_proteins":
        extract_proteins(args.dataset, args.device, args.esm_model, args.limit)
    elif args.stage == "export":
        export_dataset_features(args.dataset)


if __name__ == "__main__":
    main()
