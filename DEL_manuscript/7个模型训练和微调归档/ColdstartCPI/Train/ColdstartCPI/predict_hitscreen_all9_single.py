#!/usr/bin/env python3
"""Predict one ColdstartCPI-formatted HitScreen target with a trained checkpoint."""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from prefetch_generator import BackgroundGenerator
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from dataset import collater_embeding
from model import ColdstartCPI
from lora_utils import inject_coldstart_lora


class PairDataset(Dataset):
    def __init__(self, pairs: np.ndarray):
        self.pairs = pairs

    def __getitem__(self, item: int):
        return self.pairs[item]

    def __len__(self) -> int:
        return len(self.pairs)


def load_pickle(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def metric_outputs(df: pd.DataFrame, out_prefix: Path) -> dict:
    y_true = df["Y"].astype(float).to_numpy()
    y_score = df["pred"].astype(float).to_numpy()
    summary = {
        "n_total": int(len(df)),
        "n_active": int(y_true.sum()),
        "n_decoy": int(len(df) - y_true.sum()),
        "active_rate": float(y_true.mean()) if len(df) else np.nan,
        "AUROC": float(roc_auc_score(y_true, y_score)),
        "AUPRC": float(average_precision_score(y_true, y_score)),
    }

    ranked = df.sort_values("pred", ascending=False).reset_index(drop=True)
    top_rows = []
    for frac in [0.005, 0.01, 0.02, 0.05, 0.10]:
        k = max(1, int(np.ceil(len(ranked) * frac)))
        top = ranked.head(k)
        hits = int(top["Y"].sum())
        precision = hits / k
        recall = hits / summary["n_active"] if summary["n_active"] else np.nan
        ef = precision / summary["active_rate"] if summary["active_rate"] else np.nan
        top_rows.append(
            {
                "top_fraction": frac,
                "top_percent": frac * 100,
                "top_k": k,
                "active_hits": hits,
                "precision": precision,
                "recall": recall,
                "EF": ef,
            }
        )
        key = f"top{frac * 100:g}%"
        summary[f"{key}_precision"] = precision
        summary[f"{key}_recall"] = recall
        summary[f"{key}_EF"] = ef
        summary[f"{key}_active_hits"] = hits

    pd.DataFrame([summary]).to_csv(out_prefix.with_name(out_prefix.name + "_summary.csv"), index=False)
    pd.DataFrame(top_rows).to_csv(out_prefix.with_name(out_prefix.name + "_top_fraction_metrics.csv"), index=False)
    ranked.to_csv(out_prefix.with_name(out_prefix.name + "_ranked_predictions.csv"), index=False)
    ranked.head(max(1, int(np.ceil(len(ranked) * 0.01)))).to_csv(
        out_prefix.with_name(out_prefix.name + "_top1_percent_hits.csv"), index=False
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--unify-num", type=int, default=512)
    parser.add_argument("--head-num", type=int, default=4)
    parser.add_argument("--model-dataset", default="HitScreen")
    parser.add_argument("--use-lora", action="store_true")
    parser.add_argument("--lora-rank", type=int, default=4)
    parser.add_argument("--lora-alpha", type=float, default=8.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    feature_dir = dataset_dir / "feature"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = pd.read_csv(dataset_dir / "pairs.csv")
    drug_features = load_pickle(feature_dir / "compound_Mol2Vec300.pkl")
    drug_matrices = load_pickle(feature_dir / "compound_Atom2Vec300.pkl")
    protein_features = load_pickle(feature_dir / "aas_ProtTransBertBFD1024.pkl")

    available = pairs["head"].isin(drug_features) & pairs["head"].isin(drug_matrices) & pairs["tail"].isin(protein_features)
    skipped = pairs.loc[~available].copy()
    pairs = pairs.loc[available].reset_index(drop=True)
    if not skipped.empty:
        skipped.to_csv(out_dir / f"{args.model_name}_skipped_missing_features.csv", index=False)
    if pairs.empty:
        raise RuntimeError(f"No rows with complete ColdstartCPI features in {dataset_dir}")

    dataset = PairDataset(pairs[["head", "tail", "label"]].values)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        collate_fn=collater_embeding(drug_features, drug_matrices, protein_features),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ColdstartCPI(args.unify_num, args.head_num, dataset=args.model_dataset).to(device)
    if args.use_lora:
        injected = inject_coldstart_lora(
            model, args.lora_rank, args.lora_alpha, args.lora_dropout
        )
        print(f"Injected LoRA modules: {injected}", flush=True)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))
    model.eval()

    preds = []
    with torch.no_grad():
        pbar = tqdm(enumerate(BackgroundGenerator(loader)), total=len(loader))
        for _, batch in pbar:
            inputs, _labels = batch
            inputs = [x.to(device) for x in inputs]
            logits = model(inputs)
            scores = F.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
            preds.extend(scores.tolist())

    out = pairs[["SMILES", "Protein", "Y", "head", "tail", "label"]].copy()
    out["pred"] = preds
    out["model_name"] = args.model_name
    pred_path = out_dir / f"{args.model_name}_predictions.csv"
    out.to_csv(pred_path, index=False)
    summary = metric_outputs(out, out_dir / args.model_name)
    coverage = {
        "dataset_dir": str(dataset_dir),
        "model_name": args.model_name,
        "checkpoint": str(args.checkpoint),
        "input_rows": int(len(pairs) + len(skipped)),
        "predicted_rows": int(len(pairs)),
        "skipped_missing_features": int(len(skipped)),
        **summary,
    }
    pd.DataFrame([coverage]).to_csv(out_dir / f"{args.model_name}_coverage_summary.csv", index=False)
    print(pd.DataFrame([coverage]).to_string(index=False))
    print(f"Predictions: {pred_path}")


if __name__ == "__main__":
    main()
