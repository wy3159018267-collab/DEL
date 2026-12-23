#!/usr/bin/env python3
"""Calculate EF/AUROC/AUPRC/BEDROC from GraphBAN predictions."""

from __future__ import annotations

import argparse
import math

import pandas as pd
from rdkit.ML.Scoring import Scoring
from sklearn.metrics import average_precision_score, roc_auc_score


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output-ef", required=True)
    parser.add_argument("--output-ranked", required=True)
    parser.add_argument("--target", default="HSVPol")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    df["Y"] = df["Y"].astype(int)
    df["pred"] = df["pred"].astype(float)
    ranked = df.sort_values("pred", ascending=False).reset_index(drop=True)
    ranked.to_csv(args.output_ranked, index=False)

    n = len(ranked)
    positives = int(ranked["Y"].sum())
    decoys = n - positives
    active_rate = positives / n
    row = {"target": args.target, "actives": positives, "decoys": decoys}
    for pct in [0.1, 0.5, 1.0, 5.0]:
        k = max(1, math.ceil(n * pct / 100.0))
        hits = int(ranked.head(k)["Y"].sum())
        row[f"EF{pct:g}%"] = round((hits / k) / active_rate, 3)
        row[f"hits{pct:g}%"] = hits
        row[f"top_k{pct:g}%"] = k

    y = ranked["Y"].to_numpy()
    s = ranked["pred"].to_numpy()
    row["AUROC"] = round(float(roc_auc_score(y, s)), 3)
    row["AUPRC"] = round(float(average_precision_score(y, s)), 3)
    row["BEDROC"] = round(
        float(Scoring.CalcBEDROC([[float(score), int(truth)] for score, truth in zip(s, y)], 1, 80.5)),
        3,
    )

    out = pd.DataFrame([row])
    out.to_csv(args.output_ef, index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
