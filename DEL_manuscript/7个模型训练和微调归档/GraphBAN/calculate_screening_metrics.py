#!/usr/bin/env python3
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def top_fraction_metrics(df, score_col, label_col, fractions):
    rows = []
    total = len(df)
    total_pos = int(df[label_col].sum())
    base_rate = total_pos / total if total else np.nan
    ranked = df.sort_values(score_col, ascending=False).reset_index(drop=True)
    for frac in fractions:
        k = max(1, int(np.ceil(total * frac)))
        top = ranked.head(k)
        hits = int(top[label_col].sum())
        precision = hits / k
        recall = hits / total_pos if total_pos else np.nan
        ef = precision / base_rate if base_rate else np.nan
        rows.append(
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
    return pd.DataFrame(rows), ranked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--score-col", default="pred")
    parser.add_argument("--label-col", default="Y")
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    df[args.label_col] = df[args.label_col].astype(float)
    df[args.score_col] = df[args.score_col].astype(float)

    y_true = df[args.label_col].to_numpy()
    y_score = df[args.score_col].to_numpy()
    summary = {
        "n_total": len(df),
        "n_active": int(y_true.sum()),
        "n_decoy": int(len(df) - y_true.sum()),
        "active_rate": float(y_true.mean()),
        "AUROC": float(roc_auc_score(y_true, y_score)),
        "AUPRC": float(average_precision_score(y_true, y_score)),
    }

    fractions = [0.005, 0.01, 0.02, 0.05, 0.10]
    top_df, ranked = top_fraction_metrics(df, args.score_col, args.label_col, fractions)
    for _, row in top_df.iterrows():
        key = f"top{row['top_percent']:g}%"
        summary[f"{key}_precision"] = row["precision"]
        summary[f"{key}_recall"] = row["recall"]
        summary[f"{key}_EF"] = row["EF"]
        summary[f"{key}_active_hits"] = int(row["active_hits"])

    prefix = Path(args.output_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(prefix.with_name(prefix.name + "_summary.csv"), index=False)
    top_df.to_csv(prefix.with_name(prefix.name + "_top_fraction_metrics.csv"), index=False)
    ranked.head(max(1, int(np.ceil(len(ranked) * 0.01)))).to_csv(
        prefix.with_name(prefix.name + "_top1_percent_hits.csv"), index=False
    )
    ranked.to_csv(prefix.with_name(prefix.name + "_ranked_predictions.csv"), index=False)

    print(pd.DataFrame([summary]).to_string(index=False))
    print(top_df.to_string(index=False))


if __name__ == "__main__":
    main()
