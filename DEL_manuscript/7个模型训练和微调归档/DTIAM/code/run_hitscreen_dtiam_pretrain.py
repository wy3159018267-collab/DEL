import argparse
import os
import pickle
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from utils import load_data, pr_auc, roc_auc


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["data_target", "cold_v4"], required=True)
    parser.add_argument("--time-limit", type=int, default=0)
    parser.add_argument("--preset", default="medium_quality_faster_train")
    args = parser.parse_args()

    data_dir = ROOT / "data" / "hitscreen" / args.dataset
    feat_dir = data_dir / "features"
    fold_dir = data_dir / "data_folds" / "warm_start"
    model_dir = ROOT / "results" / "hitscreen_pretrain" / args.dataset / "autogluon_model"
    result_dir = ROOT / "results" / "hitscreen_pretrain" / args.dataset
    result_dir.mkdir(parents=True, exist_ok=True)

    comp_feat = pickle.load(open(feat_dir / "compound_features.pkl", "rb"))
    prot_feat = pickle.load(open(feat_dir / "protein_features.pkl", "rb"))
    train_data, valid_data = load_data(str(fold_dir) + "/", 0, comp_feat, prot_feat)
    feature_cols = [c for c in train_data.columns if c != "y"]
    train_data[feature_cols] = train_data[feature_cols].astype("float32", copy=False)
    valid_data[feature_cols] = valid_data[feature_cols].astype("float32", copy=False)

    valid_x = valid_data.drop(columns=["y"])
    if model_dir.exists():
        shutil.rmtree(model_dir)
    fit_kwargs = {
        "train_data": train_data,
        "presets": args.preset,
        "hyperparameters": {"GBM": {}},
    }
    if args.time_limit > 0:
        fit_kwargs["time_limit"] = args.time_limit

    predictor = TabularPredictor(
        label="y",
        eval_metric="roc_auc",
        path=str(model_dir),
        verbosity=2,
    ).fit(**fit_kwargs)

    probs = predictor.predict_proba(valid_x)
    score = np.asarray(probs.iloc[:, 1])
    y = np.asarray(valid_data["y"])
    metrics = {"dataset": args.dataset, "AUROC": roc_auc(y, score), "AUPR": pr_auc(y, score)}
    pd.DataFrame([metrics]).to_csv(result_dir / "valid_metrics.csv", index=False)
    print(metrics)


if __name__ == "__main__":
    main()
