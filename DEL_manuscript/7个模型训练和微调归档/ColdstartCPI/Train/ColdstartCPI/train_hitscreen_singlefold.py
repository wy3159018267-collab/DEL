#!/usr/bin/env python3
"""Single-fold ColdstartCPI trainer for HitScreen-prepared datasets."""

from __future__ import annotations

import argparse
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from prefetch_generator import BackgroundGenerator
from sklearn import metrics
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from tqdm import tqdm

from dataset import load_scenario_dataset
from model import ColdstartCPI
from lora_utils import configure_lora_head


def apply_freeze_mode(model: ColdstartCPI, freeze_mode: str) -> None:
    if freeze_mode == "none":
        return

    for param in model.parameters():
        param.requires_grad = False

    trainable_prefixes = {
        "head_only": ["predict_layer"],
        "freeze_feature_units": ["Interacting_Layer", "predict_layer"],
    }
    if freeze_mode not in trainable_prefixes:
        raise ValueError(f"Unknown freeze_mode: {freeze_mode}")

    for name, param in model.named_parameters():
        if any(name.startswith(prefix) for prefix in trainable_prefixes[freeze_mode]):
            param.requires_grad = True


def trainable_parameter_summary(model: ColdstartCPI) -> str:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    trainable_modules = sorted(
        {
            name.split(".")[0]
            for name, param in model.named_parameters()
            if param.requires_grad
        }
    )
    return (
        f"trainable_params={trainable} total_params={total} "
        f"trainable_fraction={trainable / total:.4f} "
        f"trainable_modules={','.join(trainable_modules)}"
    )


def pr_auc(y, pred):
    precision, recall, _ = metrics.precision_recall_curve(y, pred)
    return metrics.auc(recall, precision)


def evaluate(model, loader, loss_fn, device):
    model.eval()
    losses, y_true, y_pred, y_score = [], [], [], []
    with torch.no_grad():
        pbar = tqdm(enumerate(BackgroundGenerator(loader)), total=len(loader))
        for _, data in pbar:
            inputs, labels = data
            labels = labels.to(device)
            inputs = [x.to(device) for x in inputs]
            logits = model(inputs)
            loss = loss_fn(logits, labels)
            scores = F.softmax(logits, dim=1).detach().cpu().numpy()
            preds = np.argmax(scores, axis=1)
            y_true.extend(labels.detach().cpu().numpy())
            y_pred.extend(preds)
            y_score.extend(scores[:, 1])
            losses.append(float(loss.item()))
    return {
        "loss": float(np.mean(losses)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUROC": float(metrics.roc_auc_score(y_true, y_score)),
        "AUPRC": float(pr_auc(y_true, y_score)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--scenario", default="warm_start")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--unify_num", type=int, default=128)
    parser.add_argument("--head_num", type=int, default=2)
    parser.add_argument("--model_dataset", default="HitScreen")
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--init_checkpoint", default=None)
    parser.add_argument(
        "--freeze_mode",
        default="none",
        choices=["none", "freeze_feature_units", "head_only", "lora_head"],
    )
    parser.add_argument("--lora_rank", type=int, default=4)
    parser.add_argument("--lora_alpha", type=float, default=8.0)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    args = parser.parse_args()

    seed = 20260624
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    output_dir = Path(args.output_dir or f"../../Results/{args.dataset}/{args.scenario}_singlefold")
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, valid_loader, test_loader = load_scenario_dataset(
        args.dataset, args.scenario, args.fold, batch_size=args.batch_size
    )
    model = ColdstartCPI(
        unify_num=args.unify_num, head_num=args.head_num, dataset=args.model_dataset
    ).to(device)
    if args.init_checkpoint:
        print(f"Loading init checkpoint: {args.init_checkpoint}", flush=True)
        state = torch.load(args.init_checkpoint, map_location=device)
        model.load_state_dict(state)
    if args.freeze_mode == "lora_head":
        injected = configure_lora_head(
            model, args.lora_rank, args.lora_alpha, args.lora_dropout
        )
        print(f"Injected LoRA modules: {injected}", flush=True)
    else:
        apply_freeze_mode(model, args.freeze_mode)
    print(f"Freeze mode: {args.freeze_mode}", flush=True)
    print(trainable_parameter_summary(model), flush=True)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    best_score = -1.0
    best_epoch = 0
    stale = 0
    log_lines = []
    ckpt = output_dir / "valid_best_checkpoint.pth"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        pbar = tqdm(enumerate(BackgroundGenerator(train_loader)), total=len(train_loader))
        for _, data in pbar:
            inputs, labels = data
            labels = labels.to(device)
            inputs = [x.to(device) for x in inputs]
            optimizer.zero_grad()
            logits = model(inputs)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            train_losses.append(float(loss.item()))

        valid = evaluate(model, valid_loader, loss_fn, device)
        score = valid["AUROC"] + valid["AUPRC"]
        line = (
            f"Epoch {epoch}/{args.epochs} train_loss={np.mean(train_losses):.5f} "
            f"valid_loss={valid['loss']:.5f} valid_AUROC={valid['AUROC']:.5f} "
            f"valid_AUPRC={valid['AUPRC']:.5f}"
        )
        print(line, flush=True)
        log_lines.append(line)

        if score > best_score:
            best_score = score
            best_epoch = epoch
            stale = 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    train_metrics = evaluate(model, train_loader, loss_fn, device)
    test_metrics = evaluate(model, test_loader, loss_fn, device)

    with open(output_dir / "results.txt", "w") as f:
        f.write("\n".join(log_lines) + "\n")
        f.write(f"best_epoch={best_epoch}\n")
        f.write("train " + str(train_metrics) + "\n")
        f.write("test " + str(test_metrics) + "\n")
    print(f"best_epoch={best_epoch}")
    print("train", train_metrics)
    print("test", test_metrics)
    print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
