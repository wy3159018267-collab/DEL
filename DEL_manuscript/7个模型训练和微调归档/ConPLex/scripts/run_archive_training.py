#!/usr/bin/env python3
"""Run archived ConPLex code with local data and separate output directories."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets_hs_conplex"
ARCHITECTURES = {"sigmoid": "", "mlp_head": "_mlp_head", "mlp_head_only": "_mlp_head_only"}


def validate_dataset(dataset: Path) -> dict:
    info = {}
    for split in ("train", "val", "test"):
        path = dataset / "DAVIS" / f"{split}.csv"
        with path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            required = {"SMILES", "Target Sequence", "Label"}
            if not required.issubset(reader.fieldnames or []):
                raise ValueError(f"Invalid columns in {path}: {reader.fieldnames}")
            # The original loader uses index_col=0; reject unindexed tables.
            if not reader.fieldnames or reader.fieldnames[0] in required:
                raise ValueError(f"Missing CSV index column: {path}")
            first = next(reader, None)
            if first is None or any(not first.get(k, "").strip() for k in required):
                raise ValueError(f"Empty or invalid first row: {path}")
        info[split] = str(path)
    return info


def default_checkpoint(architecture: str) -> Path:
    if architecture == "sigmoid":
        name = "hitscreen_cold_v4_pretrain_sigmoid_seed42_ep50"
        folder = "best_models_hitscreen"
    else:
        name = "hitscreen_cold_v4_pretrain_mlp_head_seed42_ep50"
        folder = "best_models_hitscreen_mlp_head"
    return ROOT / folder / name / f"{name}_best_model.pt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["pretrain", "finetune", "list"])
    parser.add_argument("--dataset", help="Path relative to datasets_hs_conplex, or an absolute path")
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="mlp_head")
    parser.add_argument("--checkpoint", type=Path, help="Fine-tuning initial weights; defaults to cold-v4")
    parser.add_argument("--run-id")
    parser.add_argument("--output-root", type=Path, default=ROOT / "archive_runs")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--dry-run", action="store_true", help="Validate paths and print the command without training")
    args = parser.parse_args()
    if args.mode == "list":
        print("\n".join(str(p.parent.relative_to(DATA)) for p in sorted(DATA.rglob("DAVIS"))
                        if (p / "train.csv").is_file()))
        return
    if not args.dataset:
        parser.error("--dataset is required")
    dataset = Path(args.dataset)
    if not dataset.is_absolute():
        dataset = DATA / dataset
    # Keep archival resource links in the command, rather than resolving to original output paths.
    dataset = dataset.absolute()
    splits = validate_dataset(dataset)
    suffix = ARCHITECTURES[args.architecture]
    if args.mode == "pretrain":
        if args.architecture == "mlp_head_only":
            parser.error("mlp_head_only is a fine-tuning architecture")
        if args.dataset not in {"cold_v4", "data_target"}:
            parser.error("pretrain --dataset must be cold_v4 or data_target")
        if args.checkpoint:
            parser.error("Use finetune to load a checkpoint")
        config = ROOT / "config" / f"hitscreen_{args.dataset}_pretrain{suffix}.yaml"
        checkpoint = None
    else:
        config = ROOT / "config" / f"hitscreen_finetune_from_cold_v4{suffix}.yaml"
        checkpoint = args.checkpoint or default_checkpoint(args.architecture)
        if not checkpoint.is_absolute():
            checkpoint = ROOT / checkpoint
        if not checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint unavailable (including link target): {checkpoint}")
    if not config.is_file():
        raise FileNotFoundError(config)
    epochs = args.epochs if args.epochs is not None else (50 if args.mode == "pretrain" else 10)
    lr = args.lr if args.lr is not None else (1e-4 if args.mode == "pretrain" else 5e-5)
    if epochs < 1 or lr <= 0:
        parser.error("--epochs and --lr must be positive")
    stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%dT%H%M%S_%f")
    run_id = args.run_id or f"archive_{args.mode}_{dataset.name}_{args.architecture}_{stamp}"
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        parser.error("--run-id must be a single directory name")
    output_root = args.output_root.absolute()
    # Reject output inside any original project or archived checkpoint/data resource.
    archive_real = ROOT.resolve()
    output_real = output_root.resolve()
    if archive_real not in output_real.parents or output_root.relative_to(ROOT).parts[0] in {
        "datasets_hs_conplex", "models", "conplex_dti", "config", "scripts"
    } or output_root.relative_to(ROOT).parts[0].startswith("best_models"):
        parser.error("--output-root must be a separate directory inside this archive (default: archive_runs)")
    run_dir = output_root / run_id
    if run_dir.exists():
        raise FileExistsError(f"Choose a new --run-id; output already exists: {run_dir}")
    command = [sys.executable, "-m", "conplex_dti", "train", "--run-id", run_id,
               "--config", str(config), "--data-cache-dir", str(dataset),
               "--model-save-dir", str(run_dir / "models"),
               "--log-file", str(run_dir / "train.log"), "--device", str(args.device),
               "--epochs", str(epochs), "--lr", str(lr)]
    if checkpoint:
        command += ["--checkpoint", str(checkpoint)]
    plan = {"mode": args.mode, "cwd": str(ROOT), "command": command, "splits": splits,
            "checkpoint": str(checkpoint) if checkpoint else None,
            "run_directory": str(run_dir), "dry_run": args.dry_run}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if args.dry_run:
        return
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "command.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    result = subprocess.run(command, cwd=ROOT, env=env)
    expected = run_dir / "models" / run_id / f"{run_id}_best_model.pt"
    if result.returncode == 0 and not expected.is_file():
        raise RuntimeError(f"Training returned without a final checkpoint; inspect {run_dir / 'train.log'}")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
