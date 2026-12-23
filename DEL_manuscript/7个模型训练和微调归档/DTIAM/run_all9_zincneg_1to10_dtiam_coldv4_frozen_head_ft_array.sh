#!/bin/bash
#SBATCH --job-name=dtiam_zincneg
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=160G
#SBATCH --time=72:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/share/home/u25511/wangyan/DTIAM/dtiam_all9_zincneg_1to10_lr5e6_ep10_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/DTIAM/dtiam_all9_zincneg_1to10_lr5e6_ep10_%A_%a.err
#SBATCH --chdir=/share/home/u25511/wangyan/DTIAM
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028

set -euo pipefail

source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/dtiam_env
export PYTHONUNBUFFERED=1

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

echo "====================================="
echo "DTIAM ${TARGET} ZINC-negative 1:10 frozen-head fine-tune"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="
nvidia-smi

flock /share/home/u25511/wangyan/DTIAM/data/hitscreen/feature_cache.sqlite.lock \
  python -u code/finetune_all9_zincneg_1to10_dtiam_frozen_head.py \
    --stage extract_missing \
    --targets "${TARGET}" \
    --device cuda

python -u code/finetune_all9_zincneg_1to10_dtiam_frozen_head.py \
  --stage train_predict \
  --targets "${TARGET}" \
  --device cuda

echo "Finished: $(date)"
