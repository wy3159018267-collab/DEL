#!/bin/bash
#SBATCH --job-name=dtiam_zincneg_pred
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=120G
#SBATCH --time=24:00:00
#SBATCH --array=0-26%3
#SBATCH --output=/share/home/u25511/wangyan/DTIAM/dtiam_all9_zincnegft_dude_deepcoy_zinc_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/DTIAM/dtiam_all9_zincnegft_dude_deepcoy_zinc_%A_%a.err
#SBATCH --chdir=/share/home/u25511/wangyan/DTIAM
#SBATCH --exclude=gpu4020

set -euo pipefail
source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/dtiam_env
export PYTHONUNBUFFERED=1

echo "DTIAM all9 ZINCnegFT prediction"
echo "Task index: ${SLURM_ARRAY_TASK_ID}"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
nvidia-smi

python -u code/predict_all9_zincnegft_dude_deepcoy_zinc_dtiam.py \
  --stage predict \
  --task-index "${SLURM_ARRAY_TASK_ID}"

echo "Finished: $(date)"
