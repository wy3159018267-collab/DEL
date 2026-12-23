#!/bin/bash
#SBATCH --job-name=dtiam_zincneg_feat
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=180G
#SBATCH --time=72:00:00
#SBATCH --output=/share/home/u25511/wangyan/DTIAM/dtiam_all9_zincnegft_test_feature_extract_%j.out
#SBATCH --error=/share/home/u25511/wangyan/DTIAM/dtiam_all9_zincnegft_test_feature_extract_%j.err
#SBATCH --chdir=/share/home/u25511/wangyan/DTIAM
#SBATCH --exclude=gpu4020

set -euo pipefail
source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/dtiam_env
export PYTHONUNBUFFERED=1

echo "DTIAM all9 ZINCnegFT DUDE/DeepCoy/ZINC feature extraction"
echo "Start: $(date)"
nvidia-smi

python -u code/predict_all9_zincnegft_dude_deepcoy_zinc_dtiam.py \
  --stage extract_missing \
  --device cuda

echo "Finished: $(date)"
