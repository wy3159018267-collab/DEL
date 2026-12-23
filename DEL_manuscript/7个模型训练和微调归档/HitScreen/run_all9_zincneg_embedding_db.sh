#!/bin/bash
#SBATCH --job-name=hs_zincneg_emb
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --output=hitscreen_all9_zincneg_embedding_db_%j.out
#SBATCH --error=hitscreen_all9_zincneg_embedding_db_%j.err
#SBATCH --mem=256G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/HitScreen
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4025,gpu4028,gpu4036

set -euo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/hitscreen_env

export PYTORCH_JIT=0
export PYTORCH_NVFUSER_DISABLE=1
export PYTHONUNBUFFERED=1

echo "====================================="
echo "HitScreen all9 ZINCneg 1:10 embedding DB"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="

python -u build_all9_zincneg_train_embedding_db.py

echo "Finished: $(date)"
