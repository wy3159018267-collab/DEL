#!/bin/bash
#SBATCH -J cpx_zincnegft_tests
#SBATCH -p L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=0-26%3
#SBATCH -o /share/home/u25511/wangyan/ConPLex/conplex_all9_zincnegft_dude_deepcoy_zinc_%A_%a.out
#SBATCH -e /share/home/u25511/wangyan/ConPLex/conplex_all9_zincnegft_dude_deepcoy_zinc_%A_%a.err
#SBATCH --chdir=/share/home/u25511/wangyan/ConPLex
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028

set -euo pipefail

source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/conplex_env
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONPATH="/share/home/u25511/wangyan/ConPLex:${PYTHONPATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY

echo "====================================="
echo "ConPLex all9 ZINCneg FT test prediction"
echo "Task: ${SLURM_ARRAY_TASK_ID}"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="
nvidia-smi

python -u predict_all9_zincnegft_dude_deepcoy_zinc_conplex.py --task-index "${SLURM_ARRAY_TASK_ID}"

echo "Finished: $(date)"
