#!/usr/bin/env bash
#SBATCH --job-name=cx_pub9_dcgt
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-8%2
#SBATCH --chdir=/share/home/u25511/wangyan/ConPLex
#SBATCH --output=/share/home/u25511/wangyan/ConPLex/conplex_all9_publiccontrolft_deepcoyglobaltest_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/ConPLex/conplex_all9_publiccontrolft_deepcoyglobaltest_%A_%a.err
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028

set -euo pipefail

source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/conplex_env
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONPATH="/share/home/u25511/wangyan/ConPLex:${PYTHONPATH:-}"
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY no_proxy NO_PROXY

echo "ConPLex Public-control FT -> all9 DeepCoyGlobalTest"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Start: $(date)"
nvidia-smi

python -u predict_all9_publiccontrolft_deepcoyglobaltest_conplex.py --target-index "${SLURM_ARRAY_TASK_ID}"

echo "Finished: $(date)"
