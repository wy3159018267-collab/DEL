#!/usr/bin/env bash
#SBATCH --job-name=mmf_zincneg_pred
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=160G
#SBATCH --time=24:00:00
#SBATCH --array=0-26%2
#SBATCH --chdir=/share/home/u25511/wangyan/MMF_DTI
#SBATCH --output=/share/home/u25511/wangyan/MMF_DTI/mmf_all9_zincnegft_dude_deepcoy_zinc_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/MMF_DTI/mmf_all9_zincnegft_dude_deepcoy_zinc_%A_%a.err
#SBATCH --exclude=gpu4020

set -euo pipefail

source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/mmfdti_env

export HF_HOME=/share/home/u25511/wangyan/hf_cache
export HF_HUB_CACHE=/share/home/u25511/wangyan/hf_cache/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=offline
export PYTHONUNBUFFERED=1
export PYTHONPATH="/share/home/u25511/wangyan/MMF_DTI:${PYTHONPATH:-}"
export MMF_MOL_ENCODER_PATH=/share/home/u25511/wangyan/hf_cache/manual/seyonec_ChemBERTa-zinc-base-v1
export MMF_PROT_TOKENIZER_PATH=/share/home/u25511/wangyan/hf_cache/manual/Rostlab_prot_bert_bfd

echo "====================================="
echo "MMF-DTI all9 ZINCnegFT prediction"
echo "Task index: ${SLURM_ARRAY_TASK_ID}"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="
nvidia-smi

python -u predict_all9_zincnegft_dude_deepcoy_zinc_mmf.py \
  --task-index "${SLURM_ARRAY_TASK_ID}" \
  --num-workers "${SLURM_CPUS_PER_TASK:-7}"

echo "Finished: $(date)"
