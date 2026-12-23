#!/bin/bash
#SBATCH --job-name=mmf_zincneg
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=128G
#SBATCH --time=72:00:00
#SBATCH --array=0-8%3
#SBATCH --output=/share/home/u25511/wangyan/MMF_DTI/mmf_all9_zincneg_1to10_lr5e6_ep10_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/MMF_DTI/mmf_all9_zincneg_1to10_lr5e6_ep10_%A_%a.err
#SBATCH --chdir=/share/home/u25511/wangyan/MMF_DTI
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028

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

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

INIT_CKPT=${INIT_CKPT:-/share/home/u25511/wangyan/MMF_DTI/weights/Dataset-HITSCREEN_COLD_V4_Lambda-learnable_TextFeat-False_Property-False_Missing-0_Unseen-No/DTI-epoch=027-valid_loss=0.2381-valid_auroc=0.9704-valid_auprc=0.9618.ckpt}
CFG_ROOT="/share/home/u25511/wangyan/MMF_DTI/config/finetune_all9_zincneg_1to10_coldv4_lr5e6_ep10"

python -u prepare_all9_zincneg_mmf_finetune.py

DATASET="HITSCREEN_MMF_FT_COLDV4_${TARGET}_ZINCneg_1to10_lr5e6_ep10"
CONFIG="${CFG_ROOT}/${DATASET}.yaml"

echo "====================================="
echo "MMF-DTI ${TARGET} ZINC-negative 1:10 full fine-tune"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "DATASET=${DATASET}"
echo "CONFIG=${CONFIG}"
echo "INIT_CKPT=${INIT_CKPT}"
echo "====================================="
nvidia-smi

test -s "${INIT_CKPT}"
test -s "${CONFIG}"
test -s "/share/home/u25511/wangyan/MMF_DTI/data/${DATASET}_train.csv"
test -s "/share/home/u25511/wangyan/MMF_DTI/data/${DATASET}_valid.csv"

python -u run_finetune_from_ckpt.py \
  -c "${CONFIG}" \
  -s 42 \
  --init-ckpt "${INIT_CKPT}"

echo "Finished: $(date)"
