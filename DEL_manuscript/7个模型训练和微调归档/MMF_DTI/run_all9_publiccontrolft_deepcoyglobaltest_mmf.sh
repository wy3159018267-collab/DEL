#!/usr/bin/env bash
#SBATCH --job-name=mmf_pub9_dcgt
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --array=0-8%2
#SBATCH --chdir=/share/home/u25511/wangyan/MMF_DTI
#SBATCH --output=/share/home/u25511/wangyan/MMF_DTI/mmf_all9_publiccontrolft_deepcoyglobaltest_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/MMF_DTI/mmf_all9_publiccontrolft_deepcoyglobaltest_%A_%a.err
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028,gpu4036

set -euo pipefail

source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/mmfdti_env
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export HF_HOME=/share/home/u25511/wangyan/hf_cache
export HF_HUB_CACHE=/share/home/u25511/wangyan/hf_cache/hub
export MMF_MOL_ENCODER_PATH=/share/home/u25511/wangyan/hf_cache/manual/seyonec_ChemBERTa-zinc-base-v1
export MMF_PROT_TOKENIZER_PATH=/share/home/u25511/wangyan/hf_cache/manual/Rostlab_prot_bert_bfd
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="/share/home/u25511/wangyan/MMF_DTI:${PYTHONPATH:-}"

echo "MMF-DTI Public-control FT -> all9 DeepCoyGlobalTest"
echo "Array task: ${SLURM_ARRAY_TASK_ID}"
echo "Start: $(date)"
nvidia-smi

python -u predict_all9_publiccontrolft_deepcoyglobaltest_mmf.py --target-index "${SLURM_ARRAY_TASK_ID}"

echo "Finished: $(date)"
