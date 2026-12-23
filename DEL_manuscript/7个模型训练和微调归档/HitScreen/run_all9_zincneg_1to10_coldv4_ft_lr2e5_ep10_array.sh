#!/bin/bash
#SBATCH --job-name=hs_all9_zincft
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-8%3
#SBATCH --output=hitscreen_all9_zincneg_1to10_lr2e5_ep10_%A_%a.out
#SBATCH --error=hitscreen_all9_zincneg_1to10_lr2e5_ep10_%A_%a.err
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

BASE_DIR="/share/home/u25511/wangyan/HitScreen"
TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

DATA_DIR="${BASE_DIR}/data/finetune_DEL_samples_filtered/${TARGET}_ZINC_1to10"
FINETUNE_DB="${BASE_DIR}/data/finetune_DEL_samples_filtered/finetune_DEL_all9_ZINCneg_1to10_molecule_embeddings.db"
PROTEIN_DB="${BASE_DIR}/data/finetune_DEL_samples_filtered/lml_Ankh_Large_protein_embeddings.db"
CHECKPOINT="${BASE_DIR}/results/data_v4_without_CHEMBL_DUDE_targets_and_homologs/best_model_epoch_16.pth"
RUN_NAME="ratio_1to10_zincneg_lr2e5_ep10"
POS_NEG_RATIO="0.1"

for required in \
    "${DATA_DIR}/train.csv" \
    "${DATA_DIR}/val.csv" \
    "${FINETUNE_DB}" \
    "${PROTEIN_DB}" \
    "${CHECKPOINT}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Missing or empty required file: ${required}" >&2
        exit 1
    fi
done

echo "====================================="
echo "HitScreen all9 ZINC-negative fine-tuning"
echo "Target: ${TARGET}"
echo "Data: ${DATA_DIR}"
echo "Embedding DB: ${FINETUNE_DB}"
echo "Pretrained cold_v4 checkpoint: ${CHECKPOINT}"
echo "Run name: ${RUN_NAME}"
echo "LR: 2e-5"
echo "Epochs: 10"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Start: $(date)"
echo "====================================="

python "${BASE_DIR}/main_2.py" \
    --data "${DATA_DIR}" \
    --run_name "${RUN_NAME}" \
    --pos_neg_ratio "${POS_NEG_RATIO}" \
    --smiles_db_path "${FINETUNE_DB}" \
    --protein_db_path "${PROTEIN_DB}" \
    --checkpoint_path "${CHECKPOINT}" \
    --max_epoch 10 \
    --batch_size 32 \
    --lr 2e-5 \
    --dropout 0.5 \
    --num_workers 7 \
    --finetune_strategy precise_qv

echo "Finished: $(date)"
