#!/bin/bash
#SBATCH --job-name=gb_all9_zincneg
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-8%3
#SBATCH --output=graphban_all9_zincneg_1to10_lr5e6_ep10_%A_%a.out
#SBATCH --error=graphban_all9_zincneg_1to10_lr5e6_ep10_%A_%a.err
#SBATCH --mem=100G
#SBATCH --time=48:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/GraphBAN
#SBATCH --exclude=gpu4001,gpu4003

set -eo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/graphban_env
export LD_LIBRARY_PATH=/share/home/u25511/wangyan/graphban_env/lib:${LD_LIBRARY_PATH:-}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
PROTEIN="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

LR="${LR:-5e-6}"
LR_TAG="${LR_TAG:-lr5e6}"
MAX_EPOCH="${MAX_EPOCH:-10}"
SEED="${SEED:-12}"
TEACHER_EPOCH="${TEACHER_EPOCH:-10}"
FREEZE_STRATEGY="${FREEZE_STRATEGY:-bcn_mlp}"
TEST_NAME="${TEST_NAME:-CHEMBL10}"
RESULT_ROOT="${RESULT_ROOT:-result/all9_zincneg_1to10_graphban_coldv4_ft_lr5e6_ep10}"
INIT_MODEL="${INIT_MODEL:-result/hitscreen_chembl_cold_v4_pretrain/chembl33_cold_v4_seed12_ep50_lr1e-5_noda/best_model_epoch_43.pth}"
ESM_MODEL_PATH="${ESM_MODEL_PATH:-/share/home/u25511/wangyan/GraphBAN/pretrained_models/esm/esm1b_t33_650M_UR50S.pt}"
CHEMBERTA_PATH="${CHEMBERTA_PATH:-/share/home/u25511/wangyan/GraphBAN/ChemBERTa-77M-MTR}"

DATA_DIR="Data/${PROTEIN}_ZINCneg_1to10_graphban"
TRAIN_PATH="${DATA_DIR}/train.csv"
VAL_PATH="${DATA_DIR}/val.csv"
TEST_PATH="${DATA_DIR}/test_${TEST_NAME}.csv"
TEACHER_PATH="${DATA_DIR}/teacher_seed${SEED}_epoch${TEACHER_EPOCH}.parquet"
TAG="${PROTEIN}_ZINCneg_1to10_v4pretrain_freeze_bcnmlp_${LR_TAG}_ep${MAX_EPOCH}"
OUT_DIR="${RESULT_ROOT}/${PROTEIN}/${TAG}"
PRED_NAME="${PROTEIN}_${TEST_NAME}_${TAG}_predictions.csv"

echo "====================================="
echo "GraphBAN all9 ZINC-negative 1:10 cold-v4 fine-tuning"
echo "Array task: ${SLURM_ARRAY_TASK_ID}; protein: ${PROTEIN}"
echo "Train: ${TRAIN_PATH}"
echo "Val: ${VAL_PATH}"
echo "Test: ${TEST_PATH}"
echo "Init model: ${INIT_MODEL}"
echo "LR: ${LR}; Max epoch: ${MAX_EPOCH}; Freeze: ${FREEZE_STRATEGY}"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="

python -u prepare_all9_zincneg_graphban.py --target "${PROTEIN}"

test -s "${TRAIN_PATH}"
test -s "${VAL_PATH}"
test -s "${TEST_PATH}"
test -s "${INIT_MODEL}"
test -s "${ESM_MODEL_PATH}"

if [[ ! -s "${TEACHER_PATH}" ]]; then
    python -u inductive_mode/teacher_gae.py \
        --train_path "${TRAIN_PATH}" \
        --seed "${SEED}" \
        --epoch "${TEACHER_EPOCH}" \
        --teacher_path "${TEACHER_PATH}"
else
    echo "Teacher exists, skip: ${TEACHER_PATH}"
fi

python -u inductive_mode/run_model.py \
    --train_path "${TRAIN_PATH}" \
    --val_path "${VAL_PATH}" \
    --test_path "${TEST_PATH}" \
    --seed "${SEED}" \
    --mode inductive \
    --teacher_path "${TEACHER_PATH}" \
    --output_dir "${OUT_DIR}" \
    --max_epoch "${MAX_EPOCH}" \
    --lr "${LR}" \
    --esm_model_path "${ESM_MODEL_PATH}" \
    --chemberta_path "${CHEMBERTA_PATH}" \
    --disable_da \
    --init_model "${INIT_MODEL}" \
    --freeze_strategy "${FREEZE_STRATEGY}"

BEST_MODEL="$(ls -1 "${OUT_DIR}"/best_model_epoch_*.pth | sort | tail -n 1)"
echo "Best fine-tuned model: ${BEST_MODEL}"

python -u inductive_mode/predict.py \
    --test_path "${TEST_PATH}" \
    --trained_model "${BEST_MODEL}" \
    --save_dir "${PRED_NAME}" \
    --output_dir "${OUT_DIR}/screen" \
    --esm_model_path "${ESM_MODEL_PATH}" \
    --chemberta_path "${CHEMBERTA_PATH}" \
    --binary 2

python -u calculate_screening_metrics.py \
    --input "${OUT_DIR}/screen/${PRED_NAME}" \
    --score-col pred \
    --label-col Y \
    --output-prefix "${OUT_DIR}/screen/${PROTEIN}_${TEST_NAME}_${TAG}"

echo "Finished GraphBAN ${PROTEIN} ZINC-negative fine-tuning: $(date)"
