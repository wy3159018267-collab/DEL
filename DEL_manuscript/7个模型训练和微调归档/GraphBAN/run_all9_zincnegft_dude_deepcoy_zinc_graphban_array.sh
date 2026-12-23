#!/bin/bash
#SBATCH --job-name=gb_zincneg_pred
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=4
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-26%3
#SBATCH --output=graphban_all9_zincnegft_dude_deepcoy_zinc_%A_%a.out
#SBATCH --error=graphban_all9_zincnegft_dude_deepcoy_zinc_%A_%a.err
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/GraphBAN

set -euo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/graphban_env
export LD_LIBRARY_PATH=/share/home/u25511/wangyan/graphban_env/lib:${LD_LIBRARY_PATH:-}
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TESTSETS=(DUDE DeepCoy ZINC)
TARGET_INDEX=$((SLURM_ARRAY_TASK_ID / 3))
TEST_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
TARGET="${TARGETS[$TARGET_INDEX]}"
TEST_SET="${TESTSETS[$TEST_INDEX]}"

TAG="${TARGET}_ZINCneg_1to10_v4pretrain_freeze_bcnmlp_lr5e6_ep10"
MODEL_DIR="result/all9_zincneg_1to10_graphban_coldv4_ft_lr5e6_ep10/${TARGET}/${TAG}"
MODEL_PATH="$(ls -1 "${MODEL_DIR}"/best_model_epoch_*.pth | sort | tail -n 1)"
TEST_PATH="Data/all9_DUDE_DeepCoy_ZINC_1to10_screen_graphban/${TARGET}/${TARGET}_${TEST_SET}_test.csv"
ESM_MODEL_PATH="/share/home/u25511/wangyan/GraphBAN/pretrained_models/esm/esm1b_t33_650M_UR50S.pt"
CHEMBERTA_PATH="/share/home/u25511/wangyan/GraphBAN/ChemBERTa-77M-MTR"
RESULT_ROOT="result/all9_zincnegft_DUDE_DeepCoy_ZINC_test_graphban"
OUT_DIR="${RESULT_ROOT}/${TARGET}/${TEST_SET}"
PRED_NAME="${TARGET}_${TEST_SET}_GraphBAN_ZINCnegFT_1to10_predictions.csv"
PREFIX="${OUT_DIR}/${TARGET}_${TEST_SET}_GraphBAN_ZINCnegFT_1to10"

echo "====================================="
echo "GraphBAN all9 ZINCnegFT prediction"
echo "Task index: ${SLURM_ARRAY_TASK_ID}"
echo "Target: ${TARGET}"
echo "Test set: ${TEST_SET}"
echo "Model: ${MODEL_PATH}"
echo "Test path: ${TEST_PATH}"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="
nvidia-smi

test -s "${MODEL_PATH}"
test -s "${TEST_PATH}"
test -s "${ESM_MODEL_PATH}"
test -d "${CHEMBERTA_PATH}"
mkdir -p "${OUT_DIR}"

python -u inductive_mode/predict.py \
  --test_path "${TEST_PATH}" \
  --trained_model "${MODEL_PATH}" \
  --save_dir "${PRED_NAME}" \
  --output_dir "${OUT_DIR}" \
  --esm_model_path "${ESM_MODEL_PATH}" \
  --chemberta_path "${CHEMBERTA_PATH}" \
  --binary 2

python -u graphban_predictions_to_ef.py \
  --predictions "${OUT_DIR}/${PRED_NAME}" \
  --output-ef "${PREFIX}_summary.csv" \
  --output-ranked "${PREFIX}_ranked_predictions.csv" \
  --target "${TARGET}"

echo "Finished GraphBAN ${TARGET} ${TEST_SET} ZINCnegFT prediction: $(date)"
