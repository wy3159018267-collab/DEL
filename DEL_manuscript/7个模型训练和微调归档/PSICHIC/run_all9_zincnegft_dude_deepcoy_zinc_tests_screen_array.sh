#!/bin/bash
#SBATCH --job-name=ps_zincft_screen
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-26%3
#SBATCH --output=psichic_all9_zincnegft_dude_deepcoy_zinc_%A_%a.out
#SBATCH --error=psichic_all9_zincnegft_dude_deepcoy_zinc_%A_%a.err
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/PSICHIC
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4025,gpu4028,gpu4036

set -eo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/psichic_env

export LD_LIBRARY_PATH=/share/home/u25511/wangyan/psichic_env/lib/python3.9/site-packages/torch/lib:/share/home/u25511/wangyan/psichic_env/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TESTSETS=(DUDE DeepCoy ZINC)

TARGET_INDEX=$((SLURM_ARRAY_TASK_ID / 3))
TEST_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
TARGET="${TARGETS[$TARGET_INDEX]}"
TESTSET="${TESTSETS[$TEST_INDEX]}"

case "${TARGET}" in
    sEH|DDR1|CK1a)
        LR_TAG="lr5e5"
        ;;
    *)
        LR_TAG="lr5e6"
        ;;
esac

MODEL_PATH="result/${TARGET}_ZINCneg_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_${LR_TAG}_ep10/save_model_seed1"
SCREEN_DIR="dataset/all9_DUDE_DeepCoy_ZINC_1to10_screen"
SCREEN_FILE="${SCREEN_DIR}/${TARGET}_${TESTSET}_screen.csv"
BASE_OUT="result/all9_ZINCnegFT_DUDE_DeepCoy_ZINC_tests"
OUT_DIR="${BASE_OUT}/${TARGET}/${TESTSET}"
PREFIX="${TARGET}_${TESTSET}_PSICHIC_zincnegft_1to10"

python -u prepare_all9_dude_deepcoy_zinc_psichic_screens.py

for required in \
    "${MODEL_PATH}/config.json" \
    "${MODEL_PATH}/degree.pt" \
    "${MODEL_PATH}/model.pt" \
    "${SCREEN_FILE}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Missing or empty required file: ${required}" >&2
        exit 1
    fi
done

mkdir -p "${OUT_DIR}"

echo "====================================="
echo "PSICHIC ZINCneg-FT screening"
echo "Target: ${TARGET}"
echo "Testset: ${TESTSET}"
echo "Model: ${MODEL_PATH}"
echo "Screen file: ${SCREEN_FILE}"
echo "Output: ${OUT_DIR}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Start: $(date)"
echo "====================================="

python -u screening.py \
    --trained_model_path "${MODEL_PATH}" \
    --screenfile "${SCREEN_FILE}" \
    --result_path "${OUT_DIR}" \
    --batch_size 64 \
    --device cuda:0 \
    --save_interpret False \
    --save_cluster False

python -u psichic_screening_to_ef.py \
    --screening_csv "${OUT_DIR}/screening.csv" \
    --output_txt "${OUT_DIR}/${PREFIX}_results.txt" \
    --output_ef "${OUT_DIR}/${PREFIX}_results_EF.csv"

cp "${OUT_DIR}/${PREFIX}_results_EF.csv" "${OUT_DIR}/${PREFIX}_summary.csv"

echo "====================================="
echo "Finished: $(date)"
echo "Screening CSV: ${OUT_DIR}/screening.csv"
echo "EF metrics: ${OUT_DIR}/${PREFIX}_results_EF.csv"
echo "====================================="
