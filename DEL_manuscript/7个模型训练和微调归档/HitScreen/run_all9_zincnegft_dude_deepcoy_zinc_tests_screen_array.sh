#!/bin/bash
#SBATCH --job-name=hs_zincft_screen
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-26%3
#SBATCH --output=hitscreen_all9_zincnegft_dude_deepcoy_zinc_%A_%a.out
#SBATCH --error=hitscreen_all9_zincnegft_dude_deepcoy_zinc_%A_%a.err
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
CSV_BASE="/share/home/u25511/wangyan/CHEMBL_with_DUDE_csv_20260715"
PROTEIN_DB="${BASE_DIR}/data/finetune_DEL_samples_filtered/lml_Ankh_Large_protein_embeddings.db"

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TESTSETS=(DUDE DeepCoy ZINC)

TARGET_INDEX=$((SLURM_ARRAY_TASK_ID / 3))
TEST_INDEX=$((SLURM_ARRAY_TASK_ID % 3))
TARGET="${TARGETS[$TARGET_INDEX]}"
TESTSET="${TESTSETS[$TEST_INDEX]}"

MODEL="${BASE_DIR}/results/${TARGET}_ZINC_1to10_ratio_1to10_zincneg_lr2e5_ep10/best_model_epoch_10.pth"
OUT_DIR="${BASE_DIR}/data/${TARGET}_results/${TARGET}_ZINCnegFT_HitScreen_tests"
mkdir -p "${OUT_DIR}"

case "${TESTSET}" in
    DUDE)
        if [[ "${TARGET}" == "BRD4" ]]; then
            TEST_FILE="${CSV_BASE}/BRD4_CHEMBL10_with_DUDE.csv"
            TEST_DB="${BASE_DIR}/CHEMBL_with_DUDE/BRD4_CHEMBL10_molecule_embeddings.db"
        elif [[ "${TARGET}" == "AuroraA" ]]; then
            TEST_FILE="${CSV_BASE}/Aurora_A_CHEMBL_with_DUDE.csv"
            TEST_DB="${BASE_DIR}/CHEMBL_with_DUDE/Aurora_A_CHEMBL_molecule_embeddings.db"
        elif [[ "${TARGET}" == "CAIX" && -s "${BASE_DIR}/CHEMBL_with_DUDE/CAIX_CHEMBL_molecule_embeddings.db" ]]; then
            TEST_FILE="${CSV_BASE}/CAIX_CHEMBL_with_DUDE.csv"
            TEST_DB="${BASE_DIR}/CHEMBL_with_DUDE/CAIX_CHEMBL_molecule_embeddings.db"
        else
            TEST_FILE="${CSV_BASE}/${TARGET}_CHEMBL_with_DUDE.csv"
            TEST_DB="${BASE_DIR}/CHEMBL_with_DUDE/${TARGET}_CHEMBL_molecule_embeddings.db"
        fi
        TEST_LABEL="DUDEtest"
        ;;
    DeepCoy)
        TEST_FILE="${CSV_BASE}/${TARGET}_CHEMBL10_DeepCoy_global_MWmatched_1to10/${TARGET}_CHEMBL10_DeepCoy_global_MWmatched_1to10.csv"
        TEST_DB="${BASE_DIR}/CHEMBL_with_DUDE/${TARGET}_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db"
        TEST_LABEL="DeepCoyGlobalTest"
        ;;
    ZINC)
        TEST_FILE="${CSV_BASE}/${TARGET}_CHEMBL10_ZINC_random_MWLogPmatched_1to10/${TARGET}_CHEMBL10_ZINC_random_MWLogPmatched_1to10.csv"
        TEST_DB="${BASE_DIR}/CHEMBL_with_DUDE/${TARGET}_CHEMBL10_ZINC_random_molecule_embeddings.db"
        TEST_LABEL="ZINCrandomTest"
        ;;
    *)
        echo "Unknown testset: ${TESTSET}" >&2
        exit 1
        ;;
esac

OUTPUT_FILE="${OUT_DIR}/${TARGET}_ZINCnegFT_${TEST_LABEL}_results.txt"
EF_FILE="${OUTPUT_FILE%.txt}_EF.csv"

for required in \
    "${MODEL}" \
    "${TEST_FILE}" \
    "${TEST_DB}" \
    "${PROTEIN_DB}"; do
    if [[ ! -s "${required}" ]]; then
        echo "Missing or empty required file: ${required}" >&2
        exit 1
    fi
done

echo "====================================="
echo "HitScreen ZINCneg-FT screening"
echo "Target: ${TARGET}"
echo "Testset: ${TESTSET}"
echo "Model: ${MODEL}"
echo "Test file: ${TEST_FILE}"
echo "Test DB: ${TEST_DB}"
echo "Output: ${OUTPUT_FILE}"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Start: $(date)"
echo "====================================="

python "${BASE_DIR}/screening_11betaHSD1.py" \
    --test_file "${TEST_FILE}" \
    --model_path "${MODEL}" \
    --output_file "${OUTPUT_FILE}" \
    --smiles_db_path "${TEST_DB}" \
    --protein_db_path "${PROTEIN_DB}" \
    --dropout 0.5 \
    --batch_size 32 \
    --num_workers 7

python -c "import sys; sys.path.append('${BASE_DIR}/data'); from screening_power_csv import main; main('${OUTPUT_FILE}', '${EF_FILE}')"

echo "====================================="
echo "Finished: $(date)"
echo "Predictions: ${OUTPUT_FILE}"
echo "EF metrics: ${EF_FILE}"
echo "====================================="
