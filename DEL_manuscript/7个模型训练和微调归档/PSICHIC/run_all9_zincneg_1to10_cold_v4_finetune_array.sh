#!/bin/bash
#SBATCH --job-name=ps_all9_zincneg
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-8%3
#SBATCH --output=psichic_all9_zincneg_1to10_ep10_%A_%a.out
#SBATCH --error=psichic_all9_zincneg_1to10_ep10_%A_%a.err
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/PSICHIC
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4025,gpu4028,gpu4036

set -eo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/psichic_env

export LD_LIBRARY_PATH=/share/home/u25511/wangyan/psichic_env/lib/python3.9/site-packages/torch/lib:/share/home/u25511/wangyan/psichic_env/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
TARGET="${TARGETS[$SLURM_ARRAY_TASK_ID]}"

case "${TARGET}" in
    sEH|DDR1|CK1a)
        LR="5e-5"
        LR_TAG="lr5e5"
        ;;
    *)
        LR="5e-6"
        LR_TAG="lr5e6"
        ;;
esac

DATA_DIR="dataset/${TARGET}_ZINCneg_finetune_ratio_1to10"
MODEL_DIR="result/HitScreen_cold_v4_pretrain_classification/save_model_seed1"
OUT_DIR="result/${TARGET}_ZINCneg_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_${LR_TAG}_ep10"

python -u prepare_all9_zincneg_psichic_finetune.py --targets "${TARGET}"

for required in \
    "${DATA_DIR}/train.csv" \
    "${DATA_DIR}/valid.csv" \
    "${DATA_DIR}/test.csv" \
    "${MODEL_DIR}/config.json" \
    "${MODEL_DIR}/degree.pt" \
    "${MODEL_DIR}/model.pt"; do
    if [[ ! -s "${required}" ]]; then
        echo "Missing or empty required file: ${required}" >&2
        exit 1
    fi
done

if [[ ! -s "${DATA_DIR}/protein.pt" ]]; then
    echo "No protein.pt found for ${TARGET}; PSICHIC will rebuild protein graph cache."
fi
if [[ -e "${DATA_DIR}/ligand.pt" ]]; then
    echo "Unexpected ligand.pt exists after prepare: ${DATA_DIR}/ligand.pt" >&2
    exit 1
fi

echo "====================================="
echo "PSICHIC all9 ZINC-negative fine-tuning"
echo "Target: ${TARGET}"
echo "Data: ${DATA_DIR}"
echo "Output: ${OUT_DIR}"
echo "Pretrained model: ${MODEL_DIR}"
echo "Learning rate: ${LR}"
echo "Epochs: 10"
echo "Node: ${SLURM_NODELIST:-local}"
echo "Start: $(date)"
echo "====================================="

python -u main.py \
    --datafolder "${DATA_DIR}" \
    --result_path "${OUT_DIR}" \
    --trained_model_path "${MODEL_DIR}" \
    --config_path "${MODEL_DIR}/config.json" \
    --classification_task True \
    --regression_task False \
    --mclassification_task 0 \
    --finetune_modules "['cls_out','mol_out','prot_out','atom_attn_lin','residue_attn_lin']" \
    --lrate "${LR}" \
    --batch_size 16 \
    --epochs 10 \
    --evaluate_epoch 1 \
    --device cuda:0 \
    --save_interpret False \
    --skip_test_during_train True

echo "Finished: $(date)"
