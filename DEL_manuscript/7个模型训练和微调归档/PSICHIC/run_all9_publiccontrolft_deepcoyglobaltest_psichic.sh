#!/bin/bash
#SBATCH --job-name=ps_pub9_dcgt
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-8%3
#SBATCH --output=/share/home/u25511/wangyan/PSICHIC/psichic_all9_publiccontrolft_deepcoyglobaltest_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/PSICHIC/psichic_all9_publiccontrolft_deepcoyglobaltest_%A_%a.err
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/PSICHIC
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028,gpu4036

set -eo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/psichic_env
export LD_LIBRARY_PATH=/share/home/u25511/wangyan/psichic_env/lib/python3.9/site-packages/torch/lib:/share/home/u25511/wangyan/psichic_env/lib:${LD_LIBRARY_PATH:-}
export PYTHONUNBUFFERED=1

RESULT_ROOT="result/All9_DeepCoyGlobalTest_PSICHIC_publiccontrolft"

CASES=(
  "AuroraA|dataset/7targets_DeepCoyGlobalTest_1to10_screen/AuroraA_DeepCoyGlobalTest_screen.csv|result/AuroraA_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "BRD4|dataset/BRD4_CHEMBL10_DeepCoy_global_MWmatched_1to10/BRD4_CHEMBL10_DeepCoy_global_MWmatched_1to10_screen.csv|result/BRD4_PublicControl_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "CAIX|dataset/CAIX_DUD-E_DeepCoyGlobalTest_screen/CAIX_DeepCoyGlobalTest_screen.csv|result/CAIX_PublicControl_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "CK1a|dataset/7targets_DeepCoyGlobalTest_1to10_screen/CK1a_DeepCoyGlobalTest_screen.csv|result/CK1a_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "CK1d|dataset/7targets_DeepCoyGlobalTest_1to10_screen/CK1d_DeepCoyGlobalTest_screen.csv|result/CK1d_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "DDR1|dataset/7targets_DeepCoyGlobalTest_1to10_screen/DDR1_DeepCoyGlobalTest_screen.csv|result/DDR1_PublicControl_ChEMBL_BindingDB_PubChem_p4p5_30uM_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "MAPK14|dataset/7targets_DeepCoyGlobalTest_1to10_screen/MAPK14_DeepCoyGlobalTest_screen.csv|result/MAPK14_PublicControl_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "PARP2|dataset/7targets_DeepCoyGlobalTest_1to10_screen/PARP2_DeepCoyGlobalTest_screen.csv|result/PARP2_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
  "sEH|dataset/7targets_DeepCoyGlobalTest_1to10_screen/sEH_DeepCoyGlobalTest_screen.csv|result/sEH_PublicControl_ChEMBL_BindingDB_PubChem_DUDEall_HitScreen_cold_v4_ratio_1to10_stage1_head_pool_attn_lr5e6_ep10/save_model_seed1"
)

IFS="|" read -r TARGET SCREEN_FILE MODEL_PATH <<< "${CASES[${SLURM_ARRAY_TASK_ID}]}"
LABEL="${TARGET}_DeepCoyGlobalTest_PSICHIC_publiccontrolft_1to10"
OUT_DIR="${RESULT_ROOT}/${TARGET}/${LABEL}"

for required in "${SCREEN_FILE}" "${MODEL_PATH}/config.json" "${MODEL_PATH}/degree.pt" "${MODEL_PATH}/model.pt"; do
  test -s "${required}"
done

echo "====================================="
echo "PSICHIC Public-control FT -> DeepCoyGlobalTest"
echo "Target: ${TARGET}"
echo "Screen file: ${SCREEN_FILE}"
echo "Model: ${MODEL_PATH}"
echo "Output: ${OUT_DIR}"
echo "Start: $(date)"
echo "Node: ${SLURM_NODELIST:-local}"
echo "====================================="
nvidia-smi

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
  --output_txt "${OUT_DIR}/${LABEL}_results.txt" \
  --output_ef "${OUT_DIR}/${LABEL}_results_EF.csv"

echo "Finished ${TARGET}: $(date)"
echo "EF file: ${OUT_DIR}/${LABEL}_results_EF.csv"
