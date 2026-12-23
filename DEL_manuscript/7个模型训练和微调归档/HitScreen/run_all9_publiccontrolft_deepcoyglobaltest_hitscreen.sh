#!/bin/bash
#SBATCH --job-name=hs_pub9_dcgt
#SBATCH --partition=L40
#SBATCH -N 1
#SBATCH --cpus-per-task=7
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:l40:1
#SBATCH --array=0-8%3
#SBATCH --output=/share/home/u25511/wangyan/HitScreen/hitscreen_all9_publiccontrolft_deepcoyglobaltest_%A_%a.out
#SBATCH --error=/share/home/u25511/wangyan/HitScreen/hitscreen_all9_publiccontrolft_deepcoyglobaltest_%A_%a.err
#SBATCH --mem=256G
#SBATCH --time=16:00:00
#SBATCH --chdir=/share/home/u25511/wangyan/HitScreen
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4025,gpu4028,gpu4036

set -euo pipefail

source ~/miniconda3/bin/activate
conda activate /share/home/u25511/wangyan/hitscreen_env
export PYTORCH_JIT=0
export PYTORCH_NVFUSER_DISABLE=1
export PYTHONUNBUFFERED=1

BASE="/share/home/u25511/wangyan/HitScreen"
PROTEIN_DB="${BASE}/data/finetune_DEL_samples_filtered/lml_Ankh_Large_protein_embeddings.db"
OUT_ROOT="${BASE}/data/All9_DeepCoyGlobalTest_HitScreen_publiccontrolft"

CASES=(
  "AuroraA|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/AuroraA/pairs.csv|CHEMBL_with_DUDE/AuroraA_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/AuroraA_PublicPos_ChEMBL_BindingDB_PubChem_DUDEall_1to10_auroraa_publiccontrol_pubchem_dudeall_1to10_lr2e5_ep10/best_model_epoch_10.pth"
  "BRD4|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_BRD4_DeepCoyGlobalTest_screen/BRD4/pairs.csv|CHEMBL_with_DUDE/BRD4_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/BRD4_PublicPos_PubChem_DUDEall_1to10_brd4_publiccontrol_dudeall_1to10_lr2e5_ep10/best_model_epoch_9.pth"
  "CAIX|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_CAIX_DeepCoyGlobalTest_screen/CAIX/pairs.csv|CHEMBL_with_DUDE/CAIX_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/CAIX_PublicPos_BindingDB_PubChem_DUDEall_1to10_caix_publiccontrol_dudeall_1to10_lr2e5_ep10/best_model_epoch_10.pth"
  "CK1a|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/CK1a/pairs.csv|CHEMBL_with_DUDE/CK1a_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/CK1a_PublicPos_ChEMBL_BindingDB_PubChem_DUDEall_1to10_ck1a_publiccontrol_pubchem_dudeall_1to10_lr2e5_ep10/best_model_epoch_10.pth"
  "CK1d|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/CK1d/pairs.csv|CHEMBL_with_DUDE/CK1d_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/CK1d_PublicPos_ChEMBL_BindingDB_PubChem_DUDEall_1to10_ck1d_publiccontrol_pubchem_dudeall_1to10_lr2e5_ep10/best_model_epoch_9.pth"
  "DDR1|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/DDR1/pairs.csv|CHEMBL_with_DUDE/DDR1_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/DDR1_PublicPos_ChEMBL_BindingDB_PubChem_p4p5_30uM_DUDEall_1to10_ddr1_publiccontrol_pubchem_dudeall_1to10_lr2e5_ep10/best_model_epoch_7.pth"
  "MAPK14|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/MAPK14/pairs.csv|CHEMBL_with_DUDE/MAPK14_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/MAPK14_PublicPos_PubChem_DUDEall_1to10_mapk14_publiccontrol_dudeall_1to10_lr2e5_ep10/best_model_epoch_9.pth"
  "PARP2|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/PARP2/pairs.csv|CHEMBL_with_DUDE/PARP2_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/PARP2_PublicPos_ChEMBL_BindingDB_PubChem_DUDEall_1to10_parp2_publiccontrol_pubchem_dudeall_1to10_lr2e5_ep10/best_model_epoch_10.pth"
  "sEH|/share/home/u25511/wangyan/ColdstartCPI/Datasets/HitScreen_7targets_DeepCoyGlobalTest_screen/sEH/pairs.csv|CHEMBL_with_DUDE/sEH_CHEMBL10_DeepCoyGlobalTest_molecule_embeddings.db|results/sEH_PublicPos_ChEMBL_BindingDB_PubChem_DUDEall_1to10_seh_publiccontrol_pubchem_dudeall_1to10_lr2e5_ep10/best_model_epoch_10.pth"
)

IFS="|" read -r TARGET TEST_FILE TEST_DB MODEL <<< "${CASES[${SLURM_ARRAY_TASK_ID}]}"
TEST_DB="${BASE}/${TEST_DB}"
MODEL="${BASE}/${MODEL}"
OUT_DIR="${OUT_ROOT}/${TARGET}"
TEST_FILE_WITH_ID="${OUT_DIR}/${TARGET}_DeepCoyGlobalTest_HitScreen_input_with_ID.csv"
OUTPUT_FILE="${OUT_DIR}/${TARGET}_DeepCoyGlobalTest_HitScreen_publiccontrolft_results.txt"
EF_FILE="${OUTPUT_FILE%.txt}_EF.csv"

test -s "${TEST_FILE}"
test -s "${TEST_DB}"
test -s "${MODEL}"
test -s "${PROTEIN_DB}"
mkdir -p "${OUT_DIR}"

python - <<PY
import pandas as pd

src = "${TEST_FILE}"
dst = "${TEST_FILE_WITH_ID}"
df = pd.read_csv(src)
if "ID" not in df.columns:
    if "head" in df.columns:
        ids = df["head"].astype(str)
    else:
        ids = [f"row:{i}" for i in range(len(df))]
    df.insert(0, "ID", ids)
df.to_csv(dst, index=False)
PY

echo "HitScreen Public-control FT -> DeepCoyGlobalTest"
echo "Target: ${TARGET}"
echo "Model: ${MODEL}"
echo "Test file: ${TEST_FILE_WITH_ID}"
echo "Start: $(date)"
nvidia-smi

python "${BASE}/screening_11betaHSD1.py" \
  --test_file "${TEST_FILE_WITH_ID}" \
  --model_path "${MODEL}" \
  --output_file "${OUTPUT_FILE}" \
  --smiles_db_path "${TEST_DB}" \
  --protein_db_path "${PROTEIN_DB}" \
  --dropout 0.5 \
  --batch_size 32 \
  --num_workers 7

python -c "import sys; sys.path.append('${BASE}/data'); from screening_power_csv import main; main('${OUTPUT_FILE}', '${EF_FILE}')"

echo "Finished ${TARGET}: $(date)"
echo "EF: ${EF_FILE}"
