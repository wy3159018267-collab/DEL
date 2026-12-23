#!/bin/bash
#SBATCH --job-name=dtiam_pub9_dcgt
#SBATCH --partition=L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=180G
#SBATCH --time=72:00:00
#SBATCH --output=/share/home/u25511/wangyan/DTIAM/dtiam_all9_publiccontrolft_deepcoyglobaltest_%j.out
#SBATCH --error=/share/home/u25511/wangyan/DTIAM/dtiam_all9_publiccontrolft_deepcoyglobaltest_%j.err
#SBATCH --chdir=/share/home/u25511/wangyan/DTIAM
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028

set -euo pipefail

source /share/home/u25511/miniforge3/bin/activate /share/home/u25511/wangyan/dtiam_env
export PYTHONUNBUFFERED=1

echo "DTIAM Public-control FT -> all9 DeepCoyGlobalTest"
echo "Start: $(date)"
nvidia-smi

python -u code/predict_all9_publiccontrolft_deepcoyglobaltest_dtiam.py --stage extract_missing --device cuda
python -u code/predict_all9_publiccontrolft_deepcoyglobaltest_dtiam.py --stage predict --device cuda

echo "Finished: $(date)"
