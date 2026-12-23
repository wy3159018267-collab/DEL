#!/bin/bash
#SBATCH -J cpx_all9_zincneg
#SBATCH -p L40
#SBATCH --gres=gpu:l40:1
#SBATCH --cpus-per-task=7
#SBATCH --mem=128G
#SBATCH --time=48:00:00
#SBATCH --array=0-8%3
#SBATCH -o /share/home/u25511/wangyan/all9_comprehensive_finetune_analysis/DEL论文/7个模型训练和微调归档/ConPLex/conplex_all9_zincneg_1to10_lr5e5_ep10_%A_%a.out
#SBATCH -e /share/home/u25511/wangyan/all9_comprehensive_finetune_analysis/DEL论文/7个模型训练和微调归档/ConPLex/conplex_all9_zincneg_1to10_lr5e5_ep10_%A_%a.err
#SBATCH --chdir=/share/home/u25511/wangyan/all9_comprehensive_finetune_analysis/DEL论文/7个模型训练和微调归档/ConPLex
#SBATCH --exclude=gpu4008,gpu4015,gpu4020,gpu4024,gpu4028

# Archive launcher; original preserved in historical_launchers/.
set -euo pipefail
if [[ -n "${CONPLEX_ARCHIVE_ROOT:-}" ]]; then
  ROOT="$CONPLEX_ARCHIVE_ROOT"
elif [[ -n "${SLURM_JOB_ID:-}" ]]; then
  ROOT="/share/home/u25511/wangyan/all9_comprehensive_finetune_analysis/DEL论文/7个模型训练和微调归档/ConPLex"
else
  ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
fi
PYTHON="${CONPLEX_PYTHON:-/share/home/u25511/wangyan/conplex_env/bin/python}"
if [[ ! -x "$PYTHON" ]]; then
  echo "Set CONPLEX_PYTHON to a Python >=3.9 interpreter with ConPLex dependencies." >&2
  exit 1
fi
export PYTHONDONTWRITEBYTECODE=1

TARGETS=(BRD4 CAIX sEH AuroraA DDR1 MAPK14 CK1a CK1d PARP2)
INDEX="${SLURM_ARRAY_TASK_ID:-0}"
if [[ ! "$INDEX" =~ ^[0-8]$ ]]; then echo "Invalid task index: $INDEX" >&2; exit 1; fi
TARGET="${TARGETS[$INDEX]}"

exec "$PYTHON" "$ROOT/scripts/run_archive_training.py" finetune \
  --dataset "finetune_all9_ZINCneg_1to10/${TARGET}/ratio_1to10" --architecture mlp_head --epochs 10 --lr 5e-5 "$@"
