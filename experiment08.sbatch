#!/bin/bash
#SBATCH --job-name=08-JointNMR
#SBATCH --clusters=htc
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64000M
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/experiment08-%A_%a.out
#SBATCH --error=logs/experiment08-%A_%a.err

set -eo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from Tensor_NMR_Transfer}"
module purge
module load Anaconda3/2025.06-1
if [[ -n "${TENSOR_NMR_CUDA_MODULE:-}" ]]; then module load "$TENSOR_NMR_CUDA_MODULE"; fi
ARC_ENV="${TENSOR_NMR_ARC_ENV:-/data/oums-atom-elec-ml/trin4011/envs/graph-pes-arc}"
conda activate "$ARC_ENV"
PYTHON="${TENSOR_NMR_ARC_PYTHON:-$ARC_ENV/bin/python}"
[[ -x "$PYTHON" ]] || { echo "Missing ARC interpreter: $PYTHON" >&2; exit 1; }
export TENSOR_NMR_ARC_ENV="$ARC_ENV" TENSOR_NMR_ARC_PYTHON="$PYTHON"
export TENSOR_NMR_CONFIG_BATCHING=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export WANDB_MODE="${WANDB_MODE:-online}"
TASK_CACHE="${TMPDIR:-/tmp}/tensor-nmr-08-${SLURM_JOB_ID}-${SLURM_ARRAY_TASK_ID:-single}"
mkdir -p "$TASK_CACHE"
export XDG_CACHE_HOME="$TASK_CACHE/xdg" MPLCONFIGDIR="$TASK_CACHE/matplotlib"
trap 'rm -rf "$TASK_CACHE"' EXIT
echo "Mode: ${1:-array}; W&B: $WANDB_MODE; interpreter: $PYTHON"

if [[ "${1:-}" == --smoke ]]; then
    srun "$PYTHON" scripts/experiment08.py smoke --device cuda \
      --output "provenance/experiment08/smoke-${SLURM_JOB_ID}"
elif [[ "${1:-}" == --resume ]]; then
    [[ $# -eq 2 || $# -eq 3 ]] || { echo 'Usage: sbatch experiment08.sbatch --resume RUN_DIR [MAX_EPOCHS]'; exit 2; }
    srun "$PYTHON" scripts/experiment08.py resume "$2" ${3:+--max-epochs "$3"}
    srun "$PYTHON" scripts/experiment08.py complete "$2"
elif [[ "${1:-}" == --evaluate ]]; then
    shift
    srun "$PYTHON" scripts/evaluate_experiment08.py --device cuda "$@"
else
    [[ $# -eq 1 ]] || { echo 'Array job requires a smoke-results.json receipt'; exit 2; }
    srun "$PYTHON" scripts/experiment08.py receipt "$1"
    TASK_INDEX="${SLURM_ARRAY_TASK_ID:?Expected Slurm array}"
    ROW=$(awk -F '\t' -v task="$TASK_INDEX" '$1==task {print; exit}' provenance/experiment08/pending.tsv)
    [[ -n "$ROW" ]] || { echo "No config for array task $TASK_INDEX"; exit 2; }
    IFS=$'\t' read -r INDEX CONFIG RUN_NAME <<< "$ROW"
    echo "Task $INDEX: $CONFIG -> $RUN_NAME"
    bash train.sbatch "$CONFIG" "$RUN_NAME"
    srun "$PYTHON" scripts/experiment08.py complete "graph-pes-results/${RUN_NAME}-${SLURM_JOB_ID}"
fi
