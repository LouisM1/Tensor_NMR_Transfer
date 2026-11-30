#!/bin/bash
# Submit Experiment 08 (in-house Joint Shielding + EFG) from ARC project root.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs provenance/experiment08
[[ -f provenance/experiment08/pending.tsv && -f experiment08.sbatch ]] || exit 1
[[ $(wc -l < provenance/experiment08/pending.tsv) -eq 15 ]] || { echo 'Expected 15 tasks'; exit 1; }
MAX_PARALLEL="${EXPERIMENT08_MAX_PARALLEL:-5}"
[[ "$MAX_PARALLEL" =~ ^[1-9][0-9]*$ ]] || { echo 'EXPERIMENT08_MAX_PARALLEL must be positive'; exit 2; }
FLAGS=(--clusters=htc --partition=short --nodes=1 --ntasks=1 --cpus-per-task=8 --mem=64000M --gres=gpu:l40s:1 --export=ALL)
sbatch --test-only "${FLAGS[@]}" --time=01:00:00 --job-name=08-smoke experiment08.sbatch --smoke
sbatch --test-only "${FLAGS[@]}" --time=12:00:00 --array="0-14%$MAX_PARALLEL" experiment08.sbatch prospective-smoke-receipt.json
if [[ "${1:-}" == --dry-run ]]; then
    echo 'Scheduler checks passed; no jobs submitted.'
    exit 0
fi
[[ $# -eq 0 ]] || { echo 'Usage: bash submit-experiment08.sh [--dry-run]'; exit 2; }
STATE=provenance/experiment08/submission.txt
if ! (set -o noclobber; : > "$STATE") 2>/dev/null; then
    echo "Existing pipeline recorded in $STATE. Inspect it before submitting a duplicate." >&2
    exit 1
fi
SMOKE=$(sbatch --parsable "${FLAGS[@]}" --time=01:00:00 --job-name=08-smoke experiment08.sbatch --smoke)
SMOKE=${SMOKE%%;*}
[[ "$SMOKE" =~ ^[0-9]+$ ]] || { echo 'Unexpected smoke job ID'; exit 1; }
echo "SMOKE=$SMOKE" >> "$STATE"
RECEIPT="provenance/experiment08/smoke-${SMOKE}/smoke-results.json"
ARRAY=$(sbatch --parsable "${FLAGS[@]}" --time=12:00:00 --array="0-14%$MAX_PARALLEL" \
  --dependency="afterok:$SMOKE" --kill-on-invalid-dep=yes --job-name=08-sweep experiment08.sbatch "$RECEIPT")
ARRAY=${ARRAY%%;*}
[[ "$ARRAY" =~ ^[0-9]+$ ]] || { echo 'Unexpected array job ID'; exit 1; }
echo "ARRAY=$ARRAY" >> "$STATE"
echo "GPU smoke: $SMOKE; 15-run array: $ARRAY; max simultaneous jobs: $MAX_PARALLEL"
echo "squeue --clusters=htc -j $SMOKE,$ARRAY"
