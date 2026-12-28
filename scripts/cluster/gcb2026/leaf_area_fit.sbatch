#!/bin/bash
#SBATCH --account=bb1596 --partition=gpu --nodes=1 --gres=gpu:1 --constraint=a100_80
#SBATCH --cpus-per-task=16 --mem=200G --time=12:00:00 --job-name=leaf_fit
# Leaf-area fit, continued from its last update. Queue as many links as needed:
#   OUT=<fit folder> PY=<python> sbatch scripts/cluster/gcb2026/leaf_area_fit.sbatch
#   sbatch --dependency=afterany:<id> ... ; a finished fit goes on to its free-running score.
set -euo pipefail
: "${OUT:?fit folder}" "${PY:?python}"
CONFIG=${CONFIG:-config/lmip/gcb2026_leaf_area_fit.yaml}
for p in core land atmosphere coupler tools ml ocean ice; do PYTHONPATH="$PWD/packages/$p:${PYTHONPATH:-}"; done
export PYTHONPATH="$PWD:$PWD/src:$PYTHONPATH" JAX_ENABLE_X64=1 JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/scratch/${USER:0:1}/$USER/jax_cache_leaf_fit}
STOP=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
"$PY" -u scripts/run/fit_land_carbon.py --config "$CONFIG" --out "$OUT" --stop-at $((STOP - 300))
if [ "$(wc -l < "$OUT/updates.jsonl")" -ge "$(grep -oP '^updates: \K\d+' "$CONFIG")" ] && [ ! -e "$OUT/scores.json" ]; then
  "$PY" -u scripts/run/fit_land_carbon.py --config "$CONFIG" --out "$OUT" --evaluate --stop-at $((STOP - 300))
fi
