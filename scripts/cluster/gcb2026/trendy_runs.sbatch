#!/bin/bash
#SBATCH --account=bb1596 --partition=gpu --nodes=1 --gres=gpu:1 --constraint=a100_80
#SBATCH --cpus-per-task=32 --mem=240G --time=10:00:00 --job-name=trendy_runs
# TRENDY runs, several on one card, each continued by YEARS model years from its last state
# (docs/land/gcb2026_trendy_runs.md):
#   ROOT=<runs> RUNS="S0 S2 S3 S4" YEARS=10 sbatch scripts/cluster/gcb2026/trendy_runs.sbatch
#   ROOT=... sbatch --dependency=afterok:<id> ...     the next years; a run that does not close or finish ends the chain
set -euo pipefail
: "${ROOT:?folder of the runs}" "${RUNS:?e.g. S0 S2 S3 S4}" "${YEARS:?model years per job}"
PY=${PY:-/work/bb1596/b381103/diffESM/venv_gcb2026/bin/python}
for p in core land atmosphere coupler tools ml ocean ice; do PYTHONPATH="$PWD/packages/$p:${PYTHONPATH:-}"; done
export PYTHONPATH="$PWD:$PWD/src:$PYTHONPATH" JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export JAX_COMPILATION_CACHE_DIR=${JAX_COMPILATION_CACHE_DIR:-/scratch/${USER:0:1}/$USER/jax_cache_trendy}
tool() { JAX_PLATFORMS=cpu "$PY" -W ignore scripts/run/trendy_runs.py "$@"; }

# The land step waits for the start of its many small kernels, not for the card, so several runs fit
# side by side. Without this service the card would serve one process at a time.
export CUDA_MPS_PIPE_DIRECTORY=/dev/shm/mps_$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/dev/shm/mps_log_$SLURM_JOB_ID
mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
nvidia-cuda-mps-control -d
trap 'echo quit | nvidia-cuda-mps-control; rm -rf "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"' EXIT

pids=()
for run in $RUNS; do
  config=$(tool next --root "$ROOT" --run "$run" --years "$YEARS")
  [ -n "$config" ] || { echo "$run is complete"; continue; }
  echo "$run: $config"
  JAX_PLATFORMS=cuda,cpu XLA_PYTHON_CLIENT_PREALLOCATE=false "$PY" -u scripts/run/run_lmip_biophys.py \
    --config "$config" --output-dir "$ROOT/$run" > "${config%.yaml}.$SLURM_JOB_ID.log" 2>&1 &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
for run in $RUNS; do tool check --root "$ROOT" --run "$run" --finished || failed=1; done
exit $failed
