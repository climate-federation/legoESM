#!/bin/bash
#SBATCH --job-name=marbl_calib
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/bgc_grad/logs/%x_%j.out
set -euo pipefail
export JAX_ENABLE_X64=1
export JAX_PLATFORMS=cpu
export LEGOESM_HEATFLUX=colleague
export LEGOESM_KV=0.0
export LEGOESM_KPP='{"K_bg": 1e-6}'
export LEGOESM_WINDSTRESS=1
export LEGOESM_ITF_STRAIT_DEPTH=700
export XLA_FLAGS="--xla_disable_hlo_passes=constant_folding"
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
echo "=== $(date) === NBLOCK=${NBLOCK:-6} MAXITER=${MAXITER:-3} WNPP=${WNPP:-0}"
$PY /work/bb1596/b384036/b384036/bgc_grad/marbl_calib.py
echo "=== $(date) done ==="
