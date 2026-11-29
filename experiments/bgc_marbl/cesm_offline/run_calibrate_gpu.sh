#!/bin/bash
#SBATCH --job-name=jaxcal
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxcal_%j.log
#
# Gradient-based calibration from the spun-up restart.
#   TWIN=1 DAYS=10 sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_calibrate_gpu.sh   # twin experiment first
#   DAYS=10 sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_calibrate_gpu.sh          # fit to observations
# Choose DAYS no longer than the longest window that passed run_gradient_gpu.sh.
set -euo pipefail
RES=${RES:-1}; DT=${DT:-0.2}; NBGC=${NBGC:-2}; DAYS=${DAYS:-10}; MAXITER=${MAXITER:-40}
export MARBL_FORCING_SRC=cesm2
export NUMPY_MODEL_DIR=/work/bb1596/b384036/b384036/CESM_1dcolumn
export LEGOESM_ROOT=/work/bb1596/b384036/diffESM/legoesm_main_nov10
export JAX_OFFLINE_OUT=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p /work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs "$JAX_OFFLINE_OUT"
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python -u \
    /work/bb1596/b384036/b384036/jax_marbl/jax_offline/calibrate_jax.py \
    --res "$RES" --dt "$DT" --bgc-substeps "$NBGC" --days "$DAYS" --maxiter "$MAXITER" ${TWIN:+--twin}
