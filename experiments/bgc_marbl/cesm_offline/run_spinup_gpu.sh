#!/bin/bash
#SBATCH --job-name=jaxoff
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxoff_%j.log
#
# Spin-up + transient run of the JAX offline model on CESM2 circulation.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_spinup_gpu.sh            # 1 deg (default)
#   RES=4 DT=0.4 NBGC=4 SPINUP=6 sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_spinup_gpu.sh
# Resubmitting continues from /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/jaxglobal_cesm2_<res>deg_restart.npz
set -euo pipefail
RES=${RES:-1}; DT=${DT:-0.2}; NBGC=${NBGC:-2}; SPINUP=${SPINUP:-10}; Y0=${Y0:-1995}; Y1=${Y1:-2014}
export MARBL_FORCING_SRC=cesm2
export NUMPY_MODEL_DIR=/work/bb1596/b384036/b384036/CESM_1dcolumn
export LEGOESM_ROOT=/work/bb1596/b384036/diffESM/legoesm_main_nov10
export JAX_OFFLINE_OUT=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p /work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs "$JAX_OFFLINE_OUT"
cd /work/bb1596/b384036/b384036/CESM_1dcolumn        # the NumPy model resolves its forcing cache relative to itself
/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python -u \
    /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_global_jax.py \
    --res "$RES" --dt "$DT" --bgc-substeps "$NBGC" --spinup "$SPINUP" --y0 "$Y0" --y1 "$Y1" \
    --time-budget 7.5 ${PARAMS:+--params "$PARAMS"} ${INIT:+--init "$INIT"}
