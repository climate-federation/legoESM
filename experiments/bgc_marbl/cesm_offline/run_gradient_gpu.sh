#!/bin/bash
#SBATCH --job-name=jaxgrad
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=04:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxgrad_%j.log
#
# Gradient check over windows of increasing length, from the spun-up restart.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_gradient_gpu.sh
#   RES=4 DT=0.4 NBGC=4 WINDOWS="2 5 10 30" sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_gradient_gpu.sh
set -euo pipefail
RES=${RES:-1}; DT=${DT:-0.2}; NBGC=${NBGC:-2}; WINDOWS=${WINDOWS:-"2 5 10"}
export MARBL_FORCING_SRC=cesm2
export NUMPY_MODEL_DIR=/work/bb1596/b384036/b384036/CESM_1dcolumn
export LEGOESM_ROOT=/work/bb1596/b384036/diffESM/legoesm_main_nov10
export JAX_OFFLINE_OUT=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output
export XLA_PYTHON_CLIENT_PREALLOCATE=false
mkdir -p /work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs "$JAX_OFFLINE_OUT"
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
for D in $WINDOWS; do
    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python -u \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/check_gradient.py \
        --res "$RES" --dt "$DT" --bgc-substeps "$NBGC" --days "$D"
done
