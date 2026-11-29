#!/bin/bash
#SBATCH --job-name=jaxv3
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=06:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxv3_%j.log
#
# Baseline "v3": 1 degree, CESM2 circulation, and now CESM2's own iron and light:
#   dissolved iron nudged to CESM2 dfe (30 days), iron deposition from fsfe, shortwave from rsntds.
# 10-year spin-up from observations, then 1995-2014, then the comparison with WOA for 2014.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_v3_gpu.sh
set -uo pipefail
export JAXOFF_CESM2=1
export JAXOFF_FE_TAU=${FE_TAU:-30}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
TAG=${TAG:-v3}
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/run_global_jax.py --res 1 --dt 0.2 --bgc-substeps 2 --positive clip --tag $TAG --spinup 10 --y0 1995 --y1 2014 --time-budget 5.5
echo "=== evaluation of 2014 ==="
TAG=${TAG}_ $PY -u $D/evaluate_jax.py --res 1 --year 2014
