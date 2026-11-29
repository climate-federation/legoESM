#!/bin/bash
#SBATCH --job-name=jaxfull
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxfull_%j.log
#
# Free-running full-depth model: 60 levels to 5400 m, started from CESM2's own January 1995
# biogeochemical state, no interior restoring (sponge at 74S and 64N only), iron nudged to CESM2,
# repeated 1995-1999 climatological circulation. Each yearly line shows the drift.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_full_gpu.sh
# Resubmit the same command to continue from the restart (YEARS is the total wanted).
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1
export JAXOFF_FE_TAU=${FE_TAU:-30}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
$PY -u $D/run_global_jax.py --res 1 --dt 0.2 --bgc-substeps 2 --positive clip --tag ${TAG:-full} \
    --spinup ${YEARS:-100} --spinup-only --time-budget 7.4
