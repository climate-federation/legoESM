#!/bin/bash
#SBATCH --job-name=jaxcal
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxcal_%j.log
#
# Calibration from the spun-up baseline (default: v5):
#   1. twin experiment (10-day windows, 2 seasons)  2. fit to chlorophyll and WOA maps (30-day windows, 4 seasons)
# both with a prior and a Laplace posterior.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_calibration_gpu.sh
set -uo pipefail
export JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1
export JAXOFF_FE_TAU=${FE_TAU:-30}
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MARBL_CHL_FILE=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
BASE=${BASE:-v5}
R=$D/output/jaxglobal_cesm2_1deg_${BASE}_restart.npz
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
nvidia-smi --query-gpu=name,memory.total --format=csv
echo "=== twin experiment ==="
$PY -u $D/calibrate_real.py --init $R --twin --days 10 --seasons 2 --maxiter ${TWIN_MAXITER:-15} --name twin_$BASE || echo "FAILED: twin"
echo "=== fit to observations ==="
$PY -u $D/calibrate_real.py --init $R --days ${DAYS:-30} --seasons ${SEASONS:-4} --maxiter ${MAXITER:-12} --name obs_$BASE || echo "FAILED: fit"
