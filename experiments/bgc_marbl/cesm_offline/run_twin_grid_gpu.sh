#!/bin/bash
#SBATCH --job-name=jaxgrid
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=06:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxgrid_%j.log
#
# Calibration at 1 degree with the map-based cost, from the spun-up v2 state:
#   1. twin experiment (recover hidden parameters), 2. exploratory fit of nutrients and oxygen to WOA.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_twin_grid_gpu.sh
set -uo pipefail
DAYS=${DAYS:-10}; MAXITER=${MAXITER:-40}; BATCH=${BATCH:-4096}; CHUNK=${CHUNK:-4}
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
R=$D/output/jaxglobal_cesm2_1deg_v2_restart.npz
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
nvidia-smi --query-gpu=name,memory.total --format=csv
OPT="--res 1 --dt 0.2 --bgc-substeps 2 --init $R --batch $BATCH --tracer-chunk $CHUNK --days $DAYS --positive patankar --cost grid --maxiter $MAXITER"
echo "=== twin calibration, map-based cost ==="
$PY -u $D/calibrate_jax.py $OPT --twin || echo "FAILED: twin"
echo "=== fit to WOA maps (exploratory) ==="
$PY -u $D/calibrate_jax.py $OPT || echo "FAILED: WOA fit"
