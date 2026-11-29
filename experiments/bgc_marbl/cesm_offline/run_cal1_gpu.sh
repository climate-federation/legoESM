#!/bin/bash
#SBATCH --job-name=jaxcal1
#SBATCH --partition=gpu
#SBATCH --account=bb1596_gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120G
#SBATCH --time=08:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/jax_marbl/jax_offline/logs/jaxcal1_%j.log
#
# Gradient checks and twin calibration at 1 degree, from the spun-up v2 state.
#   sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_cal1_gpu.sh
#   BATCH=2048 CHUNK=2 sbatch /work/bb1596/b384036/b384036/jax_marbl/jax_offline/run_cal1_gpu.sh   # if memory runs out
set -uo pipefail
BATCH=${BATCH:-4096}; CHUNK=${CHUNK:-4}
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
D=/work/bb1596/b384036/b384036/jax_marbl/jax_offline
R=$D/output/jaxglobal_cesm2_1deg_v2_restart.npz
export XLA_PYTHON_CLIENT_PREALLOCATE=false
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
nvidia-smi --query-gpu=name,memory.total --format=csv
OPT="--res 1 --dt 0.2 --bgc-substeps 2 --init $R --batch $BATCH --tracer-chunk $CHUNK"
check () { echo "=== gradient check: $1, $2 days ==="; $PY -u $D/check_gradient.py $OPT --days $2 --positive $1 || echo "FAILED: $1 $2"; }
for W in 2 5 10; do check patankar $W; done
echo "=== twin calibration ==="
$PY -u $D/calibrate_jax.py $OPT --days 10 --twin --positive patankar --maxiter 20 || echo "FAILED: twin"
for W in 2 5 10; do check clip $W; done
check patankar 30
