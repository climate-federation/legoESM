#!/bin/bash
#SBATCH --job-name=sbi_sims
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=05:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/bgc_grad/logs/%x_%A_%a.out
set -euo pipefail
export JAX_ENABLE_X64=1
export LEGOESM_HEATFLUX=colleague
export LEGOESM_KV=0.0
export LEGOESM_KPP='{"K_bg": 1e-6}'
export LEGOESM_WINDSTRESS=1
export LEGOESM_ITF_STRAIT_DEPTH=700
export XLA_FLAGS="--xla_disable_hlo_passes=constant_folding"
export MEMBER=$SLURM_ARRAY_TASK_ID
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
echo "=== $(date) === member $MEMBER  NSIM=${NSIM:-35}  NBLOCK=${NBLOCK:-120}"
$PY /work/bb1596/b384036/b384036/bgc_grad/marbl_calib.py
echo "=== $(date) done ==="
