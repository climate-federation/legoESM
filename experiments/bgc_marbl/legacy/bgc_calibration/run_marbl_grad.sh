#!/bin/bash
#SBATCH --job-name=marbl_grad
#SBATCH --account=bb1596
#SBATCH --partition=shared
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96000
#SBATCH --time=02:00:00
#SBATCH --output=/work/bb1596/b384036/b384036/bgc_grad/logs/%x_%j.out
set -euo pipefail
export OMP_NUM_THREADS=1
export JAX_PLATFORMS=cpu
PY=/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python
cd /work/bb1596/b384036/b384036/bgc_grad
echo "=== $(date) ==="
$PY -c "import legoesm.ocean.biogeochemistry.marbl.driver3d as d; print('marbl from:', d.__file__)"
$PY "$@"
echo "=== $(date) done ==="
