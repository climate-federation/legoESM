#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --job-name=wb6-forecast-checks
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/forecast_checks_%j.out
set -euo pipefail
WT=${1:?instrument checkout}
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR=""
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -m pytest -q -o addopts='' tests/bench/test_wb_speedy_forecasts.py
