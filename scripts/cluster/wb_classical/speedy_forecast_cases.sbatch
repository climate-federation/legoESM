#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --job-name=wb6-forecast-cases
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/cases_%j.out
set -euo pipefail
MODEL=${1:?frozen runtime}
INSTRUMENT=${2:?instrument checkout}
ROOT=${3:?artifacts}
cd "$INSTRUMENT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR="" PYTHONUNBUFFERED=1
export PYTHONPATH="$(ls -d "$INSTRUMENT"/packages/*/ | tr '\n' ':')$INSTRUMENT/src:$INSTRUMENT"
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python -m pytest -q -o addopts='' tests/bench/test_wb_speedy_forecasts.py
cd "$MODEL"
export PYTHONPATH="$(ls -d "$MODEL"/packages/*/ | tr '\n' ':')$MODEL/src:$INSTRUMENT:$MODEL"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR="" PYTHONUNBUFFERED=1
PROBE="$ROOT/forecast_probe_$SLURM_JOB_ID.py"
cp "$INSTRUMENT/scripts/bench/wb_speedy_forecasts.py" "$PROBE"
/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python "$PROBE" --mode prepare \
 --sigma-record "$ROOT/29855169/spectral_pe_setup_rank0.json" --out "$ROOT/forecast_cases_$SLURM_JOB_ID"
