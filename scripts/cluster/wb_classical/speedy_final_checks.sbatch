#!/usr/bin/env bash
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:20:00
#SBATCH --job-name=wb6-final-checks
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/final_checks_%j.out
set -euo pipefail
WT=${1:?checkout}
ROOT=${2:?artifacts}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_COMPILATION_CACHE=false LEGOESM_JIT_CACHE_DIR=""
mkdir -p "$ROOT/final_checks_$SLURM_JOB_ID"
git rev-parse HEAD > "$ROOT/final_checks_$SLURM_JOB_ID/instrument_sha.txt"
"$PY" -m pytest -q -o addopts='' \
 tests/ml/test_scale_build_spectral_core.py::test_speedy_opt_in_factory_keeps_history_between_leads \
 tests/evaluations/test_wb_era5_cases.py::test_headline_mapping \
 tests/evaluations/test_wb_era5_cases.py::test_surface_pressure_opt_in_is_not_sea_level_pressure
