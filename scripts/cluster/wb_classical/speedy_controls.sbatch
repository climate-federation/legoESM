#!/usr/bin/env bash
# CPU-only controls; each heavy CAM6 compiler gets a fresh process.
#SBATCH --account=bb1596
#SBATCH --partition=compute,shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --job-name=wb6-cpu-controls
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/split_%j.out
set -uo pipefail
ulimit -c 0
WT=${1:?instrument checkout}
ROOT=${2:?artifact root}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
OUT="$ROOT/split_$SLURM_JOB_ID"
mkdir -p "$OUT"
cd "$WT"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export LEGOESM_JIT_CACHE_DIR="" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
export WB_TRIAL_TEST_JSON="$OUT/manufactured_budgets.json"
"$PY" -m pytest -q -s -o addopts='' \
  tests/ml/test_wb_speedy_trial.py tests/core/test_synthesis_unique_scatter.py \
  tests/atmosphere/hydrostatic/unit/test_speedy_wb_geometry.py \
  tests/evaluations/test_wb_era5_cases.py::test_surface_pressure_opt_in_is_not_sea_level_pressure \
  tests/bench/test_classical_profile_probes.py \
  -k 'coupled or eager_jit or ad_finite or unknown_dycore or synthesis_unique or native_wb or surface_pressure or kernel_counter or speedy_matched or cam6_control_compare'
printf '%s\n' "$?" > "$OUT/small_tests_exitcode.txt"
for MODE in ad fd parity budget; do
  "$PY" scripts/validate/wb_speedy_coupled_controls.py --mode "$MODE" --out "$OUT/$MODE.json"
  printf '%s\n' "$?" > "$OUT/${MODE}_exitcode.txt"
done
"$PY" scripts/validate/wb_speedy_coupled_controls.py --mode compare \
  --budget "$OUT/budget.json" --ad "$OUT/ad.json" --fd "$OUT/fd.json" \
  --out "$OUT/cam6_budgets.json"
printf '%s\n' "$?" > "$OUT/compare_exitcode.txt"
printf 'WB_SPEEDY_SPLIT_CONTROL_PROCESSES_TERMINAL\n'
# Native feasibility still fails; process completion never repaints it green.
for NAME in small_tests ad fd parity budget compare; do
  if [[ $(cat "$OUT/${NAME}_exitcode.txt") != 0 ]]; then exit 1; fi
done
