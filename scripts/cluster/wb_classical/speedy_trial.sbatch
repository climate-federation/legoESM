#!/usr/bin/env bash
# Whole-step VG only; no optimizer or training invocation.
# 2 A100-80 GPUs, expected 3 GPUh, capped 4 GPUh (2 x 2h).
# WT is an isolated committed runtime WITHOUT the separate transform fix.
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=2
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --mem=192G
#SBATCH --time=02:00:00
#SBATCH --job-name=wb6-speedy-pair
#SBATCH --output=/scratch/b/b381103/nrprof/profile6/pair_%j.out
set -euo pipefail
WT=${1:?isolated runtime checkout}
ROOT=${2:?artifact root}
SHA=${3:?committed runtime SHA}
INSTRUMENT=${4:?instrument checkout}
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
cd "$WT"
test "$(git rev-parse HEAD)" = "$SHA"
test -z "$(git status --porcelain --untracked-files=no)"
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT/src:$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false XLA_CLIENT_MEM_FRACTION=0.9
unset XLA_PYTHON_CLIENT_MEM_FRACTION
export LEGOESM_JIT_CACHE_DIR="" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
OUT="$ROOT/$SLURM_JOB_ID"
mkdir -p "$OUT"
# CPU conservation/AD/geometry controls precede accepting any GPU timing.
# This avoids a separate scarce CPU-queue dependency; allocated idle GPU time
# remains inside the stated four-GPU-hour cap.
if (
  cd "$INSTRUMENT"
  export PYTHONPATH="$(ls -d "$INSTRUMENT"/packages/*/ | tr '\n' ':')$INSTRUMENT/src:$INSTRUMENT"
  export JAX_PLATFORMS=cpu WB_TRIAL_TEST_JSON="$ROOT/budgets.json"
  "$PY" -m pytest -q -s -o addopts='' \
    tests/ml/test_wb_speedy_trial.py tests/core/test_synthesis_unique_scatter.py \
    tests/atmosphere/hydrostatic/unit/test_speedy_wb_geometry.py \
    tests/evaluations/test_wb_era5_cases.py::test_surface_pressure_opt_in_is_not_sea_level_pressure \
    tests/bench/test_classical_profile_probes.py \
    -k 'coupled_budgets or synthesis_unique or kernel_counter or full_history or ad_finite or unknown_dycore or native_wb or speedy_matched or surface_pressure'
  SMALL_STATUS=$?
  # The heavy native-feasibility control moved out of ordinary unit CI.
  # Keep it in this acceptance gate explicitly, in its own compiler process.
  "$PY" scripts/validate/wb_speedy_coupled_controls.py --mode budget \
    --out "$OUT/cam6_budget.json"
  BUDGET_STATUS=$?
  printf '%s\n' "$SMALL_STATUS" > "$OUT/small_tests_exitcode.txt"
  printf '%s\n' "$BUDGET_STATUS" > "$OUT/cam6_budget_exitcode.txt"
  [[ $SMALL_STATUS == 0 && $BUDGET_STATUS == 0 ]]
); then
  CONTROL_STATUS=0
else
  CONTROL_STATUS=$?
  printf 'WB_SPEEDY_PHYSICS_CONTROLS_FAILED %s; timing diagnostic only, acceptance HOLD\n' "$CONTROL_STATUS"
fi
printf '%s\n' "$CONTROL_STATUS" > "$OUT/controls_exitcode.txt"
for ARM in spectral_pe speedy; do
  export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_dump_to=$OUT/hlo_$ARM --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_loss_fn"
  if "$PY" -u scripts/bench/profile_wb_classical.py \
    --deck config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml \
    --model-sha "$SHA" --devices 2 --mode vg --stage 1 --adjoint-steps 6 \
    --repeats 5 --dycore "$ARM" --out "$OUT/$ARM.json"; then
    printf '0\n' > "$OUT/${ARM}_exitcode.txt"
  else
    CODE=$?
    printf '%s\n' "$CODE" > "$OUT/${ARM}_exitcode.txt"
    printf 'WB_SPEEDY_ARM_FAILED %s %s\n' "$ARM" "$CODE"
  fi
done
if [[ $CONTROL_STATUS == 0 && $(cat "$OUT/spectral_pe_exitcode.txt") == 0 && $(cat "$OUT/speedy_exitcode.txt") == 0 ]]; then
  printf 'WB_SPEEDY_MATCHED_PAIR_COMPLETE\n'
else
  printf 'WB_SPEEDY_MATCHED_PAIR_FAILED\n'
  exit 1
fi
