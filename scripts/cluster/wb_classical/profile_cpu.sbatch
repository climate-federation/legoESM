#!/usr/bin/env bash
# Reuses profile2 CPU checks, shape preflight and dry dycore comparison.
# Usage: sbatch profile_cpu.sbatch deck|checks|shape|dycore ABSOLUTE_INSTRUMENT_ROOT ABSOLUTE_OUTPUT_ROOT
#SBATCH --account=bb1596
#SBATCH --partition=compute
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=00:30:00
#SBATCH --output=/scratch/b/b381103/nrprof/profile4/cpu_%j.out
set -euo pipefail
MODE=${1:?deck, checks, shape or dycore}
WT=${2:?absolute instrument root}
OUT=${3:?absolute output root}/$SLURM_JOB_ID
SNAP=/work/bd1083/b309178/diffESM/legoesm_pg/wbsurface_frozen/cls_7e641f9efd
SHA=7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
mkdir -p "$OUT"
export PYTHONPATH="$(ls -d "$SNAP"/packages/*/ | tr '\n' ':')$SNAP/src:$WT:$SNAP"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
export LEGOESM_JIT_CACHE_DIR="" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
cd "$WT"
case "$MODE" in
  deck)
    # Owner-held pre-existing v9 omission; retain the sampling-diff check.
    "$PY" -m pytest -q -p no:cacheprovider -o addopts='' \
      --deselect=tests/unit/test_morrison_warm_rain_unset.py::test_every_morrison_deck_names_its_warm_rain_law \
      tests/unit/test_morrison_warm_rain_unset.py::test_every_morrison_deck_names_its_warm_rain_law \
      tests/bench/test_classical_profile_probes.py::test_thin_deck_only_changes_sampling_epoch_budget_and_validation_enable
    ;;
  checks)
    # Exact owner-authorized exception, not a module-wide exclusion.
    "$PY" -m pytest -q -p no:cacheprovider -o addopts='' \
      --deselect=tests/unit/test_morrison_warm_rain_unset.py::test_every_morrison_deck_names_its_warm_rain_law \
      tests/unit/test_morrison_warm_rain_unset.py \
      tests/bench/test_classical_profile_probes.py \
      tests/ml/test_wb_state_cache.py \
      tests/atmosphere/hydrostatic/unit/test_speedy_pe.py::test_jit_and_grad_through_integration \
      tests/atmosphere/hydrostatic/unit/test_speedy_pe.py::test_scan_from_state_carry_and_tracer_gradient
    ;;
  shape|shape64|shapeoff|shapestart)
    cd "$SNAP"
    EXTRA=()
    if [[ "$MODE" == shape64 ]]; then EXTRA=(--fp64); fi
    if [[ "$MODE" == shapeoff ]]; then EXTRA=(--compile-only --convection-off); fi
    if [[ "$MODE" == shapestart ]]; then EXTRA=(--adjoint-steps 2 --diagnostic-steps 2); fi
    "$PY" -u "$WT/scripts/bench/profile_wb_classical.py" --model-sha "$SHA" \
      --deck config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml \
      --devices 1 --mode vg --shape-only "${EXTRA[@]}" --out "$OUT/shape.json"
    ;;
  dycore)
    cd "$SNAP"
    "$PY" -u "$WT/scripts/bench/bench_speedy_vs_spectral.py" --model-sha "$SHA" \
      --out "$OUT/dycore.json"
    ;;
  *) exit 2 ;;
esac
printf 'PROFILE_CPU_COMPLETE %s\n' "$MODE"
