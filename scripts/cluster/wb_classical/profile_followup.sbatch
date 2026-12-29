#!/usr/bin/env bash
# Profiling only. Cost is stated in preregistration/status before submission.
# Usage: sbatch ... profile_followup.sbatch scenes|gradients|trace|fwd|sensitivity|fp64|ablation WT OUT
#SBATCH --account=bb1596
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --constraint=a100_80
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=02:00:00
#SBATCH --output=/scratch/b/b381103/nrprof/profile5/gpu_%j.out
set -euo pipefail
ACTION=${1:?scenes, gradients, trace, fwd, sensitivity, fp64, ablation}
WT=${2:?instrument worktree}
OUT=${3:?output root}/$SLURM_JOB_ID
EXTRA=("${@:4}")
SNAP=/work/bd1083/b309178/diffESM/legoesm_pg/wbsurface_frozen/cls_7e641f9efd
PY=/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python
NSYS=/sw/spack-levante/cuda-13.2.1-7d6sgk/bin/nsys
mkdir -p "$OUT"
cd "$SNAP"
export PYTHONPATH="$(ls -d "$SNAP"/packages/*/ | tr '\n' ':')$SNAP/src:$WT:$SNAP"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
export LEGOESM_JIT_CACHE_DIR="" JAX_ENABLE_COMPILATION_CACHE=false PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=1
export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_dump_to=$OUT/hlo --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_loss_fn"
BASE=("$PY" -u "$WT/scripts/bench/profile_wb_classical.py" --model-sha
  7e641f9efd3c853f68369f9ff1f91e1b7ad6f9d8 --deck
  config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml --devices 1 --repeats 1)
sha256sum "$WT/scripts/bench/profile_wb_classical.py" config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml > "$OUT/inputs.sha256"
set_dump() {
  export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_dump_to=$OUT/hlo_$1 --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_loss_fn"
}
nsys_checked() {
  local arm=$1
  shift
  "$NSYS" profile "$@" 2>&1 | tee "$OUT/${arm}_collector.log"
  "$PY" - "$OUT/${arm}_collector.log" "$OUT/${arm}_trace.nsys-rep" <<'PY'
import hashlib,re,sys
from pathlib import Path
def rejected(text):
    return bool(re.search(
        r'targetprofilingfailed|arrow.{0,200}(?:capacity|overflow)|'
        r'(?:cuda|gpu|trace)(?:\s+trace)?\s+events.{0,80}(?:lost|drop)',
        text,re.I|re.S))
# A successful process exit does not override a collector's own failure.
if (rejected('Generated: accepted_trace.nsys-rep')
    or not rejected('TargetProfilingFailed: Arrow capacity overflow')
    or not rejected('WARNING: CUDA events were dropped')):
    raise AssertionError('collector planted controls failed')
log,report=map(Path,sys.argv[1:])
if rejected(log.read_text()) or not report.is_file() or report.stat().st_size==0:
    raise RuntimeError('collector gate rejected trace; no runtime verdict')
print('PROFILE_COLLECTOR_GATE_COMPLETE',hashlib.sha256(log.read_bytes()).hexdigest(),flush=True)
PY
  # The collector and application have independent completion conditions.
  test -s "$OUT/${arm}_rank0.json"
}
case "$ACTION" in
  gradients)
    # GPU0 also hosts eager setup buffers; 75% pool failed while physical
    # capacity remained. Explicit resource-only diagnostic setting, stamped.
    unset XLA_PYTHON_CLIENT_MEM_FRACTION
    export XLA_CLIENT_MEM_FRACTION=0.9
    "${BASE[@]}" --mode vg --devices 2 --scene-days 0 90 181 "${EXTRA[@]}" --out "$OUT/vg.json"
    ;;
  trace)
    case "${PROFILE_TRACE_ARM:-both}" in
      both) ARMS=(fwd vg) ;;
      fwd|vg) ARMS=("$PROFILE_TRACE_ARM") ;;
      *) printf 'invalid PROFILE_TRACE_ARM\n' >&2; exit 2 ;;
    esac
    for arm in "${ARMS[@]}"; do
      set_dump "$arm"
      nsys_checked "$arm" --trace=cuda --sample=none --cpuctxsw=none \
        --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
        --output="$OUT/${arm}_trace" "${BASE[@]}" --mode "$arm" \
        --adjoint-steps 2 --diagnostic-steps 2 --capture-cuda "${EXTRA[@]}" --out "$OUT/$arm.json"
    done
    ;;
  scenes)
    nsys_checked vg --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
      --output="$OUT/vg_trace" "${BASE[@]}" --mode vg --scene-days 0 90 181 \
      --capture-cuda --out "$OUT/vg.json"
    ;;
  fwd)
    nsys_checked fwd --trace=cuda,nvtx --sample=none --cpuctxsw=none \
      --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
      --output="$OUT/fwd_trace" "${BASE[@]}" --mode fwd --capture-cuda \
      --out "$OUT/fwd.json"
    ;;
  sensitivity)
    "${BASE[@]}" --mode fwd --fwd-ulp --out "$OUT/fwd.json"
    ;;
  fp64)
    set_dump fp64_fwd
    "${BASE[@]}" --mode fwd --fp64 --out "$OUT/fp64_fwd.json"
    set_dump fp64_vg
    "${BASE[@]}" --mode vg --fp64 --out "$OUT/fp64_vg.json"
    ;;
  ablation)
    "${BASE[@]}" --mode vg --compile-only --convection-off --out "$OUT/off.json"
    ;;
  *) exit 2 ;;
esac
printf 'PROFILE_FOLLOWUP_COMPLETE %s\n' "$ACTION"
