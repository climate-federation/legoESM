#!/bin/bash -l
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --gpus-per-node=4
#SBATCH --constraint=a100_80
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --nodes=8
#SBATCH --time=02:00:00
#SBATCH --output=ocean_mpas_spmd_ab_%j.log

# MPAS ocean SPMD GPU scaling A/B matrix (Claude + Codex Round 2 design).
#
# Pre-registration (one variable per comparison, interleaved on one allocation):
#   A   : standard / gpoly / 20 / sfc / ppermute  (production GPU baseline)
#   S   : single_reduce / gpoly / 20 / sfc / ppermute  (vs A: -20 allreduces, -1 gpoly halo)
#   J   : single_reduce / jacobi / 30 / sfc / ppermute (precond control for D)
#   D   : single_reduce_deep / jacobi / 30 / sfc / ppermute (vs J: deep-halo cadence)
#   D50 : single_reduce_deep / jacobi / 50 / sfc / ppermute (50-iter control for C)
#   C   : chebyshev_deep / jacobi / 50 / sfc / ppermute     (vs D50: zero in-loop allreduces)
#   M   : standard / gpoly / 20 / metis / ppermute          (vs A: partitioner)
#   R   : standard / gpoly / 20 / sfc / ragged              (vs A: ragged_all_to_all)
#   RM  : standard / gpoly / 20 / metis / ragged            (vs M & R: partitioner x ragged)
#
#   CONFIRM (arm beats control): paired A/B delta exceeds control repeat spread
#                                AND in-job finite + conservation-drift gate
#                                passes (plus separate untimed Helmholtz
#                                residual parity check before promoting any
#                                solver change to default).
#   REFUTE                     : delta within repeat spread or any gate fails.
#
# Usage examples:
#   sbatch --nodes=8  ocean_mpas_spmd_ab_matrix.sbatch                 # strong L8 @ 32 GPUs
#   MODE=weak CELLS_PER_DEVICE=20480 sbatch --nodes=32 ocean_mpas_spmd_ab_matrix.sbatch
#   ARMS="A S S A R R" sbatch --nodes=8 ocean_mpas_spmd_ab_matrix.sbatch

set -uo pipefail
SUBMIT_DIR="${SLURM_SUBMIT_DIR:-$(pwd)}"
export LEGOESM_REPO="${LEGOESM_REPO:-$SUBMIT_DIR}"
export LEGOESM_PYTHON="${LEGOESM_PYTHON:-/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python}"
export JAX_PLATFORMS=cuda,cpu
export JAX_USE_SHARDY_PARTITIONER="${JAX_USE_SHARDY_PARTITIONER:-1}"
export LEGOESM_XLA_OVERLAP=0
source "${SUBMIT_DIR}/scripts/cluster/scaling_levante/_env.sh"
cd "$REPO"

export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_shard_autotuning=false --xla_gpu_enable_latency_hiding_scheduler=false"
export LEGOESM_MESH_CACHE_DIR="${LEGOESM_MESH_CACHE_DIR:-/work/bd1083/b309178/diffESM/legoesm_mesh_cache}"
export SCRATCH="${SCRATCH:-/scratch/${USER:0:1}/$USER}"
OUTDIR="${OUTDIR:-$SCRATCH/legoesm_scaling/ocean_mpas_ab_${SLURM_JOB_ID:-local}}"
mkdir -p "$OUTDIR"

PPN=4
NN="${SLURM_JOB_NUM_NODES:-8}"
ND=$(( NN * PPN ))
MODE="${MODE:-strong}"
SUBDIVISION="${SUBDIVISION:-8}"
CELLS_PER_DEVICE="${CELLS_PER_DEVICE:-20480}"
NLEV="${NLEV:-40}"
DT="${DT:-600}"
X64="${JAX_ENABLE_X64:-0}"
ARMS="${ARMS:-A S R M J D D50 C RM A}"
LIMIT_S="${LIMIT_S:-1800}"
# Conservation drift gates (same calibration as bench_ocean_mpas_scaling.py).
if [[ "$X64" == "1" ]]; then
  DRIFT_VOL_MAX="${DRIFT_VOL_MAX:-1e-6}"
  DRIFT_TRACER_MAX="${DRIFT_TRACER_MAX:-1e-6}"
else
  DRIFT_VOL_MAX="${DRIFT_VOL_MAX:-1e-3}"
  DRIFT_TRACER_MAX="${DRIFT_TRACER_MAX:-1e-3}"
fi

# Ocean GPU control NCCL pin (8 channels; 32-ch stalled at 128 GPUs, job 27589437).
COMMON_ENV=(
  "JAX_ENABLE_X64=$X64"
  "NCCL_MIN_NCHANNELS=8"
  "NCCL_MAX_NCHANNELS=8"
  "NCCL_P2P_NET_CHUNKSIZE=131072"
  "LEGOESM_MPAS_SIZE_COLORING=1"
  "LEGOESM_MPAS_HALO_BALLAST=1"
  "LEGOESM_MPAS_HALO_NOCOMM=0"
  "LEGOESM_MPAS_HALO_NOSTAGE=0"
)

if [[ "$MODE" == "strong" ]]; then
  PROBLEM_ARGS=(--mode strong --subdivision "$SUBDIVISION")
elif [[ "$MODE" == "weak" ]]; then
  PROBLEM_ARGS=(--mode weak --cells-per-device "$CELLS_PER_DEVICE")
else
  echo "Invalid MODE=$MODE (expected strong|weak)" >&2
  exit 2
fi

echo "nodes=$NN nd=$ND mode=$MODE x64=$X64 arms=($ARMS) outdir=$OUTDIR sha=$(git rev-parse --short HEAD)"
rc=0
idx=0

run_arm() {
  local label="$1"
  local variant precond iters ragged=0 part=sfc
  case "$label" in
    A)   variant=standard;           precond=gpoly;  iters=20 ;;
    S)   variant=single_reduce;      precond=gpoly;  iters=20 ;;
    J)   variant=single_reduce;      precond=jacobi; iters=30 ;;
    D)   variant=single_reduce_deep; precond=jacobi; iters=30 ;;
    D50) variant=single_reduce_deep; precond=jacobi; iters=50 ;;
    C)   variant=chebyshev_deep;     precond=jacobi; iters=50 ;;
    R)   variant=standard;           precond=gpoly;  iters=20; ragged=1 ;;
    M)   variant=standard;           precond=gpoly;  iters=20; part=metis ;;
    RM)  variant=standard;           precond=gpoly;  iters=20; ragged=1; part=metis ;;
    *)   echo "Unknown arm label: $label" >&2; return 2 ;;
  esac

  idx=$(( idx + 1 ))
  local tag="${MODE}_d${ND}_x${X64}_${idx}_${label}"
  rm -f "$OUTDIR/${tag}.jsonl"
  echo "=== arm $tag $(date '+%F %T') variant=$variant precond=$precond iters=$iters part=$part ragged=$ragged"
  local t0=$SECONDS
  if ! env "${COMMON_ENV[@]}" "LEGOESM_MPAS_RAGGED_HALO=$ragged" \
        timeout --kill-after=30 "$LIMIT_S" \
        srun --export=ALL --nodes="$NN" --ntasks="$ND" --ntasks-per-node="$PPN" \
             --gpus-per-node=4 --gpu-bind=none --cpu-bind=cores \
             --cpus-per-task="$(( ${SLURM_CPUS_ON_NODE:-256} / PPN ))" \
             --kill-on-bad-exit=1 \
             "$PY" scripts/bench/bench_ocean_mpas_spmd_scaling.py \
             --multicontroller --n-devices "$ND" "${PROBLEM_ARGS[@]}" \
             --nlev "$NLEV" --dt "$DT" --lloyd 0 --partition-method "$part" \
             --halo-depth 2 --pcg-variant "$variant" --pcg-precond "$precond" \
             --pcg-poly-sweeps 4 --pcg-fixed-iters "$iters" --eta-clamp-iters 3 \
             --probe-steps 3 --block-steps 20 --blocks 3 \
             --out "$OUTDIR/${tag}.jsonl" < /dev/null; then
    echo "!!! FAILED $tag after $(( SECONDS - t0 ))s"; rc=1
    [[ -e "$OUTDIR/${tag}.jsonl" ]] && mv -f "$OUTDIR/${tag}.jsonl" "$OUTDIR/${tag}.failed.jsonl"
  else
    if ! "$PY" -c '
import json, sys
path, vmax, tmax = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
with open(path) as f:
    rec = json.loads(f.readlines()[-1])
ok = bool(rec.get("finite_ok"))
vd = float(rec["volume_drift_m"])
hd = float(rec["heat_rel_drift"])
sd = float(rec["salt_rel_drift"])
print("    gate: ms={} transport={} vol_drift={:.2e} heat_drift={:.2e} salt_drift={:.2e}".format(
    rec["steady_median_ms"], rec["halo_transport"], vd, hd, sd))
if not (ok and vd <= vmax and hd <= tmax and sd <= tmax):
    sys.exit(f"GATE FAILED: finite={ok} vol={vd:.2e} (max {vmax:.1e}) "
             f"heat={hd:.2e} salt={sd:.2e} (max {tmax:.1e})")
' "$OUTDIR/${tag}.jsonl" "$DRIFT_VOL_MAX" "$DRIFT_TRACER_MAX"; then
      echo "!!! GATE FAILED $tag after $(( SECONDS - t0 ))s"; rc=1
      mv -f "$OUTDIR/${tag}.jsonl" "$OUTDIR/${tag}.failed.jsonl"
    else
      echo "--- ok $tag in $(( SECONDS - t0 ))s"
    fi
  fi
}

for label in $ARMS; do
  run_arm "$label" || rc=1   # an unknown label fails the job too
done

echo "=== DONE rc=$rc $(date '+%F %T') ==="
exit "$rc"
