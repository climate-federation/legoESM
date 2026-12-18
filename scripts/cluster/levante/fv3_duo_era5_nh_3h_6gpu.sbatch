#!/usr/bin/env bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80
#SBATCH --nodes=2
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=3
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --job-name=duo_nh_6gpu
#SBATCH --output=/scratch/b/b381103/duo_era5_nh_3h/%x-%j.out
# Non-hydrostatic FV3-duo ERA5 3 h probe on six GPUs, one cube face each
# (same deck as fv3_duo_era5_nh_3h.sbatch).  First a parity pair (one GPU
# vs six; budget series and final state differenced, the job stops if a field
# differs by more than PARITY_TOL of its maximum), then C${RES}.
# Every task sees its node's three GPUs; jax.distributed picks the one whose
# index is the task's SLURM_LOCALID (so no --gpus-per-task binding).
# Usage: WT=<worktree> [RES=384] [HOURS=3] [PARITY=0 to skip the pair] sbatch <this file>
set -uo pipefail
WT=${WT:?set WT to the worktree}
cd "$WT" || exit 1
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# XLA's autotuner deadlocks when several ranks compile (job 29590856 sat 3.5 h
# in Autotuner::Autotune waiting on the coordination service; same as
# scripts/cluster/fv3_native/gpu_deck_ladder.sbatch).  Both parity arms get
# the flag, so the pair still differs in the device count only.
export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_autotune_level=0"
PY=${PY:-/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python}
OUT=/scratch/b/b381103/duo_era5_nh_3h/$SLURM_JOB_ID
mkdir -p "$OUT/one" "$OUT/six" "$OUT/run"
echo "nodes $SLURM_JOB_NODELIST sha $(git -c safe.directory='*' rev-parse HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"
probe() { # resolution, hours, budget-every, out dir, devices
  "$PY" scripts/bench/bench_fv3_duo_era5_nh_3h.py \
    --era5-zarr "${ERA5_ZARR:-/scratch/b/b381103/sfno_era5_pool/era5_2020-01-01T00.zarr}" \
    --date 2020-01-01T00 --resolution "$1" --eta fv3_l64_gfs --km 64 \
    --dt 150 --k-split 1 --n-split 8 --terrain-filter-iter 4 --hours "$2" \
    ${CONSV_FLAGS:?e.g. --consv-te 1 --consv-te-adiabatic --consv-te-include-lid} \
    --budget-every "$3" --plot-dir "$4" --devices "$5" ${6:+--dump-state "$6"} ${WLIM:+--w-limiter-diag} ${DCON:+--d-con "$DCON"} ${DCLOSE:+--d-con-nh-closure "$DCLOSE"}
}
export -f probe; export PY; export CONSV_FLAGS="${CONSV_FLAGS:?e.g. --consv-te 1 --consv-te-adiabatic --consv-te-include-lid}"
# --mem makes Slurm raise SLURM_CPUS_PER_TASK above the requested 16, which
# srun then refuses as a conflict; state the request once, on each srun.
unset SLURM_CPUS_PER_TASK SLURM_TRES_PER_TASK
SR="srun --cpus-per-task=16 --kill-on-bad-exit=1 --time=${STEP_MINUTES:-100}"
if [ "${PARITY:-1}" = 1 ]; then
PR=${PARITY_RES:-96}; PH=${PARITY_HOURS:-3}
echo "=== parity C$PR $PH h, one GPU"
$SR --nodes=1 --ntasks=1 --gres=gpu:1 bash -c 'probe "$1" "$2" 1 "$0/one" 1 "$0/one/state.npz"' "$OUT" $PR $PH || { echo "parity one-GPU run failed"; exit 3; }
echo "=== parity C$PR $PH h, six GPUs"
$SR --ntasks=6 bash -c 'probe "$1" "$2" 1 "$0/six" 6 "$0/six/state.npz"' "$OUT" $PR $PH || { echo "parity six-GPU run failed"; exit 3; }
"$PY" - "$OUT" "${PARITY_TOL:-1e-6}" <<'PYEOF' || { echo "parity check failed"; exit 4; }
import json, sys
import numpy as np
out, tol = sys.argv[1], float(sys.argv[2])
a, b = (json.load(open(f"{out}/{d}/series.json")) for d in ("one", "six"))
assert a.keys() == b.keys() and a["t_s"] == b["t_s"], "series differ in keys or times"
for s in (a, b):
    assert all(len(v) == len(s["t_s"]) and np.isfinite(v).all() for v in s.values()), "short or non-finite series"
worst = 0.0
for k in a:
    if k != "t_s":
        d = max(abs(y - x) / abs(x) if x else (0.0 if y == 0 else float("inf"))
                for x, y in zip(a[k], b[k]))
        worst = max(worst, d)
        print(f"[PARITY] budget {k}: max relative difference six vs one GPU, {len(a[k])} samples: {d:.3e}")
for k, x in np.load(f"{out}/one/state.npz.t0.npz").items():   # report only
    y = np.load(f"{out}/six/state.npz.t0.npz")[k]
    print(f"[PARITY] start state {k}: max|six - one| / max|one| = "
          f"{float(np.abs(y - x).max()) / max(float(np.abs(x).max()), 1e-300):.3e}")
sa, sb = (np.load(f"{out}/{d}/state.npz") for d in ("one", "six"))
assert set(sa.files) == set(sb.files)
for k in sa.files:
    x, y = sa[k], sb[k]
    assert x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all(), k
    ref = float(np.abs(x).max())
    d = float(np.abs(y - x).max()) / ref if ref > 0 else (0.0 if not np.abs(y).max() else float("inf"))
    worst = max(worst, d)
    print(f"[PARITY] state {k}: max|six - one| / max|one| = {d:.3e}")
sys.exit(0 if worst <= tol else f"[PARITY] FAILED: {worst:.3e} > {tol:g}")
PYEOF
fi
echo "=== C${RES:-384} ${HOURS:-3} h, six GPUs"; $SR --ntasks=6 bash -c 'probe "$1" "$2" "$3" "$0/run" 6 ${DUMP:+"$0/run/state.npz"}' "$OUT" "${RES:-384}" "${HOURS:-3}" "${EVERY:-12}"
RC=$?
echo "run_rc=$RC"
exit $RC
