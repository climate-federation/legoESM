#!/bin/bash
#SBATCH --account=bb1596 --partition=compute --nodes=4 --exclusive --time=08:00:00 --job-name=trendy_run
# One TRENDY run on processors, continued by YEARS model years from its last state (docs/land/gcb2026_trendy_runs.md):
#   ROOT=<runs> RUN=S3 YEARS=60 sbatch --nodes=4 scripts/cluster/gcb2026/trendy_run_cores.sbatch
#   ROOT=... sbatch --dependency=afterok:<id> ...     the next years; a run that does not close or finish ends the chain
set -euo pipefail
: "${ROOT:?folder of the runs}" "${RUN:?e.g. S3}" "${YEARS:?model years per job}"
PY=${PY:-/work/bb1596/b381103/diffESM/venv_gcb2026/bin/python}
for p in core land atmosphere coupler tools ml ocean ice; do PYTHONPATH="$PWD/packages/$p:${PYTHONPATH:-}"; done
export PY PYTHONPATH="$PWD:$PWD/src:$PYTHONPATH" JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
export LEGOESM_ALLOW_CPU_COMPILE_CACHE=1 LEGOESM_JIT_CACHE_DIR=${LEGOESM_JIT_CACHE_DIR:-/scratch/${USER:0:1}/$USER/jax_cache_trendy_cores}
tool() { "$PY" -W ignore scripts/run/trendy_runs.py "$@"; }

CONFIG=$(tool next --root "$ROOT" --run "$RUN" --years "$YEARS")
[ -n "$CONFIG" ] || { echo "$RUN is complete"; exit 0; }
echo "$RUN: $CONFIG"; export CONFIG ROOT RUN
# Whole solver loops as one function save 15 % (the last flag).
export XLA_FLAGS="--xla_force_host_platform_device_count=16 --xla_cpu_multi_thread_eigen=false --xla_backend_extra_options=xla_cpu_small_while_loop_byte_threshold=1000000000000000000"
# Eight cores share a cache: one process for each such group, 16 on a node, with a device for each of its 16 hardware
# threads (thread 128 + n belongs to core n; with the second threads a node does a third more).
srun --ntasks-per-node=16 --cpu-bind=none --kill-on-bad-exit=1 bash -c '
  first=$((8 * SLURM_LOCALID)); exec taskset -c $first-$((first + 7)),$((first + 128))-$((first + 135)) \
  "$PY" -u scripts/run/run_lmip_biophys.py --multicontroller --n-devices 16 --config "$CONFIG" --output-dir "$ROOT/$RUN"' \
  > "${CONFIG%.yaml}.$SLURM_JOB_ID.log" 2>&1
tool check --root "$ROOT" --run "$RUN" --finished
