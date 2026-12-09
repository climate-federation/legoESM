#!/usr/bin/env bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80
#SBATCH --nodes=2
#SBATCH --ntasks=6
#SBATCH --ntasks-per-node=3
#SBATCH --gpus-per-task=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
#SBATCH --time=04:00:00
#SBATCH --job-name=duo_nh_6gpu
#SBATCH --output=/scratch/b/b381103/duo_era5_nh_3h/%x-%j.out
# Non-hydrostatic FV3-duo ERA5 3 h probe on six GPUs, one cube face each
# (same deck as fv3_duo_era5_nh_3h.sbatch).  First a C48 half-hour parity
# pair (one GPU vs six) whose budget series are differenced, then C${RES}.
# Usage: WT=<worktree> [RES=384] sbatch <this file>
set -uo pipefail
WT=${WT:?set WT to the worktree}
cd "$WT" || exit 1
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=${PY:-/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python}
OUT=/scratch/b/b381103/duo_era5_nh_3h/$SLURM_JOB_ID
mkdir -p "$OUT/one" "$OUT/six" "$OUT/run"
echo "nodes $SLURM_JOB_NODELIST sha $(git -c safe.directory='*' rev-parse HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"
probe() { # resolution, hours, budget-every, out dir, devices
  "$PY" scripts/bench/bench_fv3_duo_era5_nh_3h.py \
    --era5-zarr "${ERA5_ZARR:-/scratch/b/b381103/sfno_era5_pool/era5_2020-01-01T00.zarr}" \
    --date 2020-01-01T00 --resolution "$1" --eta fv3_l64_gfs --km 64 \
    --dt 150 --k-split 1 --n-split 8 --terrain-filter-iter 4 --hours "$2" \
    --budget-every "$3" --plot-dir "$4" --devices "$5"
}
export -f probe; export PY
echo "=== parity C48, one GPU"; srun --nodes=1 --ntasks=1 bash -c 'probe 48 0.5 1 "$0/one" 1' "$OUT"
echo "one_rc=$?"
echo "=== parity C48, six GPUs"; srun --ntasks=6 bash -c 'probe 48 0.5 1 "$0/six" 6' "$OUT"
echo "six_rc=$?"
"$PY" - "$OUT" <<'PYEOF'
import json, sys
a, b = (json.load(open(f"{sys.argv[1]}/{d}/series.json")) for d in ("one", "six"))
for k in a:
    if k != "t_s":
        print(f"[PARITY] {k}: max relative difference six vs one GPU over "
              f"{len(a[k])} samples {max(abs(y / x - 1.0) for x, y in zip(a[k], b[k])):.3e}")
PYEOF
echo "=== C${RES:-384}, six GPUs"; srun --ntasks=6 bash -c 'probe "$1" 3 12 "$0/run" 6' "$OUT" "${RES:-384}"
RC=$?
echo "run_rc=$RC"
exit $RC
