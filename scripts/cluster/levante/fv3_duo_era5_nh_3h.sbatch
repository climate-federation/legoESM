#!/usr/bin/env bash
#SBATCH --account=bb1596_gpu
#SBATCH --partition=gpu
#SBATCH --constraint=a100_80
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=04:00:00
#SBATCH --job-name=duo_era5_nh_3h
#SBATCH --output=/scratch/b/b381103/duo_era5_nh_3h/%x-%j.out
# Dynamics-only (no physics) 3 h advance of the FV3 duo cube, NON-hydrostatic,
# from one ERA5 state: wall s per simulated 3 h, fp64 dry/vapour mass and AAM
# budgets, maps.  Detail choices by vote (author/GLM/codex, see the commit):
# FV3 GFS L64 table (the L40 table cannot hold Tibet: its second-lowest layer
# is 57 Pa thick at 505 hPa), dt 150 s, k_split 1 / n_split 8, production damping deck (FV3DuoConfig
# defaults), 1 GPU, 37-level Levante pool ERA5 snapshot 2020-01-01T00 (C192 unless RES is set), ERA5 terrain + 4
# filter passes.  Usage: WT=<worktree> sbatch <this file>
set -uo pipefail
WT=${WT:?set WT to the worktree}
cd "$WT" || exit 1
export PYTHONPATH="$WT/src:$(ls -d "$WT"/packages/*/ | tr '\n' ':')$WT"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
PY=${PY:-/work/bd1083/b309178/diffESM/legoesm_pg/legoESM/.venv/bin/python}
OUT=/scratch/b/b381103/duo_era5_nh_3h/$SLURM_JOB_ID
mkdir -p "$OUT"
echo "host $(hostname) sha $(git -c safe.directory='*' rev-parse HEAD) dirty $(git -c safe.directory='*' status --porcelain | wc -l)"
nvidia-smi -L
"$PY" -c "import legoesm.atmosphere, legoesm.training, legoesm.core; print('paths', legoesm.atmosphere.__path__, legoesm.training.__path__, legoesm.core.__path__)"
"$PY" scripts/bench/bench_fv3_duo_era5_nh_3h.py \
  --era5-zarr "${ERA5_ZARR:-/scratch/b/b381103/sfno_era5_pool/era5_2020-01-01T00.zarr}" \
  --date 2020-01-01T00 --resolution "${RES:-192}" --eta fv3_l64_gfs --km 64 \
  --dt "${DT:-150}" --k-split "${KSPLIT:-1}" --n-split "${NSPLIT:-8}" --terrain-filter-iter 4 --hours "${HOURS:-3}" \
  ${CONSV_FLAGS:?e.g. --consv-te 1 --consv-te-adiabatic --consv-te-include-lid} \
  ${DAMPING:+--damping "$DAMPING"} ${HYDRO:+--hydrostatic} ${DCON:+--d-con "$DCON"} ${DCLOSE:+--d-con-nh-closure "$DCLOSE"} ${WLIM:+--w-limiter-diag} ${STAGES:+--pre-remap-diag} ${HORD:+--hord-dyn "$HORD"} ${EVERY:+--budget-every "$EVERY"} --plot-dir "$OUT" &
PID=$!
# this process's own GPU memory only (another job's GPU must not count)
while kill -0 $PID 2>/dev/null; do
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits \
    | awk -F', ' -v p=$PID '$1 == p {print $2}' >> "$OUT/gpu_mem_mib.txt"
  sleep 5
done
wait $PID
RC=$?
echo "[MEMORY] nvidia-smi peak used by pid $PID: $(sort -n "$OUT/gpu_mem_mib.txt" | tail -1) MiB (5 s samples)"
echo "RC=$RC"
exit $RC
