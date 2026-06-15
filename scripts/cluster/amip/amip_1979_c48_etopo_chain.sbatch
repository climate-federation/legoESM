#!/usr/bin/env bash
#SBATCH --job-name=amip_1979_c48_etopo
#SBATCH --account=bd1179
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00

# 1979 AMIP C48 ETOPO — self-chaining job.
#
# Usage (first link):
#   sbatch --export=OUTDIR=/scratch/b/b309178/amip_1979_etopo \
#          scripts/cluster/amip/amip_1979_c48_etopo_chain.sbatch
#
# Or use the convenience wrapper:
#   scripts/cluster/amip/submit_amip_1979_etopo_chain.sh [OUTDIR]
#
# On success, this script re-submits itself until TARGET_DAYS is reached.
# Each link covers ~140 simulation days (JIT ~24 min + 140 d × 4.5 min/d ≈ 11 h).
# Total wall time for 365 d: ~27.5 h across 3 links (≤ 12 h each).
#
# Mechanism:
#   --max-wallclock-seconds 41400 (11.5 h) → driver checkpoints and exits
#   cleanly at 11.5 h so SLURM can kill cleanly at 12 h. The next link reads
#   the latest checkpoint_day_NNNN.npz and resumes via range(start_step, total).
#   All links use --days 365 (TOTAL, not remaining — cubed-sphere convention).
#
# SLURM_NTASKS is intentionally NOT set (no --ntasks) so distributed=False
# and the 3-GPU face-parallel SPMD path is used.

set -uo pipefail

: "${OUTDIR:=/scratch/b/b309178/amip_1979_etopo}"
: "${TARGET_DAYS:=365}"

REPO=/scratch/b/b309178/legoesm_amip_topo
PY=/work/bd1083/b309178/mambaforge/envs/diffesm/bin/python
FORCING=/work/bd1083/b309178/diffESM/legoesm_ap/forcing_amip
ERA5_IC=/scratch/b/b309178/era5_ic_1979-01-01.zarr
ETOPO=/work/bd1083/b309178/diffESM/legoesm_ap/data/bathymetry/etopo_1deg_clean.nc
PKG="${REPO}/packages"

mkdir -p "${OUTDIR}"
# Redirect logs into OUTDIR (overrides #SBATCH --output/--error defaults)
exec > >(tee -a "${OUTDIR}/slurm-${SLURM_JOB_ID:-local}.out") \
     2> >(tee -a "${OUTDIR}/slurm-${SLURM_JOB_ID:-local}.err" >&2)

for p in "${ERA5_IC}" "${FORCING}" "${ETOPO}"; do
    [[ -e "${p}" ]] || { echo "ERROR: missing ${p}"; exit 1; }
done

export PYTHONPATH="${REPO}/src:${PKG}/core:${PKG}/atmosphere:${PKG}/coupler:${PKG}/tools:${PKG}/ml:${PKG}/ocean:${PKG}/land:${PKG}/ice"
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

BRANCH=$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo "unknown")
echo "AMIP 1979 C48 ETOPO chain  job=${SLURM_JOB_ID:-local}  branch=${BRANCH}  $(date -u)"
echo "  OUTDIR: ${OUTDIR}  TARGET_DAYS: ${TARGET_DAYS}"

# Find the latest checkpoint to resume from (empty for the first link).
LATEST_CKPT=$(ls -1 "${OUTDIR}"/checkpoint_day_*.npz 2>/dev/null | sort -V | tail -1 || true)
LATEST_DAY=0
if [[ -n "${LATEST_CKPT}" ]]; then
    LATEST_DAY=$(basename "${LATEST_CKPT}" | sed -E 's/checkpoint_day_0*([0-9]+)\.npz/\1/')
    echo "  Resuming from ${LATEST_CKPT}  (day ${LATEST_DAY}/${TARGET_DAYS})"
else
    echo "  First link — starting from ERA5 IC"
fi

if (( LATEST_DAY >= TARGET_DAYS )); then
    echo "  Already at or past target (${LATEST_DAY} >= ${TARGET_DAYS}). Nothing to do."
    exit 0
fi

cd "${REPO}"
CMD=(
    "${PY}" -u scripts/run/run_amip_cmip6_deck.py
        --forcing-dir "${FORCING}"
        --start-year 1979
        --end-year 2014
        --resolution 48
        --nlev 40
        --grid-type cubed_sphere
        --discretization cdgrid
        --radiation rrtmg
        --rad-update-steps 12
        --clouds sundqvist
        --microphysics kessler
        --convection tiedtke
        --turbulence louis
        --gravity-wave-drag hines
        --diurnal-cycle
        --ic era5
        --ic-path "${ERA5_IC}"
        --days "${TARGET_DAYS}"
        --dt 150
        --diag-days 5
        --checkpoint-days 30
        --monthly-means
        --output "${OUTDIR}"
        --extra
            --cmip-output
            --topography "${ETOPO}"
            --dynamic-albedo
            --clear-sky-diag
            --max-wallclock-seconds 41400
)
if [[ -n "${LATEST_CKPT}" ]]; then
    CMD+=( --restart-from "${LATEST_CKPT}" )
fi

echo "[chain] launching: ${CMD[*]}"
"${CMD[@]}"
RC=$?
echo "[chain] run_amip exit=${RC}  $(date -u)"

# Auto-chain: re-submit if not done and this link succeeded (exit 0 = clean
# wallclock exit or genuine completion).
if (( RC == 0 )); then
    NEW_CKPT=$(ls -1 "${OUTDIR}"/checkpoint_day_*.npz 2>/dev/null | sort -V | tail -1 || true)
    NEW_DAY=0
    [[ -n "${NEW_CKPT}" ]] && NEW_DAY=$(basename "${NEW_CKPT}" | sed -E 's/checkpoint_day_0*([0-9]+)\.npz/\1/')
    if (( NEW_DAY < TARGET_DAYS )) && [[ -n "${SLURM_JOB_ID:-}" ]]; then
        NEXT=$(sbatch \
                 --dependency="afterok:${SLURM_JOB_ID}" \
                 --export="OUTDIR=${OUTDIR},TARGET_DAYS=${TARGET_DAYS}" \
                 "$0" | awk '{print $NF}')
        echo "[chain] ${NEW_DAY}/${TARGET_DAYS} d done; queued next link: ${NEXT}"
    else
        echo "[chain] reached ${NEW_DAY}/${TARGET_DAYS} d — chain complete."
    fi
fi
exit "${RC}"
