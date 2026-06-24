#!/usr/bin/env bash
#SBATCH --job-name=amip_1979_c48_bm
#SBATCH --account=bd1179
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=12:00:00

# 1979 AMIP C48 — Bechtold convection + Morrison microphysics + real CMIP6 forcing.
#
# Usage (first link):
#   sbatch --export=OUTDIR=/scratch/b/b309178/amip_1979_bm \
#          scripts/cluster/amip/amip_1979_c48_bechtold_morrison_chain.sbatch
#
# Forcing: real CMIP6 / ICON boundary conditions from /pool/data/ICON.
#   SST/SIC  : ICON bc_sst/bc_sic 1978-2016 (tosbcs K, siconcbcs %)
#   Solar    : CMIP6 14-band TSI spectrum 1850-2299
#   GHG      : CMIP6 historical greenhouse_historical_plus
#   Ozone    : input4MIPs UReading-CCMI-1-0 1950-1999
#   Aerosol  : Kinne sw_b14 1979 rasterized
#   Volcanic : CMIP6 bc_aeropt stratospheric 1979
#
# Physics: Bechtold convection (default config), Morrison double-moment
# microphysics, Sundqvist clouds, Louis turbulence, Hines GWD, RRTMG radiation,
# ETOPO topography, ERA5 land mask, dynamic ocean albedo.
# aerosol-CCN coupling intentionally OFF: Kinne 1979 AOD → CCN via Andreae 2009
# gives Twomey albedo 46% (vs obs 30%) and energy deficit -29 W/m² → blow-up day 75.
# Pierre's cloud calibration (rh_crit=0.77, q_c_diagnostic=1e-3) was tuned without
# CCN coupling; aerosol file is still passed for radiative SW/LW direct effect.
# --surface-bulk-scheme coare3 / --gustiness-zi 300: retained for chain continuity
# with job 25839277 (bm_v3).  COARE3 applies to ALL tiles including land (no per-tile
# dispatch), which is physically incorrect over land.  Fix: implement per-tile bulk
# dispatch, then restrict coare3 to ocean tiles.  Do not change mid-chain (would
# alter surface fluxes at the restart and break physical continuity).
#
# Chain mechanism: identical to amip_1979_c48_etopo_chain.sbatch.
# Each link: JIT ~24 min + ~140 d × 4.5 min/d ≈ 11 h.  3 links for 365 d.

set -uo pipefail

: "${OUTDIR:=/scratch/b/b309178/amip_1979_bm}"
: "${TARGET_DAYS:=365}"
: "${REPO:=/work/bd1083/b309178/diffESM/legoesm_ap}"
PY=/work/bd1083/b309178/mambaforge/envs/diffesm/bin/python
ERA5_IC=/scratch/b/b309178/era5_ic_1979-01-01.zarr
ETOPO=/work/bd1083/b309178/diffESM/legoesm_ap/data/bathymetry/etopo_1deg_clean.nc
PKG="${REPO}/packages"

# Real CMIP6 / ICON forcing files
ICON_ROOT=/pool/data/ICON/grids/public/mpim
SST=${ICON_ROOT}/0019/sst_and_seaice/r0001/bc_sst_1979_2016.nc
SIC=${ICON_ROOT}/0019/sst_and_seaice/r0001/bc_sic_1979_2016.nc
SOLAR=${ICON_ROOT}/common/solar_radiation/swflux_14band_cmip6_1850-2299-v3.2.nc
GHG=${ICON_ROOT}/independent/greenhouse_gases/greenhouse_historical_plus.nc
OZONE=${ICON_ROOT}/common/ozone_cmip6_forcing/historical/vmro3_input4MIPs_ozone_CMIP_UReading-CCMI-1-0_gn_195001-199912.nc
AEROSOL=${ICON_ROOT}/common/aerosol_kinne/aeropt_kinne_sw_b14_fin_1979_rast.nc
VOLCANIC=${ICON_ROOT}/common/aerosol_volcanic_cmip6/bc_aeropt_cmip6_volc_lw_b16_sw_b14_1979.nc

mkdir -p "${OUTDIR}"
exec > >(tee -a "${OUTDIR}/slurm-${SLURM_JOB_ID:-local}.out") \
     2> >(tee -a "${OUTDIR}/slurm-${SLURM_JOB_ID:-local}.err" >&2)

for p in "${ERA5_IC}" "${ETOPO}" "${SST}" "${SIC}" "${SOLAR}" "${GHG}" "${OZONE}" "${AEROSOL}" "${VOLCANIC}"; do
    [[ -e "${p}" ]] || { echo "ERROR: missing ${p}"; exit 1; }
done

export PYTHONPATH="${REPO}/src:${PKG}/core:${PKG}/atmosphere:${PKG}/coupler:${PKG}/tools:${PKG}/ml:${PKG}/ocean:${PKG}/land:${PKG}/ice"
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

BRANCH=$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo "unknown")
echo "AMIP 1979 C48 Bechtold+Morrison (real CMIP6 forcing)  job=${SLURM_JOB_ID:-local}  branch=${BRANCH}  $(date -u)"
echo "  OUTDIR: ${OUTDIR}  TARGET_DAYS: ${TARGET_DAYS}"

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
    "${PY}" -u scripts/run/run_amip.py
        --start-year 1979
        --resolution 48
        --nlev 40
        --grid-type cubed_sphere
        --discretization cdgrid
        --radiation rrtmg
        --rad-update-steps 12
        --clouds sundqvist
        --microphysics morrison
        --convection bechtold
        --turbulence louis
        --gravity-wave-drag hines
        --diurnal-cycle
        --ic era5
        --ic-path "${ERA5_IC}"
        --dataset custom
        --forcing-path "${SST}"
        --sst-var tosbcs
        --sst-offset 0.0
        --sic-path "${SIC}"
        --sic-var siconcbcs
        --sic-scale 0.01
        --solar-source file
        --solar-file "${SOLAR}"
        --solar-tsi-var TSI
        --ozone-forcing external
        --ozone-file "${OZONE}"
        --ghg-forcing external
        --ghg-file "${GHG}"
        --aerosol-forcing external
        --aerosol-file "${AEROSOL}"
        --volcanic-aerosol-file "${VOLCANIC}"
        --topography "${ETOPO}"
        --slab-land-active
        --surface-bulk-scheme coare3
        --gustiness-zi 300
        --q-c-diagnostic 3e-4
        --dynamic-albedo
        --days "${TARGET_DAYS}"
        --dt 150
        --diag-days 5
        --checkpoint-days 30
        --monthly-means
        --cmip-output
        --clear-sky-diag
        --max-wallclock-seconds 41400
        --output "${OUTDIR}"
)
if [[ -n "${LATEST_CKPT}" ]]; then
    CMD+=( --restart-from "${LATEST_CKPT}" )
fi

echo "[chain] launching: ${CMD[*]}"
"${CMD[@]}"
RC=$?
echo "[chain] run_amip exit=${RC}  $(date -u)"

if (( RC == 0 )); then
    NEW_CKPT=$(ls -1 "${OUTDIR}"/checkpoint_day_*.npz 2>/dev/null | sort -V | tail -1 || true)
    NEW_DAY=0
    [[ -n "${NEW_CKPT}" ]] && NEW_DAY=$(basename "${NEW_CKPT}" | sed -E 's/checkpoint_day_0*([0-9]+)\.npz/\1/')
    if (( NEW_DAY < TARGET_DAYS )) && [[ -n "${SLURM_JOB_ID:-}" ]]; then
        NEXT=$(sbatch \
                 --dependency="afterok:${SLURM_JOB_ID}" \
                 --export="OUTDIR=${OUTDIR},TARGET_DAYS=${TARGET_DAYS},REPO=${REPO}" \
                 "$0" | awk '{print $NF}')
        echo "[chain] ${NEW_DAY}/${TARGET_DAYS} d done; queued next link: ${NEXT}"
    else
        echo "[chain] reached ${NEW_DAY}/${TARGET_DAYS} d — chain complete."
    fi
fi
exit "${RC}"
