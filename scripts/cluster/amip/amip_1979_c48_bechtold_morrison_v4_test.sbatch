#!/usr/bin/env bash
#SBATCH --job-name=amip_bm_v4_test
#SBATCH --account=bd1179
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=04:00:00

# 1979 AMIP C48 v4 — 30-day stability test.
#
# Differs from bm_v3 (job 25839277 / 25854349) by removing COARE3 bulk
# scheme and convective gustiness over ALL tiles.  bm_v3 blew up at day 210
# with T_max=435K / energy residual -125 W/m²; root cause is COARE3 applied
# to land tiles (ocean-tuned iterative MOST, physically wrong over land →
# systematic sensible-heat error → runaway energy surplus).
#
# Changes vs bm_v3:
#   REMOVED  --surface-bulk-scheme coare3   (reverts to default "constant")
#   REMOVED  --gustiness-zi 300             (no convective gustiness)
#   KEPT     --slab-land-active             (slab SEB active, ETOPO f_land)
#   KEPT     --q-c-diagnostic 3e-4          (Pierre cloud calibration)
#   KEPT     Bechtold + Morrison + all CMIP6 forcing
#
# If this 30-day run is stable (no blowup, T_mean drift < 0.5K/30d,
# pr > 1.0 mm/d), promote to a full 365-day chain.
#
# Usage:
#   sbatch scripts/cluster/amip/amip_1979_c48_bechtold_morrison_v4_test.sbatch

set -uo pipefail

: "${OUTDIR:=/scratch/b/b309178/amip_1979_bm_v4_test}"
: "${TARGET_DAYS:=30}"
: "${REPO:=/work/bd1083/b309178/diffESM/legoesm_ap}"
PY=/work/bd1083/b309178/mambaforge/envs/diffesm/bin/python
ERA5_IC=/scratch/b/b309178/era5_ic_1979-01-01.zarr
ETOPO=/work/bd1083/b309178/diffESM/legoesm_ap/data/bathymetry/etopo_1deg_clean.nc
PKG="${REPO}/packages"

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
echo "AMIP 1979 C48 bm_v4 30-day test  job=${SLURM_JOB_ID:-local}  branch=${BRANCH}  $(date -u)"
echo "  OUTDIR: ${OUTDIR}  TARGET_DAYS: ${TARGET_DAYS}"
echo "  Key change: no COARE3 bulk scheme (land-tile energy blowup fix)"

cd "${REPO}"
"${PY}" -u scripts/run/run_amip.py \
    --start-year 1979 \
    --resolution 48 \
    --nlev 40 \
    --grid-type cubed_sphere \
    --discretization cdgrid \
    --radiation rrtmg \
    --rad-update-steps 12 \
    --clouds sundqvist \
    --microphysics morrison \
    --convection bechtold \
    --turbulence louis \
    --gravity-wave-drag hines \
    --diurnal-cycle \
    --ic era5 \
    --ic-path "${ERA5_IC}" \
    --dataset custom \
    --forcing-path "${SST}" \
    --sst-var tosbcs \
    --sst-offset 0.0 \
    --sic-path "${SIC}" \
    --sic-var siconcbcs \
    --sic-scale 0.01 \
    --solar-source file \
    --solar-file "${SOLAR}" \
    --solar-tsi-var TSI \
    --ozone-forcing external \
    --ozone-file "${OZONE}" \
    --ghg-forcing external \
    --ghg-file "${GHG}" \
    --aerosol-forcing external \
    --aerosol-file "${AEROSOL}" \
    --volcanic-aerosol-file "${VOLCANIC}" \
    --topography "${ETOPO}" \
    --slab-land-active \
    --q-c-diagnostic 3e-4 \
    --dynamic-albedo \
    --days "${TARGET_DAYS}" \
    --dt 150 \
    --diag-days 5 \
    --checkpoint-days 30 \
    --monthly-means \
    --cmip-output \
    --clear-sky-diag \
    --output "${OUTDIR}"
RC=$?
echo "[v4-test] run_amip exit=${RC}  $(date -u)"
exit "${RC}"
