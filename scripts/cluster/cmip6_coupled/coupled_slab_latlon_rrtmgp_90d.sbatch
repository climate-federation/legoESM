#!/usr/bin/env bash
#SBATCH --job-name=coupled_slab_ll
#SBATCH --account=bd1179
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=4
#SBATCH --mem=128G
#SBATCH --time=06:00:00

# Coupled slab-ocean latlon run — reproducing Pierre's cloud-calibration validation.
#
# Configuration matches Pierre's 30d validation (3f376730e commit message):
#   grid=latlon, ic=standard, preset=slab_simple, rrtmgp radiation,
#   morrison microphysics, sbm convection, no external forcing, no aerosol-CCN.
#
# Expected output (from Pierre's validation):
#   planetary albedo ~28.5% (obs ~30%), OLR ~236 W/m² (obs ~240),
#   rsut ~85 W/m², hfls ~49.6 W/m², CWV ~15.6 kg/m²
#
# Resolution: C18-equivalent latlon (10-degree, n_lat=18, n_lon=36).
# Duration: 90 days (Pierre's production validation length).

set -uo pipefail

REPO=/work/bd1083/b309178/diffESM/legoesm_ap
PY=/work/bd1083/b309178/mambaforge/envs/diffesm/bin/python
PKG="${REPO}/packages"
OUTDIR=/scratch/b/b309178/coupled_slab_ll_${SLURM_JOB_ID:-local}

mkdir -p "${OUTDIR}"
exec > >(tee -a "${OUTDIR}/slurm-${SLURM_JOB_ID:-local}.out") \
     2> >(tee -a "${OUTDIR}/slurm-${SLURM_JOB_ID:-local}.err" >&2)

export PYTHONPATH="${REPO}/src:${PKG}/core:${PKG}/atmosphere:${PKG}/coupler:${PKG}/tools:${PKG}/ml:${PKG}/ocean:${PKG}/land:${PKG}/ice"
export JAX_PLATFORMS=cuda
export JAX_ENABLE_X64=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=0.85

BRANCH=$(git -C "${REPO}" rev-parse --short HEAD 2>/dev/null || echo "unknown")
echo "Coupled slab latlon 90d  job=${SLURM_JOB_ID:-local}  branch=${BRANCH}  $(date -u)"
echo "  OUTDIR: ${OUTDIR}"

cd "${REPO}"
"${PY}" -u scripts/run/run_coupled.py \
    --preset slab_simple \
    --grid latlon \
    --ic standard \
    --resolution 18 \
    --nlev 20 \
    --dt 450 \
    --radiation rrtmgp \
    --rad-update-steps 12 \
    --convection sbm \
    --microphysics morrison \
    --turbulence holtslag_boville \
    --gravity-wave-drag hines \
    --clouds sundqvist \
    --days 90 \
    --diag-days 5 \
    --monthly-means \
    --cmip-output \
    --cmip-resolution-deg 5.0 \
    --output "${OUTDIR}"

RC=$?
echo "[run] exit=${RC}  $(date -u)"
exit "${RC}"
