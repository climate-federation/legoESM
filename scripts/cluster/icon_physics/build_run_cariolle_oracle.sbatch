#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_cariolle_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon_cariolle_build/logs/cariolle-oracle-%j.out
#
# sbatch --export=ALL,WT=<worktree> build_run_cariolle_oracle.sbatch
# Or run directly with bash. The worktree can contain the uncommitted port.
set -euo pipefail
WT=${WT:?Set WT to the Cariolle worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon_cariolle_build
OUT=$B/out/cariolle_${SLURM_JOB_ID:-manual}
PV=$WT/.physics-validator/icon_oracle/cariolle
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
FC=/usr/bin/gfortran
FLAGS=(-O0 -ffp-contract=off -fcheck=bounds -ffree-line-length-none -fPIC)
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
export PYTHONPATH="$(ls -d "$WT"/packages/*/ | paste -sd:):$WT"
export PYTHONDONTWRITEBYTECODE=1
export TMPDIR=$B

[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON SHA mismatch"; exit 2; }
mkdir -p "$OUT"
cd "$OUT"

build() {
    local name=$1 nlat=$2 nlev=$3
    mkdir -p "$name"
    (
        cd "$name"
        git -C "$ICON" show "$ICON_SHA:src/atm_phy_aes/mo_lcariolle.f90" |
            sed -e "s/nlatx=65, nlevx=91/nlatx=$nlat, nlevx=$nlev/" \
                -e '/^  PUBLIC :: t_avi/i\  PUBLIC :: pvi, nlatx, nlevx, nmonthx, lcariolle_pres_intp_li, lcariolle_lat_intp_li, lcariolle_o3_column' \
                > mo_lcariolle.f90
        "$FC" "${FLAGS[@]}" -cpp -shared -Wl,-Bsymbolic -o liboracle.so \
            "$ICON/src/shared/mo_kind.f90" \
            "$ICON/src/physics_granules/common/mo_granules_kind.f90" \
            "$ICON/src/physics_granules/common/mo_granules_phys.f90" \
            "$ICON/src/shared/mo_physical_constants.f90" \
            "$PV/shims/io.f90" mo_lcariolle.f90 "$PV/oracle_wrapper.f90"
    )
}
build real 64 32
build synthetic 65 91

{
    echo "worktree_base $(git -C "$WT" rev-parse HEAD)"
    echo "icon_sha $ICON_SHA"
    "$FC" --version | head -1
    echo "flags ${FLAGS[*]}"
    echo "XLA_FLAGS $XLA_FLAGS"
    "$PY" -c 'import jax, jaxlib; print("jax", jax.__version__, "jaxlib", jaxlib.__version__)'
    echo "node $(hostname) job ${SLURM_JOB_ID:-manual}"
    (cd "$WT" && sha256sum \
        .physics-validator/icon_oracle/cariolle/{oracle_wrapper.f90,shims/io.f90,run_oracle.py,port/compare_port.py} \
        packages/atmosphere/legoesm/atmosphere/physics/radiation/{ozone_cariolle.py,data/cariolle_48r1_t63_cam_l32.npz} \
        tests/atmosphere/oracle_fixtures/ifs_wms_ozone.npz)
    sha256sum {real,synthetic}/{mo_lcariolle.f90,liboracle.so}
} > manifest.txt
"$PY" "$PV/run_oracle.py" "$OUT" "$OUT/fixtures"
"$PY" "$PV/port/compare_port.py" "$OUT/fixtures" --gaps "$OUT/icon_cariolle_smooth_gaps.json"
sha256sum fixtures/{real,synthetic}.npz >> manifest.txt
if "$PY" "$PV/port/compare_port.py" "$OUT/fixtures" --mutant; then
    echo "FAIL: the a8 mutant passed"
    exit 1
else
    rc=$?
    [ "$rc" -eq 4 ] || exit "$rc"
    echo "RESULT mutant a8: rejected (exit 4)"
fi
echo "CARIOLLE_JOB_DONE $OUT"
