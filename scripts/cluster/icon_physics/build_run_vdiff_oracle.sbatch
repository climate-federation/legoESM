#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --job-name=icon_vdiff_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon_oracle_build/vdiff/out/oracle-%j.log
set -euo pipefail
ulimit -c 0

WT=/burg-archive/glab/users/pg2328/_icon_vdiff_wt
OUT=/burg-archive/glab/users/pg2328/_icon_oracle_build/vdiff/out
SRC=/burg/glab/users/pg2328/icon-model-2026.10/src
GCC=/burg/opt/gcc-10.2.0
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
PV=$WT/.physics-validator/icon_oracle/vdiff
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 TMPDIR=$OUT
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'
export PYTHONPATH="$WT/src:$(printf '%s:' "$WT"/packages/*/)$WT"
BUILD=$(mktemp -d "$OUT/build.XXXXXXXX")
mkdir "$BUILD/extract"
"$PY" "$PV/extract.py" "$SRC" "$BUILD/extract" > "$BUILD/extract_manifest.txt"

sources=(
    "$SRC/shared/mo_kind.f90"
    "$SRC/physics_granules/common/mo_granules_kind.f90"
    "$SRC/physics_granules/common/mo_granules_phys.f90"
    "$SRC/shared/mo_physical_constants.f90"
    "$SRC/shared/mo_impl_constants_grf.f90"
    "$SRC/shared/mo_impl_constants.f90"
    "$PV/stubs.f90"
    "$SRC/atm_phy_schemes/mo_lookup_tables_constants.f90"
    "$SRC/atm_phy_schemes/mo_thdyn_functions.f90"
    "$SRC/atm_phy_schemes/mo_convect_tables.f90"
    "$SRC/atm_phy_schemes/mo_turb_vdiff_params.f90"
    "$SRC/configure_model/mo_turb_vdiff_config.f90"
    "$BUILD/extract/vdiff_diag.f90"
    "$BUILD/extract/vdiff_solver.f90"
    "$PV/oracle_wrapper.f90"
)
flags=(-O0 -ffp-contract=off -fPIC -cpp -I"$SRC/include")

build() (
    mkdir "$BUILD/$1"
    cd "$BUILD/$1"
    shift
    "$GCC/bin/gfortran" "${flags[@]}" "$@" -c "${sources[@]}"
    "$GCC/bin/gfortran" -shared -Wl,-Bsymbolic "$@" -o liboracle.so ./*.o
)

build oracle
build coverage --coverage
bank="$BUILD/banked"
mkdir "$bank"
cp "$BUILD/extract_manifest.txt" "$bank/extract_manifest.txt"
{
    echo "ICON 7de853356c97db40d9f57105c58e72c3bf822cb0"
    "$GCC/bin/gfortran" --version | sed -n '1p'
    echo "flags -O0 -ffp-contract=off -fPIC -cpp"
    echo "Slurm job ${SLURM_JOB_ID:-manual}"
    getconf GNU_LIBC_VERSION
    "$PY" --version
    (cd "$PV" && sha256sum extract.py fixtures.py stubs.f90 oracle_wrapper.f90 run_oracle.py)
    (cd "$BUILD" && sha256sum oracle/liboracle.so coverage/liboracle.so)
} > "$bank/manifest.txt"
"$PY" "$PV/run_oracle.py" "$BUILD/oracle/liboracle.so" "$bank"
"$PY" "$PV/run_oracle.py" "$BUILD/coverage/liboracle.so" "$bank" --check
(
    cd "$BUILD/coverage"
    "$GCC/bin/gcov" -b -c {vdiff_diag,vdiff_solver,mo_convect_tables,mo_thdyn_functions}.gcno > "$BUILD/gcov.log"
)
"$PY" "$PV/run_oracle.py" "$BUILD/coverage/liboracle.so" "$bank" --coverage "$BUILD/coverage"
mkdir -p "$PV/banked"
cp "$bank"/* "$PV/banked/"
echo "ORACLE_JOB_DONE $BUILD"
