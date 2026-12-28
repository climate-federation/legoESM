#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon2_rrtmgp_host_oracle
#
# Build + run the compiled ICON-AES radiation-host oracle (the layer around RTE+RRTMGP; ForTress,
# CLAUDE.md RULE 6; .physics-validator/icon_oracle/aes_rrtmgp_host_recipe/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#       build_run_rrtmgp_host_oracle.sbatch
# REBANK=1 skips the comparison with the committed bank (only when the fixtures were changed on purpose).
# Builds (gfortran 10.2, -O0 -ffp-contract=off):
#   oracle : -O0 -ffp-contract=off       -> liboracle.so
#   r8     : oracle + -fdefault-real-8   -> control, every banked array must be bitwise equal
#   cov    : oracle flags, --coverage on the six scheme files -> lines / branches the fixtures never
#            reach (UNCOVERED).  The harness files are not instrumented: gfortran 10.2 stops with an
#            internal compiler error in coverage_begin_function on stubs.f90 (job 11922671).
# Real ICON sources, compiled whole and unmodified: the six scheme files of
# src/atm_phy_rte_rrtmgp, mo_aes_{rad,cop,cov}_config, mo_coupling_config, constants.  The three
# scheme files with PRIVATE leaves get the cpp define -DPRIVATE=PUBLIC (vote V1).  RTE+RRTMGP is
# NOT compiled: stubs.f90 holds storage-only stand-ins for the library and the framework.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=/burg-archive/glab/users/pg2328/_icon2_build/aes_rrtmgp_host_recipe
PV=$WT/.physics-validator/icon_oracle/aes_rrtmgp_host_recipe
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=${OUT:-$B/out_${SLURM_JOB_ID:-manual}}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src data)" ] || { echo "ICON src/data dirty"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
[ -z "$(git -C "$IM" status --porcelain --untracked-files=no)" ] || { echo "iconmath dirty"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
[ -z "$(git -C "$FS" status --porcelain --untracked-files=no)" ] || { echo "fortran-support dirty"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname) job ${SLURM_JOB_ID:-manual} wt $EXPECT_SHA icon $ICON_SHA $($FC --version | head -1)"

SCHEME="atm_phy_rte_rrtmgp/mo_radiation_general.f90 atm_phy_rte_rrtmgp/mo_radiation_solar_data.f90
atm_phy_rte_rrtmgp/mo_fluxes_icon.f90 atm_phy_rte_rrtmgp/mo_cloud_gas_profiles.f90
atm_phy_rte_rrtmgp/mo_rte_rrtmgp_interface.f90 atm_phy_rte_rrtmgp/mo_rte_rrtmgp_radiation.f90"
# @pub: compiled with -DPRIVATE=PUBLIC; @fs / @im: pinned fortran-support / libiconmath sources
SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
@fs:mo_iconlib_kind.F90 @im:mo_math_constants.f90 @stubs
configure_model/mo_coupling_config.f90 configure_model/mo_aes_rad_config.f90
configure_model/mo_aes_cop_config.f90 configure_model/mo_aes_cov_config.f90
atm_phy_rte_rrtmgp/mo_radiation_general.f90 atm_phy_rte_rrtmgp/mo_radiation_solar_data.f90
atm_phy_rte_rrtmgp/mo_fluxes_icon.f90 @pub:atm_phy_rte_rrtmgp/mo_cloud_gas_profiles.f90
@pub:atm_phy_rte_rrtmgp/mo_rte_rrtmgp_interface.f90 @pub:atm_phy_rte_rrtmgp/mo_rte_rrtmgp_radiation.f90
@wrapper"

build() {  # build <name> <flags> [flag for the six scheme files only]
  local name=$1 flags=$2 scheme_flag=${3:-} O=$OUT/build_$1 s src extra
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod"
  for s in $SRCS; do
    extra=
    case $s in
      @stubs) src=$PV/stubs.f90 ;;
      @wrapper) src=$PV/oracle_wrapper.f90 ;;
      @fs:*) src=$FS/src/${s#@fs:} ;;
      @im:*) src=$IM/src/support/${s#@im:} ;;
      @pub:*) src=$ICON/src/${s#@pub:}; extra=-DPRIVATE=PUBLIC ;;
      *) src=$ICON/src/$s ;;
    esac
    case $src in $ICON/src/atm_phy_rte_rrtmgp/*) extra="$extra $scheme_flag" ;; esac
    (cd "$O/obj" && $FC $cf $extra -c "$src" -o "$O/obj/$(basename "${src%.*}").o") || { echo "COMPILE FAILED $name $src"; exit 1; }
  done
  $FC -shared -Wl,-Bsymbolic $flags $scheme_flag -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
[ "${BUILD_ONLY:-}" = 1 ] && { echo "BUILD_ONLY done $OUT"; exit 0; }
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE" --coverage

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "iconmath_sha $IM_SHA"; echo "fortran_support_sha $FS_SHA"
  $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "define_private_leaves -DPRIVATE=PUBLIC"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  "$PY" -c 'import numpy, netCDF4, sys; print("python", sys.version.split()[0], "numpy", numpy.__version__, "netCDF4", netCDF4.__version__)'
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  for s in $SRCS; do   # every compiled source file
    case $s in
      @stubs|@wrapper) ;;
      @fs:*) sha256sum "$FS/src/${s#@fs:}" ;;
      @im:*) sha256sum "$IM/src/support/${s#@im:}" ;;
      *) (cd "$ICON/src" && sha256sum "${s#@pub:}") ;;
    esac
  done
  (cd "$ICON/data" && sha256sum rrtmgp-gas-lw-g128.nc rrtmgp-gas-sw-g112.nc rrtmgp-cloud-optics-coeffs-lw.nc \
     rrtmgp-cloud-optics-coeffs-sw.nc)
  (cd "$PV" && sha256sum stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py)
} > "$OUT/manifest.txt"

for n in oracle r8 cov; do
  "$PY" "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" "$ICON/data" > "$OUT/fix_$n.log" 2>&1 \
    || fail "fixtures $n exit $?"
  if [ "$n" = oracle ]; then cat "$OUT/fix_$n.log"; else tail -2 "$OUT/fix_$n.log"; fi
done
"$PY" "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" | tail -20
grep -q "RESULT compare .* BITWISE" "$OUT/compare_r8.log" || fail "oracle vs r8 not bitwise"
"$PY" "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" | tail -20
grep -q "RESULT compare .* BITWISE" "$OUT/compare_cov.log" || fail "oracle vs cov not bitwise"
if [ "${REBANK:-}" = 1 ]; then   # fixtures were changed on purpose: the bank is replaced from this job's output
  echo "RESULT compare banked: skipped (REBANK=1)"
elif [ -n "$(ls "$PV/banked"/*.npz 2>/dev/null)" ]; then   # the banked fixtures must not move
  mkdir -p "$OUT/banked_npz" && cp -f "$PV/banked"/*.npz "$OUT/banked_npz/"
  "$PY" "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/banked_npz" 2>&1 | tee "$OUT/compare_banked.log" | tail -20
  grep -q "RESULT compare .* BITWISE" "$OUT/compare_banked.log" || fail "banked fixtures moved"
else
  echo "RESULT compare banked: nothing banked yet"
fi
"$PY" "$PV/run_oracle.py" selfcheck "$OUT/fix_oracle" > "$OUT/selfcheck.txt" 2>&1 || fail "selfcheck (wiring identities)"
cat "$OUT/selfcheck.txt"
mkdir -p "$OUT/gcov"
(cd "$OUT/build_cov/obj" && for f in $SCHEME; do
   $GCC/bin/gcov -b -c -o . "$(basename "${f%.*}").o" > "$OUT/gcov/gcov_$(basename "${f%.*}").txt" 2>&1 || true
 done; cp -f ./*.gcov "$OUT/gcov/" 2>/dev/null || true)
"$PY" "$PV/run_oracle.py" coverage "$OUT/gcov" "$OUT/coverage.txt" || fail "coverage report"
mkdir -p "$OUT/bank" && cp -f "$OUT"/fix_oracle/*.npz "$OUT/manifest.txt" "$OUT/coverage.txt" "$OUT/selfcheck.txt" "$OUT/bank/"
du -cb "$OUT"/bank/* | tail -1 | sed 's/^/RESULT bank bytes (npz + manifest + coverage + selfcheck) /'
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
