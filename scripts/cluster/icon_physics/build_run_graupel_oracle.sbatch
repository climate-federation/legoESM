#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --job-name=icon_gr_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/logs/oracle-%j.out
#
# Build + run the compiled ICON graupel oracle (ForTress protocol, CLAUDE.md RULE 6).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <worktree> rev-parse HEAD) build_run_graupel_oracle.sbatch
#
# Builds (all with system gfortran 8.5, -O0 -ffp-contract=off; source list = ICON's
# test/microphysics_1mom_schemes/CMakeLists.txt + mo_satad + mo_nwp_tuning_config):
#   oracle  : -fdefault-real-8 (as briefed)      -> liboracle.so + ICON's own driver binary
#   traced  : oracle flags, instrumented copies   -> liboracle.so (branch/intermediate trace)
#   noflag  : without -fdefault-real-8 (control)  -> liboracle.so
# Then: ICON driver + probtest check vs ICON reference (self-check of the build),
# harness replica of the driver bitwise vs driver output (self-check of the harness),
# fixtures on all three libs, bitwise oracle-vs-traced and oracle-vs-noflag, coverage.
set -euo pipefail

WT=/burg-archive/glab/users/pg2328/_icon_phys_wt
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/graupel_1mom
TEST=$ICON/test/microphysics_1mom_schemes
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
FC=/usr/bin/gfortran
CC=/usr/bin/gcc
INPUT_URL="https://swift.dkrz.de/v1/dkrz_f23c4ba9-4a6c-4d70-8739-7bca74b37234/muphys_data/aes-new-gr_moderate-dt30s_atm_3d_ml_20080801T000000Z.nc"
INPUT_MD5=$(cat "$TEST/input-data.nc.md5")
FLAGS_ORACLE="-O0 -ffp-contract=off -fdefault-real-8"
FLAGS_NOFLAG="-O0 -ffp-contract=off"
OUT=$B/out/${SLURM_JOB_ID:-manual}

# --- preflight: pinned commits only (memory: jobs read only pinned-commit worktrees)
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" "$WT/scripts/cluster/icon_physics")" ] || { echo "harness files dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
mkdir -p "$OUT" "$B/ext" "$B/data"
: > "$OUT/failures.txt"
# a failed gating check is appended here (a file: it survives the tee subshells); the job exits 1 if any
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake  # 3.18.2 (fortran-support needs >=3.18; module cmake needs newer libstdc++)
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# --- externals at the SHAs ICON 2026.10 pins (git submodule status in the ICON clone)
pin() { local url=$1 dir=$2 sha=$3
  [ -d "$B/ext/$dir" ] || git clone -q "$url" "$B/ext/$dir"
  git -C "$B/ext/$dir" checkout -q "$sha"
  [ "$(git -C "$B/ext/$dir" rev-parse HEAD)" = "$sha" ] || { echo "pin $dir failed"; exit 2; }; }
pin https://gitlab.dkrz.de/icon-libraries/libfortran-support.git fortran-support "$(git -C "$ICON" ls-tree HEAD externals/fortran-support | awk '{print $3}')"
pin https://gitlab.dkrz.de/icon-libraries/libiconmath.git iconmath "$(git -C "$ICON" ls-tree HEAD externals/iconmath | awk '{print $3}')"
pin https://github.com/MeteoSwiss/probtest.git probtest "$(git -C "$ICON" ls-tree HEAD externals/probtest | awk '{print $3}')"

# --- input data (ICON's ExternalData URL, md5 from the test dir)
if [ "$(md5sum "$B/data/input-data.nc" 2>/dev/null | cut -d' ' -f1)" != "$INPUT_MD5" ]; then
  curl -sSfL "$INPUT_URL" -o "$B/data/input-data.nc"
fi
[ "$(md5sum "$B/data/input-data.nc" | cut -d' ' -f1)" = "$INPUT_MD5" ] || { echo "input md5 mismatch"; exit 2; }
echo "input-data.nc md5 OK $INPUT_MD5"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
atm_phy_schemes/mo_2mom_mcrph_types.f90 configure_model/mo_2mom_mcrph_config.f90
atm_phy_schemes/mo_2mom_mcrph_setup.f90 physics_granules/microphys_1mom/gscp_data.f90
physics_granules/microphys_1mom/gscp_graupel.f90 physics_granules/microphys_1mom/gscp_kessler.f90
physics_granules/microphys_1mom/gscp_cloudice.f90 physics_granules/microphys_1mom/gscp_ice.f90
physics_granules/microphys_1mom/microphysics_1mom_schemes.f90
configure_model/mo_nwp_tuning_config.f90 atm_phy_schemes/mo_satad.f90"

build() {  # build <name> <flags> <traced 0|1>
  local name=$1 flags=$2 traced=$3 O=$B/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$B/ext/fortran-support" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -J$O/mod -I$O/mod -I$FSM"
  $FC $cf -c "$B/ext/iconmath/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  if [ "$traced" = 1 ]; then
    $PY "$PV/instrument.py" "$ICON/src" "$O/traced" $FC
    $FC $cf -c "$PV/icon_trace.f90" -o "$O/obj/icon_trace.o"
  fi
  for s in $SRCS; do
    local stem; stem=$(basename "$s" .f90)
    if [ "$traced" = 1 ] && [ -f "$O/traced/$stem.traced.f90" ]; then
      $FC $cf -ffree-line-length-none -c "$O/traced/$stem.traced.f90" -o "$O/obj/$stem.o"
    else
      $FC $cf -cpp -c "$ICON/src/$s" -o "$O/obj/$stem.o"
    fi
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  if [ "$traced" = 0 ]; then  # ICON's own standalone driver from the same objects
    $FC $cf -cpp -I"$CONDA/include" -c "$TEST/microphysics_1mom_driver.f90" -o "$O/driver.o"
    $FC -o "$O/microphysics_1mom_driver" "$O/driver.o" $(ls "$O"/obj/*.o | grep -v oracle_wrapper) "$FSL" \
      -L"$CONDA/lib" -lnetcdff -Wl,-rpath,"$CONDA/lib"
  fi
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags' traced=$traced"
}
build oracle "$FLAGS_ORACLE" 0
build traced "$FLAGS_ORACLE" 1
build noflag "$FLAGS_NOFLAG" 0

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  for d in fortran-support iconmath probtest; do echo "$d $(git -C "$B/ext/$d" rev-parse HEAD)"; done
  echo "input_md5 $INPUT_MD5"; echo "flags_oracle $FLAGS_ORACLE"; echo "flags_noflag $FLAGS_NOFLAG"
  echo "netcdf_fortran $CONDA/lib/libnetcdff.so (driver only)"
  echo "glibc $(ldd --version | head -1)"   # exp/log/pow come from glibc libm: oracle bits depend on it
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle traced noflag; do echo "lib_$n $(sha256sum "$B/build/$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"
cp "$B/build/traced/traced/branch_map.json" "$OUT/"

# --- self-check 1: ICON's own driver + probtest vs ICON's reference/tolerance (oracle and no-flag builds)
PROBTEST="$PY $B/ext/probtest/probtest.py"
for n in oracle noflag; do
  RUN=$OUT/driver_run_$n; mkdir -p "$RUN"; cd "$RUN"
  ln -sf "$B/data/input-data.nc" input-data.nc
  for s in graupel cloudice cloudice2mom kessler; do "$B/build/$n/microphysics_1mom_driver" "$s" > "drv_$s.log" 2>&1 || fail "driver[$n] $s exit $?"; done
  $PROBTEST init --codebase-install "$RUN" --template-name "$TEST/granule.jinja" --experiment-name 1mom > probtest_init.log 2>&1
  for ref in "$TEST"/reference/*_ref; do
    sc=$(basename "$ref" _ref)
    $PROBTEST stats --no-ensemble --file-id NetCDF "$sc.nc" --stats-file-name "$sc" > "stats_$sc.log" 2>&1
    if $PROBTEST check --reference-files "$ref" --current-files "$sc" --tolerance-files "$TEST/tolerance/$sc" > "check_$sc.log" 2>&1
    then echo "RESULT probtest ICON-driver[$n] $sc: PASS"; else echo "RESULT probtest ICON-driver[$n] $sc: FAIL"
      case $sc in graupel_*) fail "probtest ICON-driver[$n] $sc";; esac; fi  # only the ported scheme gates
  done
done
RUN=$OUT/driver_run_oracle

# --- self-check 2: harness replica (via liboracle.so) bitwise vs the driver's own output
export PYTHONPATH=$WT/packages/core
$PY -c "import legoesm.constants as c; print('legoesm.constants from', c.__file__)"
HN=$OUT/harness_nc; mkdir -p "$HN"
$PY "$PV/run_oracle.py" selfcheck "$B/build/oracle/liboracle.so" "$B/data/input-data.nc" "$RUN" "$HN" 2>&1 | tee "$OUT/selfcheck.log" || fail "harness selfcheck"
cd "$HN"
$PROBTEST init --codebase-install "$HN" --template-name "$TEST/granule.jinja" --experiment-name 1mom > probtest_init.log 2>&1
for sc in graupel_1 graupel_2 graupel_3; do
  $PROBTEST stats --no-ensemble --file-id NetCDF "$sc.nc" --stats-file-name "$sc" > "stats_$sc.log" 2>&1
  if $PROBTEST check --reference-files "$TEST/reference/${sc}_ref" --current-files "$sc" --tolerance-files "$TEST/tolerance/$sc" > "check_$sc.log" 2>&1
  then echo "RESULT probtest harness $sc: PASS"; else echo "RESULT probtest harness $sc: FAIL"; tail -5 "check_$sc.log"; fail "probtest harness $sc"; fi
done | tee -a "$OUT/selfcheck.log"

# --- fixtures on the three libs; bitwise comparisons; coverage
for n in oracle traced noflag; do
  extra=""; [ $n = traced ] && extra="--traced"
  $PY "$PV/run_oracle.py" fixtures "$B/build/$n/liboracle.so" "$OUT/fix_$n" $extra --input "$B/data/input-data.nc" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n exit $?"
  tail -1 "$OUT/fix_$n.log"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_traced" 2>&1 | tee "$OUT/compare_traced.log" || fail "compare oracle vs traced"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_noflag" 2>&1 | tee "$OUT/compare_noflag.log" || fail "compare oracle vs noflag"
$PY "$PV/run_oracle.py" coverage "$OUT/fix_traced" "$OUT/branch_map.json" "$OUT/coverage.json" 2>&1 | tee "$OUT/coverage.log" || fail "coverage"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT ($(wc -l < "$OUT/failures.txt") gating checks)"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
