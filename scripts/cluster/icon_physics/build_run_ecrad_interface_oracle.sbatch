#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon2_ecrad_iface
#
# Build + run the compiled oracle of ICON's ecRad interface kernels (mo_nwp_ecrad_utilities.f90,
# mo_nwp_ecrad_prep_aerosol.f90; ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_ecrad_interface_kernels/RULES.md).  ecRad itself is NOT built.
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#          build_run_ecrad_interface_oracle.sbatch
# Builds (gfortran 10.2, -O0 -ffp-contract=off, -D__ECRAD, rp = dp as in ICON's default configure):
#   oracle : the flags above                 -> liboracle.so
#   r8     : oracle + -fdefault-real-8       -> control, every output must be bitwise equal
#   cov    : oracle + --coverage             -> line / branch coverage of the fixtures (also bitwise equal)
# Real sources: the two scheme files (whole, unmodified), mo_kind, mo_granules_*, mo_physical_constants,
# mo_impl_constants(_grf), mo_radiation_config, mo_nwp_tuning_config (ICON 7de853356c), mo_iconlib_kind,
# mo_io_units (fortran-support), mo_math_constants, mo_math_types (iconmath), both at ICON's gitlinks.
# Stand-ins (storage and call counters only): stubs.f90.  ICON line spans: extract.py.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=nwp_ecrad_interface_kernels
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PV=$WT/.physics-validator/icon_oracle/$KEY
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=${OUT:-$B/out_${SLURM_JOB_ID:-manual}}

clean() {  # clean <repo> [<path>]: tracked files unmodified; a failing git status is a failure, not "clean"
  local st
  st=$(git -C "$1" status --porcelain --untracked-files=no ${2:+-- "$2"}) || return 1
  [ -z "$st" ]
}
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean "$WT" || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
clean "$ICON" src || { echo "ICON src dirty"; exit 2; }
for d in fortran-support iconmath; do   # support checkouts at ICON's pinned gitlinks, unmodified
  pin=$(git -C "$ICON" ls-tree HEAD "externals/$d" | awk '$2 == "commit" {print $3}')
  [ -n "$pin" ] && [ "$(git -C "$EXT/$d" rev-parse HEAD)" = "$pin" ] || { echo "$d not at ICON gitlink ${pin:-?}"; exit 2; }
  clean "$EXT/$d" || { echo "$d dirty"; exit 2; }
done
[ ! -e "$OUT" ] || { echo "output directory $OUT exists"; exit 2; }   # a fresh directory: no stale fixtures
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
FCV=$($FC --version | sed -n 1p)
echo "node $(hostname) job ${SLURM_JOB_ID:-manual} wt $EXPECT_SHA icon $ICON_SHA $FCV"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="@fs:mo_iconlib_kind.F90 @fs:mo_io_units.F90 @im:mo_math_constants.f90 @im:mo_math_types.f90
shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90
shared/mo_physical_constants.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
configure_model/mo_radiation_config.f90 configure_model/mo_nwp_tuning_config.f90
@pv:stubs.f90
atm_phy_nwp/mo_nwp_ecrad_utilities.f90 atm_phy_nwp/mo_nwp_ecrad_prep_aerosol.f90
@pv:oracle_wrapper.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1 f
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -D__ECRAD -ffree-line-length-none -J$O/mod -I$O/mod -I$ICON/src/include -I$OUT/extract"
  for s in $SRCS; do
    case $s in
      @fs:*) f=$EXT/fortran-support/src/${s#@fs:} ;;
      @im:*) f=$EXT/iconmath/src/support/${s#@im:} ;;
      @pv:*) f=$PV/${s#@pv:} ;;
      *) f=$ICON/src/$s ;;
    esac
    (cd "$O/obj" && $FC $cf -c "$f" -o "$O/obj/$(basename "${f%.*}").o")
  done
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"

manifest() {  # every value through an assignment: a failing command stops the job (set -e)
  local v d n
  echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "$FCV"
  for d in fortran-support iconmath; do v=$(git -C "$EXT/$d" rev-parse HEAD); echo "$d $v"; done
  echo "flags_oracle $FLAGS_ORACLE -cpp -D__ECRAD"; echo "flags_r8 $FLAGS_R8 -cpp -D__ECRAD"
  v=$(ldd --version | sed -n 1p); echo "glibc $v"
  v=$(lscpu | sed -n 's/^Model name: *//p'); n=$(hostname); echo "cpu $v node $n"
  v=$($PY -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)'); echo "python $v"
  for n in oracle r8 cov; do
    v=$(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1); [ ${#v} = 64 ]; echo "lib_$n $v"
  done
}
manifest > "$OUT/manifest.txt"

for n in oracle r8 cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n exit $?"
  if [ $n = oracle ]; then cat "$OUT/fix_$n.log"; else tail -1 "$OUT/fix_$n.log"; fi
done
bitcmp() {  # bitcmp <label> <dirA> <dirB> <log>: bitwise comparison of two fixture sets, gate on the RESULT line
  echo "== $1"
  local rc=0
  $PY "$PV/run_oracle.py" compare "$2" "$3" > "$4" 2>&1 || rc=$?
  tail -5 "$4"
  [ $rc = 0 ] && grep -q "RESULT compare .*BITWISE" "$4" || fail "$1: not bitwise (exit $rc)"
}
bitcmp "control: oracle vs -fdefault-real-8" "$OUT/fix_oracle" "$OUT/fix_r8" "$OUT/compare_r8.log"
bitcmp "control: oracle vs --coverage build" "$OUT/fix_oracle" "$OUT/fix_cov" "$OUT/compare_cov.log"
# Required whenever the pinned COMMIT holds banked fixtures (asked of git, not of the file system: a checkout
# without the files, e.g. a sparse one, then fails the comparison instead of skipping it).
BANKED=$(git -C "$WT" ls-tree -r --name-only HEAD -- ".physics-validator/icon_oracle/$KEY/banked")
if [ -n "$BANKED" ]; then
  bitcmp "banked fixtures vs this run" "$PV/banked" "$OUT/fix_oracle" "$OUT/compare_banked.log"
else
  echo "== no banked fixtures in this commit yet"
fi
for f in mo_nwp_ecrad_utilities mo_nwp_ecrad_prep_aerosol; do   # each file's report is required
  (cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 \
     && command cp -f "$f.f90.gcov" "$OUT/") || fail "gcov $f"
done
echo "== coverage"
$PY "$PV/run_oracle.py" coverage "$OUT" > "$OUT/coverage.txt" 2>&1 || fail "coverage report"
cat "$OUT/coverage.txt"
echo "== census"
$PY "$PV/run_oracle.py" census "$OUT/fix_oracle" > "$OUT/census.txt" 2>&1 || fail "census"
cat "$OUT/census.txt"
NB=$(cat "$OUT"/fix_oracle/*.npz | wc -c) || fail "fixture size"
NF=$(ls "$OUT"/fix_oracle/*.npz | wc -l) || fail "fixture count"
echo "fixture bytes: $NB in $NF files"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
