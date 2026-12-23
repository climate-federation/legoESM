#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --job-name=icon_aes_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/logs/aes-oracle-%j.out
#
# Build + run the compiled ICON AES muphys graupel oracle (ForTress, CLAUDE.md RULE 6).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <worktree> rev-parse HEAD) build_run_aes_oracle.sbatch
#
# Builds (system gfortran 8.5, -O0 -ffp-contract=off, the NWP graupel oracle's flags):
#   oracle : -fdefault-real-8                      -> liboracle.so
#   noflag : without -fdefault-real-8 (control)     -> liboracle.so
#   cov    : oracle flags + --coverage (gcov)       -> branch coverage of the fixtures
# ICON has no standalone AES driver/reference, so the build self-check is the harness
# check: cloud_mig in one compiled call == satad -> graupel_run -> satad composed from
# the entry points, bitwise.
set -euo pipefail

WT=${WT:-/burg-archive/glab/users/pg2328/_icon_aes_wt}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/aes_muphys
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
FC=/usr/bin/gfortran
CC=/usr/bin/gcc
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off -fdefault-real-8"
FLAGS_NOFLAG="-O0 -ffp-contract=off"
OUT=$B/out/aes_${SLURM_JOB_ID:-manual}
INPUT=$B/data/input-data.nc   # fetched + md5-checked by build_run_graupel_oracle.sbatch

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" "$WT/scripts/cluster/icon_physics")" ] || { echo "harness files dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ "$(md5sum "$INPUT" | cut -d' ' -f1)" = "$(cat "$ICON/test/microphysics_1mom_schemes/input-data.nc.md5")" ] || { echo "input md5 mismatch"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
atm_phy_aes/mo_cloud_mig/mo_cloud_mig_types.f90 atm_phy_aes/mo_cloud_mig/mo_cloud_mig_config.f90
atm_phy_aes/mo_aes_thermo.f90 atm_phy_aes/mo_cloud_mig/mo_aes_graupel.f90
@timer_stub atm_phy_aes/mo_cloud_mig/mo_cloud_mig.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$B/build/aes_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  # Expose the two private helpers in the one module compiled for this build.
  local thermo=atm_phy_aes/mo_aes_thermo.f90 thermo_copy=$O/mo_aes_thermo.f90
  local visibility_diff=$O/mo_aes_thermo_visibility.diff diff_status=0
  sed '/^  PUBLIC  :: lsc[[:space:]]/a\  PUBLIC :: dqsatdT, dqsatdT_ice' \
    "$ICON/src/$thermo" > "$thermo_copy"
  diff -u "$ICON/src/$thermo" "$thermo_copy" > "$visibility_diff" || diff_status=$?
  if [ "$name" = oracle ]; then cp "$visibility_diff" "$OUT/"; fi
  if [ "$diff_status" -ne 1 ] || ! awk '
    NR > 2 && /^[-+]/ {
      if ($0 == "+  PUBLIC :: dqsatdT, dqsatdT_ice") added++
      else unexpected = 1
    }
    END { exit !(added == 1 && !unexpected) }
  ' "$visibility_diff"; then
    fail "$name mo_aes_thermo visibility diff must only add the two PUBLIC names"
    exit 1
  fi
  $CMAKE -S "$B/ext/fortran-support" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$FLAGS_ORACLE" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -J$O/mod -I$O/mod -I$FSM"
  local s source
  for s in $SRCS; do
    if [ "$s" = @timer_stub ]; then $FC $cf -c "$PV/timer_stub.f90" -o "$O/obj/timer_stub.o"; continue; fi
    source=$ICON/src/$s
    if [ "$s" = "$thermo" ]; then source=$thermo_copy; fi
    (cd "$O/obj" && $FC $cf -cpp -c "$source" -o "$O/obj/$(basename "$s" .f90).o")
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build noflag "$FLAGS_NOFLAG"
build cov "$FLAGS_ORACLE --coverage"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  echo "fortran-support $(git -C "$B/ext/fortran-support" rev-parse HEAD)"
  echo "input_md5 $(md5sum "$INPUT" | cut -d' ' -f1)"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_noflag $FLAGS_NOFLAG"
  echo "mo_aes_thermo_visibility_diff_sha256 $(sha256sum "$OUT/mo_aes_thermo_visibility.diff" | cut -d' ' -f1)"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle noflag cov; do echo "lib_$n $(sha256sum "$B/build/aes_$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"

export PYTHONPATH=$WT/packages/core
$PY "$PV/run_oracle.py" selfcheck "$B/build/aes_oracle/liboracle.so" --input "$INPUT" 2>&1 | tee "$OUT/selfcheck.log" || fail "harness selfcheck"
for n in oracle noflag cov; do
  $PY "$PV/run_oracle.py" fixtures "$B/build/aes_$n/liboracle.so" "$OUT/fix_$n" --input "$INPUT" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n exit $?"
  tail -1 "$OUT/fix_$n.log"
  $PY "$PV/run_oracle.py" thermo-fixtures "$B/build/aes_$n/liboracle.so" "$OUT/fix_$n" --input "$INPUT" 2>&1 | tee "$OUT/thermo_$n.log" || fail "thermo fixtures $n"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_noflag" 2>&1 | tee "$OUT/compare_noflag.log" || fail "compare oracle vs noflag"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "compare oracle vs cov"
# gcov branch coverage of the ICON sources over every fixture call (cov build only)
(cd "$B/build/aes_cov/obj" && for f in mo_aes_graupel mo_aes_thermo mo_cloud_mig; do
   gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1; cp -f "$f.f90.gcov" "$OUT/" 2>/dev/null || true; done)
$PY - "$OUT" <<'PYEOF' | tee "$OUT/coverage.txt"
import re, sys, pathlib
out = pathlib.Path(sys.argv[1])
for f in sorted(out.glob("*.f90.gcov")):
    lines = f.read_text().splitlines()
    src, never, untaken = None, [], []
    for ln in lines:
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip()); cnt = m.group(1).strip()
            if cnt == "#####": never.append(src)
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):   # gcov -c prints counts
            untaken.append(src)
    print(f"RESULT coverage {f.name}: {len(never)} source lines never executed, "
          f"{len(set(untaken))} lines with an untaken branch")
    for n, t in sorted(set(untaken)):
        print(f"  untaken-branch {f.name.split('.')[0]}:{n}: {t[:110]}")
    for n, t in never:
        print(f"  never-executed {f.name.split('.')[0]}:{n}: {t[:110]}")
PYEOF
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
