#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_cape_oracle
#
# Build + run the compiled ICON CAPE/CIN parcel oracle (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_cape_parcel/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#          build_run_cape_parcel_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off          -> writes the fixtures
#   trace  : oracle + the traced ascent     -> per-level traces, outputs must be bitwise equal
#   r8     : oracle + -fdefault-real-8      -> control, bitwise equal outside eps_literal, different inside it
#   cov    : oracle + --coverage            -> line/branch coverage of the fixtures (gcov), bitwise equal
#   chk    : oracle + -fcheck=all           -> no out-of-bounds access, bitwise equal
# Real ICON sources: a verbatim, sha-checked extract of twelve routines of mo_opt_nwp_diagnostics.f90
# (extract.py), mo_kind, mo_granules_phys, mo_physical_constants, mo_lookup_tables_constants, and the
# fortran-support library (mo_fortran_tools).  No stubs.
set -euo pipefail

WT=${WT:?set WT to the job worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
FS=/burg/glab/users/pg2328/_icon_oracle_build/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=${B:-/burg-archive/glab/users/pg2328/_icon2_build/nwp_cape_parcel}
PV=$WT/.physics-validator/icon_oracle/nwp_cape_parcel
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS="-O0 -ffp-contract=off"
OUT=${OUT:-$B/out/cape_${SLURM_JOB_ID:-manual}}

clean() {  # clean <tree> [<path>]: the tree is at a commit with no local change (a failing git is a failure)
  local st
  st=$(git -C "$1" status --porcelain --untracked-files=no -- ${2:-.}) || { echo "git status failed in $1"; exit 2; }
  [ -z "$st" ] || { echo "$1 has local changes"; exit 2; }
}
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean "$WT"
# nothing but committed files in the harness directory: anything else could shadow an imported module
extra=$(git -C "$WT" status --porcelain --untracked-files=all --ignored -- "$PV") || { echo "git status failed in $WT"; exit 2; }
[ -z "$extra" ] || { echo "files in $PV that are not committed: $extra"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
clean "$ICON" src
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
clean "$FS"
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90"

build() {  # build <name> <flags> [<extract file> <wrapper flags>]
  local name=$1 flags=$2 x=${3:-cape_parcel_x} wflags=${4:-} O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod -I$O/fs/src/mod -I$ICON/src/include"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o")
  done
  (cd "$O/obj" && $FC $cf -c "$OUT/extract/$x.f90" -o "$O/obj/$x.o")
  $FC $cf $wflags -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$O/fs/src/libfortran-support.a"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags $wflags'"
}
build oracle "$FLAGS"
build trace "$FLAGS" cape_parcel_x_trace -DTRACE
build r8 "$FLAGS -fdefault-real-8"
build cov "$FLAGS --coverage"
build chk "$FLAGS -fcheck=all"
lib() { echo "$OUT/build/$1/liboracle.so"; }

# fixtures from the oracle build (traces from the trace build); the three control builds rerun the SAME inputs
$PY "$PV/run_oracle.py" fixtures "$(lib oracle)" "$(lib trace)" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || fail "fixtures oracle"
for n in r8 cov chk; do
  $PY "$PV/run_oracle.py" replay "$(lib $n)" "$OUT/fix_oracle" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "replay $n"
  tail -1 "$OUT/fix_$n.log"
  mode=controls; [ $n = r8 ] && mode=r8
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_$n" $mode 2>&1 | tee "$OUT/compare_$n.log" || fail "compare oracle vs $n"
done
# the banked fixtures must reproduce from their own banked inputs, traces included
NBANK=$( (ls "$PV"/banked/*.npz 2> /dev/null || true) | wc -l)
if [ "$NBANK" != 7 ]; then
  fail "expected 7 banked fixtures in $PV/banked, found $NBANK"
else
  $PY "$PV/run_oracle.py" replay "$(lib oracle)" "$PV/banked" "$OUT/replay_banked" "$(lib trace)" > "$OUT/replay_banked.log" 2>&1 || fail "replay banked"
  $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/replay_banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked outputs do not reproduce"
  # information only, never a gate: the generator's inputs use numpy exp/log, which may differ between CPUs
  if $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/fix_oracle" > "$OUT/compare_regenerated.log" 2>&1; then
    echo "INFO regenerated fixtures equal the banked ones: BITWISE"
  else
    echo "INFO regenerated fixtures differ from the banked ones (not a gate): $(grep -c '^DIFF' "$OUT/compare_regenerated.log" || true) arrays"
  fi
fi

# coverage of the fixtures (cov build): gcov summary + every unexecuted line / never-taken branch
(cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . cape_parcel_x.o) > "$OUT/gcov.log" 2>&1 || fail "gcov"
grep -A4 "^File.*cape_parcel_x\.f90" "$OUT/gcov.log" > "$OUT/coverage.txt" || fail "gcov summary missing"
/bin/cp -f "$OUT/build/cov/obj/cape_parcel_x.f90.gcov" "$OUT/" || fail "gcov file missing"
$PY "$PV/run_oracle.py" uncovered "$OUT/extract_manifest.txt" "$OUT/cape_parcel_x.f90.gcov" > "$OUT/uncovered.txt" || fail "uncovered listing"
cat "$OUT/coverage.txt"; tail -1 "$OUT/uncovered.txt"
echo "arms of the capping-inversion test:"; grep -A2 'IF ( cc_comp \* ABS' "$OUT/cape_parcel_x.f90.gcov" || fail "capping-inversion test not in the gcov file"
echo "libm calls: $(objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/cape_parcel_x.o" | awk '
  /^[0-9a-f]+ <.*>:$/ {fn=$2; sub(/.*_MOD_/,"",fn); sub(/>:/,"",fn)}
  /R_X86_64_PLT32/ {f=$NF; sub(/-0x4$/,"",f); if (f ~ /^(pow|exp|log|log10|sqrt)$/) n[fn " " f]++}
  END {for (k in n) print k "x" n[k]}' | sort | paste -sd';')"

# MAX/MIN operand order: every maxsd/minsd of the oracle object with the 24 preceding instructions
{ echo "# gfortran 10.2 -O0 oracle object (job ${SLURM_JOB_ID:-manual}): every maxsd/minsd with the preceding 24 instructions."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/cape_parcel_x.o" | awk '
      /^[0-9a-f]+ <.*>:$/ {fn=$2}
      {buf[NR]=$0}
      /maxsd|minsd/ {print "== " fn; for (i=NR-24; i<=NR; i++) print buf[i]}'
} > "$OUT/minmax_sites.txt"
echo "minmax sites: $(grep -c '^==' "$OUT/minmax_sites.txt")"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "fortran-support $FS_SHA"
  $FC --version | head -1
  echo "flags $FLAGS  (trace: + -DTRACE; r8: + -fdefault-real-8; cov: + --coverage; chk: + -fcheck=all)"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle trace r8 cov chk; do echo "lib_$n $(sha256sum "$(lib $n)" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /') || true
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/fixture bytes /' || true

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
