#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_pmsl_oracle
#
# Build + run the compiled ICON mean-sea-level-pressure oracle (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_pmsl/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#          build_run_pmsl_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off          -> liboracle.so, writes the fixtures
#   r8     : oracle + -fdefault-real-8      -> control, outputs must be bitwise equal
#   cov    : oracle + --coverage            -> line/branch coverage of the fixtures (gcov)
#   chk    : oracle + -fcheck=all           -> control, no out-of-bounds read, outputs bitwise equal
# Real ICON sources: mo_nh_diagnose_pmsl.f90 compiled whole, mo_kind, mo_physical_constants,
# mo_impl_constants; the fortran-support library (mo_exception, mo_fortran_tools); a verbatim,
# sha-checked extract of three routines of mo_nh_vert_interp.f90 (extract.py); three
# configuration stubs (stubs.f90).
set -euo pipefail

WT=${WT:?set WT to the job worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
FS=/burg/glab/users/pg2328/_icon_oracle_build/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=${B:-/burg-archive/glab/users/pg2328/_icon2_build/nwp_pmsl}
PV=$WT/.physics-validator/icon_oracle/nwp_pmsl
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="$FLAGS_ORACLE -fdefault-real-8"
FLAGS_COV="$FLAGS_ORACLE --coverage"
FLAGS_CHK="$FLAGS_ORACLE -fcheck=all"
OUT=${OUT:-$B/out/pmsl_${SLURM_JOB_ID:-manual}}

clean() {  # clean <tree> [<path>]: the tree is at a commit with no local change (a failing git is a failure)
  local st
  st=$(git -C "$1" status --porcelain --untracked-files=no -- ${2:-.}) || { echo "git status failed in $1"; exit 2; }
  [ -z "$st" ] || { echo "$1 has local changes"; exit 2; }
}
# no exemption: the job reads a clean worktree at the commit the caller names
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean "$WT"
# the harness directory holds nothing but committed files: an untracked or ignored file there could
# shadow a module that run_oracle.py imports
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
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 @stubs
atm_phy_nwp/mo_nh_diagnose_pmsl.f90 @x:pmsl_vert_interp_x.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod -I$FSM -I$ICON/src/include"
  for s in $SRCS; do
    case $s in
      @stubs) $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o" ;;
      @x:*) f=${s#@x:}; $FC $cf -c "$OUT/extract/$f" -o "$O/obj/${f%.*}.o" ;;
      *) (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_COV"
build chk "$FLAGS_CHK"
lib() { echo "$OUT/build/$1/liboracle.so"; }

# fixtures from the oracle build; the three control builds rerun the SAME inputs
$PY "$PV/run_oracle.py" fixtures "$(lib oracle)" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || fail "fixtures oracle"
for n in r8 cov chk; do
  $PY "$PV/run_oracle.py" replay "$(lib $n)" "$OUT/fix_oracle" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "replay $n"
  tail -1 "$OUT/fix_$n.log"
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "compare oracle vs $n"
done
# ICON's finish() paths, each in a subprocess that must die with ICON's message (cov: gcov counts them)
for n in oracle cov chk; do
  $PY "$PV/run_oracle.py" aborts "$(lib $n)" 2>&1 | sed "s/^RESULT/RESULT [$n]/" | tee "$OUT/aborts_$n.log" || fail "aborts $n"
done
# the banked fixtures must reproduce from their own banked inputs
NBANK=$( (ls "$PV"/banked/*.npz 2> /dev/null || true) | wc -l)
if [ "$NBANK" != 6 ]; then
  fail "expected 6 banked fixtures in $PV/banked, found $NBANK"
else
  $PY "$PV/run_oracle.py" replay "$(lib oracle)" "$PV/banked" "$OUT/replay_banked" > "$OUT/replay_banked.log" 2>&1 || fail "replay banked"
  $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/replay_banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked outputs do not reproduce"
  # information only, never a gate (vote Q22): the generator's inputs use numpy exp, which may differ in the
  # last bit between CPUs
  if $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/fix_oracle" > "$OUT/compare_regenerated.log" 2>&1; then
    echo "INFO regenerated fixtures equal the banked ones: BITWISE"
  else
    echo "INFO regenerated fixtures differ from the banked ones (not a gate): $(grep -c '^DIFF' "$OUT/compare_regenerated.log") arrays, $(grep '^DIFF' "$OUT/compare_regenerated.log" | cut -d' ' -f2 | cut -d/ -f1 | sort -u | tr '\n' ' ')"
  fi
fi

# coverage of the fixtures (cov build): gcov summary + every unexecuted line / never-taken branch
coverage() {  # coverage <directory for the listing>: of everything the cov library ran so far
  mkdir -p "$1"
  (cd "$OUT/build/cov/obj" && for f in mo_nh_diagnose_pmsl pmsl_vert_interp_x; do
     $GCC/bin/gcov -b -c -o . "$f.o" 2>&1 | grep -A4 "^File.*\(mo_nh_diagnose_pmsl\|pmsl_vert_interp_x\)\.f90" || true; done) > "$1/coverage.txt"
  [ "$(grep -c '^Lines executed' "$1/coverage.txt")" = 2 ] || fail "gcov summary incomplete"
  /bin/cp -f "$OUT"/build/cov/obj/{mo_nh_diagnose_pmsl,pmsl_vert_interp_x}.f90.gcov "$1/" || fail "gcov files missing"
  $PY "$PV/run_oracle.py" uncovered "$OUT/extract_manifest.txt" "$1"/{mo_nh_diagnose_pmsl,pmsl_vert_interp_x}.f90.gcov \
    > "$1/uncovered.txt" || fail "uncovered listing"
  cat "$1/coverage.txt"; tail -1 "$1/uncovered.txt"
}
coverage "$OUT"

# level-search cases (heights only; banked/levels, vote L5): the same runs, controls and gates
$PY "$PV/run_oracle.py" levels "$(lib oracle)" "$OUT/lev_oracle" 2>&1 | tee "$OUT/lev_oracle.log" || fail "levels oracle"
for n in r8 cov chk; do
  $PY "$PV/run_oracle.py" levels-replay "$(lib $n)" "$OUT/lev_oracle" "$OUT/lev_$n" > "$OUT/lev_$n.log" 2>&1 || fail "levels replay $n"
  tail -1 "$OUT/lev_$n.log"
  $PY "$PV/run_oracle.py" compare "$OUT/lev_oracle" "$OUT/lev_$n" 2>&1 | tee "$OUT/compare_lev_$n.log" || fail "compare levels oracle vs $n"
done
NLEV=$( (ls "$PV"/banked/levels/*.npz 2> /dev/null || true) | wc -l)
if [ "$NLEV" != 3 ]; then
  fail "expected 3 banked level fixtures in $PV/banked/levels, found $NLEV"
else
  $PY "$PV/run_oracle.py" levels-replay "$(lib oracle)" "$PV/banked/levels" "$OUT/replay_levels" > "$OUT/replay_levels.log" 2>&1 || fail "replay banked levels"
  $PY "$PV/run_oracle.py" compare "$PV/banked/levels" "$OUT/replay_levels" 2>&1 | tee "$OUT/compare_banked_levels.log" || fail "banked levels do not reproduce"
fi
coverage "$OUT/levels"      # the fixtures above and the level cases together

# MAX/MIN operand order: every maxsd/minsd of the oracle objects with the 24 preceding instructions
{ echo "# gfortran 10.2 -O0 oracle objects (job ${SLURM_JOB_ID:-manual}): every maxsd/minsd with the preceding 24 instructions."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  for f in mo_nh_diagnose_pmsl pmsl_vert_interp_x; do
    objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/$f.o" | awk -v f="$f.o" '
      /^[0-9a-f]+ <.*>:$/ {fn=$2}
      {buf[NR]=$0}
      /maxsd|minsd/ {print "== " f " " fn; for (i=NR-24; i<=NR; i++) print buf[i]}'
  done; } > "$OUT/minmax_sites.txt"
echo "minmax sites: $(grep -c '^==' "$OUT/minmax_sites.txt")"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "fortran-support $FS_SHA"
  $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "flags_cov $FLAGS_COV"; echo "flags_chk $FLAGS_CHK"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  echo "icon_file $(cd "$ICON/src" && sha256sum atm_phy_nwp/mo_nh_diagnose_pmsl.f90)"
  for n in oracle r8 cov chk; do echo "lib_$n $(sha256sum "$(lib $n)" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
  (cd "$OUT/lev_oracle" && sha256sum ./*.npz | sed 's/^/level fixture /')
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/fixture bytes /'
du -cb "$OUT"/lev_oracle/*.npz | tail -1 | sed 's/^/level fixture bytes /'

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
