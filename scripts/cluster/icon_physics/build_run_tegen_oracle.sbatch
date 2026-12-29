#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_tegen_oracle
#
# Build + run the compiled ICON Tegen / CAMS / Kinne aerosol oracle (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_tegen_aerosol_optics/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#          build_run_tegen_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                       -> writes the fixtures
#   r8     : oracle + -fdefault-real-8                   -> control, bitwise equal
#   cov    : oracle + --coverage                         -> line/branch coverage (gcov), bitwise equal
#   chk    : oracle + -fcheck=all -finit-real=snan       -> no out-of-bounds or uninitialised read, bitwise equal
#   inl    : oracle + -ffrontend-optimize with every matmul expanded into loops -> the *_inline outputs of the
#            band cases; everything except the matmul results bitwise equal
# Real ICON sources: mo_kind, mo_physical_constants, mo_impl_constants, mo_thdyn_functions,
# mo_lookup_tables_constants, iconmath mo_math_constants, the fortran-support library; verbatim, sha-checked
# extracts of mo_aerosol_util.f90 and mo_nwp_aerosol.f90 (extract.py); stubs.f90 (variables only).
set -euo pipefail

WT=${WT:?set WT to the job worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
IM=/burg/glab/users/pg2328/_icon_oracle_build/ext/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=/burg/glab/users/pg2328/_icon_oracle_build/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=${B:-/burg-archive/glab/users/pg2328/_icon2_build/nwp_tegen_aerosol_optics}
PV=$WT/.physics-validator/icon_oracle/nwp_tegen_aerosol_optics
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_oracle="-O0 -ffp-contract=off"
FLAGS_r8="$FLAGS_oracle -fdefault-real-8"
FLAGS_cov="$FLAGS_oracle --coverage"
FLAGS_chk="$FLAGS_oracle -fcheck=all -finit-real=snan"
FLAGS_inl="$FLAGS_oracle -ffrontend-optimize -finline-matmul-limit=1000"
MATMUL="out_absorption out_scattering out_asymmetry"
OUT=${OUT:-$B/out/tegen_${SLURM_JOB_ID:-manual}}

pinned() {  # pinned <tree> <sha> [<path>]: at that commit with no local change (a failing git is a failure)
  local st
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { echo "$1 not at $2"; exit 2; }
  st=$(git -C "$1" status --porcelain --untracked-files=no -- ${3:-.}) || { echo "git status failed in $1"; exit 2; }
  [ -z "$st" ] || { echo "$1 has local changes"; exit 2; }
}
pinned "$WT" "${EXPECT_SHA:?EXPECT_SHA not set}"
# an untracked or ignored file in the harness directory could shadow a module that run_oracle.py imports
extra=$(git -C "$WT" status --porcelain --untracked-files=all --ignored -- "$PV") || { echo "git status failed"; exit 2; }
[ -z "$extra" ] || { echo "files in $PV that are not committed: $extra"; exit 2; }
pinned "$ICON" "$ICON_SHA" src
pinned "$IM" "$IM_SHA"
pinned "$FS" "$FS_SHA"
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
@im:mo_math_constants.f90 @stubs @x:tegen_aerosol_util_x.f90 @x:tegen_nwp_aerosol_x.f90"
XMODS="tegen_aerosol_util_x tegen_nwp_aerosol_x"

build() {  # build <name>
  local name=$1 O=$OUT/build/$1 flags f
  eval "flags=\$FLAGS_$name"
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
      @im:*) f=${s#@im:}; $FC $cf -c "$IM/src/support/$f" -o "$O/obj/${f%.*}.o" ;;
      @x:*) f=${s#@x:}; $FC $cf -c "$OUT/extract/$f" -o "$O/obj/${f%.*}.o" ;;
      *) (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
for n in oracle r8 cov chk inl; do build $n; done
lib() { echo "$OUT/build/$1/liboracle.so"; }

# fixtures from the oracle build; the control builds rerun the SAME inputs
$PY "$PV/run_oracle.py" fixtures "$(lib oracle)" "$(lib inl)" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || fail "fixtures oracle"
for n in r8 cov chk inl; do
  allowed=; [ $n = inl ] && allowed=$MATMUL
  $PY "$PV/run_oracle.py" replay "$(lib $n)" "$(lib inl)" "$OUT/fix_oracle" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "replay $n"
  tail -1 "$OUT/fix_$n.log"
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_$n" $allowed 2>&1 | tee "$OUT/compare_$n.log" || fail "compare oracle vs $n"
done
$PY "$PV/run_oracle.py" tables-text "$ICON/src" "$OUT/fix_oracle/tables.npz" 2>&1 | tee "$OUT/tables_text.log" || fail "tables vs Fortran text"
# ICON's finish() paths, each in a subprocess that must die with ICON's message (cov: gcov counts them)
for n in oracle cov; do
  $PY "$PV/run_oracle.py" aborts "$(lib $n)" 2>&1 | sed "s/^RESULT/RESULT [$n]/" | tee "$OUT/aborts_$n.log" || fail "aborts $n"
done
# the banked fixtures must reproduce from their own banked inputs
$PY "$PV/run_oracle.py" replay "$(lib oracle)" "$(lib inl)" "$PV/banked" "$OUT/replay_banked" > "$OUT/replay_banked.log" 2>&1 || fail "replay banked"
tail -1 "$OUT/replay_banked.log"
$PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/replay_banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked outputs do not reproduce"
# information only: the generator's inputs use numpy exp/sin, whose last bit may differ between CPUs
$PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/fix_oracle" 2>&1 | tail -1 | sed 's/^RESULT/INFO (not a gate) regenerated fixtures/' || true

# coverage of the fixtures (cov build): gcov summary + every unexecuted line / never-taken branch
(cd "$OUT/build/cov/obj" && for f in $XMODS; do
   $GCC/bin/gcov -b -c -o . "$f.o" 2>&1 | grep -A4 "^File.*$f\.f90" || true; done) > "$OUT/coverage.txt"
[ "$(grep -c '^Lines executed' "$OUT/coverage.txt")" = 2 ] || fail "gcov summary incomplete"
gcovs=; for f in $XMODS; do gcovs="$gcovs $OUT/build/cov/obj/$f.f90.gcov"; done
$PY "$PV/run_oracle.py" uncovered "$OUT/extract_manifest.txt" $gcovs > "$OUT/uncovered.txt" || fail "uncovered listing"
cat "$OUT/coverage.txt" "$OUT/uncovered.txt"

# MAX/MIN operand order: every maxsd/minsd of the oracle objects with the 24 preceding instructions
{ echo "# gfortran 10.2 -O0 oracle objects (job ${SLURM_JOB_ID:-manual}): every maxsd/minsd with the preceding 24 instructions."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  for f in $XMODS; do
    objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/$f.o" | awk -v f="$f.o" '
      /^[0-9a-f]+ <.*>:$/ {fn=$2}
      {buf[NR]=$0}
      /maxsd|minsd/ {print "== " f " " fn; for (i=NR-24; i<=NR; i++) print buf[i]}'
  done; } > "$OUT/minmax_sites.txt"
echo "minmax sites: $(grep -c '^==' "$OUT/minmax_sites.txt")"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "iconmath $IM_SHA"; echo "fortran-support $FS_SHA"
  $FC --version | head -1
  for n in oracle r8 cov chk inl; do eval "echo \"flags_$n \$FLAGS_$n\""; done
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "libgfortran $(sha256sum "$($FC -print-file-name=libgfortran.so)" | cut -d' ' -f1)"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle r8 cov chk inl; do echo "lib_$n $(sha256sum "$(lib $n)" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/fixture bytes /'

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
