#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_spg_oracle
#
# Build + run the compiled ICON oracle of the spectral stochastic pattern generator (mo_stoch_pattern_generator.f90,
# mo_math_legendre.f90; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_stoch_pattern_generator/RULES.md).
#   sbatch -o <log> --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD) build_run_stoch_pattern_oracle.sbatch
# The fresh oracle output must be bitwise equal to the banked fixtures; NO_BANK=1 skips that for a first banking.
# Both ICON files are compiled whole and unedited.  Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off, the pattern generator with -DPRIVATE=PUBLIC so that its module state can be read
#   plain  : the same without -DPRIVATE=PUBLIC; public routines only; the patterns must be bitwise equal
#   cov    : oracle + --coverage                                -> bitwise equal; line/branch coverage
#   r8     : oracle + -fdefault-real-8 -fdefault-double-8       -> control, bitwise equal
#   chk    : oracle + -fcheck=all -finit-real=snan              -> no out-of-bounds access, bitwise equal
#   r8q    : oracle + -fdefault-real-8 alone                    -> information: DBLE() of mo_math_legendre becomes REAL(16)
set -euo pipefail

WT=${WT:-/burg-archive/glab/users/pg2328/_icon2_nwp_stoch_pattern_generator_job}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext         # read-only clones shared with the earlier oracles
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_pattern_generator
PV=$WT/.physics-validator/icon_oracle/nwp_stoch_pattern_generator
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_oracle="-O0 -ffp-contract=off"
FLAGS_plain="$FLAGS_oracle"
FLAGS_cov="$FLAGS_oracle --coverage"
FLAGS_r8="$FLAGS_oracle -fdefault-real-8 -fdefault-double-8"
FLAGS_chk="$FLAGS_oracle -fcheck=all -finit-real=snan"
FLAGS_r8q="$FLAGS_oracle -fdefault-real-8"
OUT=${OUT:-$B/out/${SLURM_JOB_ID:-manual}}

pinned() {  # pinned <tree> <sha> [<path>]: at that commit with no local change (a failing git is a failure)
  local st
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { echo "$1 not at $2"; exit 2; }
  st=$(git -C "$1" status --porcelain --untracked-files=no -- "${3:-.}") || { echo "git status failed in $1"; exit 2; }
  [ -z "$st" ] || { echo "$1 has local changes"; exit 2; }
}
pinned "$WT" "${EXPECT_SHA:?EXPECT_SHA not set}"
pinned "$ICON" "$ICON_SHA" src
pinned "$IM" "$IM_SHA"
pinned "$FS" "$FS_SHA"
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

SRCS="@fs:mo_iconlib_kind.F90 shared/mo_kind.f90
physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90
shared/mo_physical_constants.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
@im:mo_math_constants.f90 @stubs shr_horizontal/mo_math_legendre.f90 atm_phy_schemes/mo_stoch_pattern_generator.f90"
SCHEME="mo_math_legendre mo_stoch_pattern_generator"

build() {  # build <name>
  local name=$1 O=$OUT/build/$1 flags f def wdef=-DORACLE_STATE
  eval "flags=\$FLAGS_$name"
  [ "$name" = plain ] && wdef=
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod -I$ICON/src/include"
  for s in $SRCS; do
    case $s in
      @stubs) $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o" ;;
      @fs:*) f=${s#@fs:}; $FC $cf -c "$FS/src/$f" -o "$O/obj/${f%.*}.o" ;;
      @im:*) f=${s#@im:}; $FC $cf -c "$IM/src/support/$f" -o "$O/obj/${f%.*}.o" ;;
      *) def=; [[ "$s" = */mo_stoch_pattern_generator.f90 && "$name" != plain ]] && def=-DPRIVATE=PUBLIC
         (cd "$O/obj" && $FC $cf $def -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf $wdef -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o -lm
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
for n in oracle plain cov r8 chk r8q; do build $n; done

for n in oracle plain cov r8 chk r8q; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build/$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  if [ $n = oracle ]; then cat "$OUT/fix_$n.log"; else echo "[$n] $(tail -1 "$OUT/fix_$n.log")"; fi
done
grep '^CENSUS' "$OUT/fix_oracle.log" > "$OUT/census.txt" || fail "no census"
cmp_gate() {  # cmp_gate <label> <dir a> <dir b> [args]
  local l=$1 a=$2 b=$3; shift 3
  $PY "$PV/run_oracle.py" compare "$a" "$b" "$@" 2>&1 | tee "$OUT/compare_$l.log" | sed "s/^/[$l] /" || fail "compare $l"
}
cmp_gate cov "$OUT/fix_oracle" "$OUT/fix_cov"
cmp_gate r8 "$OUT/fix_oracle" "$OUT/fix_r8"
cmp_gate chk "$OUT/fix_oracle" "$OUT/fix_chk"
cmp_gate plain "$OUT/fix_oracle" "$OUT/fix_plain" --only out_spg
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8q" 2>&1 | tee "$OUT/compare_r8q.log" | sed 's/^/INFO (not a gate) [r8q] /' || true
if ls "$PV"/banked/*.npz > /dev/null 2>&1; then   # the banked oracle outputs must not move
  cmp_gate banked "$OUT/fix_oracle" "$PV/banked"
elif [ "${NO_BANK:-}" = 1 ]; then
  echo "NO_BANK=1: no banked fixtures to compare against"
else
  fail "no banked fixtures in $PV/banked (set NO_BANK=1 for a first banking)"
fi

(cd "$OUT/build/cov/obj" && for f in $SCHEME; do $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || true; done)
$PY "$PV/run_oracle.py" coverage $(for f in $SCHEME; do echo "$OUT/build/cov/obj/$f.f90.gcov"; done) > "$OUT/coverage.txt" 2>&1 || fail "coverage report"
[ "$(grep -c '^COVERAGE' "$OUT/coverage.txt")" = 2 ] || fail "coverage report incomplete"
cat "$OUT/coverage.txt"

{ echo "# calls into libm / libgcc / libgfortran in the -O0 oracle objects (relocations per routine): count, routine, symbol"
  for f in $SCHEME; do
    objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/$f.o" | awk '
      /^[0-9a-f]+ <.*>:$/ {fn=$2} /R_X86_64_(PLT32|PC32)/ && !/\./ {split($3, a, "[-+]"); print fn, a[1]}' | sort | uniq -c
  done; } > "$OUT/libm_calls.txt"
cat "$OUT/libm_calls.txt"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "iconmath_sha $IM_SHA"; echo "fortran_support_sha $FS_SHA"
  $FC --version | head -1
  for n in oracle plain cov r8 chk r8q; do eval "echo \"flags_$n \$FLAGS_$n\""; done
  echo "define_mo_stoch_pattern_generator -DPRIVATE=PUBLIC (not in plain)"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle plain cov r8 chk r8q; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$ICON/src" && sha256sum atm_phy_schemes/mo_stoch_pattern_generator.f90 shr_horizontal/mo_math_legendre.f90 | sed 's/^/icon_file /')
  (cd "$PV" && sha256sum stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py | sed 's/^/harness /')
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
} > "$OUT/manifest.txt"
echo "fixtures_bytes $(cat "$OUT"/fix_oracle/*.npz | wc -c) in $(ls "$OUT"/fix_oracle/*.npz | wc -l) files"
ls -l "$OUT/fix_oracle" | awk '{print $5, $9}'
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
