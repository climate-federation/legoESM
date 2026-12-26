#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_nlte_oracle
#
# Build + run the compiled ICON non-LTE CO2 / O3 infrared oracle (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/upatmo_nlte_co2_o3_ir/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#          build_run_nlte_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                       -> writes the fixtures
#   vrb    : ICON's file byte for byte (oracle: its one PRIVATE statement reads PUBLIC) -> nlte_heating bitwise equal
#   r8w    : everything except the scheme's file with -fdefault-real-8                  -> control, bitwise equal
#   r8     : everything with -fdefault-real-8            -> NOT equal: ICON's tables are default-real literals
#   cov    : oracle + --coverage                         -> line/branch coverage (gcov), bitwise equal
#   chk    : oracle + -fcheck=all -finit-real=snan -finit-integer=-2147483648  -> bitwise equal
# Real ICON sources: mo_upatmo_phy_nlte, mo_kind, mo_physical_constants, mo_granules_kind / _phys; iconmath
# mo_math_constants; fortran-support mo_iconlib_kind.  No stub is needed.
set -euo pipefail

WT=${WT:?set WT to the job worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
IM=/burg/glab/users/pg2328/_icon_oracle_build/ext/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=/burg/glab/users/pg2328/_icon_oracle_build/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
SCHEME=src/upatmo/physics/mo_upatmo_phy_nlte.f90
SCHEME_SHA256=15be7e8374511c438abae3b2a13924a2f29e08d40436d24b968ad0bd83597c7a
B=${B:-/burg-archive/glab/users/pg2328/_icon2_build/upatmo_nlte_co2_o3_ir}
PV=$WT/.physics-validator/icon_oracle/upatmo_nlte_co2_o3_ir
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_oracle="-O0 -ffp-contract=off"
FLAGS_vrb="$FLAGS_oracle"
FLAGS_r8w="$FLAGS_oracle -fdefault-real-8"
FLAGS_r8="$FLAGS_oracle -fdefault-real-8"
FLAGS_cov="$FLAGS_oracle --coverage"
FLAGS_chk="$FLAGS_oracle -fcheck=all -finit-real=snan -finit-integer=-2147483648"
BUILDS="oracle vrb r8w r8 cov chk"
OUT=${OUT:-$B/out/nlte_${SLURM_JOB_ID:-manual}}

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
[ "$(sha256sum < "$ICON/$SCHEME" | cut -d' ' -f1)" = "$SCHEME_SHA256" ] || { echo "$SCHEME: other sha256"; exit 2; }
mkdir -p "$OUT/open"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# the open copy: the module's one PRIVATE statement becomes PUBLIC, nothing else changes
sed 's/^  PRIVATE$/  PUBLIC/' "$ICON/$SCHEME" > "$OUT/open/mo_upatmo_phy_nlte.f90"
diff "$ICON/$SCHEME" "$OUT/open/mo_upatmo_phy_nlte.f90" > "$OUT/open.diff" || true
[ "$(cat "$OUT/open.diff")" = "$(printf '58c58\n<   PRIVATE\n---\n>   PUBLIC')" ] \
  && echo "RESULT open copy: line 58 PRIVATE -> PUBLIC is the only difference to ICON's file" || { cat "$OUT/open.diff"; exit 2; }

SRCS="$FS/src/mo_iconlib_kind.F90 $IM/src/support/mo_math_constants.f90 $ICON/src/shared/mo_kind.f90
$ICON/src/physics_granules/common/mo_granules_kind.f90 $ICON/src/physics_granules/common/mo_granules_phys.f90
$ICON/src/shared/mo_physical_constants.f90"

build() {  # build <name>
  local name=$1 O=$OUT/build/$1 flags s cf scheme=$OUT/open/mo_upatmo_phy_nlte.f90 sflags def=-DNLTE_OPEN
  eval "flags=\$FLAGS_$name"
  sflags=$flags
  [ "$name" = r8w ] && sflags=$FLAGS_oracle
  [ "$name" = vrb ] && { scheme=$ICON/$SCHEME; def=; }
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  cf="-fPIC -cpp -J$O/mod -I$O/mod -I$ICON/src/include"
  for s in $SRCS; do $FC $flags $cf -c "$s" -o "$O/obj/$(basename "${s%.*}").o"; done
  $FC $sflags $cf -c "$scheme" -o "$O/obj/mo_upatmo_phy_nlte.o"
  $FC $flags $cf $def -Wall -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags' scheme flags='$sflags' $(basename "$(dirname "$scheme")")/$(basename "$scheme")"
}
for n in $BUILDS; do build $n; done
lib() { echo "$OUT/build/$1/liboracle.so"; }
RUN="$PY $PV/run_oracle.py"

# fixtures from the oracle build; the control builds rerun the SAME inputs
$RUN fixtures "$(lib oracle)" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || { echo "ORACLE_JOB_FAILED (fixtures) $OUT"; exit 1; }
for n in vrb r8w cov chk; do
  heat=; [ $n = vrb ] && heat=heat
  $RUN replay "$(lib $n)" "$OUT/fix_oracle" "$OUT/fix_$n" $heat > "$OUT/fix_$n.log" 2>&1 || fail "replay $n"
  tail -1 "$OUT/fix_$n.log"
  $RUN compare "$OUT/fix_oracle" "$OUT/fix_$n" $heat 2>&1 | tee "$OUT/compare_$n.log" || fail "compare oracle vs $n"
done
$RUN replay "$(lib r8)" "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/fix_r8.log" 2>&1 || fail "replay r8"
$RUN r8 "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/r8.txt" || fail "r8 build moves other cases than expected"
$RUN literals "$ICON/$SCHEME" "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/literals.log" || fail "tables vs Fortran text"
# the comparison itself must be able to fail
rc=0; $RUN compare "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/compare_r8.log" 2>&1 || rc=$?
if [ $rc = 1 ] && tail -1 "$OUT/compare_r8.log" | grep -qE '^RESULT compare .* [1-9][0-9]* arrays differ \('; then
  echo "RESULT control: $(tail -1 "$OUT/compare_r8.log" | sed 's/^RESULT //')"
else fail "compare does not report the r8 build as different"; fi
$RUN undefined "$(lib chk)" 2>&1 | tee "$OUT/undefined.txt" || fail "undefined inputs behave otherwise"
grep -E '^census|heat_probe NaN|bit for bit|unwritten|uniform CO2' "$OUT/fix_oracle.log" > "$OUT/census.txt"
if ls "$PV"/banked/*.npz > /dev/null 2>&1; then     # the banked fixtures must reproduce from their own inputs
  $RUN replay "$(lib oracle)" "$PV/banked" "$OUT/replay_banked" > "$OUT/replay_banked.log" 2>&1 || fail "replay banked"
  tail -1 "$OUT/replay_banked.log"
  $RUN compare "$PV/banked" "$OUT/replay_banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked outputs do not reproduce"
  # information only: the generator uses numpy's exp, whose last bit may differ between CPUs
  $RUN compare "$PV/banked" "$OUT/fix_oracle" 2>&1 | tail -1 | sed 's/^RESULT/INFO (not a gate) regenerated fixtures/' || true
else
  echo "RESULT banked: none in the worktree yet (first run)"
fi

# coverage of the fixtures: gcov summary + every unexecuted line / never-taken branch
(cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . mo_upatmo_phy_nlte.o 2>&1 | grep -A4 "^File.*open/mo_upatmo_phy_nlte" \
  | sed "s#$OUT/##") > "$OUT/coverage.txt" \
  || fail "gcov summary"
$RUN uncovered "$OUT/build/cov/obj/mo_upatmo_phy_nlte.f90.gcov" > "$OUT/uncovered.txt" || fail "uncovered listing"
cat "$OUT/coverage.txt" "$OUT/uncovered.txt"

# MAX/MIN operand order: every maxsd/minsd of the scheme's oracle object with the 16 preceding instructions
{ echo "# gfortran 10.2 -O0 oracle object: every maxsd/minsd with the preceding 16 instructions."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/mo_upatmo_phy_nlte.o" | awk '
      /^[0-9a-f]+ <.*>:$/ {fn=$2}
      {buf[NR]=$0}
      /maxsd|minsd/ {print "== " fn; for (i=NR-16; i<=NR; i++) print buf[i]}'
} > "$OUT/minmax_sites.txt"
echo "minmax sites: $(grep -c '^==' "$OUT/minmax_sites.txt")"
if [ -f "$PV/banked/uncovered.txt" ]; then
  for f in coverage.txt uncovered.txt minmax_sites.txt undefined.txt; do
    cmp -s "$OUT/$f" "$PV/banked/$f" && echo "RESULT banked $f: identical" || fail "banked $f moved or missing"
  done
fi

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "scheme_sha256 $SCHEME_SHA256"
  echo "iconmath $IM_SHA"; echo "fortran-support $FS_SHA"
  $FC --version | head -1
  for n in $BUILDS; do eval "echo \"flags_$n \$FLAGS_$n\""; done
  echo "scheme file: vrb = ICON's, all others = open copy (PRIVATE -> PUBLIC); r8w compiles it with flags_oracle"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in $BUILDS; do echo "lib_$n $(sha256sum "$(lib $n)" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/fixture bytes /'

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
