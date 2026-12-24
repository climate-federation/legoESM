#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_snow_ice_reff_oracle
#
# Build + run the compiled ICON oracle of mo_snow_ice_reff (AES ice / snow effective radius;
# ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/aes_snow_ice_reff/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#          build_run_snow_ice_reff_oracle.sbatch
# Builds (gfortran 10.2, -O0 -ffp-contract=off; ICON's gcc configurations never pass -fdefault-real-8):
#   oracle : ICON's literal kinds                      -> the oracle
#   cov    : oracle + --coverage                       -> must be bitwise equal; gcov report
#   r8pin  : -fdefault-real-8, the module's five unsuffixed `1.0e-8` written `1.0e-8_4`
#                                                      -> must be bitwise equal (the literals are the
#                                                         only dependence on the default real kind)
#   r8     : plain -fdefault-real-8                    -> NOT bitwise by construction; negative control:
#                                                         every prediction run_oracle.py r8diff gates
#                                                         must hold (RULES.md "Oracle")
# ICON sources are compiled from the pinned, clean ICON tree. The module itself is compiled from a
# copy whose blank line 15 holds one PUBLIC statement for four PRIVATE entities (line numbers kept).
# Output: $OUT/banked/ is the directory to commit as .physics-validator/.../aes_snow_ice_reff/banked/.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon2_build/aes_snow_ice_reff
PV=$WT/.physics-validator/icon_oracle/aes_snow_ice_reff
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=${OUT:-$B/out/${SLURM_JOB_ID:-manual}}
MOD=atm_phy_aes/mo_cloud_mig/mo_snow_ice_reff.f90
GRAUPEL=atm_phy_aes/mo_cloud_mig/mo_aes_graupel.f90
PUBLIC_LINE='  PUBLIC :: reff_coeff_fu_ice, reff_coeff_fu_snow, reff_funeedles_snow, reff_funeedles_ice'
LITERAL_LINES='81 106 127 143 164 '

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
[ ! -e "$OUT" ] || [ -z "$(ls -A "$OUT")" ] || { echo "OUT $OUT is not empty (stale artefacts)"; exit 2; }
mkdir -p "$OUT/src/vis" "$OUT/src/pin" "$OUT/banked/fixtures"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# --- the two build copies of the module, each checked against ICON's bytes -------------------------
ORIG=$OUT/src/mo_snow_ice_reff.icon.f90
VIS=$OUT/src/vis/mo_snow_ice_reff.f90
PIN=$OUT/src/pin/mo_snow_ice_reff.f90
git -C "$ICON" show "$ICON_SHA:src/$MOD" > "$ORIG"
cmp -s "$ORIG" "$ICON/src/$MOD" || { echo "ICON working file differs from $ICON_SHA"; exit 2; }
changed() { diff --unchanged-line-format='' --old-line-format='' --new-line-format='%dn ' "$1" "$2" || true; }
[ -z "$(sed -n 15p "$ORIG")" ] || { echo "line 15 of ICON's module is not blank"; exit 2; }
sed "15s/^\$/$PUBLIC_LINE/" "$ORIG" > "$VIS"
sed -E 's/1\.0e-8([^_0-9]|$)/1.0e-8_4\1/' "$VIS" > "$PIN"
diff "$ORIG" "$VIS" > "$OUT/banked/visibility.diff" || true
diff "$VIS" "$PIN" > "$OUT/banked/literal_kind.diff" || true
if [ "$(wc -l < "$ORIG")" = "$(wc -l < "$VIS")" ] && [ "$(changed "$ORIG" "$VIS")" = "15 " ] \
   && [ "$(sed -n 15p "$VIS")" = "$PUBLIC_LINE" ]; then
  echo "RESULT visibility copy: differs from ICON's file in line 15 only (blank -> one PUBLIC statement)"
else fail "visibility copy differs from ICON's file in more than line 15"; exit 1; fi
if [ "$(changed "$VIS" "$PIN")" = "$LITERAL_LINES" ] && sed 's/1\.0e-8_4/1.0e-8/' "$PIN" | cmp -s - "$VIS" \
   && [ "$(grep -c '1\.0e-8' "$ORIG")" = 5 ]; then
  echo "RESULT literal-kind copy: differs in lines $LITERAL_LINES only, each by the suffix _4"
else fail "literal-kind copy: unexpected difference"; exit 1; fi
[ "$(grep -n -E '^(END |PURE )FUNCTION (snow_number|snow_lambda|ice_number)' "$ICON/src/$GRAUPEL" | cut -d: -f1 | tr '\n' ' ')" \
  = "451 498 502 516 520 533 " ] || { fail "helper line span 451-533 of mo_aes_graupel moved"; exit 1; }

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 @stubs
atm_phy_aes/mo_cloud_mig/mo_cloud_mig_types.f90 atm_phy_aes/mo_cloud_mig/mo_cloud_mig_config.f90
atm_phy_aes/mo_aes_thermo.f90 $GRAUPEL @module"

build() {  # build <name> <flags> <module copy> [extra flags for the module]
  local name=$1 flags=$2 copy=$3 extra=${4:-} O=$OUT/build_$1 s src x
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod"
  for s in $SRCS; do
    x=
    case $s in
      @stubs) src=$PV/stubs.f90 ;;
      @module) src=$copy; x=$extra ;;
      *) src=$ICON/src/$s ;;
    esac
    (cd "$O/obj" && $FC $cf $x -c "$src" -o "$O/obj/$(basename "$src" .f90).o")
  done
  (cd "$O/obj" && $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o")
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'  module copy $(basename "$(dirname "$copy")")/ $(sha256sum "$copy" | cut -c1-16)"
}
build oracle "$FLAGS_ORACLE" "$VIS" -fdump-tree-original
build cov "$FLAGS_ORACLE --coverage" "$VIS"
build r8pin "$FLAGS_R8" "$PIN"
build r8 "$FLAGS_R8" "$VIS"

# Every object except the wrapper (which reports KIND(1.0)) must be the same bytes with and without
# -fdefault-real-8 once the five literals are kind-pinned: no other code depends on the default real kind.
objdiff=
for o in "$OUT"/build_oracle/obj/*.o; do
  cmp -s "$o" "$OUT/build_r8pin/obj/$(basename "$o")" || objdiff="$objdiff $(basename "$o")"
done
if [ "$objdiff" = " oracle_wrapper.o" ]; then
  echo "RESULT objects oracle vs r8pin: $(($(ls "$OUT"/build_oracle/obj/*.o | wc -l) - 1)) of $(ls "$OUT"/build_oracle/obj/*.o | wc -l) object files byte-identical; only oracle_wrapper.o differs (default real kind probe)"
else fail "objects oracle vs r8pin differ in:${objdiff:- nothing (the kind probe must differ)}"; fi

# --- what the compiler emitted (report only, vote E3) ----------------------------------------------
DUMP=$(ls "$OUT"/build_oracle/obj/*.original 2>/dev/null | head -1 || true)
if [ -n "$DUMP" ]; then
  cp -f "$DUMP" "$OUT/banked/mo_snow_ice_reff.tree-original.txt"
  echo "== -fdump-tree-original: init_reff_funeedles"
  awk '/init_reff_funeedles \(\)/,/^}/' "$DUMP"
  echo "== -fdump-tree-original: lines holding the single-precision 1.0e-8"
  grep -n -E '9\.99999993922529|1\.0e-8' "$DUMP" || echo "(none)"
  echo "RESULT tree dump: $(grep -c -E '__builtin_pow|__builtin_tgamma|__builtin_sqrt' "$DUMP") lines call pow/tgamma/sqrt in the whole module, $(awk '/init_reff_funeedles \(\)/,/^}/' "$DUMP" | grep -c -E '__builtin_|_gfortran_') of them in init_reff_funeedles"
else fail "no -fdump-tree-original file"; fi
echo "== undefined symbols of the oracle build's mo_snow_ice_reff.o"
nm -u "$OUT/build_oracle/obj/mo_snow_ice_reff.o" | tr -s ' ' | tr '\n' ';'; echo

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_cov $FLAGS_ORACLE --coverage"
  echo "flags_r8pin $FLAGS_R8 (module copy with 1.0e-8_4)"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "python $($PY -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
  for n in oracle cov r8pin r8; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  echo "icon_module_sha256 $(sha256sum "$ORIG" | cut -d' ' -f1)  src/$MOD"
  echo "visibility_copy_sha256 $(sha256sum "$VIS" | cut -d' ' -f1)"
  echo "literal_kind_copy_sha256 $(sha256sum "$PIN" | cut -d' ' -f1)"
  for s in $SRCS; do case $s in @*) ;; *) echo "icon_source_sha256 $(sha256sum "$ICON/src/$s" | cut -d' ' -f1)  src/$s";; esac; done
  (cd "$PV" && sha256sum oracle_wrapper.f90 stubs.f90 run_oracle.py | sed 's/^/harness_sha256 /')
} > "$OUT/banked/manifest.txt"

for nk in oracle:4 cov:4 r8pin:8 r8:8; do   # build : the default real kind its library must report
  n=${nk%:*}
  $PY "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" 2>&1 | tee "$OUT/fix_$n.log" || fail "fixtures $n"
  grep -q "default real kind ${nk#*:}\$" "$OUT/fix_$n.log" || fail "build $n: default real kind is not ${nk#*:}"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "oracle vs coverage build"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8pin" 2>&1 | tee "$OUT/compare_r8pin.log" || fail "oracle vs -fdefault-real-8 with kind-pinned literals"
$PY "$PV/run_oracle.py" r8diff "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/banked/r8_control.txt" || fail "plain -fdefault-real-8 control"
# controls: a failing fixture run must fail its `| tee` pipeline, and both comparison tools must be able to fail
if $PY "$PV/run_oracle.py" fixtures "$OUT/no_such_library.so" "$OUT/control_no_library" 2>&1 | tee "$OUT/control_pipe.log" > /dev/null; then
  fail "control: a failing fixtures run went unnoticed through the pipe"
else echo "CONTROL a failing fixtures run fails its pipeline: $(tail -1 "$OUT/control_pipe.log" | cut -c1-80)"; fi
if $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/control_compare.log" 2>&1; then
  fail "control: compare called the plain -fdefault-real-8 run bitwise"
else echo "CONTROL compare can fail: $(tail -1 "$OUT/control_compare.log")"; fi
if $PY "$PV/run_oracle.py" r8diff "$OUT/fix_oracle" "$OUT/fix_r8pin" > "$OUT/control_r8diff.log" 2>&1; then
  fail "control: r8diff accepted a run without any difference"
else echo "CONTROL r8diff can fail: $(tail -1 "$OUT/control_r8diff.log")"; fi
if [ -f "$PV/banked/fixtures/meta.json" ]; then   # a rebuild must reproduce the committed bank
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked fixtures moved"
else echo "NOTE no committed fixtures: comparison skipped"; fi

(cd "$OUT/build_cov/obj" && for f in mo_snow_ice_reff mo_aes_graupel oracle_wrapper; do
   "$GCC/bin/gcov" -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || exit 1; done && cp -f ./*.gcov "$OUT/") || fail "gcov"
$PY "$PV/run_oracle.py" coverage "$OUT" 2>&1 | tee "$OUT/banked/coverage.txt" || fail "coverage report"
for r in coverage.txt r8_control.txt; do   # a rebuild must reproduce the committed reports too
  if [ -f "$PV/banked/$r" ]; then
    cmp -s "$OUT/banked/$r" "$PV/banked/$r" && echo "RESULT $r: identical to the committed report" || fail "$r differs from the committed report"
  else echo "NOTE no committed $r: comparison skipped"; fi
done

cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/banked/fixtures/"
(cd "$OUT/banked/fixtures" && sha256sum ./*.npz meta.json | sed 's/^/fixture_sha256 /') >> "$OUT/banked/manifest.txt"
echo "banked directory: $(du -sk --apparent-size "$OUT/banked" | cut -f1) kB in $(find "$OUT/banked" -type f | wc -l) files"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
