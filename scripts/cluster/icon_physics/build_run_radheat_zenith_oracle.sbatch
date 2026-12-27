#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_radheat_oracle
#
# Build + run the compiled ICON oracle of mo_radiation.f90: radheat, pre_radiation_nwp_steps,
# pre_radiation_nwp (ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_radheat_zenith/RULES.md).
#   sbatch -o <log> --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD) build_run_radheat_zenith_oracle.sbatch
# The fresh oracle output must be bitwise equal to the banked fixtures; NO_BANK=1 skips that for a first banking.
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                     -> the oracle (unpatched ICON)
#   cov    : oracle flags + --coverage                 -> must be bitwise equal; line/branch coverage
#   r8     : oracle flags + -fdefault-real-8           -> control: bitwise EXCEPT the arrays downstream of the
#            kind-less exponent `**0.15` (mo_radiation.f90:2100), which must differ (fixtures.R8_DIFF)
#   lit    : oracle flags, that one literal given _wp  -> control of the control: bitwise equal to r8 everywhere
# Real sources: ICON mo_kind, mo_physical_constants, mo_impl_constants, mo_radiation_config; libiconmath
# mo_math_constants / mo_math_types; fortran-support mo_iconlib_kind / mo_io_units; libmtime (C + Fortran) at
# ICON's submodule pin; the three routines extracted byte for byte (extract.py); framework stubs (stubs.f90).
set -euo pipefail

WT=${WT:-/burg-archive/glab/users/pg2328/_icon2_nwp_radheat_zenith_job}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext         # read-only clones shared with the earlier oracles
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_radheat_zenith
MT=$B/ext/mtime                                             # git clone of icon-libraries/libmtime
MT_SHA=9e4c2bf28a67b0c3b9639c08909d4cbf318af629             # ICON's externals/mtime submodule pin
PV=$WT/.physics-validator/icon_oracle/nwp_radheat_zenith
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
OUT=${OUT:-$B/out/${SLURM_JOB_ID:-manual}}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" submodule status externals/mtime | cut -c2-41)" = "$MT_SHA" ] || { echo "ICON does not pin mtime $MT_SHA"; exit 2; }
for r in "$ICON:$ICON_SHA" "$IM:$IM_SHA" "$FS:$FS_SHA" "$MT:$MT_SHA"; do   # compiled bytes = the pinned commits' bytes
  [ "$(git -C "${r%%:*}" rev-parse HEAD)" = "${r##*:}" ] || { echo "${r%%:*} not at ${r##*:}"; exit 2; }
done
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
for r in "$IM" "$FS" "$MT"; do
  [ -z "$(git -C "$r" status --porcelain --untracked-files=no)" ] || { echo "$r dirty"; exit 2; }
done
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"
$PY "$PV/extract.py" "$ICON/src" "$OUT/extract_lit" --lit | tee "$OUT/extract_lit_manifest.txt"

SRCS="@fs:mo_iconlib_kind.F90 @fs:mo_io_units.F90 shared/mo_kind.f90
physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90
shared/mo_physical_constants.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
@im:mo_math_constants.f90 @im:mo_math_types.f90 configure_model/mo_radiation_config.f90
@mt:mtime_constants.f90 @mt:mtime_error_handling.f90 @mt:mtime_c_bindings.f90 @mt:libmtime.f90
@stubs @x"

build() {  # build <name> <fortran flags> <extract dir>
  local name=$1 flags=$2 X=$3 O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  for c in "$MT"/src/*.c; do
    $CC -std=gnu99 -O0 -fPIC -I"$MT/include" -c "$c" -o "$O/obj/c_$(basename "${c%.c}").o"
  done
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod -I$ICON/src/include -I$X"
  for s in $SRCS; do
    case $s in
      @stubs) $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o" ;;
      @x) $FC $cf -c "$X/radheat_zenith_x.f90" -o "$O/obj/radheat_zenith_x.o" ;;
      @fs:*) f=${s#@fs:}; $FC $cf -c "$FS/src/$f" -o "$O/obj/${f%.*}.o" ;;
      @im:*) f=${s#@im:}; $FC $cf -c "$IM/src/support/$f" -o "$O/obj/${f%.*}.o" ;;
      @mt:*) f=${s#@mt:}; $FC $cf -c "$MT/src/f90/$f" -o "$O/obj/${f%.*}.o" ;;
      *) (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o -lm
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE" "$OUT/extract"
build cov "$FLAGS_ORACLE --coverage" "$OUT/extract"
build r8 "$FLAGS_ORACLE -fdefault-real-8" "$OUT/extract"
build lit "$FLAGS_ORACLE" "$OUT/extract_lit"
[ "${BUILD_ONLY:-}" = 1 ] && exit 0

for n in oracle cov r8 lit; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build/$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  if [ $n = oracle ]; then cat "$OUT/fix_$n.log"; else tail -1 "$OUT/fix_$n.log"; fi
done
grep '^CENSUS' "$OUT/fix_oracle.log" > "$OUT/census.txt" || fail "no census"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "oracle vs cov"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" --r8 2>&1 | tee "$OUT/compare_r8.log" || fail "oracle vs r8"
$PY "$PV/run_oracle.py" compare "$OUT/fix_r8" "$OUT/fix_lit" 2>&1 | tee "$OUT/compare_lit.log" || fail "r8 vs lit"
if ls "$PV"/banked/*.npz > /dev/null 2>&1; then   # the banked oracle outputs must not move
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked fixtures moved"
elif [ "${NO_BANK:-}" = 1 ]; then               # only for the first banking or a deliberate re-banking
  echo "NO_BANK=1: no banked fixtures to compare against"
else
  fail "no banked fixtures in $PV/banked (set NO_BANK=1 for a first banking)"
fi
(cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . radheat_zenith_x.o > "$OUT/gcov_summary.txt" 2>&1 || true
 cp -f radheat_zenith_x.f90.gcov "$OUT/" 2>/dev/null || true)
$PY "$PV/run_oracle.py" coverage "$OUT/radheat_zenith_x.f90.gcov" "$OUT/extract/linemap.json" > "$OUT/coverage.txt" 2>&1 || fail "coverage report"
cat "$OUT/coverage.txt"
objdump -dr "$OUT/build/oracle/obj/radheat_zenith_x.o" > "$OUT/radheat_zenith_x.objdump" || true   # MAX/MIN operand order (stage B)

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "iconmath_sha $IM_SHA"
  echo "fortran_support_sha $FS_SHA"; echo "mtime_sha $MT_SHA"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_c_mtime -std=gnu99 -O0"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov r8 lit; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  sed 's/^/extract /' "$OUT/extract_manifest.txt"
  (cd "$PV" && sha256sum extract.py stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py | sed 's/^/harness /')
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
  echo "fixtures_bytes $(cat "$OUT"/fix_oracle/*.npz | wc -c)"
} > "$OUT/manifest.txt"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "fixtures_bytes $(cat "$OUT"/fix_oracle/*.npz | wc -c) in $(ls "$OUT"/fix_oracle/*.npz | wc -l) files"
echo "ORACLE_JOB_DONE $OUT"
