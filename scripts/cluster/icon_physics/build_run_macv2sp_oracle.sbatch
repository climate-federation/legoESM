#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_macv2sp_oracle
#
# Build + run the compiled ICON MACv2-SP simple-plume oracle (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/macv2_sp_simple_plumes/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=<its HEAD> build_run_macv2sp_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                     -> liboracle.so
#   r8     : oracle + -fdefault-real-8                 -> control, outputs must be bitwise equal
#   cov    : oracle + --coverage                       -> line/branch coverage of the fixtures
# Sources: ICON mo_bc_aeropt_splumes.f90 and mo_bc_aeropt_splumes_opt.f90 compiled whole (one
# visibility line each, prepare.py), ICON mo_kind.f90, libiconmath mo_math_constants.f90,
# fortran-support mo_iconlib_kind.F90, framework stand-ins (shims.f90), oracle_wrapper.f90.
set -euo pipefail

WT=${WT:?Set WT to the job worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
PV=$WT/.physics-validator/icon_oracle/macv2_sp_simple_plumes
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE   # the fixture generator relies on its assertions
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
B=/burg-archive/glab/users/pg2328/_icon2_build/macv2_sp_simple_plumes
OUT=${OUT:-$B/out_${SLURM_JOB_ID:-manual}}
TABLE=$ICON/data/MACv2.0-SP_v1.nc
TABLE_SHA=57a68b18a83cd0d3247162aede5a4bace4f5d1a5189cca5e9d4388bd706a1717
BANDS=$ICON/data/rrtmgp-gas-sw-g112.nc
BANDS_SHA=53f64b9f2b8ec009937acfe9f8a8da31be8bdcc33a9997938f079b40c3b0d3ad

clean() {  # clean <repository> [git status arguments]: false if git fails or reports anything
  local out
  out=$(git -C "$1" status --porcelain "${@:2}") || { echo "git status failed in $1"; exit 2; }
  [ -z "$out" ]
}
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean "$WT" --untracked-files=no || { echo "worktree dirty"; exit 2; }
# also no untracked file next to the harness (an include file there would shadow the generated one)
clean "$WT" -- "$PV" scripts/cluster/icon_physics || { echo "untracked harness files"; exit 2; }
[ ! -e "$PV/splumes_memory_decl.inc" ] || { echo "stale include file next to shims.f90"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
clean "$ICON" --untracked-files=no -- src data || { echo "ICON src/data dirty"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
clean "$IM" --untracked-files=no || { echo "iconmath dirty"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
clean "$FS" --untracked-files=no || { echo "fortran-support dirty"; exit 2; }
[ "$(sha256sum "$TABLE" | cut -d' ' -f1)" = "$TABLE_SHA" ] || { echo "MACv2-SP table is not the pinned file"; exit 2; }
[ "$(sha256sum "$BANDS" | cut -d' ' -f1)" = "$BANDS_SHA" ] || { echo "band-limit file is not the pinned file"; exit 2; }
[ ! -e "$OUT" ] || { echo "output directory $OUT exists already"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/prepare.py" "$ICON" "$OUT/src" | tee "$OUT/prepare_manifest.txt"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O"
  local cf="$flags -fPIC -cpp -J$O -I$O -I$OUT/src -I$ICON/src/include"
  ( cd "$O"
    $FC $cf -c "$ICON/src/shared/mo_kind.f90" -o mo_kind.o
    $FC $cf -c "$FS/src/mo_iconlib_kind.F90" -o mo_iconlib_kind.o
    $FC $cf -c "$IM/src/support/mo_math_constants.f90" -o mo_math_constants.o
    $FC $cf -c "$PV/shims.f90" -o shims.o
    $FC $cf -c "$OUT/src/mo_bc_aeropt_splumes.f90" -o mo_bc_aeropt_splumes.o
    $FC $cf -c "$OUT/src/mo_bc_aeropt_splumes_opt.f90" -o mo_bc_aeropt_splumes_opt.o
    $FC $cf -c "$PV/oracle_wrapper.f90" -o oracle_wrapper.o
    $FC -shared -Wl,-Bsymbolic $flags -o liboracle.so ./*.o )
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "iconmath_sha $IM_SHA"; echo "fortran_support_sha $FS_SHA"
  $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "flags_cov $FLAGS_ORACLE --coverage"
  echo "preprocessor_defines none (wp = dp, rp = dp: no __SINGLE_PRECISION, __MIXED_PRECISION, __SINGLE_PRECISION_ECRAD, _OPENACC)"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "python $($PY -c 'import numpy, netCDF4; print("numpy", numpy.__version__, "netCDF4", netCDF4.__version__)')"
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  echo "input $(sha256sum "$TABLE" | cut -d' ' -f1) data/MACv2.0-SP_v1.nc (ICON tree, CC-BY-4.0 per ICON REUSE.toml)"
  echo "input $(sha256sum "$BANDS" | cut -d' ' -f1) data/rrtmgp-gas-sw-g112.nc (bnd_limits_wavenumber only)"
  (cd "$WT" && sha256sum .physics-validator/icon_oracle/macv2_sp_simple_plumes/{prepare.py,shims.f90,oracle_wrapper.f90,fixtures.py,run_oracle.py})
  sed 's/^/prepare: /' "$OUT/prepare_manifest.txt"
} > "$OUT/manifest.txt"

for n in oracle r8 cov; do
  for t in real synthetic clamp switch; do
    $PY "$PV/run_oracle.py" fixtures "$OUT/build/$n/liboracle.so" "$OUT/fix_$n" "$t" "$TABLE" "$BANDS" 2>&1 \
      | tee -a "$OUT/fix_$n.log" || fail "fixtures $n $t"
    # a Fortran STOP ends the process with status 0: require the file and the result line
    [ -s "$OUT/fix_$n/$t.npz" ] && grep -q "^RESULT fixtures $t:" "$OUT/fix_$n.log" || fail "no fixture $n $t"
  done
  $PY "$PV/run_oracle.py" aborts "$OUT/build/$n/liboracle.so" "$OUT/abort_cases_$n.txt" "$TABLE" 2>&1 \
    | tee "$OUT/aborts_$n.log" || fail "abort cases $n"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "compare oracle vs r8"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "compare oracle vs cov"
for n in r8 cov; do cmp "$OUT/abort_cases_oracle.txt" "$OUT/abort_cases_$n.txt" || fail "abort cases differ oracle vs $n"; done
if [ "${FIRST_BANK:-}" != 1 ]; then   # the banked outputs must exist and must not move (FIRST_BANK=1: before banking)
  for t in real synthetic clamp switch; do      # present, and named by the committed manifest (compare_port.py relies on it)
    [ -s "$PV/banked/$t.npz" ] || fail "banked $t.npz missing"
    grep -qxF "banked $(sha256sum < "$PV/banked/$t.npz" | cut -d' ' -f1)  ./$t.npz" "$PV/banked/manifest.txt" \
      && echo "banked $t.npz is the file of the committed manifest" || fail "banked $t.npz is not the file of its manifest"
  done
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked" 2>&1 | sed 's/^/banked: /' | tee "$OUT/compare_banked.log" \
    || fail "banked fixtures moved"   # pipefail: the comparison's own exit status
  cmp "$OUT/abort_cases_oracle.txt" "$PV/banked/abort_cases.txt" || fail "banked abort cases moved"
  (cd "$PV/banked" && sha256sum ./*.npz) | sed 's/^/banked /' >> "$OUT/manifest.txt"
else
  echo "banked: FIRST_BANK=1, no comparison with the bank"
fi

( cd "$OUT/build/cov" && $GCC/bin/gcov -b -c mo_bc_aeropt_splumes.o mo_bc_aeropt_splumes_opt.o > "$OUT/gcov_summary.txt" 2>&1 ) || fail "gcov"
$PY "$PV/run_oracle.py" coverage "$OUT/build/cov" "$WT/docs/icon_port/schemes/macv2_sp_simple_plumes.json" \
  "$OUT/coverage.txt" > "$OUT/coverage.log" 2>&1 || fail "coverage report"
tail -1 "$OUT/coverage.log"
objdump -dr --no-show-raw-insn "$OUT/build/oracle/mo_bc_aeropt_splumes.o" "$OUT/build/oracle/mo_bc_aeropt_splumes_opt.o" \
  > "$OUT/objdump.txt"
$PY "$PV/run_oracle.py" sites "$OUT/objdump.txt" "$OUT/libm_sites.txt" || fail "call-site list"
if [ "${FIRST_BANK:-}" != 1 ]; then   # the same lines and branches reached, the same libm calls in the same order
  for f in coverage.txt libm_sites.txt; do cmp "$OUT/$f" "$PV/banked/$f" || fail "banked $f moved"; done
fi
du -ch "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/fixture size: /'
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
