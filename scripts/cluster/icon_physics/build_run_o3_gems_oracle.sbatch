#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_o3_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_ozone_gems_macc_climatology/logs/o3-oracle-%j.out
#
# Build + run the compiled ICON NWP ozone oracle (GEMS/MACC climatology, o3_pl2ml, o3_timeint;
# ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_ozone_gems_macc_climatology/RULES.md).
#   sbatch --export=ALL,WT=<job tree>,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD) build_run_o3_gems_oracle.sbatch
# Builds (gfortran 10.2, -O0 -ffp-contract=off):
#   oracle : -O0 -ffp-contract=off                                  -> liboracle.so, source of the bank
#   r8     : oracle + -fdefault-real-8                              -> control, must be bitwise equal
#   guard  : oracle + -finit-real=snan -finit-integer -fcheck=bounds -> control, must be bitwise equal
#   cov    : oracle + --coverage                                    -> line/branch coverage of the fixtures
# Compiled unmodified: ICON mo_o3_util, mo_o3_gems_data, mo_o3_macc_data, mo_bcs_time_interpolation,
# mo_kind, mo_physical_constants, mo_impl_constants(_grf); iconmath mo_math_constants, mo_math_types;
# fortran-support mo_iconlib_kind; libmtime (ICON's pinned submodule commit, built once with the plain flags).
# Framework stand-ins: stubs.f90. Verbatim spans: extract_tables.py.
set -euo pipefail

WT=${WT:?set WT to the job tree}
KEY=nwp_ozone_gems_macc_climatology
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
MT=$B/ext/mtime
MT_SHA=9e4c2bf28a67b0c3b9639c08909d4cbf318af629      # ICON's submodule pointer externals/mtime
IM=$B/ext/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7      # externals/iconmath
FS=$B/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2      # externals/fortran-support
PV=$WT/.physics-validator/icon_oracle/$KEY
TABLES=$WT/packages/atmosphere/legoesm/atmosphere/physics/radiation/data/icon_o3_gems_macc.npz
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONPATH=$WT/src:$WT$(printf ':%s' "$WT"/packages/*) JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="$FLAGS_ORACLE -fdefault-real-8"
FLAGS_GUARD="$FLAGS_ORACLE -finit-real=snan -finit-integer=-9999999 -fcheck=bounds"
FLAGS_COV="$FLAGS_ORACLE --coverage"
OUT=${OUT:-$B/out/o3_${SLURM_JOB_ID:-manual}}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean() {  # clean <repo> <pathspec>: stops unless git status succeeds and reports nothing, untracked files included
  local st
  st=$(git -C "$1" status --porcelain --untracked-files=all -- "$2") || { echo "git status failed in $1"; exit 2; }
  [ -z "$st" ] || { echo "$1 dirty"; exit 2; }
}
clean "$WT" .
for r in "$ICON $ICON_SHA src" "$MT $MT_SHA ." "$IM $IM_SHA ." "$FS $FS_SHA ."; do
  set -- $r
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { echo "$1 not at $2"; exit 2; }
  clean "$1" "$3"
done
[ ! -e "$OUT" ] || { echo "$OUT exists: every run builds in a fresh directory"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract_tables.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

mkdir -p "$OUT/mtime"
( cd "$OUT/mtime"
  for c in "$MT"/src/*.c; do $CC -O0 -fPIC -std=gnu99 -I"$MT/include" -c "$c"; done
  for f in mtime_constants mtime_error_handling mtime_c_bindings libmtime; do
    $FC $FLAGS_ORACLE -fPIC -cpp -ffree-line-length-none -c "$MT/src/f90/$f.f90"
  done )

SRCS="$ICON/src/shared/mo_kind.f90 $ICON/src/physics_granules/common/mo_granules_kind.f90
$ICON/src/physics_granules/common/mo_granules_phys.f90 $ICON/src/shared/mo_physical_constants.f90
$FS/src/mo_iconlib_kind.F90 $IM/src/support/mo_math_constants.f90 $IM/src/support/mo_math_types.f90
$ICON/src/shared/mo_impl_constants_grf.f90 $ICON/src/shared/mo_impl_constants.f90 $PV/stubs.f90
$ICON/src/shared/mo_bcs_time_interpolation.f90 $ICON/src/atm_phy_schemes/mo_o3_gems_data.f90
$ICON/src/atm_phy_schemes/mo_o3_macc_data.f90 $ICON/src/atm_phy_schemes/mo_o3_util.f90 $PV/oracle_wrapper.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1 s
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -ffree-line-length-none -J$O/mod -I$O/mod -I$OUT/mtime -I$ICON/src/include -I$OUT/extract"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -c "$s" -o "$O/obj/$(basename "${s%.*}").o")
  done
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$OUT"/mtime/*.o -lm
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build guard "$FLAGS_GUARD"
build cov "$FLAGS_COV"

EXT=$OUT/extract/icon_o3_gems_macc.npz
run() { "$PY" "$PV/run_oracle.py" "$@"; }
run tables "$OUT/build/oracle/liboracle.so" "$EXT" "$TABLES" 2>&1 | tee "$OUT/tables.log" || fail "tables"
for n in oracle r8 guard; do
  run fixtures "$OUT/build/$n/liboracle.so" "$EXT" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  cat "$OUT/fix_$n.log"
done
# coverage: first without the cases ICON aborts in, then all cases (counts accumulate)
gcov_report() {  # gcov_report <out.txt>
  cp -f "$OUT"/extract/*.inc "$OUT/build/cov/obj/"       # gcov looks for the INCLUDEd spans next to the objects
  (cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . mo_o3_util.o oracle_wrapper.o > "$OUT/gcov.log" 2>&1) || fail "gcov"
  run coverage "$OUT/build/cov/obj/mo_o3_util.f90.gcov" "$OUT/build/cov/obj/tune_ozone.inc.gcov" "$1" || fail "coverage report"
}
O3_SKIP_ABORT=1 run fixtures "$OUT/build/cov/liboracle.so" "$EXT" "$OUT/fix_cov_noabort" > "$OUT/fix_cov_noabort.log" 2>&1 || fail "fixtures cov (no abort cases)"
gcov_report "$OUT/coverage_noabort.txt"
run fixtures "$OUT/build/cov/liboracle.so" "$EXT" "$OUT/fix_cov" > "$OUT/fix_cov.log" 2>&1 || fail "fixtures cov"
gcov_report "$OUT/coverage.txt"
cp -f "$OUT/build/cov/obj/mo_o3_util.f90.gcov" "$OUT/build/cov/obj/tune_ozone.inc.gcov" "$OUT/" 2>/dev/null || true
rc=0; diff "$OUT/coverage_noabort.txt" "$OUT/coverage.txt" > "$OUT/coverage_abort_only.diff" || rc=$?
[ "$rc" -le 1 ] || fail "diff of the two coverage reports (status $rc)"
echo "lines and branch outcomes reached only by the aborted cases:"; grep '^<' "$OUT/coverage_abort_only.diff" || echo "  (none)"
# ratchet: the reports must be the banked ones, line for line (a change in either direction is re-banked on purpose)
for f in coverage.txt coverage_abort_only.diff; do
  cmp "$OUT/$f" "$PV/banked/$f" || fail "$f differs from the banked report"
done

for n in r8 guard cov; do   # run_oracle.py compare exits 1 unless every array of every file is bitwise equal
  run compare "$OUT/fix_oracle" "$OUT/fix_$n" > "$OUT/compare_$n.log" 2>&1 || fail "oracle vs $n"
  tail -3 "$OUT/compare_$n.log"
done
run compare "$OUT/fix_oracle" "$PV/banked" > "$OUT/compare_banked.log" 2>&1 || fail "banked fixtures differ from this run"
tail -3 "$OUT/compare_banked.log"
run probe "$OUT/build/oracle/liboracle.so" "$OUT/build/guard/liboracle.so" 2>&1 | tee "$OUT/probe.log" || fail "guard probe"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "mtime_sha $MT_SHA"; echo "iconmath_sha $IM_SHA"
  echo "fortran-support_sha $FS_SHA"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "flags_guard $FLAGS_GUARD"; echo "flags_cov $FLAGS_COV"
  echo "flags_mtime -O0 -std=gnu99 (C), $FLAGS_ORACLE (Fortran)"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  for n in oracle r8 guard cov; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$WT" && sha256sum ".physics-validator/icon_oracle/$KEY"/{oracle_wrapper.f90,stubs.f90,extract_tables.py,fixtures.py,run_oracle.py})
  grep -E '^(file|  span|  array)' "$OUT/extract_manifest.txt"
  run digest "$OUT/fix_oracle"
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -sb "$OUT"/fix_oracle/*.npz "$EXT"

if [ -s "$OUT/failures.txt" ]; then echo "O3_ORACLE_JOB_FAILED $OUT"; cat "$OUT/failures.txt"; exit 1; fi
echo "O3_ORACLE_JOB_DONE $OUT"
