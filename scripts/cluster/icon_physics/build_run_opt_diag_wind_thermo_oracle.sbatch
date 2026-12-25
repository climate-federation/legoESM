#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_optdiag_oracle
#
# Build + run the compiled ICON wind, thermodynamic and convection diagnostics (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_opt_diag_wind_thermo/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#          build_run_opt_diag_wind_thermo_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off        -> writes the fixtures
#   r8     : oracle + -fdefault-real-8    -> control: differs exactly in the results of the two default-REAL objects
#   r8k    : r8, those two objects declared REAL(4) (extract.py, *_kind4.f90) -> bitwise equal everywhere
#   cov    : oracle + --coverage          -> line / branch coverage of the fixtures (gcov), bitwise equal
#   chk    : oracle + -fcheck=all         -> no out-of-bounds access, bitwise equal
# Real ICON sources: verbatim, sha-checked spans of eighteen routines (extract.py); mo_kind, mo_granules_kind,
# mo_granules_phys, mo_physical_constants, mo_lookup_tables_constants, mo_impl_constants(_grf), mo_nwp_tuning_config; the
# fortran-support library; mo_math_constants of libiconmath.  Storage-only types and one-process halo exchange: stubs.f90.
set -euo pipefail

WT=${WT:?set WT to the job worktree}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext          # externals at ICON's gitlinks (read only here)
FS=$EXT/fortran-support
B=${B:-/burg-archive/glab/users/pg2328/_icon2_build/nwp_opt_diag_wind_thermo}
PV=$WT/.physics-validator/icon_oracle/nwp_opt_diag_wind_thermo
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS="-O0 -ffp-contract=off"
OUT=${OUT:-$B/out/optdiag_${SLURM_JOB_ID:-manual}}

clean() {  # clean <tree> [<path>]: the tree is at a commit with no local change (a failing git is a failure)
  local st
  st=$(git -C "$1" status --porcelain --untracked-files=no -- "${2:-.}") || { echo "git status failed in $1"; exit 2; }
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
for d in fortran-support iconmath; do
  [ "$(git -C "$EXT/$d" rev-parse HEAD)" = "$(git -C "$ICON" rev-parse "HEAD:externals/$d")" ] || { echo "$d not at ICON gitlink"; exit 2; }
  clean "$EXT/$d"
done
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90
shared/mo_physical_constants.f90 atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 configure_model/mo_nwp_tuning_config.f90"

build() {  # build <name> <flags> [<suffix of the extracted files>]
  local name=$1 flags=$2 x=${3:-} O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/mod_g" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local cf="$flags -fPIC -cpp -ffree-line-length-none -J$O/mod -I$O/mod -I$O/fs/src/mod -I$ICON/src/include"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o")
  done
  $FC $cf -c "$EXT/iconmath/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o"
  for s in mo_util_phys opt_diag_x; do
    (cd "$O/obj" && $FC $cf -c "$OUT/extract/$s$x.f90" -o "$O/obj/$s.o")
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$O/fs/src/libfortran-support.a"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags' $x"
}
build oracle "$FLAGS"
build r8 "$FLAGS -fdefault-real-8"
build r8k "$FLAGS -fdefault-real-8" _kind4
build cov "$FLAGS --coverage"
build chk "$FLAGS -fcheck=all"
lib() { echo "$OUT/build/$1/liboracle.so"; }

# fixtures from the oracle build; the control builds rerun the SAME inputs
$PY "$PV/run_oracle.py" fixtures "$(lib oracle)" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || fail "fixtures oracle"
for n in r8 r8k cov chk; do
  mode=; [ $n = r8 ] && mode=r8
  $PY "$PV/run_oracle.py" replay "$(lib $n)" "$OUT/fix_oracle" "$OUT/fix_$n" $mode > "$OUT/fix_$n.log" 2>&1 || fail "replay $n"
  grep -h 'RESULT -log\|GATE\|RESULT replay' "$OUT/fix_$n.log" || true
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_$n" $mode 2>&1 | tee "$OUT/compare_$n.log" || fail "compare oracle vs $n"
done
$PY "$PV/run_oracle.py" selftest "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/selftest.log" || fail "selftest of the gates"
# the banked fixtures must reproduce from their own banked inputs
NBANK=$( (ls "$PV"/banked/*.npz 2> /dev/null || true) | wc -l)
if [ "$NBANK" != 5 ]; then
  fail "expected 5 banked fixtures in $PV/banked, found $NBANK"
else
  $PY "$PV/run_oracle.py" replay "$(lib oracle)" "$PV/banked" "$OUT/replay_banked" > "$OUT/replay_banked.log" 2>&1 || fail "replay banked"
  $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/replay_banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked outputs do not reproduce"
  # information only, never a gate: the generator's inputs use numpy exp/sin, which may differ between processors
  if $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/fix_oracle" > "$OUT/compare_regenerated.log" 2>&1; then
    echo "INFO regenerated fixtures equal the banked ones: BITWISE"
  else
    echo "INFO regenerated fixtures differ from the banked ones (not a gate): $(grep -c '^DIFF' "$OUT/compare_regenerated.log" || true) arrays"
  fi
fi

# coverage of the fixtures (cov build): gcov summary + every unexecuted line / never-taken branch
for f in opt_diag_x mo_util_phys; do
  (cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . $f.o) > "$OUT/gcov_$f.log" 2>&1 || fail "gcov $f"
  grep -A4 "^File.*$f\.f90" "$OUT/gcov_$f.log" | sed "s|$OUT|<out>|" >> "$OUT/coverage.txt" || fail "gcov summary of $f missing"
  /bin/cp -f "$OUT/build/cov/obj/$f.f90.gcov" "$OUT/" || fail "gcov file of $f missing"
done
$PY "$PV/run_oracle.py" uncovered "$OUT/extract_manifest.txt" "$OUT/opt_diag_x.f90.gcov" "$OUT/mo_util_phys.f90.gcov" > "$OUT/uncovered.txt" || fail "uncovered listing"
cat "$OUT/coverage.txt"; grep -E '^==|LINE|RESULT' "$OUT/uncovered.txt" || true
echo "library calls: $(objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/opt_diag_x.o" | awk '
  /^[0-9a-f]+ <.*>:$/ {fn=$2; sub(/.*_MOD_/,"",fn); sub(/>:/,"",fn)}
  /R_X86_64_PLT32/ {f=$NF; sub(/-0x4$/,"",f); if (f ~ /^(pow|exp|log|log10|sin|asin|sqrt|__powidf2|_gfortran_pow.*)$/) n[fn " " f]++}
  END {for (k in n) print k "x" n[k]}' | sort | paste -sd';')"

# MAX/MIN operand order, read from the same code compiled with line numbers (-g changes no instruction: checked)
O=$OUT/build/oracle
: > "$OUT/minmax_sites.txt"
for f in opt_diag_x mo_util_phys; do
  (cd "$O/obj" && $FC $FLAGS -g -fPIC -cpp -ffree-line-length-none -J"$O/mod_g" -I"$O/mod" -I"$O/fs/src/mod" -c "$OUT/extract/$f.f90" -o "$O/$f.g.o") || fail "-g build of $f"
  if cmp <(objdump -d --no-show-raw-insn "$O/obj/$f.o" | tail -n +4) <(objdump -d --no-show-raw-insn "$O/$f.g.o" | tail -n +4); then
    objdump -dl --no-show-raw-insn "$O/$f.g.o" > "$O/$f.objdump"
    if grep -qE 'maxsd|minsd' "$O/$f.objdump"; then
      $PY "$PV/run_oracle.py" minmax "$OUT/extract_manifest.txt" "$OUT/extract/$f.f90" "$O/$f.objdump" >> "$OUT/minmax_sites.txt" || fail "minmax $f"
    fi
  else
    fail "-g changes the code of $f"
  fi
done
cat "$OUT/minmax_sites.txt"
# the banked lists must be the lists of this run: a branch that is no longer reached, or a lost MAX/MIN site, is a failure
for f in coverage.txt uncovered.txt minmax_sites.txt extract_manifest.txt; do
  cmp "$PV/banked/$f" "$OUT/$f" || fail "banked $f is not the one of this run"
done

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  for d in fortran-support iconmath; do echo "$d $(git -C "$EXT/$d" rev-parse HEAD)"; done
  $FC --version | head -1
  echo "flags $FLAGS -fPIC -cpp -ffree-line-length-none  (r8: + -fdefault-real-8; r8k: the same, *_kind4.f90; cov: + --coverage; chk: + -fcheck=all)"
  echo "preprocessor _OPENACC undefined, _OPENMP undefined, __LOOP_EXCHANGE undefined"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle r8 r8k cov chk; do echo "lib_$n $(sha256sum "$(lib $n)" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /') || true
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | sed 's/^/fixture bytes /' || true

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
