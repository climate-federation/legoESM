#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_nwpdiag_oracle
#
# Build + run the compiled ICON 2026.10 NWP diagnosis oracle (column arithmetic of
# src/atm_phy_nwp/mo_nwp_diagnosis.f90; ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_diagnosis_column/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#          build_run_nwp_diagnosis_oracle.sbatch
# Builds (gfortran 10.2; -g adds line numbers for the MIN / MAX listing, no code):
#   oracle : -O0 -g -ffp-contract=off          -> liboracle.so (banked)
#   r8     : oracle + -fdefault-real-8         -> control, every array must be bitwise equal
#   cov    : oracle + --coverage               -> line / branch coverage, bitwise equal too
# Compiled whole: mo_kind, mo_granules_kind, mo_granules_phys, mo_physical_constants, mo_lookup_tables_constants,
# mo_impl_constants(_grf), mo_thdyn_functions, mo_nwp_tuning_config, and the pinned externals mo_iconlib_kind
# (fortran-support) and mo_math_constants (libiconmath).  Whole routines copied byte for byte by extract.py:
# diagnosis_icon_x.f90, diagnosis_overlap1_x.f90.  Framework: stubs.f90 (storage only).
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext          # externals at ICON's gitlinks (read only here)
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_diagnosis_column
PV=$WT/.physics-validator/icon_oracle/nwp_diagnosis_column
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FLAGS_ORACLE="-O0 -g -ffp-contract=off"
FLAGS_R8="$FLAGS_ORACLE -fdefault-real-8"
OUT=$B/out/${SLURM_JOB_ID:-manual}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
for d in fortran-support iconmath; do
  [ "$(git -C "$EXT/$d" rev-parse HEAD)" = "$(git -C "$ICON" rev-parse "HEAD:externals/$d")" ] || { echo "$d not at ICON gitlink"; exit 2; }
  [ -z "$(git -C "$EXT/$d" status --porcelain --untracked-files=no)" ] || { echo "$d has local edits"; exit 2; }
done
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)  out $OUT"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="$ICON/src/shared/mo_kind.f90 $ICON/src/physics_granules/common/mo_granules_kind.f90
$ICON/src/physics_granules/common/mo_granules_phys.f90 $ICON/src/shared/mo_physical_constants.f90
$ICON/src/atm_phy_schemes/mo_lookup_tables_constants.f90 $ICON/src/shared/mo_impl_constants_grf.f90
$ICON/src/shared/mo_impl_constants.f90 $ICON/src/atm_phy_schemes/mo_thdyn_functions.f90
$ICON/src/configure_model/mo_nwp_tuning_config.f90 $EXT/fortran-support/src/mo_iconlib_kind.F90
$EXT/iconmath/src/support/mo_math_constants.f90 $PV/stubs.f90 $OUT/extract/diagnosis_icon_x.f90
$OUT/extract/diagnosis_overlap1_x.f90 $PV/oracle_wrapper.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1 s f
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  for s in $SRCS; do
    f=$(basename "$s"); f=${f%.*}
    (cd "$O/obj" && $FC $flags -ffree-line-length-none -fPIC -cpp -J"$O/mod" -I"$O/mod" -I"$ICON/src/include" -I"$OUT/extract" -c "$s" -o "$f.o")
  done
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"

R="$PY $PV/run_oracle.py"
for n in oracle r8 cov; do
  $R fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  grep -E "^RESULT|rror|Traceback" "$OUT/fix_$n.log" || true
done
cat "$OUT/fix_oracle.log"
# coverage is counted here, before anything else runs the instrumented library
(cd "$OUT/build_cov/obj" && for f in diagnosis_icon_x diagnosis_overlap1_x; do $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || exit 1; done
 command cp -f diagnosis_*.f90.gcov "$OUT/") || fail "gcov report"
$R fixtures "$OUT/build_oracle/liboracle.so" "$OUT/fix_again" > "$OUT/fix_again.log" 2>&1 || fail "second run"
for n in r8 cov again; do $R compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "oracle vs $n"; done
$R selftest "$OUT/build_oracle/liboracle.so" "$OUT/fix_oracle" 2>&1 | tee "$OUT/selftest.log" || fail "selftest"
$R coverage "$OUT"/diagnosis_icon_x.f90.gcov "$OUT"/diagnosis_overlap1_x.f90.gcov "$OUT/extract/linemap.json" 2>&1 | tee "$OUT/coverage.txt" || fail "coverage"
for f in diagnosis_icon_x diagnosis_overlap1_x; do
  objdump -dl --no-show-raw-insn "$OUT/build_oracle/obj/$f.o" > "$OUT/$f.objdump.txt" || fail "objdump $f"
done
$R minmax "$OUT/diagnosis_icon_x.objdump.txt" "$OUT/diagnosis_overlap1_x.objdump.txt" "$OUT/extract/linemap.json" > "$OUT/minmax_sites.txt" || fail "minmax listing"
tail -1 "$OUT/minmax_sites.txt"
$R census "$OUT/fix_oracle" "$OUT/minmax_sites.txt" 2>&1 | tee "$OUT/census.txt" || fail "census"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  for d in fortran-support iconmath; do echo "$d $(git -C "$EXT/$d" rev-parse HEAD)"; done
  $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE -fPIC -cpp -ffree-line-length-none"; echo "flags_r8 $FLAGS_R8 -fPIC -cpp -ffree-line-length-none"
  echo "preprocessor __NO_ICON_LES__ undefined, _OPENACC undefined"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "python $($PY -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  $R hashes "$OUT/fix_oracle"
} > "$OUT/manifest.txt"

if [ -d "$PV/banked/fixtures" ]; then   # a banked set must not move
  $R compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tee "$OUT/compare_banked.log" || fail "fresh run vs banked"
else
  echo "RESULT no banked fixtures in this commit yet (first run)"
fi
if [ -s "$OUT/failures.txt" ]; then echo "NWP_DIAGNOSIS_ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "NWP_DIAGNOSIS_ORACLE_JOB_DONE $OUT"
