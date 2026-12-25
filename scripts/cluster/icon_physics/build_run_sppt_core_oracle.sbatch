#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_sppt_oracle
#
# Build + run the compiled ICON 2026.10 SPPT core oracle (src/sppt/mo_sppt_core.f90 and the vertical taper of
# mo_sppt_config.f90; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_sppt_core/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#          build_run_sppt_core_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                        -> banked
#   r8     : oracle + -fdefault-real-8                    -> control, bitwise equal
#   cov    : oracle + --coverage                          -> line / branch coverage, bitwise equal too
#   chk    : oracle + -fcheck=all                         -> array bounds and pointers, bitwise equal
#   ini0   : oracle + local variables preset to 0         \  bitwise equal on the bank: no case reads a variable ICON
#   ini999 : oracle + local variables preset to 999 / Inf /  never set; both also run the height tables that do (uninit)
# Every ICON file is compiled WHOLE and unchanged; the framework modules are stubs.f90 (storage only).
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
FS=/burg/glab/users/pg2328/_icon_oracle_build/ext/fortran-support      # external at ICON's gitlink (read only here)
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_sppt_core
PV=$WT/.physics-validator/icon_oracle/nwp_sppt_core
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FLAGS="-O0 -ffp-contract=off"
OUT=$B/out/${SLURM_JOB_ID:-manual}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$(git -C "$ICON" rev-parse HEAD:externals/fortran-support)" ] || { echo "fortran-support not at ICON gitlink"; exit 2; }
[ -z "$(git -C "$FS" status --porcelain --untracked-files=no)" ] || { echo "fortran-support has local edits"; exit 2; }
(cd "$ICON" && sha256sum -c "$PV/icon_sources.sha256") && (cd "$FS" && sha256sum -c "$PV/fortran_support_sources.sha256") || { echo "ICON source hash mismatch"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)  out $OUT"

I=$ICON/src
SRCS="$I/shared/mo_kind.f90 $I/physics_granules/common/mo_granules_kind.f90 $I/physics_granules/common/mo_granules_phys.f90
$I/shared/mo_physical_constants.f90 $I/shared/mo_impl_constants_grf.f90 $I/shared/mo_impl_constants.f90 $PV/stubs.f90
$FS/src/mo_iconlib_kind.F90 $FS/src/mo_util_stride.F90 $FS/src/mo_fortran_tools.F90
$I/sppt/mo_sppt_types.f90 $I/sppt/mo_sppt_config.f90 $I/sppt/mo_sppt_core.f90 $PV/oracle_wrapper.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1 s f
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  for s in $SRCS; do
    f=$(basename "$s"); f=${f%.*}
    (cd "$O/obj" && $FC $flags -ffree-line-length-none -fPIC -cpp -J"$O/mod" -I"$O/mod" -I"$I/include" -c "$s" -o "$f.o")
  done
  $GCC/bin/gcc -O0 -fPIC -c "$FS/src/util_stride.c" -o "$O/obj/util_stride_c.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS"
build r8 "$FLAGS -fdefault-real-8"
build cov "$FLAGS --coverage"
# the r8 library is the same machine code: nothing compiled here depends on the default real kind.  That the flag does change
# double-precision code with ONE literal without a kind is shown on a planted function.
printf 'REAL(8) FUNCTION planted(x)\n  REAL(8), INTENT(IN) :: x\n  planted = 0.1*x\nEND FUNCTION\n' > "$OUT/planted.f90"
(cd "$OUT" && $FC $FLAGS -c planted.f90 -o planted.o && $FC $FLAGS -fdefault-real-8 -c planted.f90 -o planted_r8.o)
if cmp -s "$OUT/planted.o" "$OUT/planted_r8.o"; then fail "planted default-real literal not seen"; else echo "RESULT planted default-real literal: code DIFFERS under -fdefault-real-8"; fi
cmp -s "$OUT/build_oracle/liboracle.so" "$OUT/build_r8/liboracle.so" && echo "RESULT r8 library: IDENTICAL machine code" || echo "RESULT r8 library: other machine code"
build chk "$FLAGS -fcheck=all"
build ini0 "$FLAGS -finit-integer=0 -finit-real=zero"
build ini999 "$FLAGS -finit-integer=999 -finit-real=inf"

R="$PY $PV/run_oracle.py"
$R fixtures "$OUT/build_oracle/liboracle.so" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || fail "fixtures"
for n in r8 cov chk ini0 ini999; do
  $R fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" "$OUT/fix_oracle" > "$OUT/fix_$n.log" 2>&1 || { fail "fixtures $n"; tail -5 "$OUT/fix_$n.log"; }
done
# coverage is counted here, before anything else runs the instrumented library
(cd "$OUT/build_cov/obj" && for f in mo_sppt_core mo_sppt_config mo_fortran_tools; do $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || exit 1; done
 command cp -f mo_sppt_core.f90.gcov mo_sppt_config.f90.gcov mo_fortran_tools.F90.gcov "$OUT/") || fail "gcov report"
for n in r8 cov chk ini0 ini999; do $R compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "oracle vs $n"; done
$R selftest "$OUT/build_oracle/liboracle.so" "$OUT/fix_oracle" 2>&1 | tee "$OUT/selftest.log" || fail "selftest"
$R census "$OUT/fix_oracle" 2>&1 | tee "$OUT/census.txt" || fail "census"
$R uninit "$OUT/build_ini0/liboracle.so" "$OUT/build_ini999/liboracle.so" 2>&1 | tee "$OUT/uninit.txt" || fail "uninit"
$R coverage "$OUT"/mo_*.gcov 2>&1 | tee "$OUT/coverage.txt" || fail "coverage"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "fortran-support $(git -C "$FS" rev-parse HEAD)"
  sed 's/^/icon_source /' "$PV/icon_sources.sha256"
  sed 's/^/fortran_support_source /' "$PV/fortran_support_sources.sha256"
  $FC --version | head -1
  echo "flags $FLAGS -fPIC -cpp -ffree-line-length-none; controls + -fdefault-real-8 | + --coverage | + -fcheck=all | + -finit-integer=0 -finit-real=zero | + -finit-integer=999 -finit-real=inf"
  echo "preprocessor __NO_ICON_LES__, _OPENACC, _OPENMP, HAVE_FC_ATTRIBUTE_CONTIGUOUS undefined"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "python $($PY -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
  for n in oracle r8 cov chk ini0 ini999; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz)
} > "$OUT/manifest.txt"

if [ -d "$PV/banked/fixtures" ]; then   # a banked set must not move: its own inputs again, and freshly generated inputs
  $R fixtures "$OUT/build_oracle/liboracle.so" "$OUT/fix_bank" "$PV/banked/fixtures" > "$OUT/fix_bank.log" 2>&1 || fail "banked inputs"
  $R compare "$OUT/fix_bank" "$PV/banked/fixtures" || fail "banked inputs vs bank"
  $R compare "$OUT/fix_oracle" "$PV/banked/fixtures" || fail "fresh run vs banked"
else
  echo "RESULT no banked fixtures in this commit yet (first run)"
fi
if [ -s "$OUT/failures.txt" ]; then echo "SPPT_CORE_ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "SPPT_CORE_ORACLE_JOB_DONE $OUT"
