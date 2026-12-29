#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_utilphys_oracle
#
# Build + run the compiled ICON nwp_util_phys oracle (src/atm_phy_nwp/mo_util_phys.f90; ForTress,
# CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_util_phys/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#          build_run_nwp_util_phys_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off       -> liboracle.so (as ICON builds: no real promotion)
#   r8     : oracle + -fdefault-real-8   -> control: bitwise except at the two default-REAL sites,
#                                           which MUST differ (run_oracle.py compare-r8)
#   cov    : oracle flags + --coverage   -> line / branch coverage of the fixtures (must equal oracle bitwise)
# Real ICON sources compiled whole: mo_kind, mo_granules_kind, mo_granules_phys, mo_physical_constants,
# mo_lookup_tables_constants, mo_impl_constants(_grf), mo_thdyn_functions, mo_nwp_tuning_config,
# mo_util_phys; pinned externals: fortran-support mo_iconlib_kind, libiconmath mo_math_constants;
# byte-for-byte spans: set_qnc/qni/qnr/qns (extract.py); framework stubs: stubs.f90.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext          # externals at ICON's gitlinks (read only here)
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_util_phys
PV=$WT/.physics-validator/icon_oracle/nwp_util_phys
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=${OUT:-$B/out/${SLURM_JOB_ID:-manual}}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
# compiled bytes must be the pinned commits' bytes, not local edits
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
for d in fortran-support iconmath; do
  [ "$(git -C "$EXT/$d" rev-parse HEAD)" = "$(git -C "$ICON" rev-parse "HEAD:externals/$d")" ] || { echo "$d not at ICON gitlink"; exit 2; }
  [ -z "$(git -C "$EXT/$d" status --porcelain --untracked-files=no)" ] || { echo "$d has local edits"; exit 2; }
done
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
configure_model/mo_nwp_tuning_config.f90 @fs:mo_iconlib_kind.F90 @im:mo_math_constants.f90
@stubs @x:mo_2mom_mcrph_util.f90 atm_phy_nwp/mo_util_phys.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -ffree-line-length-none -J$O/mod -I$O/mod -I$ICON/src/include"
  for s in $SRCS; do
    case $s in
      @stubs) $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o" ;;
      @fs:*) f=${s#@fs:}; $FC $cf -c "$EXT/fortran-support/src/$f" -o "$O/obj/${f%.*}.o" ;;
      @im:*) f=${s#@im:}; $FC $cf -c "$EXT/iconmath/src/support/$f" -o "$O/obj/${f%.*}.o" ;;
      @x:*) f=${s#@x:}; $FC $cf -c "$OUT/extract/$f" -o "$O/obj/${f%.*}.o" ;;
      *) (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"
[ "${BUILD_ONLY:-}" = 1 ] && exit 0

for n in oracle r8 cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build/$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n exit $?"
  echo "== fixtures $n"; cat "$OUT/fix_$n.log"
done
$PY "$PV/run_oracle.py" compare-r8 "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "oracle vs r8"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "oracle vs cov"
$PY "$PV/run_oracle.py" selftest "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/selftest.log" || fail "selftest of the comparison gates"

(cd "$OUT/build/cov/obj" && for f in mo_util_phys mo_2mom_mcrph_util oracle_wrapper; do
   $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || true; done; cp -f ./*.gcov "$OUT/" 2>/dev/null || true)
$PY "$PV/run_oracle.py" coverage "$OUT/mo_util_phys.f90.gcov" "$OUT/mo_2mom_mcrph_util.f90.gcov" > "$OUT/coverage.txt" || fail "coverage listing"
cat "$OUT/coverage.txt"
objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/mo_util_phys.o" > "$OUT/objdump_mo_util_phys.txt"
$PY "$PV/run_oracle.py" minmax "$OUT/objdump_mo_util_phys.txt" > "$OUT/minmax_sites.txt" || fail "minmax listing"
tail -1 "$OUT/minmax_sites.txt"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  for d in fortran-support iconmath; do echo "$d $(git -C "$EXT/$d" rev-parse HEAD)"; done
  $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE -fPIC -cpp -ffree-line-length-none"; echo "flags_r8 $FLAGS_R8 -fPIC -cpp -ffree-line-length-none"
  echo "preprocessor __NO_ICON_LES__ undefined, _OPENACC undefined, __LOOP_EXCHANGE undefined"
  echo "glibc $(ldd --version | head -1)"
  echo "numpy $($PY -c 'import numpy; print(numpy.__version__)')"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  echo "tracer layouts banked: inwp_gscp 1, 2, 3, 4, 7, 8; not banked: 5, 6 (same code lines, other index values)"
  $PY "$PV/run_oracle.py" hashes "$OUT/fix_oracle"
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"

if ls "$PV"/banked/*.npz > /dev/null 2>&1; then   # the banked outputs must not move
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked" 2>&1 | tee "$OUT/compare_banked.log" | tail -3
  grep -q "RESULT compare BITWISE" "$OUT/compare_banked.log" || fail "fresh oracle run != banked fixtures"
else
  echo "RESULT banked: none in this commit yet (first run)"
fi
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
