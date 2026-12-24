#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_tmx_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/logs/tmx-oracle-%j.out
#
# Build + run the compiled ICON AES TMX oracle (column routines; ForTress,
# CLAUDE.md RULE 6; .physics-validator/icon_oracle/aes_tmx/RULES.md).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <worktree> rev-parse HEAD) build_run_tmx_oracle.sbatch
# Builds (gfortran 10.2, -O0 -ffp-contract=off):
#   oracle : -O0 -ffp-contract=off       -> liboracle.so
#   r8     : oracle + -fdefault-real-8   -> control, outputs must be bitwise equal
#   cov    : oracle flags + --coverage   -> line/branch coverage of the fixtures
# Real ICON sources: mo_tmx_smagorinsky, mo_tmx_numerics, mo_aes_thermo, iconmath
# mo_math_utilities (tdma_solver_vec); verbatim extracts of mo_vdf_atmo and
# mo_nh_vert_interp_les (extract.py, sha-checked); framework stubs (stubs.f90).
set -euo pipefail

WT=${WT:-/burg-archive/glab/users/pg2328/_icon_tmx_wt}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
IM=$B/ext/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=$B/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
PV=$WT/.physics-validator/icon_oracle/aes_tmx
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=${OUT:-$B/out/tmx_${SLURM_JOB_ID:-manual}}

if [ -z "${DEV:-}" ]; then   # DEV=1: development build of the working tree, never banked
  [ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
  [ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
  [ -z "$(git -C "$WT" status --porcelain --untracked-files=no -- "$PV" "$WT/scripts/cluster/icon_physics")" ] || { echo "harness files dirty"; exit 2; }
fi
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
# compiled bytes must be the pinned commits' bytes, not local edits (codex round 3)
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
[ -z "$(git -C "$IM" status --porcelain --untracked-files=no)" ] || { echo "iconmath dirty"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
[ -z "$(git -C "$FS" status --porcelain --untracked-files=no)" ] || { echo "fortran-support dirty"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt ${EXPECT_SHA:-DEV}  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"
$PY "$PV/check_transcription.py" "$ICON/src/atm_phy_aes/tmx" | tee "$OUT/transcription.log"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 atm_phy_aes/mo_aes_thermo.f90
@im:mo_math_constants.f90 @im:mo_gridman_constants.f90 @im:mo_math_types.f90 @im:mo_math_utilities.F90
@im:mo_lib_loopindices.F90 @im:../interpolation/mo_lib_interpolation_scalar.F90 @im:../interpolation/mo_lib_intp_rbf.F90
atm_phy_aes/tmx/mo_surrogate_class.f90 @stubs atm_phy_aes/tmx/mo_tmx_time_integration_class.f90
atm_phy_aes/tmx/mo_tmx_numerics.f90 atm_phy_aes/tmx/mo_tmx_smagorinsky.f90
@x:tmx_vdf_atmo_x.f90 @x:tmx_vert_interp_les_x.f90
shr_horizontal/mo_icon_interpolation_scalar.f90 shr_horizontal/mo_intp_rbf.f90 @x:tmx_vdf_atmo_h_x.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/tmx_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$B/ext/fortran-support" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod -I$FSM -I$ICON/src/include"
  for s in $SRCS; do
    case $s in
      @stubs) $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o" ;;
      @im:*) f=${s#@im:}; $FC $cf -c "$IM/src/support/$f" -o "$O/obj/$(basename "${f%.*}").o" ;;
      @x:*) f=${s#@x:}; $FC $cf -c "$OUT/extract/$f" -o "$O/obj/${f%.*}.o" ;;
      *) (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC $cf -I"$OUT/extract" -c "$PV/oracle_horizontal.f90" -o "$O/obj/oracle_horizontal.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"
[ "${BUILD_ONLY:-}" = 1 ] && exit 0

{ echo "worktree_sha ${EXPECT_SHA:-DEV}"; echo "icon_sha $ICON_SHA"; echo "iconmath_sha $IM_SHA"; $FC --version | head -1
  echo "fortran-support $(git -C "$B/ext/fortran-support" rev-parse HEAD)"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build/tmx_$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"

for n in oracle r8 cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build/tmx_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n exit $?"
  cat "$OUT/fix_$n.log"
  $PY "$PV/run_oracle.py" fixtures-stage2 "$OUT/build/tmx_$n/liboracle.so" "$OUT/stage2_$n" 2>&1 | tee "$OUT/stage2_$n.log" || fail "stage 2 fixtures $n"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "compare oracle vs r8"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "compare oracle vs cov"
export PYTHONPATH=$WT/src:$WT$(printf ':%s' "$WT"/packages/*) JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1
for n in oracle r8 cov; do
  $PY "$PV/horizontal.py" "$OUT/build/tmx_$n/liboracle.so" "$OUT/horizontal_$n" 2>&1 | tee "$OUT/horizontal_$n.log" || fail "horizontal fixtures $n"
done
for n in r8 cov; do
  $PY "$PV/run_oracle.py" compare "$OUT/horizontal_oracle" "$OUT/horizontal_$n" 2>&1 | tee "$OUT/compare_horizontal_$n.log" || fail "horizontal oracle vs $n"
done
for d in fix:. stage2:stage2; do   # the banked column outputs must not move
  $PY "$PV/run_oracle.py" compare "$OUT/${d%%:*}_oracle" "$PV/banked/${d##*:}" 2>&1 | tail -1 | tee -a "$OUT/compare_banked.log" | grep BITWISE || fail "banked ${d%%:*} moved"
done
for n in r8 cov; do
  $PY "$PV/run_oracle.py" compare "$OUT/stage2_oracle" "$OUT/stage2_$n" 2>&1 | tee "$OUT/compare_stage2_$n.log" || fail "stage 2 oracle vs $n"
done
(cd "$OUT/build/tmx_cov/obj" && for f in mo_tmx_smagorinsky mo_tmx_numerics tmx_vdf_atmo_x tmx_vert_interp_les_x tmx_vdf_atmo_h_x mo_math_utilities oracle_wrapper oracle_horizontal; do
   $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || true; done; cp -f ./*.gcov "$OUT/" 2>/dev/null || true)
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
