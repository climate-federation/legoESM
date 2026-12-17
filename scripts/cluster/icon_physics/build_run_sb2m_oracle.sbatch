#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_sb2m_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/sb2m/logs/oracle-%j.out
#
# Build + run the compiled ICON 2-moment (Seifert-Beheng) oracle (ForTress, CLAUDE.md RULE 6).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <worktree> rev-parse HEAD) build_run_sb2m_oracle.sbatch
# Builds (system gfortran 8.5, -O0 -ffp-contract=off):
#   oracle : no -fdefault-real-8 (ICON's own build configs never set it; vote V1)
#   r8     : -fdefault-real-8 control (default-real literals promoted)
# Fixtures (iicephase=1 default config) on both; iicephase=0 control on the oracle build
# (warm-domain check: the ice branch must be a no-op on the warm ice-free fixtures, and must
# change the S5 whole-call ice fixtures mcrph_ice_*).
set -euo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_sb2m_wt
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
S=$B/sb2m
PV=$WT/.physics-validator/icon_oracle/sb2m
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
FC=/usr/bin/gfortran; CC=/usr/bin/gcc
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
OUT=$S/out/${SLURM_JOB_ID:-manual}
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" "$WT/scripts/cluster/icon_physics")" ] || { echo "harness files dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no)" ] || { echo "ICON clone has local edits"; exit 2; }
for d in fortran-support iconmath; do   # externals must sit at ICON's gitlink and be clean
  [ "$(git -C "$B/ext/$d" rev-parse HEAD)" = "$(git -C "$ICON" rev-parse "HEAD:externals/$d")" ] || { echo "$d not at ICON gitlink"; exit 2; }
  [ -z "$(git -C "$B/ext/$d" status --porcelain --untracked-files=no)" ] || { echo "$d has local edits"; exit 2; }
done
[ -d "$B/ext/fortran-support" ] || { echo "fortran-support not pinned in $B/ext"; exit 2; }
mkdir -p "$OUT"; : > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
atm_phy_schemes/mo_reff_types.f90
atm_phy_schemes/mo_2mom_mcrph_types.f90 configure_model/mo_2mom_mcrph_config.f90
atm_phy_schemes/mo_2mom_mcrph_config_default.f90 atm_phy_schemes/mo_2mom_mcrph_setup.f90
atm_phy_schemes/mo_2mom_mcrph_dmin_wetgrowth.f90 atm_phy_schemes/mo_2mom_mcrph_util.f90
atm_phy_schemes/mo_2mom_mcrph_processes.f90 atm_phy_schemes/mo_2mom_mcrph_main.f90
atm_phy_schemes/mo_2mom_prepare.f90 atm_phy_schemes/mo_2mom_mcrph_driver.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1   # job-private: concurrent jobs cannot swap libraries
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$B/ext/fortran-support" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="-O0 -ffp-contract=off" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -J$O/mod -I$O/mod -I$FSM -I$CONDA/include -I$ICON/src/include"
  $FC $cf -c "$B/ext/iconmath/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o"
  for s in $SRCS; do
    $FC $cf -cpp -ffree-line-length-none -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o"
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic -o "$O/liboracle.so" "$O"/obj/*.o "$FSL" \
    -L"$CONDA/lib" -lnetcdff -Wl,-rpath,"$CONDA/lib"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "-O0 -ffp-contract=off"
build r8 "-O0 -ffp-contract=off -fdefault-real-8 -fdefault-double-8"

# job-private run dir holding ICON's release D_min file under the name init reads (votes V42/V45);
# hail fails the file's attribute check and ICON generates + writes its own table here (unused,
# itype_shedding_gh = 0, V46)
RUN=$OUT/run; mkdir -p "$RUN"; cp -L "$ICON/data/dmin_wetgrowth_lookup.nc" "$RUN/dmin_wetgrowth_lookup.nc"
cd "$RUN"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  for d in fortran-support iconmath; do echo "$d $(git -C "$B/ext/$d" rev-parse HEAD)"; done
  echo "glibc $(ldd --version | head -1)"
  echo "run dir $RUN (two_moment_mcrph_init reads dmin_wetgrowth_lookup.nc here, vote V45): copy of $ICON/data/dmin_wetgrowth_lookup.nc -> $(readlink "$ICON/data/dmin_wetgrowth_lookup.nc") sha256 $(sha256sum "$RUN/dmin_wetgrowth_lookup.nc" | cut -d' ' -f1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle r8; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"

export PYTHONPATH=$WT/packages/core
$PY "$PV/run_oracle.py" fixtures "$OUT/build/oracle/liboracle.so" "$OUT/fix_oracle" || fail "fixtures oracle"
# every banked fixture (stage 1, S2 groups, S3, S4) must be reproduced byte-identical by this build (V70)
for f in "$PV"/banked/fixtures/*.npz; do
  cmp "$f" "$OUT/fix_oracle/$(basename "$f")" || fail "banked $(basename "$f") not reproduced byte-identical"
done
echo "RESULT banked fixtures reproduced: $(ls "$PV"/banked/fixtures/*.npz | wc -l) files checked (cmp byte-identical, s2_* included)"
echo "run dir after the fixtures: $(ls "$RUN" | tr '\n' ' ')" | tee -a "$OUT/manifest.txt"
$PY "$PV/run_oracle.py" fixtures "$OUT/build/r8/liboracle.so" "$OUT/fix_r8" || fail "fixtures r8"
$PY "$PV/run_oracle.py" fixtures "$OUT/build/oracle/liboracle.so" "$OUT/fix_warm0" --iicephase 0 || fail "fixtures iicephase0"
# r8 vs oracle: recorded (default-real literal effect), not gating
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || true
# warm-domain control: gating (stage-1 scope rests on it); the S5 whole-call ice fixtures
# mcrph_ice_* legitimately differ and are left out here (vote V75) ...
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_warm0" --skip mcrph_ice 2>&1 | tee "$OUT/compare_warm0.log" || fail "iicephase 1 vs 0 not bitwise on warm fixtures"
# ... and must show the ice block live (same inputs, finite, tk or q_v changed)
for f in mcrph_ice_dt30.npz mcrph_ice_dt60.npz; do
  $PY "$PV/run_oracle.py" switch_live "$OUT/fix_oracle" "$OUT/fix_warm0" --file $f | tee -a "$OUT/compare_warm0.log" || fail "iicephase switch inert on $f"
done
# positive control: on cold columns with seeded ice the switch must change tk or q_v (same inputs)
$PY "$PV/run_oracle.py" fixtures "$OUT/build/oracle/liboracle.so" "$OUT/cold1" --cold || fail "cold iicephase1"
$PY "$PV/run_oracle.py" fixtures "$OUT/build/oracle/liboracle.so" "$OUT/cold0" --cold --iicephase 0 || fail "cold iicephase0"
$PY "$PV/run_oracle.py" compare "$OUT/cold1" "$OUT/cold0" > "$OUT/compare_cold.log" 2>&1 || true
$PY "$PV/run_oracle.py" switch_live "$OUT/cold1" "$OUT/cold0" | tee -a "$OUT/compare_cold.log" || fail "iicephase switch inert on cold seeded-ice columns"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
