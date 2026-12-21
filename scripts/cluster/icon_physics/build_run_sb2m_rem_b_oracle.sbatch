#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_sb2m_rem_b
#SBATCH --output=sb2m-rem-b-%j.out
#
# sbatch --export=ALL,EXPECT_SHA="$(git rev-parse HEAD)" build_run_sb2m_rem_b_oracle.sbatch
set -euo pipefail

WT=/burg-archive/glab/users/pg2328/_icon_2mom-rem-b_wt
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/sb2m
REM=$PV/rem_b
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
FC=/usr/bin/gfortran
CC=/usr/bin/gcc
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
OUT=$B/sb2m_rem_b/out/${SLURM_JOB_ID:-manual}
FLAGS=(-O0 -ffp-contract=off)
SRCS=(shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
      physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
      atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
      shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
      atm_phy_schemes/mo_reff_types.f90 atm_phy_schemes/mo_2mom_mcrph_types.f90
      configure_model/mo_2mom_mcrph_config.f90 atm_phy_schemes/mo_2mom_mcrph_config_default.f90
      atm_phy_schemes/mo_2mom_mcrph_setup.f90 atm_phy_schemes/mo_2mom_mcrph_dmin_wetgrowth.f90
      atm_phy_schemes/mo_2mom_mcrph_util.f90 atm_phy_schemes/mo_2mom_mcrph_processes.f90
      atm_phy_schemes/mo_2mom_mcrph_main.f90 atm_phy_schemes/mo_2mom_prepare.f90
      atm_phy_schemes/mo_2mom_mcrph_driver.f90)

check_sources() {
  [[ -n ${EXPECT_SHA:-} ]] || { echo "EXPECT_SHA not set"; return 2; }
  [[ $(git -C "$WT" rev-parse HEAD) = "$EXPECT_SHA" ]] || { echo "worktree HEAD != EXPECT_SHA"; return 2; }
  [[ -z $(git -C "$WT" status --porcelain -- "$PV" "$WT/scripts/cluster/icon_physics") ]] ||
    { echo "harness files dirty"; return 2; }
}

check_icon() {
  [[ $(git -C "$ICON" rev-parse HEAD) = "$ICON_SHA" ]] || { echo "ICON clone not at $ICON_SHA"; return 2; }
  [[ -z $(git -C "$ICON" status --porcelain --untracked-files=no) ]] ||
    { echo "ICON clone has local edits"; return 2; }
  local d
  for d in fortran-support iconmath; do
    [[ $(git -C "$B/ext/$d" rev-parse HEAD) = "$(git -C "$ICON" rev-parse "HEAD:externals/$d")" ]] ||
      { echo "$d not at ICON gitlink"; return 2; }
    [[ -z $(git -C "$B/ext/$d" status --porcelain --untracked-files=no) ]] ||
      { echo "$d has local edits"; return 2; }
  done
}

build_libraries() {
  # A new output directory isolates this build from concurrent jobs and stale objects.
  mkdir -p "$(dirname "$OUT")"
  mkdir "$OUT"
  mkdir -p "$OUT/mod" "$OUT/obj" "$OUT/access" "$OUT/fixtures" "$OUT/run"
  "$CMAKE" -S "$B/ext/fortran-support" -B "$OUT/fs" -DCMAKE_Fortran_COMPILER="$FC" -DCMAKE_C_COMPILER="$CC" \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="${FLAGS[*]}" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$OUT/fs_cmake.log"
  "$CMAKE" --build "$OUT/fs" -j "${SLURM_CPUS_PER_TASK:-4}" > "$OUT/fs_build.log"

  local cf=("${FLAGS[@]}" -fPIC "-J$OUT/mod" "-I$OUT/mod" "-I$OUT/fs/src/mod" "-I$CONDA/include" "-I$ICON/src/include")
  local link=(-shared -Wl,-Bsymbolic)
  local libs=("$OUT/fs/src/libfortran-support.a" "-L$CONDA/lib" -lnetcdff "-Wl,-rpath,$CONDA/lib")
  local s wrapper obj module original copy diff_status
  local access_objects=()
  "$FC" "${cf[@]}" -c "$B/ext/iconmath/src/support/mo_math_constants.f90" -o "$OUT/obj/mo_math_constants.o"
  "$FC" "${cf[@]}" -c "$PV/stubs.f90" -o "$OUT/obj/stubs.o"
  for s in "${SRCS[@]}"; do
    "$FC" "${cf[@]}" -cpp -ffree-line-length-none -c "$ICON/src/$s" -o "$OUT/obj/$(basename "$s" .f90).o"
  done
  for wrapper in "$REM"/wrapper_*.f90; do
    [[ -f $wrapper && $wrapper != *_acc.f90 ]] || continue
    "$FC" "${cf[@]}" -c "$wrapper" -o "$OUT/obj/$(basename "$wrapper" .f90).o"
  done
  "$FC" "${link[@]}" -o "$OUT/liboracle.so" "$OUT"/obj/*.o "${libs[@]}"

  for module in setup dmin_wetgrowth util; do
    original=$ICON/src/atm_phy_schemes/mo_2mom_mcrph_$module.f90
    copy=$OUT/access/mo_2mom_mcrph_${module}_acc.f90
    sed -e '0,/^\s*PRIVATE\s*$/s//  PUBLIC/' -e 's/\bMODULE \(mo_2mom_mcrph_[a-z_]*\)\b/MODULE \1_acc/I' \
      "$original" > "$copy"
    # Check both declaration boundaries and prove no other bytes changed.
    grep -ixq "MODULE mo_2mom_mcrph_${module}_acc" "$copy"
    grep -ixq "END MODULE mo_2mom_mcrph_${module}_acc" "$copy"
    sed -e '0,/^  PUBLIC$/s//  PRIVATE/' \
        -e "s/^\(\(END \)\?MODULE mo_2mom_mcrph_$module\)_acc$/\1/I" "$copy" | cmp "$original" -
    diff_status=0
    diff -u --label "$(basename "$original")" --label "$(basename "$copy")" "$original" "$copy" \
      > "$OUT/access/$module.diff" || diff_status=$?
    [[ $diff_status = 1 ]]
    (cd "$OUT/access" && sha256sum "$(basename "$copy")") > "$OUT/access/$module.sha256"
    obj=$OUT/access/mo_2mom_mcrph_${module}_acc.o
    "$FC" "${cf[@]}" -cpp -ffree-line-length-none -c "$copy" -o "$obj"
    access_objects+=("$obj")
  done
  for wrapper in "$REM"/wrapper_*_acc.f90; do
    [[ -f $wrapper && -f ${wrapper%_acc.f90}.f90 ]] || continue
    obj=$OUT/access/$(basename "$wrapper" .f90).o
    "$FC" "${cf[@]}" -c "$wrapper" -o "$obj"
    access_objects+=("$obj")
  done
  "$FC" "${link[@]}" -o "$OUT/libaccess.so" "$OUT"/obj/*.o "${access_objects[@]}" "${libs[@]}"

  {
    echo "worktree_sha $(git -C "$WT" rev-parse HEAD)"
    echo "icon_sha $ICON_SHA"
    "$FC" --version | sed -n '1p'
    ldd --version | sed -n '1p'
    for module in fortran-support iconmath; do
      echo "$module $(git -C "$B/ext/$module" rev-parse HEAD)"
    done
    echo "flags ${FLAGS[*]}"
    (cd "$OUT" && sha256sum liboracle.so libaccess.so)
  } > "$OUT/manifest.txt"
}

generate_fixtures() {
  local stage=$1 dest=$2
  export PYTHONPATH="$WT/packages/core${PYTHONPATH:+:$PYTHONPATH}"
  (cd "$OUT/run" && PYTHONDONTWRITEBYTECODE=1 "$PY" "$REM/run_$stage.py" fixtures \
      "$OUT/liboracle.so" "$OUT/libaccess.so" "$dest")
}

verify_banks() {
  local runner stage dest f stage_failed failed=0
  for runner in "$REM"/run_*.py; do
    [[ -f $runner ]] || continue
    stage=${runner##*/run_}
    stage=${stage%.py}
    [[ -f $REM/wrapper_$stage.f90 ]] || continue
    dest=$OUT/fixtures/$stage
    if ! generate_fixtures "$stage" "$dest"; then
      echo "GATE FAILED: fixtures $stage"
      failed=1
      continue
    fi
    stage_failed=0
    for f in "$REM/banked/$stage"/"${stage}_"*.npz; do
      cmp "$f" "$dest/${f##*/}" || stage_failed=1
    done
    for f in "$dest"/"${stage}_"*.npz; do
      cmp "$f" "$REM/banked/$stage/${f##*/}" || stage_failed=1
    done
    if ((stage_failed)); then
      echo "GATE FAILED: banked $stage fixtures differ"
      failed=1
    else
      echo "RESULT $stage banked fixtures reproduced byte-identical"
    fi
  done
  if ((failed)); then return 1; fi
}

main() {
  trap 'rc=$?; if ((rc)); then echo "ORACLE_JOB_FAILED $OUT"; fi' EXIT
  check_sources
  check_icon
  build_libraries
  verify_banks
  echo "ORACLE_JOB_DONE $OUT"
}

if [[ ${BASH_SOURCE[0]} == "$0" ]]; then
  main
fi
