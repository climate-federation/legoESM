#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_sb2m_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_build/build/oracle-rem-a-%j.out
# Build the rem-a oracle against pinned ICON and the existing sb2m object list.
set -euo pipefail
WT=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_wt
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
S=/burg-archive/glab/users/pg2328/_icon_2mom-rem-a_build/build
PV=$WT/.physics-validator/icon_oracle/sb2m
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
FC=/usr/bin/gfortran; CC=/usr/bin/gcc
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
OUT=$S/oracle-${SLURM_JOB_ID:-manual}
mkdir -p "$OUT/tmp"
export TMPDIR="$OUT/tmp" PYTHONDONTWRITEBYTECODE=1
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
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
  mkdir -p "$O/mod" "$O/obj"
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
    local source="$ICON/src/$s"
    if [[ $s == */mo_2mom_mcrph_processes.f90 ]]; then
      # Only accessibility changes in this scratch copy. The compiled routine bodies are pinned.
      sed '/^  PUBLIC :: q_crit$/a\  PUBLIC :: init_onishi, eddy_dissipation_rate, kturb_onishi_au, kturb_onishi_ac, ice_nucleation_het_hdcp2\n  PUBLIC :: sedi_icon_core, sedi_icon_box_core, sedi_icon_core_lwf, sedi_icon_box_core_lwf' \
        "$source" > "$O/mo_2mom_mcrph_processes.f90"
      "$PY" - "$source" "$O/mo_2mom_mcrph_processes.f90" <<'PYTHON'
import sys
from pathlib import Path

original, scratch = (Path(path).read_bytes().splitlines(keepends=True) for path in sys.argv[1:])
index = 0
public_added = 0
for line in scratch:
    if index < len(original) and line == original[index]:
        index += 1
    elif line.startswith(b"  PUBLIC :: ") and all(
        ident.strip().isascii() and ident.strip().replace(b"_", b"a").isalnum()
        for ident in line.removeprefix(b"  PUBLIC :: ").split(b",")
    ):
        public_added += 1
    else:
        raise SystemExit("GATE FAILED: scratch processes.f90 contains a non-PUBLIC change")
if index != len(original) or not public_added:
    raise SystemExit("GATE FAILED: scratch processes.f90 must preserve all pinned source lines")
print(f"RESULT processes.f90 scratch check: {public_added} PUBLIC lines added")
PYTHON
      sed -n '/TYPE(dep_imm_coeffs), PARAMETER :: hdcp2_nuc_coeffs/,/bet_dep = 2.0341_wp) \/)/p' \
        "$source" > "$O/hdcp2_nuc_coeffs.inc"
      source="$O/mo_2mom_mcrph_processes.f90"
      cf="$cf -I$ICON/src/atm_phy_schemes"
    fi
    if [[ $s == */mo_2mom_mcrph_driver.f90 ]]; then
      # RULE 6: the implicit call site otherwise reads an unset INTENT(OUT)
      # element below q_crit. Pin both scratch arrays before each call.
      "$PY" - "$source" "$O/mo_2mom_mcrph_driver.f90" <<'PYTHON'
import sys
from pathlib import Path

source, scratch = map(Path, sys.argv[1:])
lines = source.read_text().splitlines(keepends=True)
pins = {"graupel": "vg_sedl_now", "hail": "vh_sedl_now"}
for species, velocity in pins.items():
    at, = (i for i, line in enumerate(lines) if f"CALL sedi_vel_lwf({species}," in line)
    lines.insert(at, f"          {velocity}(:) = 0.0_wp\n")
scratch.write_text("".join(lines))
print("RESULT driver.f90 scratch check: 2 liquid velocity initializations added at call sites")
PYTHON
      source="$O/mo_2mom_mcrph_driver.f90"
    fi
    $FC $cf -cpp -ffree-line-length-none -c "$source" -o "$O/obj/$(basename "$s" .f90).o"
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC $cf -I"$O" -c "$PV/oracle_wrapper_rem_a.f90" -o "$O/obj/oracle_wrapper_rem_a.o"
  $FC -shared -Wl,-Bsymbolic -o "$O/liboracle.so" "$O"/obj/*.o "$FSL" \
    -L"$CONDA/lib" -lnetcdff -Wl,-rpath,"$CONDA/lib"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "-O0 -ffp-contract=off"
RUN=$OUT/run
mkdir -p "$RUN"
cp -L "$ICON/data/dmin_wetgrowth_lookup.nc" "$RUN/dmin_wetgrowth_lookup.nc"
cd "$RUN"
{
  echo "worktree_base $EXPECT_SHA"
  echo "icon_sha $ICON_SHA"
  "$FC" --version | head -1
  ldd --version | head -1
  for d in fortran-support iconmath; do echo "$d $(git -C "$B/ext/$d" rev-parse HEAD)"; done
  echo "input hashes"
  sha256sum "$PV/oracle_wrapper_rem_a.f90" "$PV/run_oracle_rem_a.py" "$WT/scripts/cluster/icon_physics/build_run_sb2m_rem_a_oracle.sbatch" "$RUN/dmin_wetgrowth_lookup.nc"
  sha256sum "$PV/run_oracle_rem_a_lwf.py"
  echo "oracle library hash"
  sha256sum "$OUT/build/oracle/liboracle.so"
} > "$OUT/provenance.txt"
export PYTHONPATH="$WT/packages/core"
"$PY" "$PV/run_oracle_rem_a.py" "$OUT/build/oracle/liboracle.so" "$OUT/fixtures"
"$PY" "$PV/run_oracle_rem_a.py" "$OUT/build/oracle/liboracle.so" "$OUT/fixtures_lwf" --lwf-only
(cd "$OUT/fixtures" && sha256sum -- *.npz) > "$OUT/MANIFEST_rem_a.txt"
(cd "$OUT/fixtures_lwf" && sha256sum -- *.npz) > "$OUT/MANIFEST_rem_a_lwf.txt"
echo "REM_A_ORACLE_DONE $OUT"
