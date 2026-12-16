#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --job-name=icon_turb_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/logs/turb-oracle-%j.out
#
# Build + run the compiled ICON COSMO turbulence oracle (turbtran/turbdiff/vertdiff,
# inwp_turb=icosmo; ForTress, CLAUDE.md RULE 6).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <worktree> rev-parse HEAD) build_run_turb_oracle.sbatch
# Builds (gfortran 10.2, -O0 -ffp-contract=off):
#   oracle : -O0 -ffp-contract=off       -> liboracle.so
#   r8     : oracle + -fdefault-real-8   -> control, must be bitwise equal
#   cov    : oracle flags + --coverage   -> branch coverage of the fixtures
# ICON has no standalone driver for this scheme, so the fixtures are synthetic (vote V4).
# BUILD_ONLY=1 stops after the builds.  DBG=1 builds only a debug library (bounds checks,
# sNaN-initialised locals) for uninitialised-read hunts, then exits.
set -euo pipefail

WT=${WT:-/burg-archive/glab/users/pg2328/_icon_turb_wt}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/turbdiff
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
GCC=/burg/opt/gcc-10.2.0   # gfortran 8.5 (graupel oracles) rejects turb_utilities CONTIGUOUS pointer targets
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"   # ICON config/dkrz/levante.gcc sets no -fdefault-real-8
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"   # control: the graupel oracles' flag
OUT=$B/out/turb_${SLURM_JOB_ID:-manual}

if [ -z "${DEV:-}" ]; then
  [ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
  [ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
  [ -z "$(git -C "$WT" status --porcelain -- "$PV" "$WT/scripts/cluster/icon_physics")" ] || { echo "harness files dirty"; exit 2; }
fi
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
mkdir -p "$OUT"
echo "node $(hostname)  wt ${EXPECT_SHA:-DEV}  icon $ICON_SHA  $($FC --version | head -1)"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
@mo_math_constants atm_phy_schemes/mo_lookup_tables_constants.f90
configure_model/mo_turbdiff_config.f90 lnd_phy_schemes/sfc_flake_data.f90 @stubs
atm_phy_schemes/turb_utilities.f90 atm_phy_schemes/turb_vertdiff.f90
atm_phy_schemes/turb_diffusion.f90 atm_phy_schemes/turb_transfer.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$B/build/turb_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$B/ext/fortran-support" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -J$O/mod -I$O/mod -I$FSM"
  for s in $SRCS; do
    case $s in
      @stubs) $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o" ;;
      @mo_math_constants) $FC $cf -c "$B/ext/iconmath/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o" ;;
      *) (cd "$O/obj" && $FC $cf -cpp -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
if [ -n "${DBG:-}" ]; then build dbg "$FLAGS_ORACLE -g -fbacktrace -fcheck=all -finit-real=snan -ffpe-trap=invalid,zero,overflow"; exit 0; fi
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"
[ "$(sha256sum < "$B/build/turb_oracle/liboracle.so")" = "$(sha256sum < "$B/build/turb_r8/liboracle.so")" ] \
  && echo "r8 control: liboracle.so byte-identical to oracle" || echo "r8 control: binaries differ"
[ -n "${BUILD_ONLY:-}" ] && exit 0

{ echo "worktree_sha ${EXPECT_SHA:-DEV}"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  echo "fortran-support $(git -C "$B/ext/fortran-support" rev-parse HEAD)"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "glibc $(ldd --version | head -1)"; } > "$OUT/provenance.txt"

cd "$OUT"
export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu
export PYTHONPATH=$WT/src$(for d in "$WT"/packages/*/; do printf ":%s" "${d%/}"; done)
$PY "$PV/run_oracle.py" --lib "$B/build/turb_oracle/liboracle.so" --out "$OUT" --tag oracle
$PY "$PV/run_oracle.py" --lib "$B/build/turb_r8/liboracle.so" --out "$OUT/r8" --tag r8 --compare "$OUT"
$PY "$PV/run_oracle.py" --lib "$B/build/turb_cov/liboracle.so" --out "$OUT/cov" --tag cov
# mutant controls: a one-ULP change and a byte-only change (+0.0 -> -0.0) to one banked
# output must each exit with exactly EXIT_MISMATCH (10); the undefined-element sentinel
# planted in tcm (which ICON always writes) must exit with exactly EXIT_NONFINITE (11)
mutant() {  # mutant <name> <file> <key> <python expression on array x> <expected exit>
  rm -rf "$OUT/mut_$1" && mkdir -p "$OUT/mut_$1" && cp -r "$OUT/calls" "$OUT/mut_$1/calls"
  $PY -c "import numpy as np, sys; f=sys.argv[1]; d=dict(np.load(f)); x=d['$3']; $4; np.savez(f, **d)" "$OUT/mut_$1/calls/$2"
  set +e; $PY "$PV/run_oracle.py" --out "$OUT/mut_$1" --tag "mut_$1" --compare "$OUT"; rc=$?; set -e
  [ "$rc" = "$5" ] && echo "mutant $1: exit $5 as required" || { echo "mutant $1 FAILED: exit $rc"; exit 3; }
}
mutant ulp 15_vertdiff.npz out_t_tens 'x[0,-1]=np.nextafter(x[0,-1], np.inf)' 10
mutant negzero 15_vertdiff.npz out_qc_tens 'i=np.flatnonzero(x.view(np.uint64)==0)[0]; x.flat[i]=-0.0' 10
mutant sentinel 16_turbtran.npz out_tcm 'x.view(np.uint64)[0]=0x7FF8DEADBEEF0001' 11
mutant zvari 02_turbdiff.npz out_zvari 'x.view(np.uint64)[0,0,1]=0x7FF8DEADBEEF0001' 11
mutant shape 02_turbdiff.npz out_tke 'd["out_tke"]=x[:, :-1]' 11
# a bank truncated consistently (last call dropped from files and manifest) compared with
# itself must exit 11
rm -rf "$OUT/mut_trunc" && mkdir -p "$OUT/mut_trunc" && cp -r "$OUT/calls" "$OUT/mut_trunc/calls"
$PY -c "import json, sys, pathlib; d=pathlib.Path(sys.argv[1]); j=json.loads((d/'calls.json').read_text()); (d/j['calls'].pop()['file']).unlink(); (d/'calls.json').write_text(json.dumps(j))" "$OUT/mut_trunc/calls"
set +e; $PY "$PV/run_oracle.py" --out "$OUT/mut_trunc" --tag mut_trunc --compare "$OUT/mut_trunc"; rc=$?; set -e
[ "$rc" = 11 ] && echo "mutant trunc: exit 11 as required" || { echo "mutant trunc FAILED: exit $rc"; exit 3; }
( cd "$B/build/turb_cov/obj" && for f in turb_transfer turb_diffusion turb_vertdiff turb_utilities; do
    "$GCC/bin/gcov" -b -c -o . "$ICON/src/atm_phy_schemes/$f.f90" > "$OUT/gcov_$f.log" 2>&1; done
  mkdir -p "$OUT/gcov" && cp -f ./*.gcov "$OUT/gcov/" 2>/dev/null || true )
$PY "$PV/uncovered.py" "$OUT/gcov" > "$OUT/UNCOVERED.txt"
grep "^TOTAL UNCOVERED" "$OUT/UNCOVERED.txt"
echo "DONE $OUT"
