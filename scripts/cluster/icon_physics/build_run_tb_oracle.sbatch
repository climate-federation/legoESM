#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_tb_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_tb_oracle_build/logs/oracle-%j.out
#
# Build + run the compiled ICON Tiedtke-Bechtold convection oracle (ForTress, CLAUDE.md RULE 6).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <worktree> rev-parse HEAD) build_run_tb_oracle.sbatch
# Builds (system gfortran 8.5, -O0 -ffp-contract=off): oracle (-fdefault-real-8), noflag (control,
# without it), cov (oracle flags + --coverage).  Runs every fixture arm on all three, compares
# oracle vs noflag and oracle vs cov bitwise, writes gcov branch coverage of the convection files.
set -euo pipefail
WT=${WT:-/burg-archive/glab/users/pg2328/_icon_tb_wt}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=${B:-/burg/glab/users/pg2328/_icon_tb_oracle_build}
PV=$WT/.physics-validator/icon_oracle/tiedtke_bechtold
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
FC=/usr/bin/gfortran
OUT=$B/out/${SLURM_JOB_ID:-manual}
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- "$PV" "$WT/scripts/cluster/icon_physics")" ] || { echo "harness files dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"
S=$ICON/src
SRCS="$S/shared/mo_kind.f90 $S/shared/mo_impl_constants_grf.f90 $S/shared/mo_impl_constants.f90
STUBS $S/shared/mo_time_base.f90 $S/atm_phy_nwp/mo_nwp_parameters.f90
$S/configure_model/mo_nwp_tuning_config.f90 $S/atm_phy_schemes/mo_cuparameters.f90
$S/atm_phy_schemes/mo_cufunctions.f90 $S/atm_phy_schemes/mo_adjust.f90 $S/atm_phy_schemes/mo_cuinit.f90
$S/atm_phy_schemes/mo_cuascn.f90 $S/atm_phy_schemes/mo_cudescn.f90 $S/atm_phy_schemes/mo_cuflxtends.f90
$S/atm_phy_schemes/mo_cucalclpi.f90 $S/atm_phy_schemes/mo_cucalclfd.f90 $S/atm_phy_schemes/mo_cumaster.f90
$PV/oracle_wrapper.f90"
build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$B/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $PY "$PV/make_stubs.py" "$S" "$O/stubs.f90"
  for s in $SRCS; do
    [ "$s" = STUBS ] && s=$O/stubs.f90
    $FC $flags -cpp -fPIC -ffree-line-length-none -J"$O/mod" -I"$O/mod" -I"$S/include" -c "$s" -o "$O/obj/$(basename "$s" .f90).o"
  done
  $FC $flags -shared -Wl,-Bsymbolic -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16) flags='$flags'"
}
build oracle "-O0 -ffp-contract=off -fdefault-real-8"
# instrumented: write-only stage dumps around the CUMASTRN callees (instrument.py)
$PY "$PV/instrument.py" "$S/atm_phy_schemes/mo_cumaster.f90" "$B/mo_cumaster_instr.f90" "$B/tb_dump.f90"
SRCS0=$SRCS
SRCS=$(echo "$SRCS0" | sed "s#$S/atm_phy_schemes/mo_cumaster.f90#$B/tb_dump.f90 $B/mo_cumaster_instr.f90#")
build instr "-O0 -ffp-contract=off -fdefault-real-8"
SRCS=$SRCS0
build noflag "-O0 -ffp-contract=off"
build cov "-O0 -ffp-contract=off -fdefault-real-8 --coverage"
export PYTHONPATH=$WT/packages/core
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  echo "glibc $(ldd --version | head -1)"; echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle noflag cov instr; do echo "lib_$n $(sha256sum "$B/build/$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"
for n in oracle noflag cov; do
  $PY "$PV/run_oracle.py" fixtures "$B/build/$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  tail -3 "$OUT/fix_$n.log"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_noflag" 2>&1 | tee "$OUT/compare_noflag.log" | tail -20 || fail "compare noflag"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" | tail -5 || fail "compare cov"
$PY "$PV/run_oracle.py" trace "$B/build/instr/liboracle.so" "$OUT/fix_oracle" "$OUT/trace" 2>&1 | tee "$OUT/trace.log" | tail -3 || fail "trace"
mkdir -p "$OUT/gcov"; cd "$OUT/gcov"
for f in mo_cumaster mo_cuinit mo_cuascn mo_cudescn mo_cuflxtends mo_adjust mo_cufunctions mo_cucalclpi mo_cucalclfd; do
  gcov -b -c -o "$B/build/cov/obj" "$S/atm_phy_schemes/$f.f90" > "gcov_$f.log" 2>&1 || true
done
grep -h "Lines executed\|Branches executed\|Taken at least once" gcov_*.log | head -40
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
