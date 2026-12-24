#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_tkesv_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_tkesv/logs/oracle-%j.out
#
# Build + run the compiled ICON oracle of the TKESV turbulence scheme (mo_turb_tkesv.f90);
# ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_tkesv/RULES.md.
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#       build_run_tkesv_oracle.sbatch
# Sources: whole files of the pinned ICON commit (`git show`), mo_turb_tkesv.f90 in the
# variants of prepare.py; stubs.f90 stands in for mo_exception.  Builds (gfortran 10.2):
#   oracle : -O0 -g -ffp-contract=off   -> the banked fixtures
#   r8     : oracle + -fdefault-real-8  -> control: only the turb_tkesv cases with hdiv /= 0 may differ
#   lit    : oracle flags, literal :794 in working precision -> must equal r8 bitwise everywhere
#   cov    : oracle + --coverage        -> line / branch coverage; must equal oracle bitwise
#   instr  : counted MAX, MIN and MERGE masks + local arrays copied out; must equal oracle bitwise
# Result for banking: $OUT/bank.  If the worktree holds anything in banked/, the run must
# reproduce every .npz bitwise and the text files byte for byte, else ORACLE_JOB_FAILED.
# An empty banked/ fails too, unless FIRST_BANK=1 is exported.
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_tkesv
PV=$WT/.physics-validator/icon_oracle/nwp_tkesv
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
FLAGS="-O0 -g -ffp-contract=off"
OUT=$B/out/${SLURM_JOB_ID:-manual}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT exists (requeued job?): refusing to reuse old outputs"; exit 2; }
mkdir -p "$OUT/src" "$OUT/gcov" "$OUT/bank"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"
export PYTHONPATH=$WT/src:$WT$(printf ':%s' "$WT"/packages/*) JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1

ORDER="mo_kind.f90 mo_granules_kind.f90 mo_granules_phys.f90 mo_physical_constants.f90 mo_lookup_tables_constants.f90
mo_thdyn_functions.f90 mo_impl_constants_grf.f90 mo_impl_constants.f90 mo_turbdiff_config.f90 mo_data_tkesv.f90"
for f in shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90 \
         shared/mo_physical_constants.f90 atm_phy_schemes/mo_lookup_tables_constants.f90 \
         atm_phy_schemes/mo_thdyn_functions.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 \
         configure_model/mo_turbdiff_config.f90 atm_phy_schemes/mo_data_tkesv.f90 atm_phy_schemes/mo_turb_tkesv.f90; do
  git -C "$ICON" show "$ICON_SHA:src/$f" > "$OUT/src/$(basename "$f")"
done
$PY "$PV/prepare.py" "$OUT/src/mo_turb_tkesv.f90" "$OUT/src"

build() {  # build <name> <source variant> <flags>
  local O=$OUT/build_$1 V=$2 flags=$3 s
  mkdir -p "$O/mod" "$O/obj"
  cd "$O/obj"
  for s in $ORDER; do $FC $flags -fPIC -cpp -J"$O/mod" -c "$OUT/src/$s" -o "${s%.*}.o"; done
  $FC $flags -fPIC -cpp -J"$O/mod" -c "$PV/stubs.f90" -o stubs.o
  $FC $flags -fPIC -cpp -ffree-line-length-none -J"$O/mod" -c "$OUT/src/$V/mo_turb_tkesv.f90" -o mo_turb_tkesv.o
  $FC $flags -fPIC -cpp -ffree-line-length-none -J"$O/mod" -I"$OUT/src/$V" -c "$PV/oracle_wrapper.f90" -o oracle_wrapper.o
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" ./*.o
  cd "$OUT"
  echo "built $1: $(sha256sum "$O/liboracle.so" | cut -c1-16)  source=$V flags='$flags'"
}
build oracle oracle "$FLAGS"
build r8 oracle "$FLAGS -fdefault-real-8"
build lit lit "$FLAGS"
build cov oracle "$FLAGS --coverage"
build instr instr "$FLAGS"

{ echo "worktree_sha $EXPECT_SHA"; echo "job ${SLURM_JOB_ID:-manual}"; echo "icon_sha $ICON_SHA"
  $FC --version | head -1; echo "flags $FLAGS"; echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle r8 lit cov instr; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$OUT/src" && sha256sum ./*.f90 | sed 's|^|src |; s|\./||')
  (cd "$PV" && sha256sum prepare.py fixtures.py run_oracle.py oracle_wrapper.f90 stubs.f90 | sed 's/^/harness /')
  (cd "$PV/.." && sha256sum turbdiff/fixtures.py | sed 's/^/reused /')
} > "$OUT/manifest.txt"

R="$PY $PV/run_oracle.py"
for n in oracle r8 lit cov instr; do
  s=""; [ $n != instr ] || s=$OUT/src/sites.json
  $R fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" $s > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  if [ $n = oracle ]; then cat "$OUT/fix_$n.log"; else tail -4 "$OUT/fix_$n.log"; fi
done
echo "== control: oracle vs -fdefault-real-8";          $R compare --r8 "$OUT/fix_oracle" "$OUT/fix_r8" || fail "r8 control"
echo "== control: literal :794 in wp vs -fdefault-real-8"; $R compare "$OUT/fix_lit" "$OUT/fix_r8" || fail "literal control"
echo "== control: oracle vs --coverage build";         $R compare "$OUT/fix_oracle" "$OUT/fix_cov" || fail "cov"
echo "== control: oracle vs instrumented build";       $R compare "$OUT/fix_oracle" "$OUT/fix_instr" || fail "instr"
$R controls "$OUT/fix_oracle" "$OUT/fix_r8" "$OUT/planted" > "$OUT/controls.log" 2>&1 || fail "planted failures"
grep -E "RESULT (planted|unbroken)" "$OUT/controls.log" || true
$R guards "$OUT/build_cov/liboracle.so" || fail "guards"

(cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . mo_turb_tkesv.o > "$OUT/gcov/summary.txt" 2>&1 && cp -f ./*.gcov "$OUT/gcov/") || fail "gcov"
$R coverage "$OUT/gcov" > "$OUT/bank/coverage.txt" || fail "coverage"
grep RESULT "$OUT/bank/coverage.txt"
$R sites "$OUT/build_oracle/obj/mo_turb_tkesv.o" > "$OUT/bank/minmax_sites.txt" || fail "sites"
tail -1 "$OUT/bank/minmax_sites.txt"
cp -f "$OUT"/fix_oracle/* "$OUT/fix_instr/census.txt" "$OUT"/fix_instr/trace_*.npz "$OUT/manifest.txt" "$OUT/bank/"
echo "RESULT census: $(grep -vc '^#' "$OUT/bank/census.txt") sites, $(grep -c UNCOVERED "$OUT/bank/census.txt") with an operand never returned"
echo "RESULT bank: $(ls "$OUT/bank" | wc -l) files, $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank"

if [ -n "$(ls -A "$PV/banked" 2> /dev/null)" ]; then
  $R compare --traces "$OUT/bank" "$PV/banked" || fail "banked fixtures moved or incomplete"
  for f in coverage.txt census.txt minmax_sites.txt; do
    cmp -s "$OUT/bank/$f" "$PV/banked/$f" && echo "RESULT banked $f: identical" || fail "banked $f moved or missing"
  done
  prov() { grep -E '^(icon_sha|GNU Fortran|flags|glibc|src |reused )' "$1"; }
  [ "$(prov "$OUT/manifest.txt" | grep -c '^src ')" = 11 ] \
    && diff <(prov "$OUT/manifest.txt") <(prov "$PV/banked/manifest.txt") > /dev/null \
    && echo "RESULT banked manifest.txt: same compiler, flags and sources" || fail "banked manifest.txt of another build"
else
  [ -n "${FIRST_BANK:-}" ] && echo "RESULT banked: none in the worktree yet (FIRST_BANK set)" || fail "banked/ is empty or missing"
fi
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] && [ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] \
  || fail "worktree changed while the job ran"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
