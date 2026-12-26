#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon2_aes_phy_diag_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/aes_phy_diag_helpers/logs/oracle-%j.out
#
# Build + run the compiled ICON oracle of src/atm_phy_aes/mo_aes_phy_diag.f90 (droplet_number,
# get_cvair; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/aes_phy_diag_helpers/RULES.md).
#   sbatch --export=ALL,EXPECT_SHA=$(git -C <job tree> rev-parse HEAD) build_run_aes_phy_diag_oracle.sbatch
# The rebuilt outputs must equal the banked ones bitwise; BOOTSTRAP=1 (first banking only) skips that gate.
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off       -> liboracle.so
#   r8     : oracle + -fdefault-real-8   -> control, outputs must be bitwise equal
#   cov    : oracle flags + --coverage   -> line/branch coverage of the fixtures, outputs bitwise equal
# ICON sources compiled UNCHANGED from the pinned clone: mo_kind, mo_granules_kind, mo_granules_phys,
# mo_physical_constants, mo_impl_constants(_grf), mo_aes_phy_dims, mo_aes_sfc_indices, mo_aes_cop_config,
# mo_aes_phy_diag; framework stubs (stubs.f90) and the BIND(C) wrapper carry no arithmetic.
set -euo pipefail

WT=${WT:-/burg-archive/glab/users/pg2328/_icon2_aes_phy_diag_helpers_job}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon2_build/aes_phy_diag_helpers
PV=$WT/.physics-validator/icon_oracle/aes_phy_diag_helpers
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=${OUT:-$B/out/${SLURM_JOB_ID:-manual}}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
dirty=$(git -C "$WT" status --porcelain --untracked-files=no) || { echo "git status failed in the worktree"; exit 2; }
[ -z "$dirty" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
dirty=$(git -C "$ICON" status --porcelain --untracked-files=no -- src) || { echo "git status failed in the ICON clone"; exit 2; }
[ -z "$dirty" ] || { echo "ICON src dirty"; exit 2; }
mkdir -p "$(dirname "$OUT")"
mkdir "$OUT" || { echo "output directory exists already (stale fixtures would be compared): $OUT"; exit 2; }
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 @stubs
atm_phy_aes/mo_aes_phy_dims.f90 atm_phy_aes/mo_aes_sfc_indices.f90
configure_model/mo_aes_cop_config.f90 atm_phy_aes/mo_aes_phy_diag.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -ffree-line-length-none -J$O/mod -I$O/mod -I$ICON/src/include"
  for s in $SRCS; do
    case $s in
      @stubs) (cd "$O/obj" && $FC $cf -c "$PV/stubs.f90" -o "$O/obj/stubs.o") ;;
      *) (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o") ;;
    esac
  done
  (cd "$O/obj" && $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o")
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"

for n in oracle r8 cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build/$n/liboracle.so" "$OUT/fix_$n" 2>&1 | tee "$OUT/fix_$n.log" || fail "fixtures $n"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "compare oracle vs r8"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "compare oracle vs cov"
# Self-test of the comparison: one flipped bit in one output must make it fail.
$PY "$PV/run_oracle.py" mutate "$OUT/fix_oracle" "$OUT/fix_mutant"
if $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_mutant" > "$OUT/compare_mutant.log" 2>&1; then
  fail "the comparison returned success on a copy with one flipped bit"
elif grep -q "RESULT compare .* 1 arrays differ" "$OUT/compare_mutant.log"; then
  echo "selftest: mutated copy rejected (exit status non-zero): $(grep '^DIFF' "$OUT/compare_mutant.log" | tr '\n' ' ') $(tail -1 "$OUT/compare_mutant.log")"
else
  fail "the comparison failed on the mutated copy without reporting exactly one differing array"
fi
if [ "${BOOTSTRAP:-}" = 1 ]; then
  echo "banked: BOOTSTRAP run, no comparison with banked fixtures"
else   # the banked outputs must exist and must not move
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked" 2>&1 | sed 's/^/banked: /' | tee "$OUT/compare_banked.log" || true
  grep -q "RESULT compare .* BITWISE" "$OUT/compare_banked.log" || fail "banked fixtures missing or moved"
fi

(cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . mo_aes_phy_diag.o > "$OUT/gcov_stdout.txt" 2>&1) || fail "gcov"
$PY "$PV/run_oracle.py" coverage "$OUT/build/cov/obj/mo_aes_phy_diag.f90.gcov" "$OUT/gcov_stdout.txt" "$OUT/coverage.txt" || fail "coverage list"

# The arithmetic instructions and libm calls of the two called routines (evidence for the translation rules).
objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/mo_aes_phy_diag.o" > "$OUT/disasm_mo_aes_phy_diag.txt" || fail "objdump"
for r in droplet_number get_cvair; do
  echo "== __mo_aes_phy_diag_MOD_$r (gfortran 10.2.0 $FLAGS_ORACLE)"
  awk -v f="<__mo_aes_phy_diag_MOD_$r>:" '$0 ~ f {on=1; next} on && /^$/ {on=0} on' "$OUT/disasm_mo_aes_phy_diag.txt" \
    | grep -E "minsd|maxsd|mulsd|divsd|addsd|subsd|comisd|sqrtsd|call|R_X86_64_PLT32" | sed -E 's/^ +[0-9a-f]+:\s+//' \
    | tee "$OUT/sites_$r.txt" || true
  [ -s "$OUT/sites_$r.txt" ] || fail "no arithmetic instructions extracted for $r"
done > "$OUT/arithmetic_sites.txt"
echo "arithmetic_sites: $(grep -c . "$OUT/arithmetic_sites.txt") lines, libm calls: $(grep -o -E 'PLT32\s+\w+' "$OUT/arithmetic_sites.txt" | sort | uniq -c | tr -s ' \n' ' ')"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "job ${SLURM_JOB_ID:-manual}"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "flags_cov $FLAGS_ORACLE --coverage"
  echo "flags_common -fPIC -cpp -ffree-line-length-none"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  for s in $SRCS; do [ "$s" = @stubs ] || echo "icon_src $(cd "$ICON/src" && sha256sum "$s")"; done
  (cd "$PV" && sha256sum stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py | sed 's/^/harness /')
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
