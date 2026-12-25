#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_updrag_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/upatmo_drag_diffusion_inputs/oracle_%j.log
#
# Build + run the compiled ICON 2026.10 oracle of the upper-atmosphere ion drag, molecular diffusion, frictional heating
# and of the arithmetic around them (ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/upatmo_drag_diffusion_inputs/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) <this file>
# Compiled unmodified: mo_upatmo_phy_iondrag/vdfmol/fric.f90, mo_upatmo_impl_const.f90, mo_turb_vdiff_params.f90 and ICON's
# constants modules.  Everything else is lines extract.py copies byte for byte (sha256 per span), included by
# oracle_wrapper.f90 around storage types (stubs.f90).
# Builds (gfortran 10.2), all of them must give bitwise the same results:
#   oracle : -O0 -ffp-contract=off (banked)
#   cov    : oracle flags + --coverage
#   init   : oracle flags + local variables preset (signalling NaN, -99999, .TRUE.) and array bounds checked: no banked
#            result depends on an unset variable
#   r8     : oracle flags + -fdefault-real-8: no banked result depends on a single-precision literal
# FIRST_BANK=1 : banking run, the committed bank is only listed, not enforced.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=upatmo_drag_diffusion_inputs
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext      # read-only clones shared with the earlier oracles
KIND=$EXT/fortran-support/src/mo_iconlib_kind.F90
KIND_SHA256=cfd4e53ea72e9185045da7f34cdf0a33a799575e11217a9fbb640d4e162b3b35
MATH=$EXT/iconmath/src/support/mo_math_constants.f90    # iconmath a66ba16b, the commit ICON pins
MATH_SHA256=0e6b6e5d52dfe76ccb7599609fdf1dee5bfb927ae6f22a0addb112b72f987e42
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PV=$WT/.physics-validator/icon_oracle/$KEY
HARNESS="scripts/cluster/icon_physics/build_run_upatmo_drag_oracle.sbatch
$(printf ".physics-validator/icon_oracle/$KEY/%s " extract.py stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py)"
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_COV="$FLAGS_ORACLE --coverage"
FLAGS_INIT="$FLAGS_ORACLE -finit-real=snan -finit-integer=-99999 -finit-logical=true -finit-derived -fcheck=bounds,do,mem"
FLAGS_R8="$FLAGS_ORACLE -fdefault-real-8"
OUT=$B/out/oracle_${SLURM_JOB_ID:-manual}

clean() {  # clean <repo> [pathspec]: tracked files unmodified; a failing git is "not clean"
  local s; s=$(git -C "$1" status --porcelain --untracked-files=no "${@:2}") || return 1; [ -z "$s" ]
}
sha() { sha256sum < "$1" | cut -d' ' -f1; }
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean "$WT" || { echo "worktree dirty (or git failed)"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
clean "$ICON" -- src || { echo "ICON src dirty (or git failed)"; exit 2; }
[ "$(sha "$KIND")" = "$KIND_SHA256" ] && [ "$(sha "$MATH")" = "$MATH_SHA256" ] || { echo "library source sha256 mismatch"; exit 2; }
mkdir -p "$OUT/bank/fixtures"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" > "$OUT/bank/extract_manifest.txt"
echo "RESULT source: $(grep -c '^file' "$OUT/bank/extract_manifest.txt") ICON files at their pinned sha256, $(grep -c '^span' "$OUT/bank/extract_manifest.txt") spans copied"

# --- builds ----------------------------------------------------------------------------------------------
U=$ICON/src/upatmo/physics
SRCS="$KIND $MATH $(printf "$ICON/src/%s " shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90 \
  physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90 shared/mo_impl_constants_grf.f90 \
  shared/mo_impl_constants.f90 atm_phy_schemes/mo_turb_vdiff_params.f90 upatmo/interface/mo_upatmo_impl_const.f90) \
  $U/mo_upatmo_phy_iondrag.f90 $U/mo_upatmo_phy_vdfmol.f90 $U/mo_upatmo_phy_fric.f90 $PV/stubs.f90 $PV/oracle_wrapper.f90"
build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1 s o
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  for s in $SRCS; do
    # compiled by file name from its own directory: run-time messages hold that name, so the library hash does not
    # depend on the job's output path
    o=$(basename "$s"); o=${o%.*}
    (cd "$(dirname "$s")" && $FC $flags -ffree-line-length-none -fPIC -cpp -J"$O/mod" -I"$O/mod" -I"$OUT/extract" -c "$(basename "$s")" -o "$O/obj/$o.o")
  done
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o -lm
  echo "built $name: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
pids=()
build oracle "$FLAGS_ORACLE" > "$OUT/build_oracle.log" 2>&1 & pids+=($!)
build cov "$FLAGS_COV" > "$OUT/build_cov.log" 2>&1 & pids+=($!)
build init "$FLAGS_INIT" > "$OUT/build_init.log" 2>&1 & pids+=($!)
build r8 "$FLAGS_R8" > "$OUT/build_r8.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
[ "$bad" = 0 ] || { grep -hE -B6 -A2 "Error" "$OUT"/build_*.log | head -80; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }
tail -qn 1 "$OUT"/build_{oracle,cov,init,r8}.log

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
for n in oracle cov init r8; do
  if run fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1; then :; else fail "fixtures $n"; tail -20 "$OUT/fix_$n.log"; fi
done
cat "$OUT/fix_oracle.log"
for n in cov init r8; do
  run compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "oracle vs $n"
done
command cp -r "$OUT/fix_oracle" "$OUT/fix_planted"     # planted failure: the last bit of one cell
$PY - "$OUT/fix_planted/vdfmol_columns.npz" <<'PYEOF'
import sys
import numpy as np
z = dict(np.load(sys.argv[1]))
z["out_pvol"][1, 3, 17] = np.nextafter(z["out_pvol"][1, 3, 17], 0.0)
np.savez_compressed(sys.argv[1], **z)
PYEOF
rc=0; run compare "$OUT/fix_oracle" "$OUT/fix_planted" > "$OUT/control_bit.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && grep -q 'vdfmol_columns out_pvol: NOT bitwise (1 of ' "$OUT/control_bit.log" && [ "$(grep -c 'NOT bitwise (' "$OUT/control_bit.log")" = 1 ]; then
  echo "RESULT control: the comparison sees one changed bit in one cell"
else fail "control: one changed bit was not seen (rc=$rc)"; fi
run sensitivity "$OUT/build_oracle/liboracle.so" > "$OUT/sensitivity.log" 2>&1 || fail "sensitivity"
cat "$OUT/sensitivity.log"
run facts "$OUT/fix_oracle" > "$OUT/bank/facts.txt" 2>&1 || fail "facts"
cat "$OUT/bank/facts.txt"

# --- coverage, MIN/MAX operand order, run-time libm calls, expression trees ------------------------------
OBJS="mo_upatmo_phy_iondrag mo_upatmo_phy_vdfmol mo_upatmo_phy_fric oracle_wrapper"
for o in $OBJS; do
  case $o in oracle_wrapper) ln -sf "$PV/$o.f90" "$OUT/build_cov/obj/";; *) ln -sf "$U/$o.f90" "$OUT/build_cov/obj/";; esac
  (cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . $o.o > "$OUT/gcov_$o.txt" 2>&1) || fail "gcov $o"
done
mkdir -p "$OUT/gcov"; command cp -f "$OUT"/build_cov/obj/*.gcov "$OUT/gcov/"
run coverage "$OUT/gcov" "$OUT/extract" "$ICON/src" > "$OUT/bank/coverage.txt" || fail "coverage"
cat "$OUT/bank/coverage.txt"
command cp -r "$OUT/gcov" "$OUT/cut"; head -200 "$OUT/gcov/mo_upatmo_phy_vdfmol.f90.gcov" > "$OUT/cut/mo_upatmo_phy_vdfmol.f90.gcov"
rc=0; run coverage "$OUT/cut" "$OUT/extract" "$ICON/src" > "$OUT/control_coverage.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && grep -q -- '-> NO COVERAGE DATA$' "$OUT/control_coverage.log"; then echo "RESULT control: a truncated gcov file is rejected"
else fail "control: a truncated gcov file was not rejected (rc=$rc)"; fi
{ echo "# gfortran 10.2 -O0 oracle objects: every maxsd/minsd with the 6 preceding lines."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  for o in $OBJS; do objdump -d "$OUT/build_oracle/obj/$o.o"; done | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next}
    {buf[n++ % 7] = $0}
    /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'
} > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 oracle objects: external call SITES per routine (sites, not executed calls), without the"
  echo "# gfortran run-time and module procedures.  A power that is not listed is folded or expanded inline."
  for o in $OBJS; do objdump -dr "$OUT/build_oracle/obj/$o.o"; done | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++}
    END {for (k in c) print k, c[k]}' | grep -v -E ' (_gfortran_|__m|memcpy|memset|malloc|free)' | sort
} > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt") maxsd/minsd sites; libm calls: $(grep -v '^#' "$OUT/bank/libm_calls.txt" | tr '\n' ';')"
mkdir -p "$OUT/tree"
for s in "$U/mo_upatmo_phy_iondrag.f90" "$U/mo_upatmo_phy_vdfmol.f90" "$U/mo_upatmo_phy_fric.f90" "$PV/oracle_wrapper.f90"; do
  (cd "$OUT/tree" && $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$OUT/tree" -I"$OUT/build_oracle/mod" -I"$OUT/extract" \
     -fdump-tree-original -c "$s" -o t.o) || fail "tree dump $s"
done

# --- the committed bank --------------------------------------------------------------------------------
command cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/bank/fixtures/"
if [ "${FIRST_BANK:-}" = 1 ]; then
  echo "RESULT banked: FIRST_BANK=1, this run makes a new bank; any difference from the committed one is only listed:"
  [ ! -d "$PV/banked/fixtures" ] || run compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tail -5 || true
elif [ -d "$PV/banked/fixtures" ]; then   # the banked outputs must not move
  run compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked fixtures moved"
  M=$PV/banked/manifest.txt               # and its manifest must describe them and this oracle
  H='^[0-9a-f]{64}  '
  (cd "$PV/banked" && grep -E "${H}fixtures/" manifest.txt | sha256sum -c --quiet) \
    && [ "$(grep -E "${H}fixtures/" "$M" | cut -c67- | sort)" = "$(cd "$PV/banked" && ls fixtures/* | sort)" ] \
    && (cd "$WT" && grep -E "${H}(\.physics-validator|scripts)/" "$M" | sha256sum -c --quiet) \
    && [ "$(grep -E "${H}(\.physics-validator|scripts)/" "$M" | cut -c67- | sort)" = "$(printf '%s\n' $HARNESS | sort)" ] \
    && grep -qx "icon_sha $ICON_SHA" "$M" \
    && grep -qx "lib_oracle $(sha "$OUT/build_oracle/liboracle.so")" "$M" \
    && echo "RESULT banked manifest: fixture, harness and oracle library hashes agree with this run" \
    || fail "banked manifest does not describe the banked files or this oracle library"
  nt=0
  for f in extract_manifest.txt facts.txt coverage.txt minmax_sites.txt libm_calls.txt; do
    [ -s "$OUT/bank/$f" ] && [ -s "$PV/banked/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" \
      || { fail "banked $f differs from this run (or is empty)"; nt=$((nt + 1)); }
  done
  echo "RESULT banked text: $nt of 5 banked listings differ from this run"
else
  fail "no banked fixtures in this commit (use FIRST_BANK=1 for a banking run)"
fi
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  $FC --version | head -1
  echo "mo_iconlib_kind_sha256 $KIND_SHA256"; echo "mo_math_constants_sha256 $MATH_SHA256"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_cov $FLAGS_COV"; echo "flags_init $FLAGS_INIT"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov init r8; do echo "lib_$n $(sha "$OUT/build_$n/liboracle.so")"; done
  (cd "$WT" && sha256sum $HARNESS)
  (cd "$OUT/bank" && sha256sum fixtures/*)
} > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank ($(ls "$OUT/bank/fixtures" | wc -l) fixture files)"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
if [ "${FIRST_BANK:-}" = 1 ]; then echo "ORACLE_BANKING_RUN_DONE (committed bank not enforced) $OUT"; exit 0; fi
echo "ORACLE_JOB_DONE $OUT"
