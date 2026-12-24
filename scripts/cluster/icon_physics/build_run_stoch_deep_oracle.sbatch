#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_stoch_deep_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_stoch_deep_sde/logs/oracle-%j.out
#
# Build + run the compiled ICON oracle of the stochastic deep convection closure (mo_stoch_deep.f90, the MINSTD generator
# cloud_random_numbers.f90, poisson_distr of mo_random_util.f90; ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_stoch_deep_sde/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) <this file>
# Every ICON file is compiled unmodified, except in the builds r8k and replay.  Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off
#   cov    : oracle flags + --coverage                                        -> bitwise equal to oracle
#   check  : oracle flags + -fcheck=bounds + locals preset (signalling NaN, -99999, .TRUE.) -> bitwise equal to oracle: no index
#            out of range, and these presets show no result that depends on an unset local variable
#   r8     : oracle flags + -fdefault-real-8 -> differs exactly in the arrays tagged sp (the literal .9 of eps)
#   r8k    : r8 flags; in a copy of mo_stoch_deep.f90 the .9 of the two eps lines carries kind 4 -> bitwise equal to oracle
#   replay : oracle flags, replay_rng.f90 in place of cloud_random_numbers.f90 -> the deep cases bitwise equal to oracle
# FIRST_BANK=1: make a new bank, only list the differences from the committed one.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=nwp_stoch_deep_sde
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
DEEPF=atm_phy_schemes/mo_stoch_deep.f90
RNGF=atm_phy_schemes/cloud_random_numbers.f90
UTILF=shared/mo_random_util.f90
CUPARF=atm_phy_schemes/mo_cuparameters.f90
PINS="0949c0a5c6cecbbb20228dc908498cc393ee9c01186e126aa26f4e7b5c98b54a  src/$DEEPF
34de797b5c7bd546e7371b1ae5d64c028398452d12e772f4edc32db89dd75c01  src/$RNGF
834c1519a69fb97b3e60dd131a840c89553f085609827599b586d62cdfbc5600  src/$UTILF
771c464ed3146c8a99565318ce7b8f1cf78b574af031055d5fd4a6e4de62a956  src/$CUPARF"
LITERAL_LINES="113 191"                                           # eps = .9*rdxy
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PV=$WT/.physics-validator/icon_oracle/$KEY
SCHEME=$WT/docs/icon_port/schemes/$KEY.json
HARNESS="scripts/cluster/icon_physics/build_run_stoch_deep_oracle.sbatch
$(printf ".physics-validator/icon_oracle/$KEY/%s " stubs.f90 replay_rng.f90 oracle_wrapper.f90 fixtures.py run_oracle.py)"
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_CHECK="$FLAGS_ORACLE -fcheck=bounds -finit-real=snan -finit-integer=-99999 -finit-logical=true -finit-derived"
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
(cd "$ICON" && echo "$PINS" | sha256sum -c --quiet) || { echo "ICON file sha256 mismatch"; exit 2; }
mkdir -p "$B/out"
mkdir "$OUT" "$OUT/src_r8k" "$OUT/bank" || { echo "output directory exists already: $OUT"; exit 2; }
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

SRC_K=$OUT/src_r8k/mo_stoch_deep.f90
edits=(); for l in $LITERAL_LINES; do edits+=(-e "${l}s/= \.9\*rdxy/= .9_4*rdxy/"); done
sed "${edits[@]}" "$ICON/src/$DEEPF" > "$SRC_K"
diff "$ICON/src/$DEEPF" "$SRC_K" > "$OUT/bank/literal_r8k.txt" || true
changed=$(grep -E '^[0-9]+c[0-9]+$' "$OUT/bank/literal_r8k.txt" | sed 's/c.*//' | tr '\n' ' ' | sed 's/ $//')
[ "$changed" = "$LITERAL_LINES" ] || { echo "r8k edit changed lines '$changed', expected '$LITERAL_LINES'"; exit 2; }

SRCS="shared/mo_kind.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 STUBS shared/mo_time_base.f90
atm_phy_nwp/mo_nwp_parameters.f90 configure_model/mo_nwp_tuning_config.f90 $CUPARF $UTILF $RNGF $DEEPF"

build() {  # build <name> <flags> <deep source> <generator source>
  local name=$1 flags=$2 deep=$3 rng=$4 O=$OUT/build_$1 s src
  mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$ICON/src/include"
  for s in $SRCS; do
    case $s in STUBS) src=$PV/stubs.f90 ;; "$DEEPF") src=$deep ;; "$RNGF") src=$rng ;; *) src=$ICON/src/$s ;; esac
    (cd "$O/obj" && $FC $cf -c "$src" -o "$O/obj/$(basename "$src" .f90).o")
  done
  $FC $cf $([ "$name" != replay ] || echo -DREPLAY) -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
D=$ICON/src/$DEEPF; R=$ICON/src/$RNGF; bad=0
{ build oracle "$FLAGS_ORACLE" "$D" "$R" && build cov "$FLAGS_ORACLE --coverage" "$D" "$R" \
  && build check "$FLAGS_CHECK" "$D" "$R" && build r8 "$FLAGS_R8" "$D" "$R" && build r8k "$FLAGS_R8" "$SRC_K" "$R" \
  && build replay "$FLAGS_ORACLE" "$D" "$PV/replay_rng.f90"; } > "$OUT/build.log" 2>&1 || bad=1
grep '^built' "$OUT/build.log" || true
[ "$bad" = 0 ] && [ "$(grep -c '^built' "$OUT/build.log")" = 6 ] \
  || { grep -B4 -A4 "Error" "$OUT/build.log" | head -60; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
for n in oracle cov check r8 r8k; do
  run fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || { fail "fixtures $n"; grep -v 'Warning! The limit' "$OUT/fix_$n.log" | tail -20; }
done
grep -E '^RESULT|^  reach' "$OUT/fix_oracle.log" || true
run compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 || fail "oracle vs cov"
run compare "$OUT/fix_oracle" "$OUT/fix_check" 2>&1 || fail "oracle vs check"
run compare --sp "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 || fail "oracle vs r8 (sp set)"
run compare "$OUT/fix_oracle" "$OUT/fix_r8k" 2>&1 || fail "oracle vs r8k"
run replay "$OUT/build_replay/liboracle.so" "$OUT/fix_oracle" "$OUT/fix_replay" 2>&1 | grep -v 'Warning! The limit' || fail "replay"
run compare --only deep_ "$OUT/fix_oracle" "$OUT/fix_replay" 2>&1 || fail "oracle vs replay"
rc=0; run compare "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/control_plain.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_plain.log" | grep -q -- '-> NOT BITWISE$'; then
  echo "RESULT control: the bitwise comparison rejects oracle vs r8 ($(tail -1 "$OUT/control_plain.log" | sed 's/.*: //'))"
else fail "control: the bitwise comparison did not reject the r8 build with a verdict (rc=$rc)"; fi
command cp -r "$OUT/fix_oracle" "$OUT/fix_planted"        # planted failure: one uniform of the bank moved by one double
$PY - "$OUT/fix_planted/deep_mixed.npz" <<'PYEOF'
import sys
import numpy as np
z = dict(np.load(sys.argv[1]))
i = int(np.argmax(z["out_x3d"][:, 2]))                     # the column with most births; its first flux draw
z["in_u"][i, 100] = np.nextafter(z["in_u"][i, 100], 1.0) + 1e-12
np.savez_compressed(sys.argv[1], **z)
PYEOF
rc=0; { run replay "$OUT/build_replay/liboracle.so" "$OUT/fix_planted" "$OUT/fix_planted_out" \
        && run compare --only deep_ "$OUT/fix_planted" "$OUT/fix_planted_out"; } > "$OUT/control_replay.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && grep -q 'deep_mixed out_pclmf: NOT bitwise (1 of' "$OUT/control_replay.log"; then
  echo "RESULT control: one changed uniform changes the replayed flux of that one column"
else fail "control: a changed uniform went unnoticed (rc=$rc)"; fi

# --- coverage, MIN/MAX operand order, run-time libm calls, expression trees ------------------------------
(cd "$OUT/build_cov/obj" && for f in mo_stoch_deep cloud_random_numbers mo_random_util; do $GCC/bin/gcov -b -c -o . $f.o; done \
  > "$OUT/gcov.txt" 2>&1) || fail "gcov"
run coverage "$OUT/build_cov/obj" "$SCHEME" > "$OUT/bank/coverage.txt" || fail "coverage"
grep '^RESULT' "$OUT/bank/coverage.txt" || true
{ echo "# gfortran 10.2 -O0 oracle objects: every maxsd/minsd with the 6 preceding lines."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  for f in mo_stoch_deep mo_random_util cloud_random_numbers; do
    objdump -d "$OUT/build_oracle/obj/$f.o" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next}
      {buf[n++ % 7] = $0}
      /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'
  done
} > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 oracle objects: external call SITES per routine, without the gfortran run-time."
  for f in mo_stoch_deep mo_random_util cloud_random_numbers; do
    objdump -dr "$OUT/build_oracle/obj/$f.o" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++}
      END {for (k in c) print k, c[k]}'
  done | grep -v ' _gfortran_' | sort
} > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt" || true) maxsd/minsd sites, $(grep -vc '^#' "$OUT/bank/libm_calls.txt" || true) routine/callee pairs"
mkdir -p "$OUT/tree"
for f in "$UTILF" "$RNGF" "$DEEPF"; do
  (cd "$OUT/tree" && $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$OUT/tree" -I"$OUT/build_oracle/mod" \
    -fdump-tree-original -c "$ICON/src/$f" -o tree.o) || fail "tree dump $f"
done

# --- what gets banked ----------------------------------------------------------------------------------
mkdir "$OUT/bank/fixtures"
command cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/bank/fixtures/"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_check $FLAGS_CHECK"; echo "flags_r8 $FLAGS_R8"; echo "flags_common -ffree-line-length-none -fPIC -cpp"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov check r8 r8k replay; do echo "lib_$n $(sha "$OUT/build_$n/liboracle.so")"; done
  (cd "$ICON" && for s in $SRCS; do [ "$s" = STUBS ] || sha256sum "src/$s"; done)
  (cd "$WT" && sha256sum $HARNESS)
  (cd "$OUT/bank" && sha256sum fixtures/*)
} > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank ($(ls "$OUT/bank/fixtures" | wc -l) fixture files)"

# --- the committed bank must be what this run produces -------------------------------------------------
M=$PV/banked/manifest.txt
if [ "${FIRST_BANK:-}" = 1 ]; then
  echo "RESULT banked: FIRST_BANK=1, this run makes a new bank; differences from the committed one are only listed:"
  [ ! -d "$PV/banked/fixtures" ] || run compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tail -8 || true
elif [ -s "$M" ]; then
  run compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 || fail "banked fixtures moved"
  (cd "$PV/banked" && grep -E '  fixtures/' manifest.txt | sha256sum -c --quiet) || fail "banked files do not have the hashes of their manifest"
  same_part() { diff <(grep -E "$1" "$M" | sed 's/^[0-9a-f]* *fixtures/fixtures/') <(grep -E "$1" "$OUT/bank/manifest.txt" | sed 's/^[0-9a-f]* *fixtures/fixtures/'); }
  same_part '^(icon_sha|flags_|lib_oracle)|  (src|scripts|\.physics-validator|fixtures)/' \
    && echo "RESULT banked manifest: ICON files, harness, flags, oracle library and the list of fixtures agree with this run" \
    || fail "the banked manifest does not describe this run"
  for f in coverage.txt literal_r8k.txt minmax_sites.txt libm_calls.txt; do
    [ -s "$PV/banked/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" || fail "banked $f differs from this run (or is empty)"
  done
else
  fail "no banked fixtures in this commit (use FIRST_BANK=1 for a banking run)"
fi
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
if [ "${FIRST_BANK:-}" = 1 ]; then echo "ORACLE_BANKING_RUN_DONE (committed bank not enforced) $OUT"; exit 0; fi
echo "ORACLE_JOB_DONE $OUT"
