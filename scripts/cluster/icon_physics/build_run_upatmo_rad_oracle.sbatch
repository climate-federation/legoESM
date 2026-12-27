#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_upatmo_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/upatmo_rad_srbc_euv_no/logs/oracle-%j.out
#
# Build + run the compiled ICON oracle of the upper-atmosphere heating by O2 Schumann-Runge absorption, extreme UV
# and nitric oxide (mo_upatmo_phy_srbc/euv/no.f90; ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/upatmo_rad_srbc_euv_no/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) <this file>
# Every ICON file is compiled unmodified, including mo_orbit.f90; libmtime, iconmath and fortran-support are the
# libraries at the commits ICON pins.  One generated copy, mo_upatmo_phy_euv_x (module renamed, its PRIVATE statement
# commented out), gives the wrapper the band tables and the private function euv_flux (vote A2).
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off
#   cov    : oracle flags + --coverage                                   -> must be bitwise equal to oracle
#   init   : oracle flags + local variables preset (signalling NaN, -99999, .TRUE.) and array bounds checked
#            -> must be bitwise equal: these presets show no banked result that depends on an unset variable
#   r8     : oracle flags + -fdefault-real-8 -fdefault-double-8          -> must differ exactly in the arrays tagged sp
#   r8k    : r8 flags; the 222 literals of the band tables carry an explicit kind 4 -> must be bitwise equal to
#            oracle: those literals are the complete list for what the fixtures exercise (vote A4)
# FIRST_BANK=1 : banking run, the committed bank is only listed, not enforced.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=upatmo_rad_srbc_euv_no
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
UP=src/upatmo/physics
SRBC_SHA256=8e5ed67f1b2ea2f9778c75dff404253c3a6e542d1ab20db85e13b0e4c95caf02
EUV_SHA256=3aa8617e278171635576d0c37388e01812f57a28252f649292fa629e6bad40a7
NO_SHA256=9a3fb09442c5a6836c87b13b9b7b3a7ba9a241a27074f06eeb998c34fc767dfe
ORBIT_SHA256=e12c8ca9f48707f2fb6332d17a057840d9a0df291b77f86fab62d50fdd230bce
TABLE_LINES=86,136          # al, so2, sn2, so, f74113, ai of mo_upatmo_phy_euv.f90
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext      # read-only clones shared with the earlier oracles
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
MT=$B/ext/mtime                                          # git clone of icon-libraries/libmtime
MT_SHA=9e4c2bf28a67b0c3b9639c08909d4cbf318af629         # ICON's externals/mtime submodule pin
PV=$WT/.physics-validator/icon_oracle/$KEY
SCHEME=$WT/docs/icon_port/schemes/$KEY.json
HARNESS="scripts/cluster/icon_physics/build_run_upatmo_rad_oracle.sbatch
$(printf ".physics-validator/icon_oracle/$KEY/%s " oracle_wrapper.f90 fixtures.py run_oracle.py)"   # hashed in the manifest
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_INIT="-O0 -ffp-contract=off -finit-real=snan -finit-integer=-99999 -finit-logical=true -finit-derived -fcheck=bounds,do,mem"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8 -fdefault-double-8"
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
for p in "$UP/mo_upatmo_phy_srbc.f90:$SRBC_SHA256" "$UP/mo_upatmo_phy_euv.f90:$EUV_SHA256" "$UP/mo_upatmo_phy_no.f90:$NO_SHA256" \
         "src/shared/mo_orbit.f90:$ORBIT_SHA256"; do
  [ "$(sha "$ICON/${p%%:*}")" = "${p##*:}" ] || { echo "${p%%:*} sha256 mismatch"; exit 2; }
done
[ "$(git -C "$ICON" ls-tree HEAD externals/mtime | awk '{print $3}')" = "$MT_SHA" ] || { echo "ICON does not pin mtime $MT_SHA"; exit 2; }
[ "$(git -C "$ICON" ls-tree HEAD externals/iconmath | awk '{print $3}')" = "$IM_SHA" ] || { echo "ICON does not pin iconmath $IM_SHA"; exit 2; }
for r in "$FS:$FS_SHA" "$IM:$IM_SHA" "$MT:$MT_SHA"; do
  [ "$(git -C "${r%%:*}" rev-parse HEAD)" = "${r##*:}" ] || { echo "${r%%:*} not at ${r##*:}"; exit 2; }
  clean "${r%%:*}" || { echo "${r%%:*} dirty (or git failed)"; exit 2; }
done
mkdir -p "$OUT/gen" "$OUT/gen_r8k" "$OUT/bank"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# --- generated copies ----------------------------------------------------------------------------------
copy_x() {  # copy_x <euv source> <dir>: the renamed copy without the PRIVATE statement
  sed -e 's/^\(END \)\?MODULE mo_upatmo_phy_euv$/&_x/' -e 's/^  PRIVATE$/!  PRIVATE/' "$1" > "$2/mo_upatmo_phy_euv_x.f90"
}
command cp "$ICON/$UP/mo_upatmo_phy_euv.f90" "$OUT/gen/"
copy_x "$OUT/gen/mo_upatmo_phy_euv.f90" "$OUT/gen"
diff "$OUT/gen/mo_upatmo_phy_euv.f90" "$OUT/gen/mo_upatmo_phy_euv_x.f90" > "$OUT/x.diff" || true
printf '%s\n' '> MODULE mo_upatmo_phy_euv_x' '> !  PRIVATE' '> END MODULE mo_upatmo_phy_euv_x' > "$OUT/x.want"
grep '^>' "$OUT/x.diff" | cmp -s - "$OUT/x.want" && [ "$(grep -c '^<' "$OUT/x.diff")" = 3 ] \
  || { echo "the renamed copy differs in more than its three lines:"; cat "$OUT/x.diff"; exit 2; }
sed -E "${TABLE_LINES}s/([0-9]+\.[0-9]+(e-[0-9]+)?)/\1_4/g" "$OUT/gen/mo_upatmo_phy_euv.f90" > "$OUT/gen_r8k/mo_upatmo_phy_euv.f90"
copy_x "$OUT/gen_r8k/mo_upatmo_phy_euv.f90" "$OUT/gen_r8k"
nlit=$(grep -oE '[0-9]_4\b' "$OUT/gen_r8k/mo_upatmo_phy_euv.f90" | wc -l)
sed "s/_4\b//g" "$OUT/gen_r8k/mo_upatmo_phy_euv.f90" | cmp -s - "$OUT/gen/mo_upatmo_phy_euv.f90" && [ "$nlit" = 222 ] \
  || { echo "r8k edit: $nlit literals changed, expected 222 (6 tables of 37) and nothing else"; exit 2; }
echo "RESULT source: ICON files unmodified; the renamed copy differs in 3 lines; the r8k copy appends _4 to $nlit table literals, nothing else"

# --- builds ----------------------------------------------------------------------------------------------
L=$OUT/lib; mkdir -p "$L/mod" "$L/obj"                 # libraries, once, with the oracle flags
build_libs() {
  $CMAKE -S "$FS" -B "$L/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$FLAGS_ORACLE" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF -DFS_ENABLE_BACKTRACE_TEST=OFF
  $CMAKE --build "$L/fs" -j 4
  for c in "$MT"/src/*.c; do $CC -std=gnu99 -O0 -fPIC -I"$MT/include" -c "$c" -o "$L/obj/c_$(basename "${c%.c}").o"; done
  for f in mtime_constants mtime_error_handling mtime_c_bindings libmtime; do
    $FC $FLAGS_ORACLE -fPIC -cpp -J"$L/mod" -I"$L/mod" -c "$MT/src/f90/$f.f90" -o "$L/obj/$f.o"
  done
}
build_libs > "$OUT/build_lib.log" 2>&1 &              # in the background: `set -e` stays active inside the function
wait $! || { tail -30 "$OUT/build_lib.log"; echo "ORACLE_JOB_FAILED libraries $OUT"; exit 1; }

SRCS="$IM/src/support/mo_math_constants.f90 $(printf "$ICON/src/%s " shared/mo_kind.f90 \
  physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90 \
  shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 upatmo/interface/mo_upatmo_impl_const.f90 shared/mo_orbit.f90 \
  upatmo/physics/mo_upatmo_phy_srbc.f90 upatmo/physics/mo_upatmo_phy_no.f90)"
build() {  # build <name> <flags> <directory of the two euv sources>
  local name=$1 flags=$2 gen=$3 O=$OUT/build_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$L/mod -I$L/fs/src/mod -I$ICON/src/include"
  for s in $SRCS "$gen/mo_upatmo_phy_euv.f90" "$gen/mo_upatmo_phy_euv_x.f90" "$PV/oracle_wrapper.f90"; do
    # compiled by file name from its own directory: run-time messages hold that name, so the library hash does not
    # depend on the job's output path
    (cd "$(dirname "$s")" && $FC $cf -c "$(basename "$s")" -o "$O/obj/$(basename "$s" .f90).o")
  done
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$L"/obj/*.o "$L/fs/src/libfortran-support.a" -lm
  echo "built $name: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
pids=()
build oracle "$FLAGS_ORACLE" "$OUT/gen" > "$OUT/build_oracle.log" 2>&1 & pids+=($!)
build cov "$FLAGS_ORACLE --coverage" "$OUT/gen" > "$OUT/build_cov.log" 2>&1 & pids+=($!)
build init "$FLAGS_INIT" "$OUT/gen" > "$OUT/build_init.log" 2>&1 & pids+=($!)
build r8 "$FLAGS_R8" "$OUT/gen" > "$OUT/build_r8.log" 2>&1 & pids+=($!)
build r8k "$FLAGS_R8" "$OUT/gen_r8k" > "$OUT/build_r8k.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
tail -qn 1 "$OUT"/build_{oracle,cov,init,r8,r8k}.log
[ "$bad" = 0 ] || { grep -hE -B6 -A2 "Error" "$OUT"/build_*.log | head -60; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
for n in oracle cov init r8 r8k; do
  if run fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1; then :; else fail "fixtures $n"; tail -20 "$OUT/fix_$n.log"; fi
done
cat "$OUT/fix_oracle.log"
run compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "oracle vs cov"
run compare "$OUT/fix_oracle" "$OUT/fix_init" 2>&1 | tee "$OUT/compare_init.log" || fail "oracle vs init"
run compare "$OUT/fix_oracle" "$OUT/fix_r8k" 2>&1 | tee "$OUT/compare_r8k.log" || fail "oracle vs r8k"
cmp "$OUT/build_oracle/liboracle.so" "$OUT/build_r8k/liboracle.so" \
  && echo "RESULT libraries: oracle and r8k are the same file, byte for byte" || fail "oracle and r8k libraries differ"
run compare --sp "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "oracle vs r8 (sp set)"
rc=0; run compare "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/control_plain.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_plain.log" | grep -q -- '-> NOT BITWISE$'; then
  echo "RESULT control: the bitwise comparison rejects oracle vs r8 ($(tail -1 "$OUT/control_plain.log" | sed 's/.*: //'))"
else fail "control: the bitwise comparison did not reject the r8 build with a verdict (rc=$rc)"; fi
command cp -r "$OUT/fix_oracle" "$OUT/fix_planted"     # planted failure: the last bit of one cell
$PY - "$OUT/fix_planted/no_columns.npz" <<'PYEOF'
import sys
import numpy as np
z = dict(np.load(sys.argv[1]))
z["out_heat"][3, 17] = np.nextafter(z["out_heat"][3, 17], 0.0)
np.savez_compressed(sys.argv[1], **z)
PYEOF
rc=0; run compare "$OUT/fix_oracle" "$OUT/fix_planted" > "$OUT/control_bit.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && grep -q 'no_columns out_heat: NOT bitwise (1 of ' "$OUT/control_bit.log"; then
  echo "RESULT control: the comparison sees one changed bit in one cell"
else fail "control: one changed bit was not seen (rc=$rc)"; fi
run sensitivity "$OUT/build_oracle/liboracle.so" > "$OUT/sensitivity.log" 2>&1 || fail "sensitivity"
cat "$OUT/sensitivity.log"
run facts "$OUT/fix_oracle" "$ICON/$UP/mo_upatmo_phy_euv.f90" 2>&1 | tee "$OUT/facts.log" || fail "facts"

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
else
  fail "no banked fixtures in this commit (use FIRST_BANK=1 for a banking run)"
fi

# --- coverage, MIN/MAX operand order, run-time libm calls, expression trees ------------------------------
OBJS="mo_upatmo_phy_srbc mo_upatmo_phy_euv mo_upatmo_phy_no"
for o in $OBJS; do
  ln -sf "$ICON/$UP/$o.f90" "$OUT/build_cov/obj/"     # gcov looks for the source under its compiled (relative) name
  (cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . $o.o > "$OUT/gcov_$o.txt" 2>&1 && command cp -f $o.f90.gcov "$OUT/") || fail "gcov $o"
done
run coverage "$OUT" "$SCHEME" "$ICON" > "$OUT/bank/coverage.txt" || fail "coverage"
cat "$OUT/bank/coverage.txt"
mkdir -p "$OUT/cut"; for o in $OBJS; do head -300 "$OUT/$o.f90.gcov" > "$OUT/cut/$o.f90.gcov"; done
rc=0; run coverage "$OUT/cut" "$SCHEME" "$ICON" > "$OUT/control_coverage.log" 2>&1 || rc=$?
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
for o in $OBJS; do
  (cd "$OUT/tree" && $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$OUT/tree" -I"$OUT/build_oracle/mod" -I"$L/mod" \
     -I"$L/fs/src/mod" -I"$ICON/src/include" -fdump-tree-original -c "$ICON/$UP/$o.f90" -o $o.o) || fail "tree dump $o"
done
if [ "${FIRST_BANK:-}" != 1 ]; then   # the banked listings must be byte for byte what this run produces
  nt=0
  for f in coverage.txt minmax_sites.txt libm_calls.txt; do
    [ -s "$OUT/bank/$f" ] && [ -s "$PV/banked/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" \
      || { fail "banked $f differs from this run (or is empty)"; nt=$((nt + 1)); }
  done
  echo "RESULT banked text: $nt of 3 banked listings differ from this run"
fi

# --- what gets banked ----------------------------------------------------------------------------------
mkdir -p "$OUT/bank/fixtures"
command cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/bank/fixtures/"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  echo "srbc_file_sha256 $SRBC_SHA256"; echo "euv_file_sha256 $EUV_SHA256"; echo "no_file_sha256 $NO_SHA256"; echo "orbit_file_sha256 $ORBIT_SHA256"
  $FC --version | head -1
  echo "fortran-support $FS_SHA"; echo "iconmath $IM_SHA"; echo "mtime $MT_SHA"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_cov $FLAGS_ORACLE --coverage"; echo "flags_init $FLAGS_INIT"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov init r8 r8k; do echo "lib_$n $(sha "$OUT/build_$n/liboracle.so")"; done
  (cd "$WT" && sha256sum $HARNESS)
  (cd "$OUT/bank" && sha256sum fixtures/*)
} > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank ($(ls "$OUT/bank/fixtures" | wc -l) fixture files)"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
if [ "${FIRST_BANK:-}" = 1 ]; then echo "ORACLE_BANKING_RUN_DONE (committed bank not enforced) $OUT"; exit 0; fi
echo "ORACLE_JOB_DONE $OUT"
