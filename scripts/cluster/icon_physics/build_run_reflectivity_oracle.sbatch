#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_dbz_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_radar_reflectivity/logs/oracle-%j.out
#
# Build + run the compiled ICON radar reflectivity oracle (mo_opt_nwp_reflectivity.f90; ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_radar_reflectivity/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) <this file>
# Every ICON file is compiled unmodified.  Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off
#   cov    : oracle flags + --coverage                                   -> must be bitwise equal to oracle
#   init   : oracle flags + local numbers and logicals preset (signalling NaN, -99999, .TRUE.) -> must be bitwise
#            equal to oracle: these presets show no result that depends on an unset local variable
#   r8     : oracle flags + -fdefault-real-8 -fdefault-double-8          -> must differ exactly in the arrays tagged sp
#   r8k    : r8 flags; in a copy of mo_2mom_mcrph_main.f90 the literal 0.333333 on 7 lines of the particle table
#            carries an explicit kind 4 -> must be bitwise equal to oracle: the literal list is complete for what
#            the fixtures exercise (vote R6)
# (-fdefault-double-8 keeps ICON's D-exponent literals double, as in the two-moment oracle; its generic
# real2string is then ambiguous in the fortran-support library, which is framework code without any arithmetic used
# here, so that library is built with the oracle flags in every build.)
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=nwp_radar_reflectivity
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
MODF=src/atm_phy_nwp/mo_opt_nwp_reflectivity.f90
MODF_SHA256=507032f1209dce9ad76c0826579651c6980163c560db32d8890d1849655dd516
MAINF=src/atm_phy_schemes/mo_2mom_mcrph_main.f90
MAINF_SHA256=09f513f65c955903ed5080da196fb2bae21f0b54df7b8c50e19923ca06be1faf
LITERAL_LINES="164 194 225 255 314 375 379"   # mu of graupel (2 types), hail (2 types), ice, rain; b_geo of rain
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
NETCDF=/burg-archive/glab/users/jn2808/.conda/envs/legoesm   # netcdf-fortran, only linked (wet-growth table I/O, never called)
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PV=$WT/.physics-validator/icon_oracle/$KEY
STUBS=$WT/.physics-validator/icon_oracle/sb2m/stubs.f90      # framework modules of the two-moment oracle (vote R8)
SCHEME=$WT/docs/icon_port/schemes/$KEY.json
HARNESS="scripts/cluster/icon_physics/build_run_reflectivity_oracle.sbatch .physics-validator/icon_oracle/sb2m/stubs.f90
$(printf ".physics-validator/icon_oracle/$KEY/%s " oracle_wrapper.f90 fixtures.py run_oracle.py)"   # hashed in the manifest
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_INIT="-O0 -ffp-contract=off -finit-real=snan -finit-integer=-99999 -finit-logical=true -finit-derived"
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
[ "$(sha "$ICON/$MODF")" = "$MODF_SHA256" ] || { echo "$MODF sha256 mismatch"; exit 2; }
[ "$(sha "$ICON/$MAINF")" = "$MAINF_SHA256" ] || { echo "$MAINF sha256 mismatch"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
clean "$FS" || { echo "fortran-support dirty (or git failed)"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
clean "$IM" || { echo "iconmath dirty (or git failed)"; exit 2; }
mkdir -p "$OUT/src_r8k" "$OUT/bank"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# --- r8k copy of the particle table ------------------------------------------------------------------
SRC_K=$OUT/src_r8k/mo_2mom_mcrph_main.f90
edits=(); for l in $LITERAL_LINES; do edits+=(-e "${l}s/^\( *& *\)0\.333333,/\10.333333_4,/"); done
sed "${edits[@]}" "$ICON/$MAINF" > "$SRC_K"
diff "$ICON/$MAINF" "$SRC_K" > "$OUT/bank/literals_r8k.txt" || true
changed=$(awk 'NR == FNR {a[FNR] = $0; next} a[FNR] != $0 {t = $0; gsub(/_4,/, ",", t); print FNR (t == a[FNR] ? "" : "!")}' \
  "$ICON/$MAINF" "$SRC_K" | tr '\n' ' ' | sed 's/ $//')
[ "$changed" = "$LITERAL_LINES" ] || { echo "r8k edit changed lines '$changed', expected '$LITERAL_LINES'"; exit 2; }
echo "RESULT source: all ICON files unmodified; the r8k copy appends _4 to one literal on lines $changed, nothing else"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
atm_phy_schemes/mo_2mom_mcrph_types.f90 configure_model/mo_2mom_mcrph_config.f90
atm_phy_schemes/mo_2mom_mcrph_config_default.f90 atm_phy_schemes/mo_2mom_mcrph_setup.f90
atm_phy_schemes/mo_2mom_mcrph_dmin_wetgrowth.f90 atm_phy_schemes/mo_2mom_mcrph_util.f90
atm_phy_schemes/mo_2mom_mcrph_processes.f90 MAIN
physics_granules/microphys_1mom/gscp_data.f90
physics_granules/microphys_1mom/gscp_graupel.f90 physics_granules/microphys_1mom/gscp_kessler.f90
physics_granules/microphys_1mom/gscp_cloudice.f90 physics_granules/microphys_1mom/gscp_ice.f90
physics_granules/microphys_1mom/microphysics_1mom_schemes.f90
atm_phy_nwp/mo_opt_nwp_reflectivity.f90"

build() {  # build <name> <flags> <two-moment main source>
  local name=$1 flags=$2 main=$3 O=$OUT/build_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$FLAGS_ORACLE" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 1 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$FSM -I$NETCDF/include -I$ICON/src/include"
  $FC $cf -c "$IM/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  $FC $cf -c "$STUBS" -o "$O/obj/stubs.o"
  for s in $SRCS; do
    local src=$ICON/src/$s; [ "$s" != MAIN ] || src=$main
    (cd "$O/obj" && $FC $cf -c "$src" -o "$O/obj/$(basename "$src" .f90).o")
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL" \
    -L"$NETCDF/lib" -lnetcdff -Wl,-rpath,"$NETCDF/lib"
  echo "built $name: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
pids=()
build oracle "$FLAGS_ORACLE" "$ICON/$MAINF" > "$OUT/build_oracle.log" 2>&1 & pids+=($!)
build cov "$FLAGS_ORACLE --coverage" "$ICON/$MAINF" > "$OUT/build_cov.log" 2>&1 & pids+=($!)
build init "$FLAGS_INIT" "$ICON/$MAINF" > "$OUT/build_init.log" 2>&1 & pids+=($!)
build r8 "$FLAGS_R8" "$ICON/$MAINF" > "$OUT/build_r8.log" 2>&1 & pids+=($!)
build r8k "$FLAGS_R8" "$SRC_K" > "$OUT/build_r8k.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
tail -n 1 "$OUT"/build_{oracle,cov,init,r8,r8k}.log
[ "$bad" = 0 ] || { grep -hE -A4 "Error" "$OUT"/build_*.log | head -40; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
for n in oracle cov init r8 r8k; do
  if run fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1; then :; else fail "fixtures $n"; tail -20 "$OUT/fix_$n.log"; fi
done
grep -E '^RESULT|^  reach' "$OUT/fix_oracle.log" || true
run compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "oracle vs cov"
run compare "$OUT/fix_oracle" "$OUT/fix_init" 2>&1 | tee "$OUT/compare_init.log" || fail "oracle vs init"
run compare "$OUT/fix_oracle" "$OUT/fix_r8k" 2>&1 | tee "$OUT/compare_r8k.log" || fail "oracle vs r8k"
run compare --sp "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "oracle vs r8 (sp set)"
rc=0; run compare "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/control_plain.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_plain.log" | grep -q -- '-> NOT BITWISE$'; then
  echo "RESULT control: the bitwise comparison rejects oracle vs r8 ($(tail -1 "$OUT/control_plain.log" | sed 's/.*: //'))"
else fail "control: the bitwise comparison did not reject the r8 build with a verdict (rc=$rc)"; fi
command cp -r "$OUT/fix_r8" "$OUT/fix_planted"     # planted failure: one array of the r8 run stored in single precision
$PY - "$OUT/fix_planted/t4_mix.npz" <<'PYEOF'
import sys
import numpy as np
z = dict(np.load(sys.argv[1]))
z["out_z"] = z["out_z"].astype(np.float32)
np.savez_compressed(sys.argv[1], **z)
PYEOF
rc=0; run compare --sp "$OUT/fix_oracle" "$OUT/fix_planted" > "$OUT/control_sp.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_sp.log" | grep -q 'STRUCTURE OR INPUT MISMATCH.*-> SP SET MISMATCH'; then
  echo "RESULT control: the sp gate rejects a changed dtype"
else fail "control: the sp gate did not reject a changed dtype (rc=$rc)"; fi
run abort "$OUT/build_oracle/liboracle.so" "$OUT/bank/abort_cases.txt" || fail "abort arms"
run abort "$OUT/build_cov/liboracle.so" "$OUT/abort_cov.txt" > "$OUT/abort_cov.log" 2>&1 || fail "abort arms, cov build"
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
    && grep -qx "icon_sha $ICON_SHA" "$M" && grep -qx "scheme_file_sha256 $MODF_SHA256" "$M" \
    && grep -qx "particle_table_file_sha256 $MAINF_SHA256" "$M" \
    && grep -qx "lib_oracle $(sha "$OUT/build_oracle/liboracle.so")" "$M" \
    && echo "RESULT banked manifest: fixture, harness, ICON file and oracle library hashes agree with this run" \
    || fail "banked manifest does not describe the banked files or this oracle library"
else
  fail "no banked fixtures in this commit (use FIRST_BANK=1 for a banking run)"
fi

# --- coverage, MIN/MAX operand order, run-time libm calls, expression trees ------------------------------
OBJN=mo_opt_nwp_reflectivity
(cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . $OBJN.o > "$OUT/gcov.txt" 2>&1 \
   && command cp -f $OBJN.f90.gcov "$OUT/") || fail "gcov"
run coverage "$OUT/$OBJN.f90.gcov" "$SCHEME" > "$OUT/bank/coverage.txt" || fail "coverage"
grep '^RESULT' "$OUT/bank/coverage.txt"
: > "$OUT/empty.gcov"; rc=0; run coverage "$OUT/empty.gcov" "$SCHEME" > "$OUT/control_coverage.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && grep -q -- '-> NO COVERAGE DATA$' "$OUT/control_coverage.log"; then echo "RESULT control: an empty gcov file is rejected"
else fail "control: an empty gcov file was not rejected (rc=$rc)"; fi
OBJ=$OUT/build_oracle/obj/$OBJN.o
{ echo "# gfortran 10.2 -O0 oracle object: every maxsd/minsd with the 6 preceding lines."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -d "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next}
    {buf[n++ % 7] = $0}
    /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'
} > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 oracle object: external call SITES per routine (sites, not executed calls), without the"
  echo "# gfortran run-time and module procedures. __powidf2(x, 3) is libgcc's x * (x * x)."
  echo "# A power or GAMMA that is not listed is folded or expanded inline."
  objdump -dr "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++}
    END {for (k in c) print k, c[k]}' | grep -v -E ' (_gfortran_|__m)' | sort
} > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt") maxsd/minsd sites, $(grep -vc '^#' "$OUT/bank/libm_calls.txt") routine/callee pairs"
(mkdir -p "$OUT/tree" && cd "$OUT/tree" && $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$OUT/tree" \
   -I"$OUT/build_oracle/mod" -I"$OUT/build_oracle/fs/src/mod" -I"$ICON/src/include" -fdump-tree-original \
   -c "$ICON/$MODF" -o tree.o && ls "$OUT/tree") || fail "tree dump"
if [ "${FIRST_BANK:-}" != 1 ]; then   # the banked listings must be byte for byte what this run produces
  nt=0
  for f in coverage.txt literals_r8k.txt minmax_sites.txt libm_calls.txt abort_cases.txt; do
    [ -s "$OUT/bank/$f" ] && [ -s "$PV/banked/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" \
      || { fail "banked $f differs from this run (or is empty)"; nt=$((nt + 1)); }
  done
  echo "RESULT banked text: $nt of 5 banked listings differ from this run"
fi

# --- what gets banked ----------------------------------------------------------------------------------
mkdir -p "$OUT/bank/fixtures"
command cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/bank/fixtures/"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"
  echo "scheme_file_sha256 $MODF_SHA256"; echo "particle_table_file_sha256 $MAINF_SHA256"
  $FC --version | head -1
  echo "fortran-support $FS_SHA"; echo "iconmath $IM_SHA"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_cov $FLAGS_ORACLE --coverage"; echo "flags_init $FLAGS_INIT"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "libgfortran $(ldd "$OUT/build_oracle/liboracle.so" | awk '/libgfortran/ {print $3}')"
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
