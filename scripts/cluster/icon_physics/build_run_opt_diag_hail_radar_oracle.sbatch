#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=10G
#SBATCH --job-name=icon_hr_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_opt_diag_hail_radar/logs/oracle-%j.out
#
# Build + run the compiled oracle of ICON's hydrometeor, hail and radar diagnostics (14 routines of
# mo_opt_nwp_diagnostics.f90; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_opt_diag_hail_radar/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD)[,FIRST_BANK=1] <this file>
# FIRST_BANK=1 writes a new bank to $OUT/bank; without it the committed bank must be reproduced.
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                                        -> the reference
#   cov    : oracle flags + --coverage                                    -> bitwise equal to oracle
#   chk    : oracle flags + run-time checks (bounds, pointers) + local variables preset to signalling NaN,
#            -99999, .TRUE.                                               -> bitwise equal to oracle
#   r8     : oracle flags + -fdefault-real-8 -fdefault-double-8           -> differs exactly in the arrays tagged sp
#   r8k    : r8 flags; the literal 263.15 of compute_field_tcond_max and the literals of ICON's particle table carry
#            an explicit kind 4                                           -> bitwise equal to oracle: these are all the
#            single-precision literals that matter for what the fixtures exercise
#   mut/*  : the oracle with one planted change (mutants.txt)             -> every one must change an output
# (fortran-support is built with the oracle flags in every build: with default reals promoted its generic real2string is
# ambiguous.  It supplies message, finish, init and set_acc_host_or_device only.)
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=nwp_opt_diag_hail_radar
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
MAINF=src/atm_phy_schemes/mo_2mom_mcrph_main.f90
MAINF_SHA256=09f513f65c955903ed5080da196fb2bae21f0b54df7b8c50e19923ca06be1faf
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
NETCDF=/burg-archive/glab/users/jn2808/.conda/envs/legoesm   # netcdf-fortran, only linked (wet-growth table I/O, never called)
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PV=$WT/.physics-validator/icon_oracle/$KEY
SCHEME=$WT/docs/icon_port/schemes/$KEY.json
HARNESS="scripts/cluster/icon_physics/build_run_opt_diag_hail_radar_oracle.sbatch
$(printf ".physics-validator/icon_oracle/$KEY/%s " extract.py stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py mutants.txt)"
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_CHK="$FLAGS_ORACLE -fcheck=bounds,do,mem,pointer -finit-real=snan -finit-integer=-99999 -finit-logical=true -finit-derived"
FLAGS_R8="$FLAGS_ORACLE -fdefault-real-8 -fdefault-double-8"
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
[ "$(sha "$ICON/$MAINF")" = "$MAINF_SHA256" ] || { echo "$MAINF sha256 mismatch"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
clean "$FS" || { echo "fortran-support dirty (or git failed)"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
clean "$IM" || { echo "iconmath dirty (or git failed)"; exit 2; }
mkdir -p "$OUT/bank" "$OUT/src_r8k"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# --- sources: the verbatim extract, and the r8k copies ---------------------------------------------------
$PY -I "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/bank/extract_manifest.txt"
$PY -I "$PV/extract.py" "$ICON/src" "$OUT/extract_k4" k4 | grep 'k4 edit'
SRC_K=$OUT/src_r8k/mo_2mom_mcrph_main.f90            # lines 159-415: the particle table
sed -E '159,415s/^( *& +)([0-9]+\.[0-9]*)( *,)/\1\2_4\3/' "$ICON/$MAINF" > "$SRC_K"
diff "$ICON/$MAINF" "$SRC_K" > "$OUT/bank/literals_r8k.txt" || true
sed 's/_4\( *,\)/\1/' "$SRC_K" | cmp -s - <(sed 's/_4\( *,\)/\1/' "$ICON/$MAINF") || { echo "the r8k edit changed more than kinds"; exit 2; }
echo "RESULT source: ICON's routines are verbatim spans; the r8k copies add kind 4 to $(grep -c '^>' "$OUT/bank/literals_r8k.txt") literals of the particle table and to 263.15"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90 configure_model/mo_2mom_mcrph_config.f90 STUBS
LIBLOOP shared/mo_loopindices.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
atm_phy_schemes/mo_2mom_mcrph_types.f90
atm_phy_schemes/mo_2mom_mcrph_config_default.f90 atm_phy_schemes/mo_2mom_mcrph_setup.f90
atm_phy_schemes/mo_2mom_mcrph_dmin_wetgrowth.f90 atm_phy_schemes/mo_2mom_mcrph_util.f90
atm_phy_schemes/mo_2mom_mcrph_processes.f90 MAIN
physics_granules/microphys_1mom/gscp_data.f90
physics_granules/microphys_1mom/gscp_graupel.f90 physics_granules/microphys_1mom/gscp_kessler.f90
physics_granules/microphys_1mom/gscp_cloudice.f90 physics_granules/microphys_1mom/gscp_ice.f90
physics_granules/microphys_1mom/microphysics_1mom_schemes.f90
atm_phy_nwp/mo_opt_nwp_reflectivity.f90 QSUM DIAG"

build() {  # build <name> <flags> <two-moment main source> <extract directory>
  local name=$1 flags=$2 main=$3 ex=$4 O=$OUT/build_$1 s src
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$FLAGS_ORACLE" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 1 > "$O/fs_build.log"
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$O/fs/src/mod -I$NETCDF/include -I$ICON/src/include"
  $FC $cf -c "$IM/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  for s in $SRCS; do
    case $s in
      STUBS) src=$PV/stubs.f90 ;; MAIN) src=$main ;; LIBLOOP) src=$IM/src/support/mo_lib_loopindices.F90 ;;
      QSUM) src=$ex/mo_nh_diagnose_pres_temp.f90 ;; DIAG) src=$ex/opt_diag_hail_radar_x.f90 ;; *) src=$ICON/src/$s ;;
    esac
    (cd "$O/obj" && $FC $cf -c "$src" -o "$O/obj/$(basename "${src%.*}").o")
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$O/fs/src/libfortran-support.a" \
    -L"$NETCDF/lib" -lnetcdff -Wl,-rpath,"$NETCDF/lib"
  echo "built $name: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
pids=()
build oracle "$FLAGS_ORACLE" "$ICON/$MAINF" "$OUT/extract" > "$OUT/build_oracle.log" 2>&1 & pids+=($!)
build cov "$FLAGS_ORACLE --coverage" "$ICON/$MAINF" "$OUT/extract" > "$OUT/build_cov.log" 2>&1 & pids+=($!)
build chk "$FLAGS_CHK" "$ICON/$MAINF" "$OUT/extract" > "$OUT/build_chk.log" 2>&1 & pids+=($!)
build r8 "$FLAGS_R8" "$ICON/$MAINF" "$OUT/extract" > "$OUT/build_r8.log" 2>&1 & pids+=($!)
build r8k "$FLAGS_R8" "$SRC_K" "$OUT/extract_k4" > "$OUT/build_r8k.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
tail -qn 1 "$OUT"/build_{oracle,cov,chk,r8,r8k}.log
[ "$bad" = 0 ] || { grep -hE -A4 "Error" "$OUT"/build_*.log | head -40; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
lib() { echo "$OUT/build_$1/liboracle.so"; }
run fixtures "$(lib oracle)" "$OUT/fix_oracle" > "$OUT/fix_oracle.log" 2>&1 || { fail "fixtures"; tail -20 "$OUT/fix_oracle.log"; }
grep '^RESULT' "$OUT/fix_oracle.log" || true
if [ "${FIRST_BANK:-}" = 1 ]; then
  REF=$OUT/fix_oracle
  echo "RESULT banked: FIRST_BANK=1, this run makes a new bank; differences from the committed one are only listed:"
  [ ! -d "$PV/banked/fixtures" ] || run compare "$REF" "$PV/banked/fixtures" 2>&1 | tail -5 || true
else
  REF=$PV/banked/fixtures                    # the committed inputs must give the committed outputs
  [ -d "$REF" ] || { fail "no banked fixtures in this commit (use FIRST_BANK=1)"; echo "ORACLE_JOB_FAILED $OUT"; exit 1; }
  run replay "$(lib oracle)" "$REF" "$OUT/rep_oracle" > "$OUT/rep_oracle.log" 2>&1 || fail "replay oracle"
  run compare "$REF" "$OUT/rep_oracle" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked fixtures moved"
  if run compare "$REF" "$OUT/fix_oracle" > "$OUT/compare_regenerated.log" 2>&1; then echo "INFO regenerated inputs equal the banked ones"
  else echo "INFO regenerated fixtures differ from the banked ones (numpy on another CPU; not a gate)"; fi
  M=$PV/banked/manifest.txt                  # and its manifest must describe them and this oracle
  H='^[0-9a-f]{64}  '
  (cd "$PV/banked" && grep -E "${H}fixtures/" manifest.txt | sha256sum -c --quiet) \
    && [ "$(grep -E "${H}fixtures/" "$M" | cut -c67- | sort)" = "$(cd "$PV/banked" && ls fixtures/* | sort)" ] \
    && (cd "$WT" && grep -E "${H}(\.physics-validator|scripts)/" "$M" | sha256sum -c --quiet) \
    && [ "$(grep -E "${H}(\.physics-validator|scripts)/" "$M" | cut -c67- | sort)" = "$(printf '%s\n' $HARNESS | sort)" ] \
    && grep -qx "icon_sha $ICON_SHA" "$M" && grep -qx "lib_oracle $(sha "$(lib oracle)")" "$M" \
    && echo "RESULT banked manifest: fixture, harness and oracle library hashes agree with this run" \
    || fail "banked manifest does not describe the banked files or this oracle library"
fi
for n in cov chk r8 r8k; do
  run replay "$(lib $n)" "$REF" "$OUT/rep_$n" > "$OUT/rep_$n.log" 2>&1 || { fail "replay $n"; tail -20 "$OUT/rep_$n.log"; }
done
for n in cov chk r8k; do run compare "$REF" "$OUT/rep_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "oracle vs $n"; done
run compare --sp "$REF" "$OUT/rep_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "oracle vs r8 (sp set)"
rc=0; run compare "$REF" "$OUT/rep_r8" > "$OUT/control_plain.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_plain.log" | grep -q -- '-> NOT BITWISE$'; then
  echo "RESULT control: the bitwise comparison rejects oracle vs r8 ($(tail -1 "$OUT/control_plain.log" | sed 's/.*: //'))"
else fail "control: the bitwise comparison did not reject the r8 build with a verdict (rc=$rc)"; fi
run abort "$(lib oracle)" "$OUT/bank/abort_cases.txt" || fail "abort arms"
run abort "$(lib cov)" "$OUT/abort_cov.txt" > "$OUT/abort_cov.log" 2>&1 || fail "abort arms, cov build"

# --- planted changes: recompile the extract with one edited line, relink, replay the sets that must notice it ----
mutant() {  # mutant <name> <line> <sed substitution> <sets>
  local d=$OUT/mut/$1 O=$OUT/build_oracle X=opt_diag_hail_radar_x
  mkdir -p "$d/mod"
  sed "$2$3" "$OUT/extract/$X.f90" > "$d/$X.f90"
  [ "$(diff "$OUT/extract/$X.f90" "$d/$X.f90" | grep -c '^>')" = 1 ] || { echo "RESULT mutant $1: THE EDIT CHANGED NOTHING"; return 1; }
  $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$d/mod" -I"$O/mod" -I"$O/fs/src/mod" -I"$ICON/src/include" \
    -c "$d/$X.f90" -o "$d/$X.o" || return 1
  $FC -shared -Wl,-Bsymbolic $FLAGS_ORACLE -o "$d/liboracle.so" $(ls "$O"/obj/*.o | grep -v "/$X.o") "$d/$X.o" \
    "$O/fs/src/libfortran-support.a" -L"$NETCDF/lib" -lnetcdff -Wl,-rpath,"$NETCDF/lib" || return 1
  run mutant "$d/liboracle.so" "$REF" "$d/$1" "$4"
}
mkdir -p "$OUT/mut"
grep -v '^#' "$PV/mutants.txt" > "$OUT/mut/list"
while IFS='|' read -r n l s t; do
  n=$(echo $n) l=$(echo $l) t=$(echo $t) s=$(echo "$s" | sed 's/^ *//;s/ *$//')
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n || true; done
  mutant "$n" "$l" "$s" "$t" > "$OUT/mut/$n.log" 2>&1 &
done < "$OUT/mut/list"
wait
cat "$OUT"/mut/*.log | grep '^RESULT' > "$OUT/mutants.log" || true
nm=$(wc -l < "$OUT/mut/list"); nr=$(grep -c -- '-> REJECTED$' "$OUT/mutants.log" || true)
echo "RESULT mutants: $nr of $nm planted changes change an output"
[ "$nr" = "$nm" ] || { fail "planted changes that survive"; grep -v -- '-> REJECTED$' "$OUT/mutants.log" || true; grep -L '^RESULT' "$OUT"/mut/*.log || true; }

# --- coverage, MIN/MAX operand order, run-time libm calls, expression trees ------------------------------
X=opt_diag_hail_radar_x
for o in $X mo_nh_diagnose_pres_temp; do
  (cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . $o.o > "$OUT/gcov_$o.txt" 2>&1 && command cp -f $o.f90.gcov "$OUT/") || fail "gcov $o"
done
run coverage "$SCHEME" "$OUT/$X.f90.gcov" "$OUT/mo_nh_diagnose_pres_temp.f90.gcov" > "$OUT/bank/coverage.txt" || fail "coverage"
cat "$OUT/bank/coverage.txt"
: > "$OUT/empty.gcov"; rc=0; run coverage "$SCHEME" "$OUT/empty.gcov" > "$OUT/control_coverage.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && grep -q -- '-> NO COVERAGE DATA$' "$OUT/control_coverage.log"; then echo "RESULT control: an empty gcov file is rejected"
else fail "control: an empty gcov file was not rejected (rc=$rc)"; fi
OBJ=$OUT/build_oracle/obj/$X.o
{ echo "# gfortran 10.2 -O0 oracle object: every maxsd/minsd with the 6 preceding lines."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -d "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next}
    {buf[n++ % 7] = $0}
    /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'
} > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 oracle object: external call SITES per routine (sites, not executed calls), without the"
  echo "# gfortran run-time.  __powidf2(x, 3) is libgcc's x * (x * x)."
  objdump -dr "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++}
    END {for (k in c) print k, c[k]}' | grep -v -E ' _gfortran_' | sort
} > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt") maxsd/minsd sites; $(grep -E ' (exp|log|pow|sqrt|__powidf2) ' "$OUT/bank/libm_calls.txt" | sed 's/.*_MOD_//' | paste -sd';')"
(mkdir -p "$OUT/tree" && cd "$OUT/tree" && $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$OUT/tree" \
   -I"$OUT/build_oracle/mod" -I"$OUT/build_oracle/fs/src/mod" -I"$ICON/src/include" -fdump-tree-original \
   -c "$OUT/extract/$X.f90" -o tree.o && ls "$OUT/tree") || fail "tree dump"
if [ "${FIRST_BANK:-}" != 1 ]; then   # the banked listings must be byte for byte what this run produces
  nt=0
  for f in extract_manifest.txt coverage.txt literals_r8k.txt minmax_sites.txt libm_calls.txt abort_cases.txt; do
    [ -s "$OUT/bank/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" || { fail "banked $f differs from this run (or is empty)"; nt=$((nt + 1)); }
  done
  echo "RESULT banked text: $nt of 6 banked listings differ from this run"
fi

# --- what gets banked ----------------------------------------------------------------------------------
mkdir -p "$OUT/bank/fixtures"
command cp -f "$REF"/*.npz "$REF/meta.json" "$OUT/bank/fixtures/"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "particle_table_file_sha256 $MAINF_SHA256"
  $FC --version | head -1
  echo "fortran-support $FS_SHA"; echo "iconmath $IM_SHA"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_cov $FLAGS_ORACLE --coverage"; echo "flags_chk $FLAGS_CHK"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "libgfortran $(ldd "$(lib oracle)" | awk '/libgfortran/ {print $3}')"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov chk r8 r8k; do echo "lib_$n $(sha "$(lib $n)")"; done
  (cd "$WT" && sha256sum $HARNESS)
  (cd "$OUT/bank" && sha256sum fixtures/*)
} > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank ($(ls "$OUT/bank/fixtures" | wc -l) fixture files)"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
if [ "${FIRST_BANK:-}" = 1 ]; then echo "ORACLE_BANKING_RUN_DONE (committed bank not enforced) $OUT"; exit 0; fi
echo "ORACLE_JOB_DONE $OUT"
