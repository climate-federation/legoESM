#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_aerocnum_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_aerosol_cloud_number_coupling/logs/oracle-%j.out
#
# Build + run the compiled ICON aerosol / cloud-droplet-number oracle (mo_cpl_aerosol_microphys.f90;
# ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_aerosol_cloud_number_coupling/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) <this file>
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off
#   cov    : oracle flags + --coverage                 -> must be bitwise equal to oracle
#   r8     : oracle flags + -fdefault-real-8           -> must differ exactly in the cases tagged "sp"
#   r8k    : r8 flags on a copy whose single-precision literals carry an explicit kind 4 (LITERALS
#            below) -> must be bitwise equal to oracle: the literal list is complete (vote A4)
# The scheme module is ICON's file with blank line 21 replaced by one PUBLIC statement (vote A2: the
# tables and the lookup routines are PRIVATE); every other byte and every line number is ICON's.
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
MODF=src/atm_phy_schemes/mo_cpl_aerosol_microphys.f90
MODF_SHA256=5923c0bc139b70feb65c454678e5cd1efec6e10ee616b0a367af99b0bd2c5bde
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_aerosol_cloud_number_coupling
KEY=nwp_aerosol_cloud_number_coupling
PV=$WT/.physics-validator/icon_oracle/$KEY
SCHEME=$WT/docs/icon_port/schemes/$KEY.json
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=$B/out/oracle_${SLURM_JOB_ID:-manual}
PUBLIC_LINE='  PUBLIC :: lookupt_2D, lookupt_4D, ltab4D, ltab2D, nccn_lookupcreate_segalkhain_4D, nccn_lookupcreate_segalkhain_2D, interpol_nccn_segalkhain_4D, interpol_nccn_segalkhain_2D, ice_nucleation_cooper, ice_nucleation_demott'
# r8k: the unsuffixed literals of the exercised routines whose single-precision value is not the
# double one (sulfrac, aermpm, r2, LOG10 arguments of specccn_segalkhain_cams; pi and ln 2 of
# ncn_from_tau_aerosol_speccnconst and its dust twin).  48 lines.
LITERALS=(-e '1097,1136s/^( *[a-z0-9]+\([0-9]+\) *= *)([0-9.]+(E-[0-9]+)?)/\1\2_4/'
          -e '1138,1148s/LOG10\(([0-9.]+)\)/LOG10(\1_4)/'
          -e '1360s/3\.141592653589793/&_4/' -e '1479s/3\.141592653589793/&_4/'
          -e '1399s/0\.693147180559945286/&_4/' -e '1503s/0\.693147180559945286/&_4/')
N_LITERALS=48
LITERAL_LINES=$(echo {1097..1107} {1111..1121} {1126..1136} {1138..1148} 1360 1399 1479 1503)

clean() {  # clean <repo> [pathspec]: tracked files unmodified; a failing git is "not clean"
  local s; s=$(git -C "$1" status --porcelain --untracked-files=no "${@:2}") || return 1; [ -z "$s" ]
}
[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
clean "$WT" || { echo "worktree dirty (or git failed)"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
clean "$ICON" -- src || { echo "ICON src dirty (or git failed)"; exit 2; }
[ "$(sha256sum < "$ICON/$MODF" | cut -d' ' -f1)" = "$MODF_SHA256" ] || { echo "scheme file sha256 mismatch"; exit 2; }
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
clean "$FS" || { echo "fortran-support dirty (or git failed)"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
clean "$IM" || { echo "iconmath dirty (or git failed)"; exit 2; }
mkdir -p "$OUT/src/oracle" "$OUT/src/r8k" "$OUT/bank"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# --- the two module sources -------------------------------------------------------------------
SRC_O=$OUT/src/oracle/mo_cpl_aerosol_microphys.f90
SRC_K=$OUT/src/r8k/mo_cpl_aerosol_microphys.f90
[ -z "$(sed -n 21p "$ICON/$MODF")" ] || { echo "line 21 of the scheme file is not blank"; exit 2; }
awk -v l="$PUBLIC_LINE" 'NR == 21 {print l; next} {print}' "$ICON/$MODF" > "$SRC_O"
[ "$(sed -n 21p "$SRC_O")" = "$PUBLIC_LINE" ] && cmp -s <(sed 21d "$ICON/$MODF") <(sed 21d "$SRC_O") \
  || { echo "oracle module source differs from ICON beyond line 21"; exit 2; }
echo "RESULT source: oracle module = ICON file (sha256 ${MODF_SHA256:0:16}) with line 21 (blank) -> PUBLIC statement, all other lines identical"
sed -E "${LITERALS[@]}" "$SRC_O" > "$SRC_K"
awk 'NR == FNR {a[FNR] = $0; next} a[FNR] != $0 {print FNR ": " a[FNR] "  ->  " $0}' "$SRC_O" "$SRC_K" > "$OUT/bank/literals_r8k.txt"
nlit=$(wc -l < "$OUT/bank/literals_r8k.txt")
[ "$nlit" = "$N_LITERALS" ] && [ "$(wc -l < "$SRC_O")" = "$(wc -l < "$SRC_K")" ] \
  || { echo "r8k literal edit changed $nlit lines, expected $N_LITERALS"; exit 2; }
[ "$(cut -d: -f1 "$OUT/bank/literals_r8k.txt" | tr '\n' ' ' | sed 's/ $//')" = "$LITERAL_LINES" ] \
  || { echo "r8k literal edit touched other lines than the listed ones"; exit 2; }
awk 'NR == FNR {a[FNR] = $0; next}
     a[FNR] != $0 {t = $0   # the edited line has one of the four forms, and without its single _4 it is the original
       form = ($0 ~ /^ *(sulfrac|aermpm|r2)\([0-9]+\) *= *[0-9.]+(E-[0-9]+)?_4( *!.*)?$/ ||
               $0 ~ /^ *lsigs\([0-9]+\) *= *LOG10\([0-9.]+_4\) *$/ ||
               $0 ~ /^ *REAL\(KIND=wp\), PARAMETER :: pi = 3\.141592653589793_4 *$/ ||
               $0 ~ /^ *z1oe_rho = z12 \/ 0\.693147180559945286_4 *!/)
       if (!form || gsub(/_4/, "", t) != 1 || t != a[FNR]) bad++}
     END {exit bad > 0}' "$SRC_O" "$SRC_K" || { echo "an r8k edit is not exactly one _4 appended to the real literal"; exit 2; }
echo "RESULT source: r8k copy appends _4 to one literal on each of the $nlit listed lines, nothing else (bank/literals_r8k.txt)"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
atm_phy_schemes/mo_2mom_mcrph_types.f90 configure_model/mo_2mom_mcrph_config.f90
atm_phy_schemes/mo_2mom_mcrph_setup.f90 physics_granules/microphys_1mom/gscp_data.f90
physics_granules/microphys_1mom/gscp_graupel.f90 physics_granules/microphys_1mom/gscp_kessler.f90
physics_granules/microphys_1mom/gscp_cloudice.f90 physics_granules/microphys_1mom/gscp_ice.f90
physics_granules/microphys_1mom/microphysics_1mom_schemes.f90"

build() {  # build <name> <flags> <scheme module source>
  local name=$1 flags=$2 src=$3 O=$OUT/build_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$FSM -I$ICON/src/include"
  $FC $cf -c "$IM/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o")
  done
  (cd "$O/obj" && $FC $cf -c "$src" -o "$O/obj/mo_cpl_aerosol_microphys.o")
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'  module $(basename "$(dirname "$src")")"
}
build oracle "$FLAGS_ORACLE" "$SRC_O"
build cov "$FLAGS_ORACLE --coverage" "$SRC_O"
build r8 "$FLAGS_R8" "$SRC_O"
build r8k "$FLAGS_R8" "$SRC_K"

# --- fixtures and controls --------------------------------------------------------------------
for n in oracle cov r8 r8k; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" 2>&1 | tee "$OUT/fix_$n.log" || fail "fixtures $n"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tee "$OUT/compare_cov.log" || fail "oracle vs cov"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8k" 2>&1 | tee "$OUT/compare_r8k.log" || fail "oracle vs r8k"
$PY "$PV/run_oracle.py" compare --sp "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tee "$OUT/compare_r8.log" || fail "oracle vs r8 (sp set)"
# controls that the two gates can fail: the plain comparison must reject r8, the sp gate must reject r8k,
# each with its own verdict line (a crash is not a rejection)
rc=0; $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" > "$OUT/control_plain.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_plain.log" | grep -q -- '-> NOT BITWISE$'; then
  echo "RESULT control: the bitwise comparison rejects oracle vs r8 ($(tail -1 "$OUT/control_plain.log" | sed 's/.*: //'))"
else fail "control: the bitwise comparison did not reject the r8 build with a verdict (rc=$rc)"; fi
rc=0; $PY "$PV/run_oracle.py" compare --sp "$OUT/fix_oracle" "$OUT/fix_r8k" > "$OUT/control_sp.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_sp.log" | grep -q -- '-> SP SET MISMATCH'; then
  echo "RESULT control: the sp gate rejects oracle vs r8k ($(tail -1 "$OUT/control_sp.log" | sed 's/.*-> //' | cut -c1-60))"
else fail "control: the sp gate did not reject the r8k build with a verdict (rc=$rc)"; fi
if [ -d "$PV/banked/fixtures" ]; then   # the banked outputs must not move
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked fixtures moved"
elif [ "${FIRST_BANK:-}" = 1 ]; then
  echo "RESULT banked: FIRST_BANK=1, nothing banked in this commit yet"
else
  fail "no banked fixtures in this commit (FIRST_BANK=1 is for the first banking run only)"
fi

# --- coverage, MIN/MAX operand order, run-time libm calls ---------------------------------------
(cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . mo_cpl_aerosol_microphys.o > "$OUT/gcov.txt" 2>&1 \
   && command cp -f mo_cpl_aerosol_microphys.f90.gcov "$OUT/") || fail "gcov"
$PY "$PV/run_oracle.py" coverage "$OUT/mo_cpl_aerosol_microphys.f90.gcov" "$SCHEME" > "$OUT/bank/coverage.txt" || fail "coverage"
grep '^RESULT' "$OUT/bank/coverage.txt"
OBJ=$OUT/build_oracle/obj/mo_cpl_aerosol_microphys.o
{ echo "# gfortran 10.2 -O0 oracle object: every maxsd/minsd with the 6 preceding lines."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -dr "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next}
    {buf[n++ % 7] = $0}
    /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'
} > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 oracle object: external call SITES emitted per routine (count of sites, not of"
  echo "# executed calls), without the gfortran run-time and module procedures. An EXP, LOG, LOG10 or real power"
  echo "# that is not listed for a routine is no library call there (folded at compile time, or an integer power"
  echo "# expanded inline). MIN, MAX and FLOOR are inline instructions, never calls (see minmax_sites.txt)."
  objdump -dr "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++}
    END {for (k in c) print k, c[k]}' | grep -v -E ' (_gfortran_|__)' | sort
} > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt") maxsd/minsd sites, $(grep -vc '^#' "$OUT/bank/libm_calls.txt") routine/callee pairs"

if [ -d "$PV/banked" ]; then   # the banked listings must be byte for byte what this run produces
  nt=0
  for f in coverage.txt literals_r8k.txt minmax_sites.txt libm_calls.txt; do
    [ -s "$OUT/bank/$f" ] && [ -s "$PV/banked/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" \
      || { fail "banked $f differs from this run (or is empty)"; nt=$((nt + 1)); }
  done
  echo "RESULT banked text: $nt of 4 banked listings differ from this run"
fi

# --- what gets banked ---------------------------------------------------------------------------
mkdir -p "$OUT/bank/fixtures"
command cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/bank/fixtures/"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "scheme_file_sha256 $MODF_SHA256"
  $FC --version | head -1
  echo "fortran-support $FS_SHA"; echo "iconmath $IM_SHA"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_cov $FLAGS_ORACLE --coverage"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov r8 r8k; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$WT" && sha256sum .physics-validator/icon_oracle/$KEY/{oracle_wrapper.f90,oracle.py,fixtures.py,run_oracle.py} \
     scripts/cluster/icon_physics/build_run_aerosol_cloud_number_oracle.sbatch docs/icon_port/schemes/$KEY.json)
  (cd "$OUT/bank" && sha256sum fixtures/*)
} > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank ($(ls "$OUT/bank/fixtures" | wc -l) fixture files)"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
