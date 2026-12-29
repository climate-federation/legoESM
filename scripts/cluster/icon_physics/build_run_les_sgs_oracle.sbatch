#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_les_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/les_sgs_3d_metric/logs/oracle-%j.out
#
# Build + run the compiled ICON 3-D LES turbulence oracle (mo_sgs_turbmetric.f90, terrain metric terms, Smagorinsky and
# Deardorff TKE; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/les_sgs_3d_metric/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD)[,FIRST_BANK=1] <this file>
# ICON's scheme file is compiled unmodified, with -DPRIVATE=PUBLIC so that its routines can be called one by one.
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off -finit-real=zero   local arrays that ICON reads before setting them are 0 (vote Q3)
#   r8     : oracle flags + -fdefault-real-8          -> must be bitwise equal to oracle
#   cov    : oracle flags + --coverage                -> must be bitwise equal to oracle
#   bounds : oracle flags + -fcheck=bounds            -> must be bitwise equal to oracle (no other out-of-bounds access)
#   undef  : -O0 -ffp-contract=off -finit-real=snan, p_test_run = .FALSE. and NaN in the work arrays the driver allocates
#            without setting them: what changes depends on memory ICON never sets; only the Deardorff path may
set -euo pipefail

WT=${WT:?WT (pinned job worktree) not set}
KEY=les_sgs_3d_metric
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PV=$WT/.physics-validator/icon_oracle/$KEY
SCHEME=$WT/docs/icon_port/schemes/$KEY.json
HARNESS="scripts/cluster/icon_physics/build_run_les_sgs_oracle.sbatch
$(printf ".physics-validator/icon_oracle/$KEY/%s " stubs.f90 stubs_intp.f90 extract.py oracle_wrapper.f90 fixtures.py run_oracle.py)"
LISTINGS="extract_manifest.txt coverage.txt minmax_sites.txt libm_calls.txt undefined.txt"
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
export PYTHONPATH=$WT/src:$WT$(printf ':%s' "$WT"/packages/*)
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
F0="-O0 -ffp-contract=off"
FLAGS_ORACLE="$F0 -finit-real=zero"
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
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] || { echo "fortran-support not at $FS_SHA"; exit 2; }
clean "$FS" || { echo "fortran-support dirty (or git failed)"; exit 2; }
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] || { echo "iconmath not at $IM_SHA"; exit 2; }
clean "$IM" || { echo "iconmath dirty (or git failed)"; exit 2; }
mkdir -p "$OUT/bank"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" > "$OUT/bank/extract_manifest.txt" || { cat "$OUT/bank/extract_manifest.txt"; exit 2; }
echo "RESULT source: $(grep -c '^file' "$OUT/bank/extract_manifest.txt") ICON files are the pinned ones"

LES=$ICON/src/atm_phy_les/mo_sgs_turbmetric.f90
SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90 physics_granules/common/mo_granules_phys.f90
shared/mo_physical_constants.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90
@im:support/mo_math_constants.f90 @im:support/mo_gridman_constants.f90 @im:support/mo_math_types.f90
@im:support/mo_math_utilities.F90 @im:support/mo_lib_loopindices.F90 @im:interpolation/mo_lib_interpolation_scalar.F90
@im:interpolation/mo_lib_intp_rbf.F90 @pv:stubs.f90 configure_model/mo_les_config.f90
shr_horizontal/mo_icon_interpolation_scalar.f90 shr_horizontal/mo_intp_rbf.f90 @pv:stubs_intp.f90
atm_dyn_iconam/mo_nh_vert_interp_les.f90 @x:mo_statistics_x.f90 @les @pv:oracle_wrapper.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1 s f d
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$F0" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 1 > "$O/fs_build.log"
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$O/fs/src/mod -I$ICON/src/include -I$OUT/extract"
  for s in $SRCS; do
    d=
    case $s in
      @im:*) f=$IM/src/${s#@im:} ;;
      @pv:*) f=$PV/${s#@pv:} ;;
      @x:*) f=$OUT/extract/${s#@x:} ;;
      @les) f=$LES d=-DPRIVATE=PUBLIC ;;
      *) f=$ICON/src/$s ;;
    esac
    (cd "$O/obj" && $FC $cf $d -c "$f" -o "$O/obj/$(basename "${f%.*}").o")
  done
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$O/fs/src/libfortran-support.a"
  echo "built $name: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
BUILDS="oracle r8 cov bounds undef"
pids=()
build oracle "$FLAGS_ORACLE" > "$OUT/build_oracle.log" 2>&1 & pids+=($!)
build r8 "$FLAGS_ORACLE -fdefault-real-8" > "$OUT/build_r8.log" 2>&1 & pids+=($!)
build cov "$FLAGS_ORACLE --coverage" > "$OUT/build_cov.log" 2>&1 & pids+=($!)
build bounds "$FLAGS_ORACLE -fcheck=bounds" > "$OUT/build_bounds.log" 2>&1 & pids+=($!)
build undef "$F0 -finit-real=snan" > "$OUT/build_undef.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
for n in $BUILDS; do tail -n 1 "$OUT/build_$n.log"; done
[ "$bad" = 0 ] || { grep -hE -B6 -A2 "Error" "$OUT"/build_*.log | head -60; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
if [ "${FIRST_BANK:-}" = 1 ]; then   # new inputs, made on this machine; every other run reads the banked ones
  run fixtures "$OUT/build_oracle/liboracle.so" "$OUT/fix_oracle" > "$OUT/fix_oracle.log" 2>&1 || fail "fixtures oracle"
  IN=$OUT/fix_oracle
else
  IN=$PV/banked/fixtures
  run fixtures "$OUT/build_oracle/liboracle.so" "$OUT/fix_oracle" --inputs "$IN" > "$OUT/fix_oracle.log" 2>&1 || fail "fixtures oracle"
fi
grep -E '^RESULT|^  (reach|range)|Error' "$OUT/fix_oracle.log" || tail -20 "$OUT/fix_oracle.log"
[ -f "$IN/grid.npz" ] || { echo "ORACLE_JOB_FAILED no inputs $OUT"; exit 1; }
for n in r8 cov bounds; do
  run fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" --inputs "$IN" > "$OUT/fix_$n.log" 2>&1 || { fail "fixtures $n"; tail -20 "$OUT/fix_$n.log"; }
  run compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "oracle vs $n"
done
run fixtures "$OUT/build_undef/liboracle.so" "$OUT/fix_undef" --inputs "$IN" --unpinned > "$OUT/fix_undef.log" 2>&1 || true
run compare "$OUT/fix_oracle" "$OUT/fix_undef" --undefined > "$OUT/bank/undefined.txt" 2>&1 || fail "unset memory reaches an undeclared array"
sed -i "s/fix_//g" "$OUT/bank/undefined.txt"; tail -1 "$OUT/bank/undefined.txt"
grep -q -- '-> BITWISE$' "$OUT/compare_r8.log" || fail "no BITWISE verdict for r8"
# planted failure: one array changed in its last bit must be rejected
command cp -r "$OUT/fix_r8" "$OUT/fix_planted"
$PY - "$OUT/fix_planted/smag_implicit.npz" <<'PYEOF'
import sys
import numpy as np
z = dict(np.load(sys.argv[1]))
z["out_ddt_u"][3, 4] = np.nextafter(z["out_ddt_u"][3, 4], np.inf)
np.savez_compressed(sys.argv[1], **z)
PYEOF
rc=0; run compare "$OUT/fix_oracle" "$OUT/fix_planted" > "$OUT/control_planted.log" 2>&1 || rc=$?
if [ "$rc" = 1 ] && tail -1 "$OUT/control_planted.log" | grep -q -- '-> NOT BITWISE$'; then echo "RESULT control: one changed last bit is rejected"
else fail "control: a changed last bit was not rejected (rc=$rc)"; fi

run budget "$OUT/fix_oracle" || fail "budget"

# --- two defects of ICON's Deardorff path, each shown by a process that dies -------------------------------
probe() {  # probe <build> <what> <pattern expected in the log>
  local rc=0; ulimit -c 0; run probe "$OUT/build_$1/liboracle.so" "$IN" "$2" > "$OUT/probe_$2.log" 2>&1 || rc=$?
  echo "exit $rc" >> "$OUT/probe_$2.log"
  if [ "$rc" != 0 ] && grep -q "calling ICON's driver" "$OUT/probe_$2.log" && ! grep -q "driver returned" "$OUT/probe_$2.log" \
     && grep -q -- "$3" "$OUT/probe_$2.log"; then
    echo "RESULT probe $2 ($1 build): ICON's driver dies, exit $rc: $(grep -m1 -E "$3" "$OUT/probe_$2.log" | cut -c1-160)"
  else fail "probe $2: expected a crash with '$3' (rc=$rc)"; tail -5 "$OUT/probe_$2.log"; fi
}
probe oracle kh_ie "^exit 139"      # 128 + SIGSEGV
probe bounds tke_bounds "Index '9' of dimension 2 of array 'var' above upper bound of 8"

# --- coverage, MIN/MAX operand order, libm calls, expression trees ----------------------------------------
OBJN=mo_sgs_turbmetric
(cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . $OBJN.o > "$OUT/gcov.txt" 2>&1 \
   && command cp -f $OBJN.f90.gcov smagorinsky_strain_rate.inc.gcov "$OUT/") || fail "gcov"
{ run coverage "$OUT/$OBJN.f90.gcov" "$SCHEME"
  echo "RESULT coverage smagorinsky_strain_rate.inc: $(grep -cE '^ +[0-9]+\*?:' "$OUT/smagorinsky_strain_rate.inc.gcov") lines executed," \
    "$(grep -c '#####:' "$OUT/smagorinsky_strain_rate.inc.gcov" || true) never executed"
} > "$OUT/bank/coverage.txt" || fail "coverage"
grep '^RESULT' "$OUT/bank/coverage.txt"
OBJ=$OUT/build_oracle/obj/$OBJN.o
{ echo "# gfortran 10.2 -O0 oracle object: every maxsd/minsd with the 6 preceding lines."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -d "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next}
    {buf[n++ % 7] = $0}
    /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'
} > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 oracle object: external call sites per routine, without gfortran run-time and module procedures."
  objdump -dr "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++}
    END {for (k in c) print k, c[k]}' | grep -v -E ' (_gfortran_|__m)' | sort
} > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt") maxsd/minsd sites, $(grep -vc '^#' "$OUT/bank/libm_calls.txt") routine/callee pairs"
(mkdir -p "$OUT/tree" && cd "$OUT/tree" && $FC $FLAGS_ORACLE -ffree-line-length-none -fPIC -cpp -J"$OUT/tree" \
   -I"$OUT/build_oracle/mod" -I"$OUT/build_oracle/fs/src/mod" -I"$ICON/src/include" -fdump-tree-original \
   -c "$LES" -o tree.o && [ -s $OBJN.f90.004t.original ]) || fail "tree dump"

# --- the bank ------------------------------------------------------------------------------------------
mkdir -p "$OUT/bank/fixtures"
command cp -f "$OUT"/fix_oracle/*.npz "$OUT/bank/fixtures/"
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  echo "fortran-support $FS_SHA"; echo "iconmath $IM_SHA"
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_ORACLE -fdefault-real-8"; echo "flags_cov $FLAGS_ORACLE --coverage"
  echo "flags_bounds $FLAGS_ORACLE -fcheck=bounds"; echo "flags_undef $F0 -finit-real=snan"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  # ICON's object file, not the library: the library contains the path of this job's extract directory
  for n in $BUILDS; do echo "object_$n $(sha "$OUT/build_$n/obj/$OBJN.o")"; done
  (cd "$WT" && sha256sum $HARNESS)
  (cd "$OUT/bank" && sha256sum fixtures/*)
} > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank ($(ls "$OUT/bank/fixtures" | wc -l) fixture files)"
if [ "${FIRST_BANK:-}" = 1 ]; then
  if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
  echo "ORACLE_BANKING_RUN_DONE (committed bank not enforced) $OUT"; exit 0
fi
run compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked fixtures moved"
M=$PV/banked/manifest.txt; X='^[0-9a-f]{64}  '
(cd "$PV/banked" && grep -E "${X}fixtures/" manifest.txt | sha256sum -c --quiet) \
  && [ "$(grep -E "${X}fixtures/" "$M" | cut -c67- | sort)" = "$(cd "$PV/banked" && ls fixtures/* | sort)" ] \
  && (cd "$WT" && grep -E "${X}(\.physics-validator|scripts)/" "$M" | sha256sum -c --quiet) \
  && [ "$(grep -E "${X}(\.physics-validator|scripts)/" "$M" | cut -c67- | sort)" = "$(printf '%s\n' $HARNESS | sort)" ] \
  && grep -qx "icon_sha $ICON_SHA" "$M" && grep -qx "object_oracle $(sha "$OBJ")" "$M" \
  && echo "RESULT banked manifest: fixture, harness and oracle object hashes agree with this run" \
  || fail "banked manifest does not describe the banked files or this oracle object"
nt=0
for f in $LISTINGS; do
  [ -s "$OUT/bank/$f" ] && [ -s "$PV/banked/$f" ] && cmp -s "$OUT/bank/$f" "$PV/banked/$f" \
    || { fail "banked $f differs from this run (or is empty)"; nt=$((nt + 1)); }
done
echo "RESULT banked text: $nt of $(echo $LISTINGS | wc -w) banked listings differ from this run"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
