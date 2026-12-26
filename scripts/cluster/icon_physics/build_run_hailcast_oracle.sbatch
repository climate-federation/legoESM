#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --job-name=icon_hc_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_hailcast/logs/oracle-%j.out
#
# Build + run the compiled oracle of ICON's hail growth model HAILCAST (mo_diag_hailcast.f90, compiled whole and
# unchanged; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_hailcast/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD)[,FIRST_BANK=1] <this file>
# FIRST_BANK=1 writes a new bank to $OUT/bank; without it the committed bank must be reproduced.
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                                  -> the reference
#   cov    : oracle flags + --coverage                              -> bitwise equal
#   chk    : oracle flags + bounds/do/mem/pointer checks, local variables preset to signalling NaN and -99999 -> bitwise equal
#   r8     : oracle flags + -fdefault-real-8 -fdefault-double-8     -> bitwise equal: no single-precision literal
#   trace  : ICON's file with 5 inserted lines (trace.py)           -> same diameters, whatever the unset variables hold
#   mut/*  : one planted change of ICON's file (mutants.txt)        -> every one must change a banked output
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
KEY=nwp_hailcast
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
SRC=$ICON/src/diagnostics/atmosphere/mo_diag_hailcast.f90
SRC_SHA256=04d9fc6b52b4a21bedb4116b5479c7a0e6fd755a278a0a91b82f2231b07b13a5
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
FS=$EXT/fortran-support; FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2      # mo_iconlib_kind only
IM=$EXT/iconmath;        IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7      # mo_math_constants, mo_lib_loopindices
B=/burg-archive/glab/users/pg2328/_icon2_build/$KEY
PVR=.physics-validator/icon_oracle/$KEY
PV=$WT/$PVR
HARNESS="scripts/cluster/icon_physics/build_run_hailcast_oracle.sbatch .physics-validator/icon_oracle/nwp_opt_diag_hail_radar/run_oracle.py
$(printf "$PVR/%s " stubs.f90 oracle_wrapper.f90 trace.py fixtures.py run_oracle.py mutants.txt)"
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-} PYTHONDONTWRITEBYTECODE=1
FLAGS="-O0 -ffp-contract=off"
OUT=$B/out/oracle_${SLURM_JOB_ID:?run through sbatch}
clean() { local s; s=$(git -C "$1" status --porcelain --untracked-files=no "${@:2}") || return 1; [ -z "$s" ]; }
sha() { sha256sum < "$1" | cut -d' ' -f1; }
stop() { echo "PREFLIGHT FAIL: $*"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "${EXPECT_SHA:-}" ] || stop "worktree HEAD is not EXPECT_SHA"
clean "$WT" || stop "worktree dirty"
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] && clean "$ICON" -- src || stop "ICON clone"
[ "$(sha "$SRC")" = "$SRC_SHA256" ] || stop "mo_diag_hailcast.f90 sha256"
[ "$(git -C "$FS" rev-parse HEAD)" = "$FS_SHA" ] && clean "$FS" || stop "fortran-support"
[ "$(git -C "$IM" rev-parse HEAD)" = "$IM_SHA" ] && clean "$IM" || stop "iconmath"
mkdir -p "$OUT/bank"; : > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job $SLURM_JOB_ID  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

KERNELS="terminl vaporclose massagr heatbud breakup melt"
GLOBAL=$(printf -- '--globalize-symbol=__mo_diag_hailcast_MOD_%s ' $KERNELS)   # private in ICON's module, called from outside here
CHAIN="$FS/src/mo_iconlib_kind.F90 $IM/src/support/mo_math_constants.f90 $ICON/src/shared/mo_kind.f90
$ICON/src/physics_granules/common/mo_granules_kind.f90 $ICON/src/physics_granules/common/mo_granules_phys.f90
$ICON/src/shared/mo_physical_constants.f90 $ICON/src/shared/mo_impl_constants_grf.f90 $ICON/src/shared/mo_impl_constants.f90
$PV/stubs.f90 $IM/src/support/mo_lib_loopindices.F90 $ICON/src/shared/mo_loopindices.f90"
build() {  # build <name> <flags> <hailcast source>
  local O=$OUT/build_$1 s f; mkdir -p "$O/mod" "$O/obj"
  local cf="$2 -ffree-line-length-none -fPIC -cpp -J$O/mod -I$ICON/src/include"
  cd "$O/obj"
  for s in $CHAIN; do $FC $cf -c "$s" -o "$(basename "${s%.*}").o"; done
  sed -n '/^MODULE hc_trace/,/^END MODULE hc_trace/p' "$PV/oracle_wrapper.f90" > "$O/hc_trace.f90"
  sed -n '/^MODULE icon_hailcast_oracle/,$p' "$PV/oracle_wrapper.f90" > "$O/oracle_entry.f90"
  $FC $cf -c ../hc_trace.f90 -o hc_trace.o          # relative: gfortran writes the path into the library
  $FC $cf -c "$3" -o mo_diag_hailcast.o
  objcopy $GLOBAL mo_diag_hailcast.o
  for f in $KERNELS; do nm mo_diag_hailcast.o | grep -q " T __mo_diag_hailcast_MOD_$f\$" || { echo "no global symbol $f"; return 1; }; done
  $FC $cf -c ../oracle_entry.f90 -o oracle_entry.o
  $FC -shared -Wl,-Bsymbolic $2 -o "$O/liboracle.so" *.o
  echo "built $1: $(sha "$O/liboracle.so" | cut -c1-16)  flags='$2'"
}
$PY -I "$PV/trace.py" "$SRC" "$OUT/hailcast_trace.f90"
pids=()
build oracle "$FLAGS" "$SRC" > "$OUT/build_oracle.log" 2>&1 & pids+=($!)
build cov "$FLAGS --coverage" "$SRC" > "$OUT/build_cov.log" 2>&1 & pids+=($!)
build chk "$FLAGS -fcheck=bounds,do,mem,pointer -finit-real=snan -finit-integer=-99999" "$SRC" > "$OUT/build_chk.log" 2>&1 & pids+=($!)
build r8 "$FLAGS -fdefault-real-8 -fdefault-double-8" "$SRC" > "$OUT/build_r8.log" 2>&1 & pids+=($!)
build trace "$FLAGS" "$OUT/hailcast_trace.f90" > "$OUT/build_trace.log" 2>&1 & pids+=($!)
bad=0; for p in "${pids[@]}"; do wait "$p" || bad=1; done
tail -qn 1 "$OUT"/build_{oracle,cov,chk,r8,trace}.log
[ "$bad" = 0 ] || { grep -hE -B6 -A3 "Error" "$OUT"/build_*.log | head -60; echo "ORACLE_JOB_FAILED build $OUT"; exit 1; }

# --- fixtures and controls ---------------------------------------------------------------------------
run() { $PY "$PV/run_oracle.py" "$@"; }
lib() { echo "$OUT/build_$1/liboracle.so"; }
TEXT="coverage.txt libm_calls.txt minmax_sites.txt"
if [ "${FIRST_BANK:-}" = 1 ]; then
  REF=$OUT/bank/fixtures
  run fixtures "$(lib oracle)" "$REF" || { fail fixtures; echo "ORACLE_JOB_FAILED $OUT"; exit 1; }
else
  REF=$PV/banked/fixtures                    # the committed inputs must give the committed outputs
  run fixtures "$(lib oracle)" "$OUT/rep_oracle" "$REF" || fail "replay oracle"
  run compare "$REF" "$OUT/rep_oracle" || fail "banked fixtures moved"
  M=$PV/banked/manifest.txt
  (cd "$PV/banked" && grep -E '^[0-9a-f]{64}  (fixtures|trace)/' manifest.txt | sha256sum -c --quiet) \
    && [ "$(grep -cE '^[0-9a-f]{64}  (fixtures|trace)/' "$M")" = "$(ls "$PV"/banked/fixtures/* "$PV"/banked/trace/* | wc -l)" ] \
    && (cd "$WT" && grep -E '^[0-9a-f]{64}  (\.physics-validator|scripts)/' "$M" | sha256sum -c --quiet) \
    && grep -qx "icon_sha $ICON_SHA" "$M" && grep -qx "lib_oracle $(sha "$(lib oracle)")" "$M" \
    && echo "RESULT banked manifest: fixture, harness and oracle library hashes agree with this run" || fail "banked manifest"
fi
for n in cov chk r8; do
  run fixtures "$(lib $n)" "$OUT/rep_$n" "$REF" > "$OUT/rep_$n.log" 2>&1 || { fail "replay $n"; tail -20 "$OUT/rep_$n.log"; }
  run compare "$REF" "$OUT/rep_$n" || fail "oracle vs $n"
done
run trace "$(lib trace)" "$REF" "$OUT/bank/trace" || fail "trace"
[ "${FIRST_BANK:-}" = 1 ] || run compare "$PV/banked/trace" "$OUT/bank/trace" || fail "banked trace moved"

# --- planted changes -----------------------------------------------------------------------------------
mutant() {  # mutant <name> <line> <sed substitution>
  local d=$OUT/mut/$1 O=$OUT/build_oracle; mkdir -p "$d/mod"
  sed "$2$3" "$SRC" > "$d/mo_diag_hailcast.f90"
  ! cmp -s "$SRC" "$d/mo_diag_hailcast.f90" || { echo "RESULT mutant $1: THE EDIT CHANGED NOTHING"; return 1; }
  $FC $FLAGS -ffree-line-length-none -fPIC -cpp -J"$d/mod" -I"$O/mod" -c "$d/mo_diag_hailcast.f90" -o "$d/m.o" && objcopy $GLOBAL "$d/m.o" || return 1
  $FC -shared -Wl,-Bsymbolic $FLAGS -o "$d/liboracle.so" $(ls "$O"/obj/*.o | grep -v /mo_diag_hailcast.o) "$d/m.o" || return 1
  timeout 300 $PY "$PV/run_oracle.py" mutant "$d/liboracle.so" "$REF" "$d/$1"
}
mkdir -p "$OUT/mut"; grep -v '^#' "$PV/mutants.txt" > "$OUT/mut/list"
while IFS='|' read -r n l s; do
  n=$(echo $n) l=$(echo $l) s=$(echo "$s" | sed 's/^ *//;s/ *$//')
  while [ "$(jobs -rp | wc -l)" -ge 4 ]; do wait -n || true; done
  mutant "$n" "$l" "$s" > "$OUT/mut/$n.log" 2>&1 &
done < "$OUT/mut/list"
wait
cat "$OUT"/mut/*.log | grep '^RESULT mutant' > "$OUT/mutants.log" || true
nm=$(wc -l < "$OUT/mut/list"); nr=$(grep -c -- '-> REJECTED$' "$OUT/mutants.log" || true)
echo "RESULT mutants: $nr of $nm planted changes change an output"
[ "$nr" = "$nm" ] || { fail "planted changes that survive"; grep -v -- '-> REJECTED$' "$OUT/mutants.log" || true; grep -L '^RESULT mutant' "$OUT"/mut/*.log || true; }

# --- coverage, MIN/MAX operand order, run-time libm calls --------------------------------------------------
(cd "$OUT/build_cov/obj" && $GCC/bin/gcov -b -c -o . mo_diag_hailcast.o > "$OUT/gcov.txt" 2>&1 && command cp -f mo_diag_hailcast.f90.gcov "$OUT/") || fail gcov
run coverage "$OUT/mo_diag_hailcast.f90.gcov" > "$OUT/bank/coverage.txt" || fail coverage
cat "$OUT/bank/coverage.txt"
OBJ=$OUT/build_oracle/obj/mo_diag_hailcast.o
{ echo "# gfortran 10.2 -O0 object: every maxsd/minsd with the 6 preceding lines.  AT&T 'minsd src,dst' = (dst < src) ? dst : src."
  objdump -d "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2; n = 0; next} {buf[n++ % 7] = $0}
    /\t(max|min)sd / {print "== " fn; for (i = (n > 7 ? n - 7 : 0); i < n; i++) print buf[i % 7]}'; } > "$OUT/bank/minmax_sites.txt"
{ echo "# gfortran 10.2 -O0 object: external call sites per routine (sites, not executed calls)."
  objdump -dr "$OBJ" | awk '/^[0-9a-f]+ <.*>:$/ {fn = $2} /R_X86_64_PLT32/ {split($NF, a, "-"); c[fn " " a[1]]++} END {for (k in c) print k, c[k]}' \
    | grep -v _gfortran_ | sort; } > "$OUT/bank/libm_calls.txt"
echo "RESULT sites: $(grep -c '^==' "$OUT/bank/minmax_sites.txt") maxsd/minsd; $(grep -v '^#' "$OUT/bank/libm_calls.txt" | sed 's/.*_MOD_//' | paste -sd';')"
if [ "${FIRST_BANK:-}" != 1 ]; then
  for f in $TEXT; do cmp -s "$OUT/bank/$f" "$PV/banked/$f" || fail "banked $f differs from this run"; done
  mkdir -p "$OUT/bank/fixtures"; command cp -f "$REF"/*.npz "$OUT/bank/fixtures/"
fi
{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "hailcast_sha256 $SRC_SHA256"; $FC --version | head -1
  echo "fortran-support $FS_SHA"; echo "iconmath $IM_SHA"; echo "flags_oracle $FLAGS"
  echo "glibc $(ldd --version | head -1)"; echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job $SLURM_JOB_ID"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in oracle cov chk r8 trace; do echo "lib_$n $(sha "$(lib $n)")"; done
  (cd "$WT" && sha256sum $HARNESS); (cd "$OUT/bank" && sha256sum fixtures/* trace/*); } > "$OUT/bank/manifest.txt"
echo "RESULT bank: $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
if [ "${FIRST_BANK:-}" = 1 ]; then echo "ORACLE_BANKING_RUN_DONE (committed bank not enforced) $OUT"; exit 0; fi
echo "ORACLE_JOB_DONE $OUT"
