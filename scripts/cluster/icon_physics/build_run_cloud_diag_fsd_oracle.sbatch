#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_cdfsd_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/nwp_cloud_diag_fsd/logs/oracle-%j.out
#
# Build + run the compiled ICON oracle of cloud_diag (mo_cloud_diag.f90) and
# calculate_fsd_mod (mo_fsd.f90); ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_cloud_diag_fsd/RULES.md.
#   sbatch -o <log> --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) \
#       build_run_cloud_diag_fsd_oracle.sbatch
# Sources: whole unmodified files, written from the pinned commits with `git show`
# (never the working trees).  Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off       -> liboracle.so, the banked fixtures
#   r8     : oracle + -fdefault-real-8   -> control, every array must be bitwise equal
#   cov    : oracle + --coverage         -> line / branch coverage of the fixtures
#   dbg    : oracle + -g                 -> source-line listing of the MIN/MAX and libm sites
#                                           (instruction stream checked identical to oracle)
# Result for banking: $OUT/bank (fixtures, meta.json, census.txt, coverage.txt,
# minmax_sites.txt, manifest.txt).  If the worktree holds anything in banked/, the new
# run must reproduce every .npz bitwise and coverage.txt / census.txt /
# minmax_sites.txt byte for byte, and the banked manifest must name the same build;
# a missing file fails.  A harness change that moves one of the text files
# therefore ends in ORACLE_JOB_FAILED with that one gate: re-bank from that run on
# purpose, and the run at the re-banking commit must be DONE.
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
EXT=/burg/glab/users/pg2328/_icon_oracle_build/ext
IM=$EXT/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7
FS=$EXT/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_cloud_diag_fsd
PV=$WT/.physics-validator/icon_oracle/nwp_cloud_diag_fsd
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=$B/out/${SLURM_JOB_ID:-manual}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ ! -e "$OUT" ] || { echo "$OUT exists (requeued job?): refusing to reuse old outputs"; exit 2; }
mkdir -p "$OUT/src" "$OUT/gcov" "$OUT/bank"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

# sources: the committed bytes of the pinned commits
get() { git -C "$1" show "$2:$3" > "$OUT/src/$(basename "$3")"; }
get "$FS" "$FS_SHA" src/mo_iconlib_kind.F90
get "$IM" "$IM_SHA" src/support/mo_math_constants.f90
for f in shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90 \
         physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90 \
         atm_phy_schemes/mo_lookup_tables_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90 \
         atm_phy_schemes/mo_cloud_diag.f90 atm_phy_schemes/mo_fsd.f90; do
  get "$ICON" "$ICON_SHA" "src/$f"
done
git -C "$WT" show "$EXPECT_SHA:.physics-validator/icon_oracle/nwp_cloud_diag_fsd/oracle_wrapper.f90" \
  > "$OUT/src/oracle_wrapper.f90"
ORDER="mo_iconlib_kind.F90 mo_math_constants.f90 mo_kind.f90 mo_granules_kind.f90 mo_granules_phys.f90
mo_physical_constants.f90 mo_lookup_tables_constants.f90 mo_thdyn_functions.f90 mo_cloud_diag.f90 mo_fsd.f90"
PORTED="mo_cloud_diag mo_fsd mo_thdyn_functions"

build() {  # build <name> <flags>
  local O=$OUT/build_$1 flags=$2 s
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  for s in $ORDER; do
    (cd "$O/obj" && $FC $flags -fPIC -cpp -J"$O/mod" -I"$O/mod" -c "$OUT/src/$s" -o "${s%.*}.o")
  done
  (cd "$O/obj" && $FC $flags -fPIC -cpp -J"$O/mod" -I"$O/mod" -c "$OUT/src/oracle_wrapper.f90" -o oracle_wrapper.o)
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $1: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"
build dbg "$FLAGS_ORACLE -g"
rc=0; cmp -s "$OUT/build_oracle/liboracle.so" "$OUT/build_r8/liboracle.so" || rc=$?
[ "$rc" = 1 ] || fail "the r8 control library is missing or is the oracle library (cmp status $rc)"

{ echo "worktree_sha $EXPECT_SHA"; echo "job ${SLURM_JOB_ID:-manual}"; echo "icon_sha $ICON_SHA"
  echo "iconmath_sha $IM_SHA"; echo "fortran-support_sha $FS_SHA"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$OUT/src" && sha256sum $ORDER | sed 's/^/src /')
  (cd "$OUT/src" && sha256sum oracle_wrapper.f90 | sed 's/^/harness /')
  (cd "$PV" && sha256sum fixtures.py run_oracle.py | sed 's/^/harness /')
  (cd "$PV/../cloud_cover" && sha256sum fixtures.py banked/fixtures/meta.json banked/fixtures/koe_outputs.npz \
     banked/fixtures/koe_strato.npz | sed 's/^/reused /; s|  |  cloud_cover/|')
} > "$OUT/manifest.txt"

export PYTHONPATH=$WT/src:$WT$(printf ':%s' "$WT"/packages/*) JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONDONTWRITEBYTECODE=1
for n in oracle r8 cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  if [ "$n" = oracle ]; then grep -v '^census' "$OUT/fix_$n.log" || true; else tail -1 "$OUT/fix_$n.log"; fi
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_r8" 2>&1 | tail -5 || fail "oracle vs r8 not bitwise"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tail -5 || fail "oracle vs cov not bitwise"

# coverage of the ported routines (gcov) + the MIN/MAX census of the oracle run
(cd "$OUT/build_cov/obj" && for f in $PORTED; do
   $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov/gcov_$f.txt" 2>&1 || fail "gcov $f"; done; cp -f ./*.gcov "$OUT/gcov/")
{ $PY "$PV/run_oracle.py" coverage "$OUT/gcov" || fail "coverage"; cat "$OUT/fix_oracle/census.txt"; } | tee "$OUT/coverage.txt"

# MIN/MAX operand order and libm calls, by source line (the -g objects carry the same instructions)
for f in $PORTED; do
  cmp <(cd "$OUT/build_oracle/obj" && objdump -d --no-show-raw-insn "$f.o") \
      <(cd "$OUT/build_dbg/obj" && objdump -d --no-show-raw-insn "$f.o") > /dev/null \
    && echo "RESULT dbg $f.o: instruction stream identical to the oracle object" \
    || fail "dbg object $f differs from the oracle object"
done
$PY "$PV/run_oracle.py" sites "$OUT/build_dbg/obj" $PORTED > "$OUT/minmax_sites.txt" || fail "sites"
echo "RESULT sites: $(grep -c '^== ' "$OUT/minmax_sites.txt") MIN/MAX instructions, $(grep -c '^call ' "$OUT/minmax_sites.txt") external call lines (pow, exp, __powidf2, module functions, malloc/free)"

cp -f "$OUT"/fix_oracle/*.npz "$OUT/fix_oracle/meta.json" "$OUT/fix_oracle/census.txt" "$OUT/coverage.txt" \
      "$OUT/minmax_sites.txt" "$OUT/manifest.txt" "$OUT/bank/"
echo "RESULT bank: $(ls "$OUT/bank" | wc -l) files, $(du -sb "$OUT/bank" | cut -f1) bytes in $OUT/bank"
if [ -n "$(ls -A "$PV/banked" 2> /dev/null)" ]; then   # anything banked: all of it must be there and reproduced
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked" 2>&1 | tail -5 || fail "banked fixtures moved or incomplete"
  for f in coverage.txt census.txt minmax_sites.txt; do   # coverage, census and the site listing must not move either
    cmp -s "$OUT/bank/$f" "$PV/banked/$f" && echo "RESULT banked $f: identical" || fail "banked $f moved or missing"
  done
  # the banked manifest must describe the same build: compiler, flags, glibc, source and oracle-library hashes
  prov() { grep -E '^(icon_sha|iconmath_sha|fortran-support_sha|GNU Fortran|flags_|glibc|lib_oracle|lib_r8|src |reused )' "$1"; }
  [ -f "$PV/banked/manifest.txt" ] && diff <(prov "$OUT/manifest.txt") <(prov "$PV/banked/manifest.txt") > /dev/null \
    && echo "RESULT banked manifest.txt: same compiler, flags, sources and oracle library" \
    || fail "banked manifest.txt missing or of another build"
else
  echo "RESULT banked: none in the worktree yet (first run)"
fi
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] && [ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] \
  || fail "worktree changed while the job ran"
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
