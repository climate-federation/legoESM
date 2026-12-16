#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --job-name=icon_cldcov_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/logs/cldcov-oracle-%j.out
#
# Build + run the compiled ICON cloud-cover oracle (ForTress, CLAUDE.md RULE 6) and
# compare the JAX port against it.
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) build_run_cloud_cover_oracle.sbatch
# Builds (system gfortran 8.5, -O0 -ffp-contract=off, the ICON graupel oracles' flags):
#   oracle : -fdefault-real-8 ; noflag : without it (control) ; cov : oracle + --coverage
# Then: fixtures with each build, bitwise oracle-vs-control comparisons, gcov branch
# coverage, and the port compare (A hard + glibc + SSE4_2 + algsimp off -> bitwise;
# C mutants -> must NOT be bitwise; B default widths -> RULE 5 gap json).
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/cloud_cover
CONDA=/burg-archive/glab/users/jn2808/.conda/envs/legoesm
PY=$CONDA/bin/python
FC=/usr/bin/gfortran
CC=/usr/bin/gcc
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_ORACLE="-O0 -ffp-contract=off -fdefault-real-8"
FLAGS_NOFLAG="-O0 -ffp-contract=off"
F_B="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
OUT=$B/out/cldcov_${SLURM_JOB_ID:-manual}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain -- .physics-validator packages tests scripts)" ] || { echo "tree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90
atm_phy_schemes/mo_lookup_tables_constants.f90 shared/mo_impl_constants_grf.f90
shared/mo_impl_constants.f90 atm_phy_schemes/mo_thdyn_functions.f90
atm_phy_schemes/mo_cloud_diag.f90 atm_phy_schemes/mo_cover_cosmo.f90
atm_phy_schemes/mo_cloud_cover.f90 physics_granules/cldcov_koe/mo_cldcov_koe_types.f90
physics_granules/cldcov_koe/mo_cldcov_koe.f90 physics_granules/cldcov_koe/mo_cldcov_koe_public.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$B/build/cldcov_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$B/ext/fortran-support" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$FLAGS_ORACLE" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local FSM=$O/fs/src/mod FSL=$O/fs/src/libfortran-support.a
  local cf="$flags -fPIC -J$O/mod -I$O/mod -I$FSM -I$ICON/src/include"
  $FC $cf -c "$B/ext/iconmath/src/support/mo_math_constants.f90" -o "$O/obj/mo_math_constants.o"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -cpp -c "$ICON/src/$s" -o "$O/obj/$(basename "$s" .f90).o")
  done
  $FC $cf -c "$PV/oracle_wrapper.f90" -o "$O/obj/oracle_wrapper.o"
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o "$FSL"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build noflag "$FLAGS_NOFLAG"
build cov "$FLAGS_ORACLE --coverage"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  for d in fortran-support iconmath; do echo "$d $(git -C "$B/ext/$d" rev-parse HEAD)"; done
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_noflag $FLAGS_NOFLAG"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle noflag cov; do echo "lib_$n $(sha256sum "$B/build/cldcov_$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"

export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
for n in oracle noflag cov; do
  $PY "$PV/run_oracle.py" fixtures "$B/build/cldcov_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  tail -1 "$OUT/fix_$n.log"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_noflag" 2>&1 | tail -3 || fail "oracle vs noflag"
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tail -3 || fail "oracle vs cov"
(cd "$B/build/cldcov_cov/obj" && for f in mo_cldcov_koe mo_cldcov_koe_public mo_cover_cosmo mo_cloud_cover; do
   gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1; cp -f "$f.f90.gcov" "$OUT/" 2>/dev/null || true; done)
$PY - "$OUT" <<'PYEOF' | tee "$OUT/coverage.txt"
import re, sys, pathlib
out = pathlib.Path(sys.argv[1])
for f in sorted(out.glob("*.f90.gcov")):
    never, untaken, src = [], [], None
    for ln in f.read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip())
            if m.group(1).strip() == "#####":
                never.append(src)
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken.append(src)
    print(f"RESULT coverage {f.name}: {len(never)} lines never executed, {len(set(untaken))} lines with an untaken branch")
    for n, t in sorted(set(untaken)):
        print(f"  untaken-branch {f.name.split('.')[0]}:{n}: {t[:110]}")
    for n, t in never:
        print(f"  never-executed {f.name.split('.')[0]}:{n}: {t[:110]}")
PYEOF
FX=$OUT/fix_oracle
cd "$OUT"
echo "== A hard + glibc + SSE4_2 + no algsimp"
XLA_FLAGS="$F_B" $PY "$PV/port/compare_port.py" "$FX" --libm --gap-json "$OUT/hard_gap.json" || fail "A port not bitwise"
for mut in pow dqsdt; do
  echo "== C mutant $mut"
  XLA_FLAGS="$F_B" $PY "$PV/port/compare_port.py" "$FX" --libm --mutant $mut | tail -1 && rc=0 || rc=$?
  case $rc in 4) echo "C $mut rc=4 (not bitwise, expected)";; 0) fail "MUTANT $mut BITWISE: control cannot fail";; *) fail "mutant $mut crashed rc=$rc";; esac
done
echo "== B default widths"; $PY "$PV/port/compare_port.py" "$FX" --widths default --gap-json "$OUT/default_gap.json" | tail -30 || fail "B crashed"
echo "== E per-column RULE 5 gaps"; $PY "$PV/port/smooth_gaps.py" "$FX" --write "$OUT/icon_cloud_cover_smooth_gaps.json" || fail "E gaps"
if [ -s "$OUT/failures.txt" ]; then echo "CLDCOV_JOB_FAILED $OUT"; exit 1; fi
echo "CLDCOV_JOB_DONE $OUT"
