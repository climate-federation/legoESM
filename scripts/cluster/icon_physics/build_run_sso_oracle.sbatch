#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --job-name=icon_sso_oracle
#SBATCH --output=/burg/glab/users/pg2328/_icon_oracle_build/logs/sso-oracle-%j.out
#
# Build + run the compiled ICON 2026.10 sub-grid orography oracle (mo_sso_cosmo: sso,
# sso_setup, gw_stress, gw_profil; ForTress, CLAUDE.md RULE 6) and compare the JAX port.
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) build_run_sso_oracle.sbatch
# gfortran 8.5 -O0 -ffp-contract=off, no -fdefault-real-8 (every real literal in
# mo_sso_cosmo is kind-suffixed); cov = + --coverage.  Shims for mo_exception and
# mo_fortran_tools are in $PV/shims; mo_nwp_parameters is ICON's own.
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg/glab/users/pg2328/_icon_oracle_build
PV=$WT/.physics-validator/icon_oracle/sso_cosmo
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
FC=/usr/bin/gfortran
FLAGS="-O0 -ffp-contract=off"
F_B="--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp"
OUT=$B/out/sso_${SLURM_JOB_ID:-manual}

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
atm_phy_nwp/mo_nwp_parameters.f90 SHIM:mo_exception SHIM:mo_fortran_tools
atm_phy_schemes/mo_sso_cosmo.f90"
for s in $SRCS; do   # compiled ICON sources must equal the pinned commit
  case $s in SHIM:*) ;; *) git -C "$ICON" diff --quiet HEAD -- "src/$s" || { echo "ICON source modified: $s"; exit 2; } ;; esac
done
for d in fortran-support iconmath; do   # support checkouts at ICON's pinned gitlinks (vote K1)
  pin=$(git -C "$ICON" ls-tree HEAD "externals/$d" | awk '$2 == "commit" {print $3}')
  [ -n "$pin" ] && [ "$(git -C "$B/ext/$d" rev-parse HEAD)" = "$pin" ] || { echo "$d not at ICON gitlink ${pin:-?}"; exit 2; }
done
git -C "$B/ext/fortran-support" diff --quiet HEAD -- src/mo_iconlib_kind.F90 || { echo "fortran-support modified"; exit 2; }
git -C "$B/ext/iconmath" diff --quiet HEAD -- src/support/mo_math_constants.f90 || { echo "iconmath modified"; exit 2; }

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -ffree-line-length-none -fPIC -J$O/mod -I$O/mod -I$ICON/src/include"
  (cd "$O/obj" && $FC $cf -cpp -c "$B/ext/fortran-support/src/mo_iconlib_kind.F90" -o mo_iconlib_kind.o)
  (cd "$O/obj" && $FC $cf -c "$B/ext/iconmath/src/support/mo_math_constants.f90" -o mo_math_constants.o)
  for s in $SRCS; do
    case $s in
      SHIM:*) (cd "$O/obj" && $FC $cf -c "$PV/shims/${s#SHIM:}.f90" -o "${s#SHIM:}.o") ;;
      *) (cd "$O/obj" && $FC $cf -cpp -c "$ICON/src/$s" -o "$(basename "$s" .f90).o") ;;
    esac
  done
  (cd "$O/obj" && $FC $cf -c "$PV/oracle_wrapper.f90" -o oracle_wrapper.o)
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS"
build cov "$FLAGS --coverage"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  for d in fortran-support iconmath; do echo "$d $(git -C "$B/ext/$d" rev-parse HEAD)"; done
  echo "flags $FLAGS"; echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  for n in oracle cov; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"

export PYTHONPATH="$WT/src:$(ls -d $WT/packages/*/ | sed 's:/$::' | tr '\n' ':')$WT"
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1
for n in oracle cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "fixtures $n"
  tail -1 "$OUT/fix_$n.log"
done
$PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_cov" 2>&1 | tail -3 || fail "oracle vs cov"
(cd "$OUT/build_cov/obj" && for f in mo_sso_cosmo; do
   gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 && command cp -f "$f.f90.gcov" "$OUT/"; done) || fail "gcov report"
$PY - "$OUT" <<'PYEOF' | tee "$OUT/coverage.txt" || fail "coverage report"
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
rep = out / "mo_sso_cosmo.f90.gcov"                 # votes M3, N2: report with executed lines
ok = rep.exists() and any(re.match(r"\s*\d+\*?:\s*\d+:", ln) for ln in rep.read_text().splitlines())
sys.exit(0 if ok else 1)
PYEOF
FX=$OUT/fix_oracle
cd "$OUT"
echo "== A hard + SSE4_2 + no algsimp"
XLA_FLAGS="$F_B" $PY "$PV/port/compare_port.py" "$FX" || fail "A port not bitwise"
for mut in phillips frcrith; do
  echo "== C mutant $mut"
  XLA_FLAGS="$F_B" $PY "$PV/port/compare_port.py" "$FX" --mutant $mut | tail -1 && rc=0 || rc=$?
  case $rc in 4) echo "C $mut rc=4 (not bitwise, expected)";; 0) fail "MUTANT $mut BITWISE: control cannot fail";; *) fail "mutant $mut crashed rc=$rc";; esac
done
echo "== E RULE 5 gaps per column"
env -u XLA_FLAGS $PY "$PV/port/compare_port.py" "$FX" --gaps "$OUT/icon_sso_smooth_gaps.json" || fail "E gaps"
if [ -s "$OUT/failures.txt" ]; then echo "SSO_JOB_FAILED $OUT"; exit 1; fi
echo "SSO_JOB_DONE $OUT"
