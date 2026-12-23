#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_slowphys_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/icon_port_jobs/scope2/nwp_slowphys_interface_postproc/oracle-%j.log
#
# Build + run the compiled ICON 2026.10 slow-physics interface oracle (post-processing around
# convection, SSO / GWD and cloud cover; ForTress, CLAUDE.md RULE 6;
# .physics-validator/icon_oracle/nwp_slowphys_interface_postproc/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) build_run_slowphys_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                     -> liboracle.so (banked)
#   r8     : oracle + -fdefault-real-8                 -> control, every array must be bitwise equal
#   cov    : oracle + --coverage                       -> line / branch coverage, bitwise equal too
# Compiled: ICON's mo_kind, mo_granules_kind, mo_granules_phys, mo_physical_constants (whole
# files), the lines extract.py copies byte for byte out of the three interface modules,
# mo_util_phys and mo_atm_phy_nwp_config (sha256-checked), stubs.f90 (storage only),
# oracle_wrapper.f90, and the set_acc_host_or_device shim of the sso_cosmo oracle.
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon2_build/nwp_slowphys_interface_postproc
PV=$WT/.physics-validator/icon_oracle/nwp_slowphys_interface_postproc
SHIM=$WT/.physics-validator/icon_oracle/sso_cosmo/shims/mo_fortran_tools.f90
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="-O0 -ffp-contract=off -fdefault-real-8"
OUT=$B/out/${SLURM_JOB_ID:-manual}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)  out $OUT"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

SRCS="shared/mo_kind.f90 physics_granules/common/mo_granules_kind.f90
physics_granules/common/mo_granules_phys.f90 shared/mo_physical_constants.f90"

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build_$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -ffree-line-length-none -fPIC -cpp -J$O/mod -I$O/mod -I$ICON/src/include -I$OUT/extract"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -c "$ICON/src/$s" -o "$(basename "$s" .f90).o")
  done
  (cd "$O/obj" && $FC $cf -c "$SHIM" -o mo_fortran_tools.o)
  (cd "$O/obj" && command cp -f "$OUT/extract/slowphys_icon_x.f90" "$PV/stubs.f90" "$PV/oracle_wrapper.f90" . \
     && $FC $cf -c slowphys_icon_x.f90 -o slowphys_icon_x.o && $FC $cf -c stubs.f90 -o stubs.o \
     && $FC $cf -c oracle_wrapper.f90 -o oracle_wrapper.o)
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" "$O"/obj/*.o
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_ORACLE --coverage"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "flags_cov $FLAGS_ORACLE --coverage"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname)"
  echo "python $($PY -c 'import sys, numpy; print(sys.version.split()[0], "numpy", numpy.__version__)')"
  for n in oracle r8 cov; do echo "lib_$n $(sha256sum "$OUT/build_$n/liboracle.so" | cut -d' ' -f1)"; done
} > "$OUT/manifest.txt"

for n in oracle r8 cov; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build_$n/liboracle.so" "$OUT/fix_$n" 2>&1 | tee "$OUT/fix_$n.log" || fail "fixtures $n"
done
for n in r8 cov; do
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "oracle vs $n"
done
if [ -d "$PV/banked/fixtures" ]; then   # a banked set must not move
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$PV/banked/fixtures" 2>&1 | tee "$OUT/compare_banked.log" || fail "fresh run vs banked"
else
  echo "RESULT no banked fixtures in this commit yet (first run)"
fi
# negative control: the comparison must be able to fail (one flipped bit in one output array)
$PY - "$OUT/fix_oracle" "$OUT/fix_flip" <<'PYEOF'
import pathlib, shutil, sys
import numpy as np
a, b = map(pathlib.Path, sys.argv[1:3])
shutil.rmtree(b, ignore_errors=True)
shutil.copytree(a, b)
z = dict(np.load(b / "conv_post_synth.npz"))
x = z["out_con_gust"].copy()
x.view(np.uint64)[0] ^= 1
z["out_con_gust"] = x
np.savez_compressed(b / "conv_post_synth.npz", **z)
PYEOF
rc=0; $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_flip" > "$OUT/compare_flip.log" 2>&1 || rc=$?
# exit 4 = the comparison ran to its end and found a difference (a crash exits with another status);
# the only difference reported must be the planted one
if [ "$rc" = 4 ] && [ "$(grep -c 'NOT bitwise' "$OUT/compare_flip.log")" = 2 ] \
   && [ "$(sed -n 1p "$OUT/compare_flip.log")" = "  conv_post_synth.npz out_con_gust: NOT bitwise" ] \
   && grep -q '^RESULT compare fix_oracle vs fix_flip: .* NOT bitwise$' "$OUT/compare_flip.log"; then
  echo "RESULT negative control: compare exits 4 on exactly the flipped array: $(tail -1 "$OUT/compare_flip.log")"
else
  fail "negative control: status $rc, expected 4 with the planted mismatch only"
fi
$PY "$PV/run_oracle.py" census "$OUT/fix_oracle" 2>&1 | tee "$OUT/census.txt" || fail "census: a designed arm is never taken"
objdump -d "$OUT/build_oracle/obj/oracle_wrapper.o" > "$OUT/oracle_wrapper.objdump.txt" 2>/dev/null \
  && objdump -d "$OUT/build_oracle/obj/slowphys_icon_x.o" > "$OUT/slowphys_icon_x.objdump.txt" 2>/dev/null \
  || echo "objdump not available (MIN / MAX operand order per site is read from it in the port stage)"

(cd "$OUT/build_cov/obj" && for f in oracle_wrapper slowphys_icon_x; do
   $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || exit 1; done
 command cp -f ./*.gcov "$OUT/") || fail "gcov report"
$PY - "$OUT" "$PV/extract.py" <<'PYEOF' | tee "$OUT/coverage.txt" || fail "coverage report"
import importlib.util, pathlib, re, sys
out = pathlib.Path(sys.argv[1])
spec = importlib.util.spec_from_file_location("extract", sys.argv[2]); ex = importlib.util.module_from_spec(spec); spec.loader.exec_module(ex)
first = {f"{k}.inc": (rel, b) for k, (rel, b, e) in ex.INCLUDES.items()}
files = sorted(f for f in out.glob("*.gcov") if f.name.split(".gcov")[0] in (*first, "slowphys_icon_x.f90"))
if len(files) != len(first) + 1:
    print(f"RESULT coverage: gcov files missing, found {[f.name for f in files]}"); sys.exit(1)
# gfortran's own branches on the header of nwp_cldcov_sanity_check (assumed-shape dummies), not source branches
HEADER = ("& qv, qc, qi,", "& cc_tot, qv_tot, qc_tot, qi_tot,")
gaps = 0
for f in files:
    name = f.name[:-5]
    never, untaken, src, nexec = [], [], None, 0
    for ln in f.read_text().splitlines():
        m = re.match(r"\s*([^:]+):\s*(\d+):(.*)", ln)
        if m:
            src = (int(m.group(2)), m.group(3).strip())
            tag = m.group(1).strip()
            nexec += tag not in ("-", "#####", "=====")
            if tag in ("#####", "====="):
                never.append(src)
        elif src and re.match(r"branch\s+\d+ (never executed|taken 0(%| |$))", ln):
            untaken.append(src)
    rel, off = first.get(name, ("generated module slowphys_icon_x", 1))
    where = lambda n: f"{rel}:{n + off - 1}" if name in first else f"slowphys_icon_x.f90:{n}"
    header = sorted(x for x in set(untaken) if x[1].startswith(HEADER))
    source = sorted(x for x in set(untaken) if not x[1].startswith(HEADER))
    gaps += len(never) + len(source) + (nexec == 0)
    print(f"RESULT coverage {name}: {nexec} lines executed, {len(never)} never executed, {len(source)} lines with an "
          f"untaken source branch, {len(header)} routine-header lines with compiler branches")
    for n, t in source:
        print(f"  UNCOVERED untaken-branch {where(n)}: {t[:100]}")
    for n, t in never:
        print(f"  UNCOVERED never-executed {where(n)}: {t[:100]}")
    for n, t in header:
        print(f"  header (compiler) {where(n)}: {t[:100]}")
print(f"RESULT coverage total: {gaps} uncovered lines / source branches in the extracted ICON code")
sys.exit(1 if gaps else 0)
PYEOF
du -sh --apparent-size "$OUT/fix_oracle" | sed 's/^/RESULT banked size /'
if [ -s "$OUT/failures.txt" ]; then echo "SLOWPHYS_ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "SLOWPHYS_ORACLE_JOB_DONE $OUT"
