#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_2daero_oracle
#
# Build + run the compiled ICON 2-D aerosol source oracle (dust, sea salt, anthropogenic, fire, SO4 nucleation,
# diffusion; ForTress, CLAUDE.md RULE 6; .physics-validator/icon_oracle/nwp_2d_aerosol_sources/RULES.md).
#   sbatch -o <log> --export=ALL,WT=<job worktree>,EXPECT_SHA=$(git -C <job worktree> rev-parse HEAD) \
#          build_run_2d_aerosol_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                       -> writes the fixtures
#   r8     : oracle + -fdefault-real-8                   -> control, bitwise equal
#   cov    : oracle + --coverage                         -> line/branch coverage (gcov), bitwise equal
#   chk    : oracle + -fcheck=all -finit-real=snan       -> no out-of-bounds or uninitialised read, bitwise equal
# Compiled whole and unmodified: ICON mo_aerosol_sources_types, mo_aerosol_sources, mo_aerosol_util (without
# __ECRAD), mo_loopindices, mo_thdyn_functions and the constant modules; iconmath mo_lib_laplace with its
# USEd modules; the fortran-support library; libmtime (ICON's pinned submodule commit, built once with the plain
# flags).  Verbatim, sha-checked spans: calc_ustar, rel_hum, nabla2_scalar (extract.py).  stubs.f90: storage only.
set -euo pipefail

WT=${WT:?set WT to the job worktree}
KEY=nwp_2d_aerosol_sources
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
IM=/burg/glab/users/pg2328/_icon_oracle_build/ext/iconmath
IM_SHA=a66ba16b446d4e816613532b14694368d2fc57b7      # ICON's submodule pointer externals/iconmath
FS=/burg/glab/users/pg2328/_icon_oracle_build/ext/fortran-support
FS_SHA=f15d8eb5e67487363e60f614d5b89b3748c694b2      # externals/fortran-support
B=${B:-/burg-archive/glab/users/pg2328/_icon2_build/$KEY}
MT=$B/ext/mtime
MT_SHA=9e4c2bf28a67b0c3b9639c08909d4cbf318af629      # externals/mtime
PV=$WT/.physics-validator/icon_oracle/$KEY
PY=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
CMAKE=/burg/opt/anaconda3-2020.11/anaconda3/bin/cmake
FLAGS_oracle="-O0 -ffp-contract=off"
FLAGS_r8="$FLAGS_oracle -fdefault-real-8"
FLAGS_cov="$FLAGS_oracle --coverage"
FLAGS_chk="$FLAGS_oracle -fcheck=all -finit-real=snan"
OUT=${OUT:-$B/out/2daero_${SLURM_JOB_ID:-manual}}

pinned() {  # pinned <tree> <sha> <path>: at that commit, nothing changed and nothing untracked (a failing git is a failure)
  local st
  [ "$(git -C "$1" rev-parse HEAD)" = "$2" ] || { echo "$1 not at $2"; exit 2; }
  st=$(git -C "$1" status --porcelain --untracked-files=all -- "$3") || { echo "git status failed in $1"; exit 2; }
  [ -z "$st" ] || { echo "$1 has local changes: $st"; exit 2; }
}
pinned "$WT" "${EXPECT_SHA:?EXPECT_SHA not set}" .
# an ignored file in the harness directory could shadow a module that run_oracle.py imports
extra=$(git -C "$WT" status --porcelain --untracked-files=all --ignored -- "$PV") || { echo "git status failed"; exit 2; }
[ -z "$extra" ] || { echo "files in $PV that are not committed: $extra"; exit 2; }
pinned "$ICON" "$ICON_SHA" src
pinned "$IM" "$IM_SHA" .
pinned "$FS" "$FS_SHA" .
pinned "$MT" "$MT_SHA" .
[ ! -e "$OUT" ] || { echo "$OUT exists: every run builds in a fresh directory"; exit 2; }
mkdir -p "$OUT"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  $($FC --version | head -1)"

$PY "$PV/extract.py" "$ICON/src" "$OUT/extract" | tee "$OUT/extract_manifest.txt"

mkdir -p "$OUT/mtime"
( cd "$OUT/mtime"
  for c in "$MT"/src/*.c; do $CC -O0 -fPIC -std=gnu99 -I"$MT/include" -c "$c"; done
  for f in mtime_constants mtime_error_handling mtime_c_bindings libmtime; do
    $FC $FLAGS_oracle -fPIC -cpp -ffree-line-length-none -c "$MT/src/f90/$f.f90"
  done )

S=$ICON/src
SRCS="$S/shared/mo_kind.f90 $S/physics_granules/common/mo_granules_kind.f90 $S/physics_granules/common/mo_granules_phys.f90
$S/shared/mo_physical_constants.f90 $S/shared/mo_impl_constants_grf.f90 $S/shared/mo_impl_constants.f90
$S/atm_phy_schemes/mo_lookup_tables_constants.f90 $S/atm_phy_schemes/mo_thdyn_functions.f90
$IM/src/support/mo_math_constants.f90 $IM/src/support/mo_lib_loopindices.F90 $IM/src/horizontal/mo_lib_divrot.F90
$IM/src/horizontal/mo_lib_gradients.F90 $IM/src/interpolation/mo_lib_interpolation_scalar.F90 $IM/src/horizontal/mo_lib_laplace.F90
$PV/stubs.f90 $S/shared/mo_loopindices.f90 $OUT/extract/mo_util_phys.f90 $OUT/extract/mo_math_laplace.f90
$S/atm_phy_schemes/mo_aerosol_sources_types.f90 $S/atm_phy_schemes/mo_aerosol_sources.f90 $S/atm_phy_schemes/mo_aerosol_util.f90
$PV/oracle_wrapper.f90"
COVERED="mo_aerosol_sources.f90 mo_aerosol_sources_types.f90 mo_aerosol_util.f90 mo_util_phys.f90 mo_math_laplace.f90 mo_lib_laplace.F90"
# ICON's PRIVATE functions that oracle_wrapper.f90 calls by symbol name (vote Q2)
PRIVATE_FUNCTIONS="calc_wgrav calc_hsnow_fac calc_aerosol_dust_correta_fecan1998 calc_aerosol_dust_corrz0_raupach1993
calc_aerosol_dust_ustart_shaolu2000 calc_aerosol_dust_mflux_kok2014 calc_dust_aod calc_ssa_sst_weighting calc_ssa_aod calc_ccrit"

build() {  # build <name>
  local name=$1 O=$OUT/build/$1 flags s f globalize=
  eval "flags=\$FLAGS_$name"
  mkdir -p "$O/mod" "$O/obj"
  $CMAKE -S "$FS" -B "$O/fs" -DCMAKE_Fortran_COMPILER=$FC -DCMAKE_C_COMPILER=$CC \
    -DCMAKE_BUILD_TYPE= -DCMAKE_Fortran_FLAGS="$flags" -DCMAKE_C_FLAGS="-O0" \
    -DBUILD_SHARED_LIBS=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DFS_ENABLE_BACKTRACE_TEST=OFF > "$O/fs_cmake.log"
  $CMAKE --build "$O/fs" -j 2 > "$O/fs_build.log"
  local cf="$flags -fPIC -cpp -ffree-line-length-none -J$O/mod -I$O/mod -I$O/fs/src/mod -I$OUT/mtime -I$S/include"
  for s in $SRCS; do
    (cd "$O/obj" && $FC $cf -c "$s" -o "$O/obj/$(basename "${s%.*}").o")
  done
  for f in $PRIVATE_FUNCTIONS; do globalize="$globalize --globalize-symbol=__mo_aerosol_sources_MOD_$f"; done
  objcopy $globalize "$O/obj/mo_aerosol_sources.o"
  $FC -shared -Wl,-Bsymbolic -Wl,--no-undefined $flags -o "$O/liboracle.so" "$O"/obj/*.o "$OUT"/mtime/*.o "$O/fs/src/libfortran-support.a" -lm
  nm "$O/liboracle.so" > "$O/symbols.txt"
  for f in $PRIVATE_FUNCTIONS; do
    grep -q "__mo_aerosol_sources_MOD_$f\$" "$O/symbols.txt" || fail "$name: $f is not in the library"
  done
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
BUILDS="oracle r8 cov chk"
for n in $BUILDS; do build $n; done
lib() { echo "$OUT/build/$1/liboracle.so"; }
run() { "$PY" "$PV/run_oracle.py" "$@"; }

# fixtures from the oracle build; the control builds rerun the SAME inputs
run fixtures "$(lib oracle)" "$OUT/fix_oracle" 2>&1 | tee "$OUT/fix_oracle.log" || fail "fixtures oracle"
for n in r8 cov chk; do
  run replay "$(lib $n)" "$OUT/fix_oracle" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 || fail "replay $n"
  tail -1 "$OUT/fix_$n.log"
  run compare "$OUT/fix_oracle" "$OUT/fix_$n" 2>&1 | tee "$OUT/compare_$n.log" || fail "compare oracle vs $n"
done
# the comparison itself must be able to fail: one bit of one output
$PY - "$OUT/fix_oracle" "$OUT/fix_mutant" <<'PYEND' || fail "writing the mutated bank"
import pathlib, shutil, sys
import numpy as np
src, dst = map(pathlib.Path, sys.argv[1:])
shutil.copytree(src, dst)
with np.load(src / "dust2d_random.npz") as z:
    a = {k: z[k] for k in z.files}
a["out_aerosol"][0, 4] = np.nextafter(a["out_aerosol"][0, 4], np.inf)
np.savez_compressed(dst / "dust2d_random.npz", **a)
PYEND
run compare "$OUT/fix_oracle" "$OUT/fix_mutant" > "$OUT/compare_mutant.log" 2>&1 && fail "compare accepts one changed bit"
sed 's/^RESULT/RESULT [one bit changed on purpose]/' "$OUT/compare_mutant.log"
grep -qx "DIFF dust2d_random.npz/out_aerosol" "$OUT/compare_mutant.log" && grep -q ": 1 arrays differ" "$OUT/compare_mutant.log" \
  || fail "compare does not name the changed array"
# ICON's finish() path, in a subprocess that must die with ICON's message (cov: gcov counts it)
for n in oracle cov; do
  run aborts "$(lib $n)" 2>&1 | sed "s/^RESULT/RESULT [$n]/" | tee "$OUT/aborts_$n.log" || fail "aborts $n"
done
# the banked fixtures must reproduce from their own banked inputs
if ls "$PV"/banked/*.npz > /dev/null 2>&1; then
  run replay "$(lib oracle)" "$PV/banked" "$OUT/replay_banked" > "$OUT/replay_banked.log" 2>&1 || fail "replay banked"
  tail -1 "$OUT/replay_banked.log"
  run compare "$PV/banked" "$OUT/replay_banked" 2>&1 | tee "$OUT/compare_banked.log" || fail "banked outputs do not reproduce"
  # information only: the generator's inputs use numpy exp/log, whose last bit may differ between CPUs
  run compare "$PV/banked" "$OUT/fix_oracle" 2>&1 | tail -1 | sed 's/^RESULT/INFO (not a gate) regenerated fixtures/' || true
else
  echo "NO BANK YET: replay of the banked fixtures not done"
fi

# coverage of the fixtures (cov build): gcov summary + every unexecuted line / never-taken branch in scope
gcovs=
for f in $COVERED; do
  (cd "$OUT/build/cov/obj" && $GCC/bin/gcov -b -c -o . "${f%.*}.o" 2>&1 | grep -A4 "^File.*/$f'" || true)
  gcovs="$gcovs $OUT/build/cov/obj/$f.gcov"
done > "$OUT/coverage.txt"
[ "$(grep -c '^Lines executed' "$OUT/coverage.txt")" = 6 ] || fail "gcov summary incomplete"
run uncovered $gcovs > "$OUT/uncovered.txt" || fail "uncovered listing"
cat "$OUT/coverage.txt" "$OUT/uncovered.txt"
# ratchet: a line or branch that stops (or starts) being reached is re-banked on purpose
if [ -e "$PV/banked/uncovered.txt" ]; then
  cmp "$OUT/uncovered.txt" "$PV/banked/uncovered.txt" && echo "RESULT uncovered list equals the banked one" || fail "uncovered list differs from the banked one"
fi

# MAX/MIN operand order: every maxsd/minsd of the oracle objects with the 24 preceding instructions
{ echo "# gfortran 10.2 -O0 oracle objects (job ${SLURM_JOB_ID:-manual}): every maxsd/minsd with the preceding 24 instructions."
  echo "# AT&T 'maxsd src,dst' = (dst > src) ? dst : src; 'minsd src,dst' = (dst < src) ? dst : src."
  for f in mo_aerosol_sources mo_aerosol_util mo_util_phys; do
    objdump -dr --no-show-raw-insn "$OUT/build/oracle/obj/$f.o" | awk -v f="$f.o" '
      /^[0-9a-f]+ <.*>:$/ {fn=$2}
      {buf[NR]=$0}
      /maxsd|minsd/ {print "== " f " " fn; for (i=NR-24; i<=NR; i++) print buf[i]}'
  done; } > "$OUT/minmax_sites.txt"
echo "minmax sites: $(grep -c '^==' "$OUT/minmax_sites.txt")"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "iconmath $IM_SHA"; echo "fortran-support $FS_SHA"; echo "mtime $MT_SHA"
  $FC --version | head -1
  for n in $BUILDS; do eval "echo \"flags_$n \$FLAGS_$n\""; done
  echo "flags_mtime -O0 -std=gnu99 (C), $FLAGS_oracle (Fortran)"
  echo "glibc $(ldd --version | head -1) libm $(sha256sum "$(ldd "$(lib oracle)" | awk '/libm\.so/ {print $3}')" | cut -d' ' -f1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "libgfortran $(sha256sum "$($FC -print-file-name=libgfortran.so)" | cut -d' ' -f1)"
  $PY -c 'import sys, numpy; print("python", sys.version.split()[0], "numpy", numpy.__version__)'
  for n in $BUILDS; do echo "lib_$n $(sha256sum "$(lib $n)" | cut -d' ' -f1)"; done
  for s in $SRCS; do
    case $s in "$S"/*|"$IM"/*) echo "source ${s#/burg/glab/users/pg2328/} $(sha256sum "$s" | cut -d' ' -f1)" ;; esac
  done
  (cd "$PV" && sha256sum extract.py stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py | sed 's/^/harness /')
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz | sed 's/^/fixture /')
} > "$OUT/manifest.txt"
cat "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/fixture bytes /'

if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
