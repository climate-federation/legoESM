#!/bin/bash
#SBATCH --account=glab
#SBATCH --partition=short
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --job-name=icon_kinne_oracle
#SBATCH --output=/burg-archive/glab/users/pg2328/_icon2_build/kinne_aerosol_optics/logs/kinne-oracle-%j.out
#
# Build + run the compiled ICON 2026.10 Kinne aerosol optics oracle (mo_bc_aeropt_kinne.f90; ForTress,
# CLAUDE.md RULE 6; .physics-validator/icon_oracle/kinne_aerosol_optics/RULES.md).
#   sbatch --export=ALL,WT=<pinned job worktree>,EXPECT_SHA=$(git -C <wt> rev-parse HEAD) build_run_kinne_oracle.sbatch
# Builds (gfortran 10.2):
#   oracle : -O0 -ffp-contract=off                         -> the banked fixtures
#   r8     : oracle + -fdefault-real-8                      -> control, must be bitwise equal
#   cov    : oracle + --coverage                            -> lines and branches the fixtures reach
#   chk    : oracle + -fcheck=bounds -finit-real=snan -finit-integer=-99999 -> control, bitwise equal
# Compiled: ICON's mo_kind, mo_impl_constants(_grf), mo_bcs_time_interpolation unchanged; mo_bc_aeropt_kinne
# with ONE inserted PUBLIC line (checked below); ICON's pinned libmtime; framework stubs (stubs.f90).
set -euo pipefail
WT=${WT:?WT (pinned job worktree) not set}
ICON=/burg/glab/users/pg2328/icon-model-2026.10
ICON_SHA=7de853356c97db40d9f57105c58e72c3bf822cb0
B=/burg-archive/glab/users/pg2328/_icon2_build/kinne_aerosol_optics
MT=$B/ext/mtime        # git clone of https://gitlab.dkrz.de/icon-libraries/libmtime.git (ICON submodule externals/mtime)
MT_SHA=9e4c2bf28a67b0c3b9639c08909d4cbf318af629
PV=$WT/.physics-validator/icon_oracle/kinne_aerosol_optics
PY=/burg-archive/home/pg2328/.venvs/legoesm-gpu-cudampi/bin/python
GCC=/burg/opt/gcc-10.2.0
FC=$GCC/bin/gfortran
CC=$GCC/bin/gcc
export LD_LIBRARY_PATH=$GCC/lib64:${LD_LIBRARY_PATH:-}
export PYTHONDONTWRITEBYTECODE=1
FLAGS_ORACLE="-O0 -ffp-contract=off"
FLAGS_R8="$FLAGS_ORACLE -fdefault-real-8"
FLAGS_COV="$FLAGS_ORACLE --coverage"
FLAGS_CHK="$FLAGS_ORACLE -fcheck=bounds -finit-real=snan -finit-integer=-99999"
KINNE=atm_phy_bcs/mo_bc_aeropt_kinne.f90
KINNE_SHA256=96f0c6d332621fcb381d9b3dac4298635782a263ea5f3b95561b6af878f620a8
TIW=shared/mo_bcs_time_interpolation.f90
TIW_SHA256=49b94f31d888ee1e6413c906be85c9a8d849a967a52b32c9f3fcc6369852ff50
PUBLIC_LINE='  PUBLIC :: t_ext_aeropt_kinne, ext_aeropt_kinne, pre_year, is_transient, lev_clim, dz_clim, rdz_clim, imonth_beg, imonth_end'
OUT=${OUT:-$B/out/kinne_${SLURM_JOB_ID:-manual}}

[ -n "${EXPECT_SHA:-}" ] || { echo "EXPECT_SHA not set"; exit 2; }
[ "$(git -C "$WT" rev-parse HEAD)" = "$EXPECT_SHA" ] || { echo "worktree HEAD != EXPECT_SHA"; exit 2; }
[ -z "$(git -C "$WT" status --porcelain --untracked-files=no)" ] || { echo "worktree dirty"; exit 2; }
[ "$(git -C "$ICON" rev-parse HEAD)" = "$ICON_SHA" ] || { echo "ICON clone not at $ICON_SHA"; exit 2; }
[ -z "$(git -C "$ICON" status --porcelain --untracked-files=no -- src)" ] || { echo "ICON src dirty"; exit 2; }
[ "$(git -C "$MT" rev-parse HEAD)" = "$MT_SHA" ] || { echo "mtime not at $MT_SHA"; exit 2; }
[ -z "$(git -C "$MT" status --porcelain)" ] || { echo "mtime dirty"; exit 2; }
[ "$(git -C "$ICON" ls-tree "$ICON_SHA" externals/mtime | awk '{print $3}')" = "$MT_SHA" ] || { echo "mtime is not ICON's pin"; exit 2; }
echo "$KINNE_SHA256  $ICON/src/$KINNE" | sha256sum -c --quiet -
echo "$TIW_SHA256  $ICON/src/$TIW" | sha256sum -c --quiet -
mkdir -p "$OUT/src"
: > "$OUT/failures.txt"
fail() { echo "GATE FAILED: $*" | tee -a "$OUT/failures.txt"; }
echo "node $(hostname)  job ${SLURM_JOB_ID:-manual}  wt $EXPECT_SHA  icon $ICON_SHA  mtime $MT_SHA  $($FC --version | head -1)"

# The only change to ICON's file: one PUBLIC line after line 33, so that the wrapper can copy the tables out.
awk -v line="$PUBLIC_LINE" '{ print } NR == 33 { print line }' "$ICON/src/$KINNE" > "$OUT/src/mo_bc_aeropt_kinne.f90"
diff "$ICON/src/$KINNE" "$OUT/src/mo_bc_aeropt_kinne.f90" > "$OUT/src/public_line.diff" || true
[ "$(cat "$OUT/src/public_line.diff")" = "$(printf '33a34\n> %s' "$PUBLIC_LINE")" ] || { echo "the patch is not the single PUBLIC line"; cat "$OUT/src/public_line.diff"; exit 2; }
echo "patch: $(tr '\n' ' ' < "$OUT/src/public_line.diff")"

# mtime (C and Fortran) is built once with the oracle flags and linked into every build.
MO=$OUT/build/mtime
mkdir -p "$MO/obj" "$MO/mod"
for c in "$MT"/src/*.c; do
  $CC -std=gnu99 $FLAGS_ORACLE -fPIC -I"$MT/include" -c "$c" -o "$MO/obj/c_$(basename "$c" .c).o"
done
for f in mtime_constants mtime_error_handling mtime_c_bindings libmtime; do
  $FC $FLAGS_ORACLE -fPIC -cpp -ffree-line-length-none -J"$MO/mod" -I"$MO/mod" -c "$MT/src/f90/$f.f90" -o "$MO/obj/$f.o"
done

build() {  # build <name> <flags>
  local name=$1 flags=$2 O=$OUT/build/$1
  rm -rf "$O"; mkdir -p "$O/mod" "$O/obj"
  local cf="$flags -fPIC -cpp -J$O/mod -I$O/mod -I$MO/mod"
  cd "$O/obj"
  for s in shared/mo_kind.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90; do
    $FC $cf -c "$ICON/src/$s" -o "$(basename "$s" .f90).o"
  done
  $FC $cf -c "$PV/stubs.f90" -o stubs.o
  $FC $cf -c "$ICON/src/$TIW" -o mo_bcs_time_interpolation.o
  $FC $cf -c "$OUT/src/mo_bc_aeropt_kinne.f90" -o mo_bc_aeropt_kinne.o
  $FC $cf -c "$PV/oracle_wrapper.f90" -o oracle_wrapper.o
  $FC -shared -Wl,-Bsymbolic $flags -o "$O/liboracle.so" ./*.o "$MO"/obj/*.o -lm
  cd "$OUT"
  echo "built $name: $(sha256sum "$O/liboracle.so" | cut -c1-16)  flags='$flags'"
}
build oracle "$FLAGS_ORACLE"
build r8 "$FLAGS_R8"
build cov "$FLAGS_COV"
build chk "$FLAGS_CHK"

for n in oracle r8 cov chk; do
  $PY "$PV/run_oracle.py" fixtures "$OUT/build/$n/liboracle.so" "$OUT/fix_$n" > "$OUT/fix_$n.log" 2>&1 && ok=1 || { ok=0; fail "fixtures $n"; }
  if [ "$n" = oracle ] || [ "$ok" = 0 ]; then cat "$OUT/fix_$n.log"; else tail -1 "$OUT/fix_$n.log"; fi
done
for n in r8 cov chk; do
  $PY "$PV/run_oracle.py" compare "$OUT/fix_oracle" "$OUT/fix_$n" || fail "oracle vs $n not bitwise"
done
if ls "$PV"/banked/*.npz > /dev/null 2>&1; then   # the committed bank must be what this build produces
  $PY "$PV/run_oracle.py" compare "$PV/banked" "$OUT/fix_oracle" || fail "banked fixtures differ from this build"
else
  echo "RESULT no bank committed yet at $EXPECT_SHA"
fi

(cd "$OUT/build/cov/obj" && for f in mo_bc_aeropt_kinne mo_bcs_time_interpolation; do
   $GCC/bin/gcov -b -c -o . "$f.o" > "$OUT/gcov_$f.txt" 2>&1 || true; done; cp -f ./*.f90.gcov "$OUT/" 2>/dev/null || true)
{ grep -h -A4 -E "^File '.*(mo_bc_aeropt_kinne|mo_bcs_time_interpolation)\.f90'" "$OUT"/gcov_mo_bc_aeropt_kinne.txt "$OUT"/gcov_mo_bcs_time_interpolation.txt | sed "s#$OUT/src/##; s#$ICON/##" &&
  $PY "$PV/run_oracle.py" coverage "$OUT/mo_bc_aeropt_kinne.f90.gcov" 33 set_bc_aeropt_kinne:372-677 \
      su_bc_aeropt_kinne:75-176 shift_months_bc_aeropt_kinne:181-217 read_bc_aeropt_kinne:223-366 \
      read_months_bc_aeropt_kinne:685-810 read_single_month_bc_aeropt_kinne:812-848 &&
  $PY "$PV/run_oracle.py" coverage "$OUT/mo_bcs_time_interpolation.f90.gcov" 1000000 calculate_time_interpolation_weights:44-122
} > "$OUT/coverage.txt" 2>&1 || fail "coverage report"
grep -c "^RESULT coverage" "$OUT/coverage.txt" | grep -qx 7 || fail "coverage report incomplete"
cat "$OUT/coverage.txt"

{ echo "worktree_sha $EXPECT_SHA"; echo "icon_sha $ICON_SHA"; echo "mtime_sha $MT_SHA"; $FC --version | head -1
  echo "flags_oracle $FLAGS_ORACLE"; echo "flags_r8 $FLAGS_R8"; echo "flags_cov $FLAGS_COV"; echo "flags_chk $FLAGS_CHK"
  echo "mtime_flags C: -std=gnu99 $FLAGS_ORACLE; Fortran: $FLAGS_ORACLE -cpp -ffree-line-length-none"
  echo "glibc $(ldd --version | head -1)"
  echo "cpu $(lscpu | grep 'Model name' | sed 's/.*: *//') node $(hostname) job ${SLURM_JOB_ID:-manual}"
  echo "numpy $($PY -c 'import numpy; print(numpy.__version__)')"
  echo "public_line $(tr '\n' ' ' < "$OUT/src/public_line.diff")"
  (cd "$ICON/src" && sha256sum $KINNE $TIW shared/mo_kind.f90 shared/mo_impl_constants_grf.f90 shared/mo_impl_constants.f90)
  (cd "$OUT/src" && sha256sum mo_bc_aeropt_kinne.f90 | sed 's/mo_bc/patched:mo_bc/')
  (cd "$PV" && sha256sum stubs.f90 oracle_wrapper.f90 fixtures.py run_oracle.py)
  for n in oracle r8 cov chk; do echo "lib_$n $(sha256sum "$OUT/build/$n/liboracle.so" | cut -d' ' -f1)"; done
  (cd "$OUT/fix_oracle" && sha256sum ./*.npz)
} > "$OUT/manifest.txt"
du -cb "$OUT"/fix_oracle/*.npz | tail -1 | sed 's/^/RESULT fixture bytes /'
if [ -s "$OUT/failures.txt" ]; then echo "ORACLE_JOB_FAILED $OUT"; exit 1; fi
echo "ORACLE_JOB_DONE $OUT"
