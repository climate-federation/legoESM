#!/usr/bin/env bash
# Reuse the uninstrumented stage 1 objects; they contain ICON's complete 1mom
# source list and the unmodified standalone driver. See build_run_cloudice_oracle.sbatch.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=/burg/glab/users/pg2328/_icon_1mom_build
stage1=$build/cloudice/build/noflag
icon=/burg/glab/users/pg2328/icon-model-2026.10
inputs=/burg/glab/users/pg2328/_icon_oracle_build
testdir=$icon/test/microphysics_1mom_schemes
py=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
out=$build/cloudice2mom
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$out" MPLCONFIGDIR="$out/mpl"
export PYTHONPATH="$here/../../../packages/core${PYTHONPATH:+:$PYTHONPATH}"
cd "$out"
test "$(md5sum "$inputs/data/input-data.nc" | cut -d' ' -f1)" = "$(cat "$testdir/input-data.nc.md5")"
flags=(-O0 -ffp-contract=off)
gfortran "${flags[@]}" -fPIC -I"$stage1/mod" -c "$here/oracle_wrapper.f90" -o oracle_wrapper.o
gfortran -shared -Wl,-Bsymbolic -o liboracle.so oracle_wrapper.o "$stage1"/obj/*.o "$stage1"/fs/src/libfortran-support.a
ln -sf "$inputs/data/input-data.nc" input-data.nc
"$stage1/microphysics_1mom_driver" cloudice2mom >driver.log 2>&1
probtest=("$py" "$inputs/ext/probtest/probtest.py")
"${probtest[@]}" init --codebase-install "$out" --template-name "$testdir/granule.jinja" --experiment-name 1mom >probtest_init.log 2>&1
for case in cloudice2mom_{1,2,3}; do
    "${probtest[@]}" stats --no-ensemble --file-id NetCDF "$case.nc" --stats-file-name "$case" >"stats_$case.log" 2>&1
    "${probtest[@]}" check --reference-files "$testdir/reference/${case}_ref" \
        --current-files "$case" --tolerance-files "$testdir/tolerance/$case" >"check_$case.log" 2>&1
    echo "RESULT probtest $case PASS"
done
"$py" "$here/run_oracle.py" "$out/liboracle.so" "$out/input-data.nc" "$out/cloudice2mom_2.nc" "$out/fixtures"
{
    git -C "$icon" rev-parse HEAD
    git -C "$here" rev-parse HEAD
    gfortran --version | sed -n '1p'
    ldd --version | sed -n '1p'
    printf 'flags %s\n' "${flags[*]}"
    sha256sum "$out/liboracle.so" "$stage1/microphysics_1mom_driver"
    md5sum "$inputs/data/input-data.nc"
} >manifest.txt
