#!/usr/bin/env bash
# Compile an independent coverage build from the original ICON source.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=/burg/glab/users/pg2328/_icon_1mom_build
out=$build/cloudice2mom
stage1=$build/cloudice/build/noflag
icon=/burg/glab/users/pg2328/icon-model-2026.10
py=/burg-archive/glab/users/jn2808/.conda/envs/legoesm/bin/python
mkdir -p "$out/coverage"
cd "$out/coverage"
export TMPDIR="$out" PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/../../../packages/core${PYTHONPATH:+:$PYTHONPATH}"
src="$icon/src/physics_granules/microphys_1mom/gscp_ice.f90"
gfortran -O0 -ffp-contract=off --coverage -cpp -fPIC -I"$stage1/mod" \
    -I"$stage1/fs/src/mod" -c "$src" -o gscp_ice.o
objects=()
for obj in "$stage1"/obj/*.o; do
    [[ "$obj" == */gscp_ice.o ]] || objects+=("$obj")
done
gfortran -shared --coverage -Wl,-Bsymbolic -o libcoverage.so "$out/oracle_wrapper.o" \
    gscp_ice.o "${objects[@]}" "$stage1"/fs/src/libfortran-support.a
"$py" "$here/run_oracle.py" "$PWD/libcoverage.so" "$out/input-data.nc" "$out/cloudice2mom_2.nc" fixtures
gcov -b -c gscp_ice.o
