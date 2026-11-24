#!/bin/bash
# Build the standalone CAM6 beta-ridge orographic gravity-wave-drag oracle.
# The CAM sources are compiled UNMODIFIED from ESCOMP/CAM tag
# cam_cesm2_1_rel_60 (SHA a03b84b7c4e34f965b115686f22a043b85739e56); either a
# git checkout at that SHA or a directory of the raw files fetched at that SHA
# (src/physics/cam/*.F90, src/utils/*.F90), verified by the md5sums below.
# stubs.F90 replaces only kind/log/abort/logfile/const/spmd/namelist/unit
# modules.  Usage: build.sh <CAM tree> <build dir>
set -euo pipefail
CAM=${1:?CAM cam_cesm2_1_rel_60 tree}; B=${2:?build dir}
HERE=$(cd "$(dirname "$0")" && pwd)
SHA=a03b84b7c4e34f965b115686f22a043b85739e56
if [ -d "$CAM/.git" ]; then
  test "$(git -C "$CAM" rev-parse HEAD)" = "$SHA" || { echo "CAM not at $SHA" >&2; exit 1; }
  test -z "$(git -C "$CAM" status --porcelain)" || { echo "CAM checkout not clean" >&2; exit 1; }
fi
mkdir -p "$B"; cd "$B"
cp -f "$CAM"/src/utils/{coords_1d,linear_1d_operators}.F90 .
cp -f "$CAM"/src/physics/cam/{gw_utils,vdiff_lu_solver,gw_diffusion,gw_common,gw_rdg}.F90 .
cp -f "$HERE/stubs.F90" "$HERE/driver.F90" .
# md5 of the raw files at $SHA (raw.githubusercontent.com/ESCOMP/CAM/$SHA/...)
md5sum -c "$HERE/sources.md5"
FF="-O0 -fno-fast-math -ffpe-trap=invalid,zero,overflow -fcheck=bounds -cpp -DUSE_CONTIGUOUS= -ffree-line-length-none"
for f in stubs coords_1d gw_utils linear_1d_operators vdiff_lu_solver \
         gw_diffusion gw_common gw_rdg driver; do
  gfortran $FF -c $f.F90
done
gfortran $FF -o gw_rdg_oracle stubs.o coords_1d.o gw_utils.o linear_1d_operators.o \
  vdiff_lu_solver.o gw_diffusion.o gw_common.o gw_rdg.o driver.o
echo BUILD_OK
