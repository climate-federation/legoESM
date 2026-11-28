#!/bin/bash
# Build the standalone CAM6 ridge gravity-wave-drag oracle.  The CAM sources
# are compiled UNMODIFIED from ESCOMP/CAM tag cam_cesm2_1_rel_60; stubs.F90 /
# mpi_stub.F90 replace only kind/log/abort/logfile/constant/namelist-read
# support.  The md5 of every CAM source is printed (make_fixture.py stamps
# them into the fixture).  Usage: build.sh <CAM checkout> <build dir>
set -euo pipefail
CAM=${1:?CAM cam_cesm2_1_rel_60 checkout}; B=${2:?build dir}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$B"; cd "$B"
cp -f "$CAM"/src/utils/{coords_1d,linear_1d_operators}.F90 .
cp -f "$CAM"/src/physics/cam/{gw_utils,vdiff_lu_solver,gw_diffusion,gw_common,gw_rdg}.F90 .
cp -f "$HERE"/{stubs,mpi_stub,driver}.F90 .
FF="-O0 -fno-fast-math -ffpe-trap=invalid,zero,overflow -fcheck=bounds -cpp -DUSE_CONTIGUOUS= -ffree-line-length-none"
# mpi_bcast is called with logical and real buffers: gfortran >= 10 needs the
# flag, older ones only warn
AM=""; gfortran -fallow-argument-mismatch -c mpi_stub.F90 2>/dev/null && AM=-fallow-argument-mismatch
gfortran $FF $AM -c mpi_stub.F90
for f in stubs coords_1d gw_utils linear_1d_operators vdiff_lu_solver gw_diffusion gw_common; do
  gfortran $FF -c $f.F90
done
gfortran $FF $AM -c gw_rdg.F90
gfortran $FF -c driver.F90
gfortran $FF -o gw_rdg_oracle stubs.o mpi_stub.o coords_1d.o gw_utils.o linear_1d_operators.o \
  vdiff_lu_solver.o gw_diffusion.o gw_common.o gw_rdg.o driver.o
md5sum gw_rdg.F90 gw_common.F90 gw_utils.F90 gw_diffusion.F90 vdiff_lu_solver.F90 \
  coords_1d.F90 linear_1d_operators.F90 | tee cam_md5.txt
echo BUILD_OK
