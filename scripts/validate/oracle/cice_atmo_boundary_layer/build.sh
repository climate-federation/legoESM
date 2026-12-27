#!/bin/bash
# Build the standalone CICE 5 sea-ice flux oracle: UNMODIFIED ice_atmo.F90,
# ice_constants.F90 and ice_kinds_mod.F90 of CESM_CICE5 tag
# cice5_cesm2_1_1_20231220; stubs.F90 replaces only block sizes, log unit,
# task number and the abort call.  shr_const_mod.F90 is CIME's with THREE
# values set to legoESM's (dry-air and vapour gas constants, vapour heat
# capacity), as shr_flux_adjust_constants does for the sea law's oracle.
# Usage: build.sh <cice source dir (src)> <cime checkout> <build dir>
set -euo pipefail
CICE=${1:?cice src}; CIME=${2:?cime checkout}; B=${3:?build dir}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$B"; cd "$B"
cp -f "$CICE/source/ice_atmo.F90" "$CICE/source/ice_kinds_mod.F90" "$CICE/drivers/cesm/ice_constants.F90" "$CIME/src/share/util/shr_kind_mod.F90" "$HERE/stubs.F90" "$HERE/driver.F90" .
echo "6abf65be08011dc6c0b0a3c76114833590d4c073  ice_atmo.F90" | sha1sum -c -
sed -E -e 's|(SHR_CONST_RDAIR +=).*|\1 287.05_R8|' -e 's|(SHR_CONST_RWV +=).*|\1 461.51_R8|' \
    -e 's|(SHR_CONST_CPWV +=).*|\1 1846.0_R8|' "$CIME/src/share/util/shr_const_mod.F90" > shr_const_mod.F90
[ "$(diff "$CIME/src/share/util/shr_const_mod.F90" shr_const_mod.F90 | grep -c '^>')" = 3 ]
FF="-O0 -ffree-line-length-none"
gfortran $FF -c shr_kind_mod.F90 shr_const_mod.F90 ice_kinds_mod.F90 ice_constants.F90 stubs.F90
gfortran $FF -cpp -c ice_atmo.F90
gfortran $FF -c driver.F90
gfortran -o drv driver.o ice_atmo.o stubs.o ice_constants.o ice_kinds_mod.o shr_const_mod.o shr_kind_mod.o
echo BUILD_OK
