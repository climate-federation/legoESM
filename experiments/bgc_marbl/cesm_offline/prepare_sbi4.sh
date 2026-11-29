#!/bin/bash
# Build the 4 degree model once on a login node, before any GPU job: this creates the caches of the
# CESM2 circulation, the mask and the atlas at 4 degrees, and prints the observed targets on that grid.
#   bash /work/bb1596/b384036/b384036/jax_marbl/jax_offline/prepare_sbi4.sh
set -uo pipefail
export JAXOFF_FULLDEPTH=1 JAXOFF_CESM2=1 JAXOFF_DIURNAL=1 JAXOFF_WO=1 JAXOFF_EDDY=1 JAXOFF_FE_TAU=30
export JAX_PLATFORMS=cpu
CHL=/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc
[ -f "$CHL" ] && export MARBL_CHL_FILE=$CHL
cd /work/bb1596/b384036/b384036/CESM_1dcolumn
/work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python -u /work/bb1596/b384036/b384036/jax_marbl/jax_offline/sbi4.py prepare
