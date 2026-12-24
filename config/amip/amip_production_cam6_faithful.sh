#!/usr/bin/env bash
# CAM-FAITHFUL forcing paths for amip_production_cam6_faithful.yaml: source
# THIS file instead of amip_production.sh.  It names CAM6's own greenhouse-gas
# set and ozone, then sources the production launcher, whose other paths are
# unchanged.  The launcher passes paths as flags, which override the deck, so
# these two cannot be deck keys.
#
#   GHG    built by scripts/data/adapt_cmip6_ghg.py --cam6-lbc-file from CAM6's
#          LBC_1750-2015_CMIP6_GlobAnnAvg_c180926.nc (flbc_list CO2, CH4, N2O,
#          CFC11eq, CFC12): CFC-11-EQUIVALENT in the CFC-11 slot (357.76 ppt in
#          1979; the production file carries raw CFC-11, 157.64 ppt), explicit
#          zeros for CFC-22, CCl4, CF4, CO, NO2 (rrtmg_state.F90).
#          sha256 014bbacea34ad99e6e0b8ecfe74f02a967bc79fbce7c3e08ad4efbd6e3882ced
#   OZONE  built by scripts/data/adapt_cesm_forcing.py ozone from CAM6's
#          ozone_strataero_WACCM_L70_zm5day_18500101-20150103_CMIP6ensAvg_c180923.nc
#          (prescribed_ozone_file, hist_cam6): zonal-mean 5-day ozone on pressure
#          levels, 1978-2014.
#          sha256 561102c4ca8303b8b27d4524d8db3664e69926b747efe5024e88b9c1eafe1db9
: "${CAM6_FORCING:=/work/bb1596/b309178/diffESM/legoesm_ap/data/cam6_forcing}"
: "${GHG:=${CAM6_FORCING}/ghg_cam6_lbc_cfc11eq_zero5_c20261125.nc}"
: "${OZONE:=${CAM6_FORCING}/ozone_cam6_waccm_zm5day_plev_1978-2014.nc}"
# shellcheck source=config/amip/amip_production.sh
source "$(dirname "${BASH_SOURCE[0]}")/amip_production.sh"
