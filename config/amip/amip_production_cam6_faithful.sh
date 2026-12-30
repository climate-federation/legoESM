#!/usr/bin/env bash
# CAM-FAITHFUL forcing paths for amip_production_cam6_faithful.yaml: source
# THIS file instead of amip_production.sh.  It names CAM6's own greenhouse-gas
# set, ozone, terrain, land share, sea surface and plants, then sources the production launcher, whose
# other paths are unchanged.  The launcher passes paths as flags, which override
# the deck, so these cannot be deck keys.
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
#   TERRAIN  CESM2's CMIP6 surface height (0.9 x 1.25 degrees, nc3000 PHIS / g),
#          written as boxes of 0.0625 degrees (campaign folder, December 2026).
#          sha256 05afb13d1b4913a20593336671ecf3820d2eee412f218ae88cac059a0e9e2ed6
#   LAND SHARE  the land share CESM2's atmosphere and land run with, what its ocean
#          model's mask leaves (frac of domain.lnd.fv0.9x1.25_gx1v7.151020.nc, by
#          scripts/data/build_sftlf_from_surfdata.py --var frac --lat yc --lon xc):
#          29.30 % of the globe on the 120 km mesh, as in the original.  The surface
#          file's own share, which production uses, gives 30.74 %.
#          sha256 a37b350d27af8604a4c04f599fbaa3183b870440d5b79004c0f6b23b0dcfb232
#   SEA SURFACE  CAM6's sst_HadOIBl_bc_0.9x1.25_1850_2017_c180507.nc (docn stream of
#          hist_cam6; mid-month values, linear in time as in the original), in degC;
#          the deck names its variables SST_cpl and ice_cov.  The PCMDI file differs
#          by 0.02 to 0.05 K and 2 to 3 points of ice cover at the ice edge.
#          sha256 e3eaf2c925c55f75642f50119eae24bcea804b05df9f37c138147baab77b7ed2
#   PLANTS  the production surface file with the plants (cover, leaf and stem area,
#          heights by month) of the original CESM 2.1 run of 1979, built from its land
#          restarts and monthly history by scripts/data/build_cam6_plants_surfdata.py.  Leaf
#          area of a cell as the model interpolates it, against the original's monthly means:
#          at most 0.12 off (rms) in any month and belt.  The cover is that of 1979 in every
#          year.  With --deposition: the original's soot and dust of
#          each month of 1979, which darken the snow.  With --cover: soil, lakes and ice
#          sheets of the original's own surface file on its land share, 87.3, 1.8 and 10.9 %
#          of the land; the ice shelves around Antarctica are ice.
#          With --slope: its saturated part of the soil by month and its mean slope, for the
#          water on the ground.
#          sha256 2cad573ab20cf620667fbd21bf3888d1ff438f89749578d4505082b2eff98270
#   SOIL  sand, clay and organic matter by level, depth to bedrock, soil colour and glaciers of the original's own
#          surface file (0.9 x 1.25 degrees) with the plant cover above, in the 17-type form, by
#          scripts/data/build_cam6_soil_surfdata.py.  Production reads CLM's file of 1.9 x 2.5
#          degrees.
#          sha256 6ae60c3ced64eac65b77ab6f42bec571c9d3fd97084ecfb8e0b8dab1c198664e
: "${CAM6_FORCING:=/work/bb1596/b309178/diffESM/legoesm_ap/data/cam6_forcing}"
: "${GHG:=${CAM6_FORCING}/ghg_cam6_lbc_cfc11eq_zero5_c20261125.nc}"
: "${OZONE:=${CAM6_FORCING}/ozone_cam6_waccm_zm5day_plev_1978-2014.nc}"
: "${ETOPO:=/work/bb1596/b381103/diffESM/amip_cam6bias_2026-11/cam6_parity/faithful_main/cmip6_audit/orography/out/cam_nc3000_elev_0.0625deg.nc}"
CAM6_SST=/work/bb1596/b381103/diffESM/amip_main_2026-12/inputs/sst_HadOIBl_bc_0.9x1.25_1850_2017_c180507.nc
: "${SST:=${CAM6_SST}}"
: "${SIC:=${CAM6_SST}}"
: "${AMIP_SST_OFFSET:=273.15}"
: "${AMIP_LAND_MASK:=/work/bb1596/b381103/diffESM/amip_main_2026-12/inputs/sftlf_cesm_fv0.9x1.25_gx1v7.nc}"
: "${AMIP_SURFDATA:=/work/bb1596/b381103/diffESM/amip_main_2026-12/inputs/legoesm_surfdata_cam6ref1979_leafmonths.nc}"
: "${CLM_SURFDATA:=/work/bb1596/b381103/diffESM/amip_main_2026-12/inputs/surfdata_clm_0.9x1.25_cam6ref1979_17pfts_bedrock.nc}"
# shellcheck source=config/amip/amip_production.sh
source "$(dirname "${BASH_SOURCE[0]}")/amip_production.sh"
