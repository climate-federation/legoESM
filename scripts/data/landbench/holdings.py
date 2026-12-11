"""LandBench group holdings on Ginsburg (paths from the design spec, Datasets section).

Only products with a cluster path are listed; "download" products are absent for now.
Globs are absolute. Contents/years are NOT assumed here: see audit_holdings.py.
"""

_G = "/burg-archive/glab"

HOLDINGS = {
    # forcing
    "mswep": {"glob": f"{_G}/projects/ET_proj/MSWEP/*/*.nc", "class": "forcing"},
    "era5land_daily": {"glob": f"{_G}/users/rg3390/data/ERA5/era5land_annual_cycle/era5land_daily_*.nc", "class": "forcing"},
    # point targets
    "fluxnet2015": {"glob": f"{_G}/users/jf3423/data/FLUXNET2015/FLX_*_FULLSET_*.zip", "class": "target"},
    "ameriflux_2025": {"glob": f"{_G}/users/jf3423/data/AMERIFLUX_20250415.zip", "class": "target"},
    "icos_2025": {"glob": f"{_G}/users/jf3423/data/ICOS_20250415.zip", "class": "target"},
    "ozflux_2025": {"glob": f"{_G}/users/jf3423/data/OZ_20250415/*_L6_Daily.nc", "class": "target"},
    "fluxcom_xbase_sites": {"glob": f"{_G}/users/jf3423/data/FLUXCOM_XBASE_DATA/*_FLUXCOM_XBASE.nc", "class": "optional_eval"},
    "sapfluxnet": {"glob": f"{_G}/projects/SAPFLUXNET/processed/per_site/*/whole_day.csv", "class": "target"},
    # gridded targets
    "gleam_v42_025_monthly": {"glob": f"{_G}/users/jf3423/data/GLEAM/E_*_GLEAM_v4.2a_MO_025deg.nc", "class": "target"},
    "gleam_v42_native": {"glob": f"{_G}/users/rg3390/data/GLEAM/v4.2/E_*_GLEAM_v4.2a.nc", "class": "target"},
    "gleam_v38": {"glob": f"{_G}/users/rg3390/data/GLEAM/v3.8/E_*_GLEAM_v3.8a.nc", "class": "optional_eval"},
    "fluxcom_rs_le": {"glob": f"{_G}/users/jf3423/data/FLUXCOM/LE.*.nc", "class": "target"},
    "grace": {"glob": f"{_G}/users/jf3423/data/GRACE/GRCTellus*.nc", "class": "target"},
    "csif_v2": {"glob": f"{_G}/users/rg3390/data/CSIF/CSIF_v2/*.nc", "class": "target"},
    "glab_vod": {"glob": f"{_G}/users/rg3390/data/GLAB_VOD/GLABVOD_regrid_025deg_*.nc", "class": "target"},
    "esacci_sm": {"glob": f"{_G}/users/os2328/data/ESACCI/esacci_xr_all.zarr", "class": "target"},
    "smap_9km_monthly": {"glob": f"{_G}/users/os2328/data/smap_9km_2018_2021_monthly.nc", "class": "target"},
    "esa_cci_biomass": {"glob": f"{_G}/users/rg3390/data/ESA_CCI_Biomass/original/cci_agb_*.tif", "class": "optional_eval"},
    "lcsif": {"glob": f"{_G}/users/rg3390/data/LCSIF/LCSIF_regrid_025deg_*.nc.gz", "class": "target"},
    # ancillary
    "beck_koppen": {"glob": f"{_G}/users/jf3423/data/Beck_KG_V1_present_0p0083.tif", "class": "ancillary"},
}
