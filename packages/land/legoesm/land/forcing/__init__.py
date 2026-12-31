"""Land forcing readers (TRENDY / LMIP).

CRU-JRA weather, annual CO2 and monthly burned area for forced land-only runs.  See
``docs/land/lmip_biophys_runbook.md`` for the operational runbook.
"""

from legoesm.land.forcing.burned_area import burned_share_of_land, load_burned_area, load_dead_trees
from legoesm.land.forcing.cru_jra import (
    CRUJRA_FREQ_HOURS,
    CRUJRA_NLAT,
    CRUJRA_NLON,
    LandForcing,
    LandForcingColumns,
    build_forcing_weights,
    disaggregate_forcing,
    forcing_to_atm_surface,
    load_annual_co2,
    load_cru_jra,
    read_crujra_year,
    read_crujra_v4_year,
    CRUJRA_V4_SOURCE,
    PREPARED_SOURCE,
    prepared_columns_file,
    regrid_forcing,
    keep_forcing_columns,
    stage_forcing,
    stage_forcing_years,
    synthetic_land_forcing,
)
from legoesm.land.forcing.solar import cos_solar_zenith

__all__ = [
    "CRUJRA_FREQ_HOURS",
    "CRUJRA_NLAT",
    "CRUJRA_NLON",
    "LandForcing",
    "LandForcingColumns",
    "build_forcing_weights",
    "burned_share_of_land",
    "cos_solar_zenith",
    "disaggregate_forcing",
    "forcing_to_atm_surface",
    "load_cru_jra",
    "read_crujra_year",
    "read_crujra_v4_year",
    "CRUJRA_V4_SOURCE",
    "PREPARED_SOURCE",
    "prepared_columns_file",
    "regrid_forcing",
    "keep_forcing_columns",
    "stage_forcing",
    "stage_forcing_years",
    "load_annual_co2",
    "load_burned_area",
    "load_dead_trees",
    "synthetic_land_forcing",
]
