"""Land atmospheric-forcing readers (TRENDY / LMIP).

Currently: CRU-JRA (CLM datm format) for forced land-only runs.  See
``docs/land/lmip_biophys_runbook.md`` for the operational runbook.
"""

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
    regrid_forcing,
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
    "cos_solar_zenith",
    "disaggregate_forcing",
    "forcing_to_atm_surface",
    "load_cru_jra",
    "read_crujra_year",
    "read_crujra_v4_year",
    "CRUJRA_V4_SOURCE",
    "regrid_forcing",
    "stage_forcing",
    "stage_forcing_years",
    "load_annual_co2",
    "synthetic_land_forcing",
]
