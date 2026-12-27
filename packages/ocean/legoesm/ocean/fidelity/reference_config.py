"""Configuration of the recipes that reproduce another ocean model.

A recipe is matched against its reference with one set of schemes.  Where the
ocean model's own default moves later, the recipe must not move with it, so the
values it was matched with are stated here; a recipe overrides them by naming
the field."""
from __future__ import annotations

from legoesm.ocean.state import LatLonCGridOceanConfig

__all__ = ["reference_ocean_config"]

# Defaults until 2026-12-27.  The model's own now conserve energy (rotation that
# does no work, no smoothing of the sea surface, friction returned as heat); none
# of the references heats by friction.
_MATCHED_WITH = dict(
    barotropic_coriolis="avg",
    barotropic_diffusion_alpha=0.01,
    coriolis_baroclinic_operator="four_point",
    coriolis_time_scheme="forward_backward",
    pgf_quadrature="cell_integral",
    frictional_heating=False,
)


def reference_ocean_config(**fields) -> LatLonCGridOceanConfig:
    """``LatLonCGridOceanConfig.from_flat`` on the values recipes were matched with."""
    return LatLonCGridOceanConfig.from_flat(**{**_MATCHED_WITH, **fields})
