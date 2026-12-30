"""Configuration of the recipes that reproduce another ocean model.

Shared pins preserve selected values used to match the reference models.
Other fields inherit the model defaults.  A recipe can override either by
naming the field."""
from __future__ import annotations

from legoesm.ocean.state import LatLonCGridOceanConfig

__all__ = ["reference_ocean_config"]

# Defaults until 2026-12-27.  The model's own now conserve energy (rotation that
# does no work, no smoothing of the sea surface, friction returned as heat); none
# of the references heats by friction.  The Coriolis time scheme is not pinned:
# recipes take the model's centred step, since the older one made energy.
_MATCHED_WITH = dict(
    barotropic_coriolis="avg",
    barotropic_diffusion_alpha=0.01,
    coriolis_baroclinic_operator="four_point",
    pgf_quadrature="cell_integral",
    frictional_heating=False,
)


def reference_ocean_config(**fields) -> LatLonCGridOceanConfig:
    """Build a model config with the shared recipe pins and explicit overrides."""
    return LatLonCGridOceanConfig.from_flat(**{**_MATCHED_WITH, **fields})
