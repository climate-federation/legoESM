"""Every driver-supported row, built through the PRODUCTION factory
(``component_factory.create_atmosphere_dycore``), returns exactly the
registry class AND variant that DRIVER_ROWS claims -- the routing table is
observed, not just hand-written.  Minimal grids; a few seconds per row
(the U-Net emulator ~30 s)."""
from __future__ import annotations

import jax
import pytest

from tests.dycore_gate.registry import DRIVER_ROWS, REGISTRY, RETIRED

_RES = {"gaussian": 21, "latlon": 16, "mpas": 2, "cubed_sphere": 12}
_NLEV = 5


def product_identity(model) -> tuple[str, str]:
    """(``module.Class``, variant) of a factory product; the variant is the
    FV3 duo hydrostatic switch, else empty."""
    cls = type(model)
    key = f"{cls.__module__}.{cls.__qualname__}"
    if cls.__name__ == "FV3DuoDynamicsModel":
        return key, f"hydrostatic={bool(model.config.hydrostatic)}"
    return key, ""


def product_failures(row, model) -> list[str]:
    key, variant = DRIVER_ROWS[row]
    got_key, got_variant = product_identity(model)
    errs = []
    if got_key != key:
        errs.append(f"{row}: factory built {got_key}, DRIVER_ROWS says {key}")
    elif not got_variant.startswith(variant):
        errs.append(f"{row}: factory built variant {got_variant!r}, "
                    f"DRIVER_ROWS says {variant!r}")
    e = REGISTRY.get(got_key)
    if e is None or e.status == RETIRED:
        errs.append(f"{row}: factory built {got_key}, unregistered or RETIRED")
    return errs


def _build(row):
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    from legoesm.grids.vertical import create_sigma_coordinate
    model_type, disc, grid_type = row
    if grid_type == "plane":
        from legoesm.grids.plane import create_plane_grid
        grid = create_plane_grid(nx=8, ny=4, nlev=_NLEV, dx=200.0, dy=200.0)
        res = 8
    else:
        from legoesm.grids.factory import create_grid
        res = _RES[grid_type]
        grid = create_grid(grid_type, res)
    # dry, physics-free, fixer-off decks (the FV3 duo lane refuses moist
    # physics; the energy fixer is not wired on every lane)
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type=grid_type, resolution=res, nlev=_NLEV),
        dycore=DycoreConfig(model_type=model_type, discretization=disc,
                            dt=300.0, energy_fixer=False),
        days=1, radiation="none", convection="none", microphysics="none",
        turbulence="none", gravity_wave_drag="none", precision="fp64")
    return create_atmosphere_dycore(cfg, grid, create_sigma_coordinate(_NLEV))


@pytest.mark.parametrize("row", sorted(DRIVER_ROWS), ids=lambda r: "-".join(r))
def test_factory_builds_the_registered_solver_and_variant(row):
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    errs = product_failures(row, _build(row))
    assert not errs, "\n".join(errs)


# ---- planted ----------------------------------------------------------------

class _FakeCfg:
    def __init__(self, hydrostatic):
        self.hydrostatic = hydrostatic


def _fake(cls_name, module, **attrs):
    cls = type(cls_name, (), {})
    cls.__module__ = module
    obj = cls()
    for k, v in attrs.items():
        setattr(obj, k, v)
    return obj


def test_planted_nh_row_returning_the_hydrostatic_variant_fails():
    row = ("nonhydrostatic", "fv3_duo", "cubed_sphere")
    misrouted = _fake("FV3DuoDynamicsModel",
                      "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics",
                      config=_FakeCfg(hydrostatic=True))
    assert any("variant 'hydrostatic=True'" in e
               for e in product_failures(row, misrouted))
    right = _fake("FV3DuoDynamicsModel",
                  "legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics",
                  config=_FakeCfg(hydrostatic=False))
    assert product_failures(row, right) == []


def test_planted_row_returning_a_retired_solver_fails():
    row = ("shallow_water", "spectral", "gaussian")
    retired = _fake("CDGridShallowWaterModel",
                    "legoesm.atmosphere.dynamics.gcm.shallow_water_fv3_cdgrid")
    errs = product_failures(row, retired)
    assert any("RETIRED" in e for e in errs) and any("DRIVER_ROWS says" in e
                                                     for e in errs)
