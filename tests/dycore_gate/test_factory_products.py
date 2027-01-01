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
    # the probes call ``type(model).step``: a factory-installed INSTANCE
    # step (a different compiled path) would run unprobed code
    if "step" in getattr(model, "__dict__", {}):
        errs.append(f"{row}: factory product carries an instance-level step "
                    f"that bypasses the class step the probes exercise")
    return errs


def deck_config(row, microphysics: str = "none", res: int | None = None):
    """The physics-free, fixer-off fp64 deck of ``row`` (the ONE deck the
    factory-product, driver-route and driver-state tests share): dry
    unless a microphysics scheme is selected.  SPEEDY runs only on its own
    T30 96x48 grid and L8 sigma at its 2400 s step, and its factory refuses
    the (DycoreConfig default) mass fixer: the core has none
    (tests/unit/test_speedy_driver_factory.py)."""
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    model_type, disc, grid_type = row
    if disc == "speedy":
        res, nlev, dyc = 30, 8, {"dt": 2400.0, "fix_mass": False}
        grd = {"vertical_coord": "speedy"}
    else:
        res = 8 if grid_type == "plane" else (
            _RES[grid_type] if res is None else res)
        # ICON-NH has no mass fixer: its factory refuses fix_mass
        nlev, dyc, grd = _NLEV, {"dt": 300.0}, {}
        if disc == "icon":
            dyc["fix_mass"] = False
    return ExperimentConfig(
        grid=GridConfig(grid_type=grid_type, resolution=res, nlev=nlev,
                        **grd),
        dycore=DycoreConfig(model_type=model_type, discretization=disc,
                            energy_fixer=False, **dyc),
        days=1, radiation="none", convection="none",
        microphysics=microphysics,
        turbulence="none", gravity_wave_drag="none", precision="fp64")


def _build(row, microphysics: str = "none", res: int | None = None):
    """The production factory's product for ``row`` on its
    :func:`deck_config` (``microphysics``: "none" = the dry deck;
    "kessler" = the moist selection the moist-buoyancy driver-route probes
    use; ``res``: the horizontal resolution, default :data:`_RES` -- the
    factory scales its diffusion to the grid it is given)."""
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    # the deck is fp64: build under the fp64 policy the driver's bootstrap
    # sets for it (the process default is fp32, which builds fp32 grids),
    # and restore the caller's policy so the build cannot leak into, or
    # depend on, any other test in the process
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        return _build_fp64(row, microphysics, res)
    finally:
        set_policy(prev)


def _build_fp64(row, microphysics: str, res: int | None):
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.vertical import create_sigma_coordinate
    cfg = deck_config(row, microphysics, res)
    _, disc, grid_type = row
    if disc == "speedy":
        from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
        return create_atmosphere_dycore(cfg, sp.create_speedy_grid(30),
                                        sp.speedy_sigma_coordinate(8))
    if grid_type == "plane":
        from legoesm.grids.plane import create_plane_grid
        grid = create_plane_grid(nx=8, ny=4, nlev=_NLEV, dx=200.0, dy=200.0)
    else:
        from legoesm.grids.factory import create_grid
        grid = create_grid(grid_type, cfg.grid.resolution)
    return create_atmosphere_dycore(cfg, grid, create_sigma_coordinate(_NLEV))


@pytest.mark.parametrize("row", sorted(DRIVER_ROWS), ids=lambda r: "-".join(r))
def test_factory_builds_the_registered_solver_and_variant(row):
    assert jax.config.jax_enable_x64, "run the gate with JAX_ENABLE_X64=1"
    model = _build(row)
    errs = product_failures(row, model)
    errs += config_failures(row, model)
    assert not errs, "\n".join(errs)


def config_failures(row, model) -> list[str]:
    """The product's scheme-selecting config matches the reviewed digest."""
    from scripts.matrix.conservation_probes import config_digest
    from tests.dycore_gate.test_budget_freeze import FROZEN_FACTORY_CONFIGS
    want = FROZEN_FACTORY_CONFIGS.get(row)
    got = config_digest(getattr(model, "config", None))
    if want is None:
        return [f"{row}: no reviewed factory config digest"]
    if got != want:
        return [f"{row}: factory product config changed ({got} != reviewed "
                f"{want}): a scheme switch under the same class"]
    return []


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


def test_planted_factory_scheme_flip_fails():
    from typing import NamedTuple

    from scripts.matrix.conservation_probes import config_digest
    from tests.dycore_gate import test_budget_freeze as tbf

    class Cfg(NamedTuple):
        time_integrator: str = "ssprk3"
    row = ("hydrostatic", "spectral", "gaussian")
    model = _fake("SpectralPrimitiveEquationModel",
                  "legoesm.atmosphere.dynamics.gcm.spectral_pe",
                  config=Cfg("ssprk3"))
    saved = tbf.FROZEN_FACTORY_CONFIGS[row]
    try:
        tbf.FROZEN_FACTORY_CONFIGS[row] = config_digest(Cfg("ssprk3"))
        assert config_failures(row, model) == []
        model.config = Cfg("leapfrog")             # same class, new scheme
        assert any("factory product config changed" in e
                   for e in config_failures(row, model))
    finally:
        tbf.FROZEN_FACTORY_CONFIGS[row] = saved


def test_planted_instance_step_on_factory_product_fails():
    row = ("hydrostatic", "spectral", "gaussian")
    key, variant = DRIVER_ROWS[row]
    mod, cls = key.rsplit(".", 1)
    model = _fake(cls, mod)
    model.step = lambda s, dt: s
    assert any("instance-level step" in e
               for e in product_failures(row, model))


#: the reviewed PRODUCTION defaults of the driver's fixer inputs: the
#: product checks pass them explicitly, so a flipped default would not
#: show there; changing one is a reviewed gate change
FROZEN_DYCORECONFIG_FIXER_DEFAULTS = {
    "conservation_fixer": True, "fix_mass": True, "energy_fixer": True,
}


def test_driver_fixer_defaults_are_the_reviewed_ones():
    import dataclasses

    from legoesm.driver.config import DycoreConfig

    from scripts.matrix.conservation_probes import _FIXER_FIELD
    d = DycoreConfig()
    names = (d._fields if hasattr(d, "_fields")
             else [f.name for f in dataclasses.fields(d)])
    got = {n: getattr(d, n) for n in names if _FIXER_FIELD.search(n)}
    assert got == FROZEN_DYCORECONFIG_FIXER_DEFAULTS, got
