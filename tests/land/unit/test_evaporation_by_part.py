"""Transpiration and the canopy's evaporation are what the soil and the leaves lost, not what the air asked for."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land.canopy.interception import InterceptionConfig
from legoesm.land.config import RichardsConfig
from legoesm.land.multilayer_land import init_multilayer_land_state, step_multilayer_land_with_diagnostics
from legoesm.land.richards import dry_floor
from legoesm.land.soil_grid import make_soil_grid
from tests.land.unit.test_canopy_snow import _N, _cfg, _forcing, _params

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"), reason="float64 water budgets; JAX_ENABLE_X64=1")


@pytest.mark.parametrize("leaves, soil_is_empty", [("snow", False), ("rain", False), ("dry", False), ("dry", True)])
def test_every_part_is_what_its_own_store_lost(leaves, soil_is_empty):
    """Calm air and no rain or snow over two spruce columns whose cold soil lies under 60 mm of snow and does
    not drain: the leaves' store pays the canopy's part, the roots' water leaves the soil, and the rest is
    the snow's.  Roots that may drink an empty soil get next to nothing of what the leaves ask for."""
    dt, cfg = 1800.0, _cfg(on=True)._replace(interception=InterceptionConfig(), richards=RichardsConfig(bottom_bc="zero_flux"))
    dz, floor = jnp.asarray(make_soil_grid(cfg.soil_grid).dz), float(np.max(dry_floor(cfg.hydraulics)[1]))
    if soil_is_empty:
        cfg = cfg._replace(theta_wp=floor - 0.02, theta_fc=floor - 0.01)
    s = init_multilayer_land_state(_N, cfg, T_init=272.5, **(dict(theta_init=floor + 1e-8) if soil_is_empty else {}))._replace(
        snow_depth=jnp.asarray([60.0, 60.0, 0.0]), W_canopy=jnp.asarray([0.1, 0.1, 0.0]) * (leaves == "rain"),
        W_canopy_snow=jnp.asarray([5.0, 5.0, 0.0]) * (leaves == "snow"))
    f = _forcing((268.0,) * _N)._replace(precip_total=jnp.zeros(_N), precip_snow=jnp.zeros(_N), q_lowest=jnp.full(_N, 0.002),
                                         u_lowest=jnp.zeros(_N), v_lowest=jnp.zeros(_N), sw_down=jnp.full(_N, 400.0))
    new, r, _, out = jax.jit(lambda s: step_multilayer_land_with_diagnostics(s, f, cfg, 1.0, dt, lat=jnp.full(_N, 1.1), land_params=_params()))(s)
    lost = lambda store: np.asarray(store(s) - store(new))[:2]
    leaf, soil, snow = (lost(x) for x in (lambda s: s.W_canopy + s.W_canopy_snow, lambda s: s.theta_soil @ dz * constants.rho_water, lambda s: s.snow_depth))
    canopy, roots = (np.asarray(x)[:2] * dt for x in (out.canopy_evaporation, out.transpiration))
    assert bool(out.converged[:2].all()) and ((canopy > 1e-2).all() if leaves != "dry" else (canopy <= 0).all())
    assert (np.asarray(out.LE_canopy)[:2] / 2.5e6 * dt > 3e-4).all() and ((roots < 1e-4).all() if soil_is_empty else (roots > 1e-4).all())
    np.testing.assert_allclose(canopy, leaf, atol=1e-7)
    np.testing.assert_allclose(roots, soil, atol=1e-7)
    np.testing.assert_allclose(np.asarray(r.surface_mass_flux)[:2] * dt - canopy - roots, snow, atol=1e-7)
