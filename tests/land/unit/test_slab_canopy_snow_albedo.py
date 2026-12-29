"""Slab land with the two-leaf canopy: snow brightens the ground (#3278).

One albedo per column: the canopy absorbs with it and the atmosphere reflects
with it.  Before, ``snow_albedo_feedback`` was read in the bulk path only: under
any snow both ends kept the albedo of bare ground, and after dark the slab
handed over ``LandConfig.albedo_land``, with which nothing absorbs at sunrise.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.land.boundary_data.gap_fill import bare_canopy_params
from legoesm.land.canopy.radiative_transfer import broadband_albedo
from legoesm.land.config import LandConfig
from legoesm.land.slab_land import step_land_with_diagnostics
from legoesm.land.surface_scheme import SimpleSEBConfig
from legoesm.surface_albedo import LandAlbedoConfig, land_albedo
from legoesm.thermo import latent_heat_fusion

from tests.land.unit._slab_two_layer_cases import column_state, diurnal_forcing

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="needs JAX_ENABLE_X64=1 (fp64 budgets)")
DT, LIGHT, SNOWFALL = 1800.0, 400.0, 1.0e-4   # s, W/m2, kg/m2/s
GRID, N = (2, 3), 6                           # cells on a grid, as the coupler has them
MELTING = 4
# bare, dusting, partial cover, deep and old, melting, snow on an ice sheet
SNOW = np.array([0.0, 1.0, 10.0, 200.0, 40.0, 30.0])        # kg/m2
AGE = np.array([0.0, 0.0, 1.0, 40.0, 5.0, 2.0]) * 86400.0   # s
T_GROUND = np.array([272.0, 268.0, 262.0, 255.0, 274.0, 250.0])
T_AIR = T_GROUND + np.array([-2.0, -2.0, -2.0, -2.0, 6.0, -2.0])
VIS, NIR = np.array([0.1] * 5 + [0.8]), np.array([0.2] * 5 + [0.55])
GROUND = broadband_albedo(VIS, NIR).reshape(GRID)           # without snow, under any leaves
COVER_SCALE = np.linspace(1.2, 0.3, N)        # snow covers rough cells less


def _grid(tree, dtype="float64"):
    return jax.tree.map(lambda x: jnp.asarray(x, dtype).reshape(GRID), tree)


def _state(snow):
    s = column_state(N, 268.0)
    return _grid(s._replace(
        T_soil=s.T_soil.replace(data=jnp.asarray(T_GROUND)),
        snow_depth=s.snow_depth.replace(data=jnp.asarray(snow)),
        snow_age=s.snow_age.replace(data=jnp.asarray(AGE))))


def _weather(light, snowfall=0.0):
    f = diurnal_forcing(12, N, q=1.0e-3)[1]
    return _grid(f._replace(
        T_lowest=jnp.asarray(T_AIR), sw_down=jnp.full(N, light),
        cos_zenith=jnp.full(N, 0.5 if light > 0.0 else 0.0),
        precip_total=jnp.full(N, snowfall), precip_snow=jnp.full(N, snowfall),
        lw_down=jnp.full(N, 220.0), rho_lowest=jnp.full(N, 1.3)))


def _config(on, dtype="float64"):
    return LandConfig(snow_albedo_feedback=on, land_albedo=LandAlbedoConfig(
        snow_cover_scale=_grid(COVER_SCALE, dtype)))


def _step(on, dtype="float64"):
    params = _grid(bare_canopy_params(N)._replace(
        LAI=jnp.array([1.5, 1.5, 4.0, 0.5, 1.5, 0.0]), hc=jnp.full(N, 5.0),
        ALB_VIS=jnp.asarray(VIS), ALB_NIR=jnp.asarray(NIR)), dtype)
    return jax.jit(lambda s, f: step_land_with_diagnostics(
        s, f, _config(on, dtype), 1.0, DT, lat=jnp.full(GRID, 1.0, dtype), doy=80.0,
        land_params=params))


def _albedo(snow, age):
    """What multilayer_land absorbs with: snow on each band's own albedo."""
    return broadband_albedo(*(land_albedo(
        None, snow, age, _config(True).land_albedo, base_albedo=_grid(a)) for a in (VIS, NIR)))


@pytest.fixture(scope="module")
def step():
    return _step(True)


@pytest.mark.parametrize("light_before", [0.0, LIGHT])
def test_absorbed_and_reflected_light_add_up_to_the_incoming(step, light_before):
    """The atmosphere reflects with the albedo of the last hand-over; the land
    absorbs the rest, and no more, also at sunrise and after fresh snow."""
    s1, held, *_ = step(_state(SNOW), _weather(light_before, SNOWFALL))
    s2, resp, _, sfc = step(s1, _weather(LIGHT))

    assert held.albedo.shape == GRID
    np.testing.assert_allclose(held.albedo, _albedo(s1.snow_depth.data, s1.snow_age.data), rtol=1e-13)
    assert np.all(held.albedo > GROUND + 1e-3)       # the first cell by its fresh snow alone
    absorbed = jnp.reshape(sfc.sw_net, GRID)
    np.testing.assert_allclose(absorbed + held.albedo * LIGHT, LIGHT, rtol=1e-13)

    # Heat of the column [W/m2]: in - out - stored = 0, with the light the
    # atmosphere did not get back; the snow melts at the cost of its fusion heat.
    cfg = LandConfig()
    melted = s1.snow_depth.data - s2.snow_depth.data - DT * resp.frozen_mass_flux
    assert np.ravel(melted)[MELTING] > 1e-2
    stored = (cfg.C_soil * cfg.d_soil * (s2.T_soil.data - s1.T_soil.data)
              + latent_heat_fusion(constants.T_freeze) * melted) / DT
    gained = (1.0 - held.albedo) * LIGHT + 220.0 - resp.lw_up - resp.shflx - resp.lhflx
    np.testing.assert_allclose(gained, stored, rtol=0, atol=1e-6)


def test_switched_off_or_without_snow_the_ground_keeps_its_albedo(step):
    off, no_snow = _step(False), _state(0.0 * SNOW)
    in_the_dark = np.full(GRID, LandConfig().albedo_land)            # what the slab handed over before
    for light, before in ((0.0, in_the_dark), (LIGHT, GROUND)):
        (_, snowy, _, a), (_, bare, _, b) = (off(s, _weather(light)) for s in (_state(SNOW), no_snow))
        np.testing.assert_allclose(bare.albedo, before, rtol=1e-13)
        np.testing.assert_array_equal(snowy.albedo, bare.albedo)
        np.testing.assert_array_equal(a.sw_net, b.sw_net)
        np.testing.assert_allclose(step(no_snow, _weather(light))[1].albedo, GROUND, rtol=1e-13)


@pytest.mark.parametrize("scheme", ["canopy", "bulk"])
@pytest.mark.parametrize("on", [True, False])
def test_the_slab_takes_the_sunlight_the_radiation_delivered(on, scheme):
    """``AtmToSurface.sw_net``: absorbed to round-off whatever the snow has done
    since, by day, in low light and at night, and stored as heat; the albedo handed
    on is that of the land's own snow, not the one of the light it was given."""
    cfg = _config(on)
    if scheme == "bulk":
        cfg = cfg._replace(surface_scheme=SimpleSEBConfig())
    step = jax.jit(lambda s, f: step_land_with_diagnostics(
        s, f, cfg, 1.0, DT, lat=jnp.full(GRID, 1.0), doy=80.0))
    share = _grid(np.array([0.9, 0.3, 0.9, 0.9, 0.1, 0.5]))
    ground = [jnp.full(GRID, a) for a in ((0.1, 0.2) if scheme == "canopy" else (cfg.albedo_land,))]

    def own(s):             # of the snow it is left with, on the ground's own albedo
        if on and scheme == "bulk":
            return land_albedo(jnp.full(GRID, 1.0), s.snow_depth.data, s.snow_age.data, cfg.land_albedo)
        bands = [land_albedo(None, s.snow_depth.data, s.snow_age.data, cfg.land_albedo, base_albedo=a)
                 if on else a for a in ground]
        return broadband_albedo(*bands) if scheme == "canopy" else bands[0]

    for light in (LIGHT, 0.5, 0.0):
        weather = _weather(light)._replace(sw_net=share * light)
        s1, resp, _, sfc = step(_state(SNOW), weather)
        np.testing.assert_allclose(jnp.reshape(sfc.sw_net, GRID), share * light, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(resp.albedo, own(s1), rtol=1e-13)
        melted = _state(SNOW).snow_depth.data - s1.snow_depth.data - DT * resp.frozen_mass_flux
        stored = (cfg.C_soil * cfg.d_soil * (s1.T_soil.data - _state(SNOW).T_soil.data)
                  + latent_heat_fusion(constants.T_freeze) * melted) / DT
        gained = share * light + 220.0 - resp.lw_up - resp.shflx - resp.lhflx
        if scheme == "canopy":
            np.testing.assert_allclose(gained, stored, rtol=0, atol=1e-6)
    # one more W/m2 delivered warms the ground, by a finite slope
    g = jax.grad(lambda x: jnp.sum(step(_state(SNOW), _weather(LIGHT)._replace(
        sw_net=x))[0].T_soil.data))(share * LIGHT)
    assert np.all(np.isfinite(g)) and np.all(np.ravel(g)[[1, 2, 3, 5]] > 0.0), g


def test_the_albedo_keeps_the_precision_of_the_state():
    """All input in float32: so are the stored snow and the albedo handed over,
    although x64 widens the step's own work."""
    state, weather = _grid((_state(SNOW), _weather(LIGHT)), "float32")
    s1, resp, *_ = jax.eval_shape(_step(True, "float32"), state, weather)
    assert s1.snow_depth.data.dtype == s1.snow_age.data.dtype == resp.albedo.dtype == jnp.float32


def test_gradients_with_respect_to_the_snow(step):
    def f(snow):   # columns do not touch each other: the sum's gradient is per column
        s1, resp, _, sfc = step(_state(snow), _weather(LIGHT))
        return jnp.stack([jnp.ravel(x) for x in (resp.albedo, sfc.sw_net, s1.T_soil.data)])

    grad = np.asarray(jax.jacrev(lambda x: jnp.sum(f(x), axis=1))(jnp.asarray(SNOW)))
    assert np.all(np.isfinite(grad)), grad
    h, partial, frozen = 1e-3, [1, 2, 4, 5], [1, 2, 5]
    slope = np.asarray(f(SNOW + h) - f(SNOW - h)) / (2 * h)
    np.testing.assert_allclose(grad[:2, partial], slope[:2, partial], rtol=1e-4)
    np.testing.assert_allclose(grad[2, frozen], slope[2, frozen], rtol=1e-3)
    assert np.all(grad[0, partial] > 1e-5) and np.all(grad[1, partial] < -1e-3)
    assert np.all(grad[2, [1, 2]] < 0.0)      # brighter ground takes up less heat
