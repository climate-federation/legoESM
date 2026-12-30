"""Water that crosses the soil's boundary brings or takes its heat, and somebody pays (#3414).

Counted from liquid water at 0 degC: rain enters at the air's temperature and its heat comes
out of the sensible heat; the vapour that leaves the ground and the roots gives its heat back
to the air; runoff and drainage take theirs to the river (``runoff_heat``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.config import MultiLayerLandConfig
from legoesm.land import multilayer_land as land
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, seed_snow_layers, step_multilayer_land_with_diagnostics)
from legoesm.land.snow_column import SnowColumnState, column_enthalpy
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import psi_from_theta
from legoesm.land.soil_thermal import (
    SoilThermalConfig, add_moved_water_heat, soil_layer_enthalpy)
from legoesm.land.surface_scheme import TwoLeafCanopyConfig
from legoesm.thermo import saturation_specific_humidity
from tests.land.unit.test_plant_types import _BARE, _lp, _snowy, _surface

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"),
    reason="float64 budget gates; run with JAX_ENABLE_X64=1")

_GRID, _DT, _TF, _RHO = SoilGridConfig(n_layers=10, total_depth=3.0), 1800.0, constants.T_freeze, constants.rho_water
_CFG = MultiLayerLandConfig(
    soil_grid=_GRID, snow_scheme="layered", thermal=SoilThermalConfig(enable_freeze_thaw=True),
    surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=True))
#        warm and wet, warm and dry, near saturation, frozen, melting snow
_T0 = jnp.array([300.0, 310.0, 288.0, 268.0, 274.0])
_THETA = jnp.array([0.35, 0.12, 0.42, 0.25, 0.30])
_SWE = jnp.array([0.0, 0.0, 0.0, 0.0, 15.0])
_N = 5


def _start(cfg=_CFG, cells=slice(None)):
    theta = _THETA[cells, None] * jnp.ones((1, cfg.soil_grid.n_layers))
    s = init_multilayer_land_state(theta.shape[0], cfg, T_init=280.0, theta_init=0.2)
    s = s._replace(T_soil=_T0[cells, None] - 0.8 * jnp.arange(theta.shape[1]), snow_depth=_SWE[cells],
                   theta_soil=theta, psi_soil=psi_from_theta(theta, cfg.hydraulics))
    return seed_snow_layers(s, cfg)


def _weather(rain, T_air=290.0, n=_N):
    o = jnp.ones(n)
    return AtmToSurface(
        sw_down=350 * o, lw_down=330 * o, precip_total=rain * o, precip_snow=0 * o,
        T_lowest=T_air * o, q_lowest=0.006 * o, u_lowest=4 * o, v_lowest=0 * o,
        p_lowest=0.99e5 * o, p_surface=1e5 * o, rho_lowest=1e5 / (constants.R_d * T_air) * o,
        cos_zenith=0.6 * o, co2_ppmv=400 * o, has_radiation=o, has_precipitation=o)


def _step(s, rain, cfg=_CFG, lp=None, T_air=290.0, **air):
    """New state, and what the land gains less what air and river say [J/m2]."""
    dz, cells = jnp.asarray(make_soil_grid(cfg.soil_grid).dz), s.T_soil.shape[0]
    n, r, _, d = step_multilayer_land_with_diagnostics(
        s, _weather(rain, T_air, cells)._replace(**air), cfg, 1.0, _DT, lat=jnp.full(cells, 0.4),
        land_params=lp)

    def energy(s):          # liquid water at 0 degC = 0
        soil = soil_layer_enthalpy(s.T_soil, s.theta_soil, dz, cfg.hydraulics, cfg.thermal)
        pack = column_enthalpy(SnowColumnState(
            s.snow_ice_layers, s.snow_liq_layers, s.snow_T_layers, s.snow_rho_layers))
        return (soil - _RHO * constants.L_f * dz * s.theta_soil).sum(1) + (   # latent-ok: reference energy
            pack - constants.L_f * s.snow_depth)                              # latent-ok: reference energy

    from_air = d.sw_net + d.lw_net - r.shflx - r.lhflx + cfg.thermal.Q_geothermal
    left = energy(n) - energy(s) - _DT * (
        from_air + constants.L_f * r.frozen_mass_flux - d.runoff_heat)        # latent-ok: reference energy
    return n, (left, d.runoff_heat, n.runoff_subsurface, s.T_soil[:, -1], r.shflx, d.held)


def test_soil_air_and_river_keep_the_heat_of_the_water():
    """Six wet hours, then a dry day: what the land gains is what the air gave less what the
    river took.  Unpaid before: up to several 1e4 J/m2 a step under rain on warm soil."""
    rain = jnp.concatenate([jnp.full(12, 4.0e-3), jnp.zeros(48)])
    _, (left, river, drained, T_base, _, held) = jax.jit(
        lambda s: jax.lax.scan(_step, s, rain))(_start())
    assert not np.asarray(held).any()
    np.testing.assert_allclose(left, 0.0, atol=1e-3)
    # the river's heat is that of the drainage, at the temperature of the lowest layer
    c_w = _CFG.thermal.C_water_vol / _RHO
    np.testing.assert_allclose(river[:, :4], (c_w * drained * (T_base - _TF))[:, :4],
                               rtol=5e-3, atol=1e-6)
    assert float(jnp.abs(river).max()) > 0.1


def test_sorted_sleet_and_ground_with_its_own_heat_close_too():
    """The CAM6-like deck's land under sleet of 0.85 degC: the land sorts it into rain and
    snow, and snow and bare soil have their own sunlight and heat.  The heat of the rain that
    is left and of the pond is booked once, the heat of fusion of the sorted snow too."""
    cells = jnp.array([0, 1, 4])
    cfg = _snowy(2)._replace(snow_ground_heat="own", rain_snow_split="clm5")
    lp = _lp(2, _surface(({_BARE: 1.0},) * 3))
    s = _start(cfg, cells)._replace(surface_water=jnp.array([5e-3, 0.0, 0.0]))
    sleet = jnp.concatenate([jnp.full(12, 4.0e-3), jnp.zeros(12)])
    end, (left, river, _, _, _, held) = jax.jit(lambda s: jax.lax.scan(
        lambda s, p: _step(s, p, cfg, lp, T_air=274.0, q_lowest=jnp.full(3, 0.0035)), s, sleet))(s)
    assert not np.asarray(held).any() and (end.snow_depth > 1.0).any()
    np.testing.assert_allclose(left, 0.0, atol=1e-3)
    assert float(jnp.abs(river).max()) > 0.1


def test_the_air_pays_the_heat_of_the_rain():
    """Rain of 17 degC on dry soil: the sensible heat gives c_w R (T_air - 0 degC) more to the
    ground than it would for the same rain at 0 degC, whatever the soil's temperature."""
    grid = make_soil_grid(_GRID)
    theta = jnp.full((2, 10), 0.2)
    T = jnp.array([310.0, 280.0])[:, None] * jnp.ones((1, 10))
    new = theta.at[:, 0].add(2e-3 / grid.dz[0])                    # 2 kg/m2 stay on top
    args = (T, theta, new, jnp.full(2, 2.0), jnp.zeros_like(T), jnp.zeros(2), grid,
            _CFG.hydraulics, _CFG.thermal, _DT)
    c_w = _CFG.thermal.C_water_vol / _RHO
    warm, gained, _ = add_moved_water_heat(*args, offered=(jnp.full(2, 2.0), jnp.full(2, 34.0)))
    cold, nothing, _ = add_moved_water_heat(*args, offered=(jnp.full(2, 2.0), jnp.zeros(2)))
    # 1e-4 kg/m2 of the inflow count at the top layer's temperature (smoothed onset)
    np.testing.assert_allclose(gained, c_w * 2.0 * 17.0, rtol=0, atol=c_w * 1e-4 * 40.0)
    np.testing.assert_allclose(nothing, 0.0, atol=c_w * 1e-4 * 40.0)
    assert (warm[:, 0] > cold[:, 0]).all() and warm[0, 0] < 310.0 and warm[1, 0] > 280.0
    # a pond that evaporates while nothing crosses the soil's surface leaves the soil alone
    same, nothing, drained = add_moved_water_heat(
        T, theta, theta, jnp.zeros(2), *args[4:], offered=(jnp.full(2, 5.0), jnp.zeros(2)))
    np.testing.assert_allclose(same, T, rtol=0, atol=1e-12)
    np.testing.assert_allclose(jnp.stack([nothing, drained]), 0.0, atol=1e-9)


def test_a_pond_enters_the_soil_at_the_airs_temperature():
    """A calm night with soil, sky and saturated air at 17 degC and 5 kg/m2 on top: the pond
    soaks in without cooling the soil, as water of 0 degC would, and the budget closes."""
    o = jnp.ones(_N)
    night = dict(sw_down=0 * o, cos_zenith=0 * o, lw_down=constants.sigma_sb * 290.0**4 * o,
                 q_lowest=saturation_specific_humidity(290.0 * o, 1e5 * o))
    s = init_multilayer_land_state(_N, _CFG, T_init=290.0, theta_init=0.25)
    pond = seed_snow_layers(s._replace(surface_water=jnp.full(_N, 5e-3)), _CFG)
    (dry, _), (wet, (left, *_)) = (
        _step(x, 0.0, **night) for x in (seed_snow_layers(s, _CFG), pond))
    assert (wet.surface_water < 4e-3).all()                                 # it soaks in
    np.testing.assert_allclose(left, 0.0, atol=1e-3)
    assert float(jnp.abs(wet.T_soil - dry.T_soil).max()) < 0.3


def test_dew_brings_the_heat_of_the_ground_it_falls_on():
    """A humid night of 20 degC over soil of 17 degC: the air pays c_w x dew x its temperature,
    that of the top layer for dew on the ground, the air's for what drips from the leaves."""
    o = jnp.ones(_N)
    night = dict(sw_down=0 * o, cos_zenith=0 * o, lw_down=300.0 * o,
                 q_lowest=saturation_specific_humidity(293.0 * o, 1e5 * o), T_lowest=293.0 * o)
    s = seed_snow_layers(init_multilayer_land_state(_N, _CFG, T_init=290.0, theta_init=0.25), _CFG)
    seen, real = {}, land.add_moved_water_heat

    def spy(*args, **kw):
        out = real(*args, **kw)
        seen.update(water_in=args[3], moved=out[1] + out[2], top=args[0][:, 0] - _TF)
        return out
    with pytest.MonkeyPatch.context() as m:
        m.setattr(land, "add_moved_water_heat", spy)
        _, (left, *_) = _step(s, 0.0, **night)
    dew, c_w = np.asarray(seen["water_in"]), _CFG.thermal.C_water_vol / _RHO
    assert (dew > 1e-3).all(), dew
    np.testing.assert_allclose(left, 0.0, atol=1e-3)
    mean = np.asarray(seen["moved"]) / (c_w * dew)
    assert (mean > seen["top"]).all() and (seen["top"] > 17.0).all() and (mean < 293.0 - _TF).all(), mean


def test_sensible_heat_is_differentiable_in_the_rain():
    """Against central differences in every column under drizzle and rain; at no rain the land
    step has a kink (``max(rain, 0)``), so there the slope is only bounded by that of the
    drizzle.  It was -1e12 while the rain's temperature was a ratio of zero to nearly zero."""
    s = _start()
    f = jax.jit(lambda rain: _step(s, rain)[1][4])
    slope = jax.jit(jax.jacrev(f))
    for rain in (1.0e-5, 1.0e-3):
        h = 1e-7
        np.testing.assert_allclose(slope(rain), (f(rain + h) - f(rain - h)) / (2 * h),
                                   rtol=1e-3, atol=1.0)
    drizzle, none = np.asarray(slope(1.0e-5)), np.asarray(slope(0.0))
    assert (np.abs(none) < 1.1 * np.abs(drizzle)).all(), (none, drizzle)
