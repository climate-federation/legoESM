"""The ground evaporates at the pore humidity of the END of the land step (#3349).

The top soil layer of production is 3 mm thick: half an hour of evaporation takes the
humidity of its pores from 0.5 to 0.  With the humidity of the start of the step the
evaporation of dry ground went on and off from one half hour to the next.  float64
(JAX_ENABLE_X64=1); every multi-step case is ONE jitted scan.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.config import MultiLayerLandConfig, RichardsConfig
from legoesm.land.multilayer_land import (
    init_multilayer_land_state, resort_precipitation, seed_snow_layers,
    step_multilayer_land_with_diagnostics)
from legoesm.land.richards import dry_floor, pore_humidity, solve_richards
from legoesm.land.snow_column import SnowColumnState, column_enthalpy
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import (
    SoilHydraulicsConfig, psi_from_theta, theta_from_psi)
from legoesm.land.soil_thermal import soil_layer_enthalpy
from legoesm.land.surface_scheme import TwoLeafCanopyConfig
from legoesm.thermo import latent_heat_vaporization
from tests.land.unit.test_plant_types import _BARE, _lp, _snowy, _surface

pytestmark = pytest.mark.skipif(
    not jax.config.read("jax_enable_x64"),
    reason="float64 budget gates; run with JAX_ENABLE_X64=1")

_GRID = SoilGridConfig(n_layers=10, total_depth=3.0)      # top layer 2.9 mm
_N = 2
_WET = jnp.array([0.06, 0.08])       # water above the dry floor [m3/m3]: main alternates


def _config(snow_scheme="bulk"):
    return MultiLayerLandConfig(
        soil_grid=_GRID, snow_scheme=snow_scheme,
        richards=RichardsConfig(bottom_bc="zero_flux"),
        surface_scheme=TwoLeafCanopyConfig(implicit_ground_flux=True))


def _state(cfg, above_floor):
    floor = jnp.max(dry_floor(cfg.hydraulics)[1])
    s = init_multilayer_land_state(_N, cfg, T_init=300.0, theta_init=0.2)
    theta = floor + jnp.asarray(above_floor)[:, None] * jnp.ones((1, cfg.soil_grid.n_layers))
    return s._replace(theta_soil=theta, psi_soil=psi_from_theta(theta, cfg.hydraulics))


def _weather():
    o = jnp.ones(_N)
    return AtmToSurface(
        sw_down=500 * o, lw_down=350 * o, precip_total=0 * o, precip_snow=0 * o,
        T_lowest=300 * o, q_lowest=0.005 * o, u_lowest=5 * o, v_lowest=0 * o,
        p_lowest=0.99e5 * o, p_surface=1e5 * o,
        rho_lowest=1e5 / (constants.R_d * 300) * o, cos_zenith=0.7 * o,
        co2_ppmv=412 * o, has_radiation=o, has_precipitation=o)


def _run(cfg, dt, n_steps, above_floor=_WET):
    """Latent heat [W/m2] and what each step leaves open: water [kg/m2], latent heat less
    L_v times the vapour [W/m2] and, with layered snow, which has the heat the column
    received on record, surface energy [W/m2]."""
    weather, dz = _weather(), jnp.asarray(make_soil_grid(cfg.soil_grid).dz)

    def water(s):
        return (s.theta_soil @ dz + s.surface_water) * constants.rho_water

    def step(s, _):
        n, r, _, d = step_multilayer_land_with_diagnostics(
            s, weather, cfg, 1.0, dt, lat=jnp.full(_N, 0.3))
        open_water = water(n) - water(s) + dt * (r.surface_mass_flux + r.freshwater_flux)
        vapour = r.lhflx - r.surface_mass_flux * latent_heat_vaporization(s.T_soil[:, 0])
        out = (r.lhflx, open_water, vapour)
        if cfg.snow_scheme == "layered":
            out += (d.sw_net + d.lw_net - r.shflx - r.lhflx - d.snow_ground_heat_applied,)
        return n, out

    out = jax.jit(lambda s: jax.lax.scan(step, s, None, length=n_steps)[1])(
        _state(cfg, above_floor))
    return [np.asarray(x) for x in out]


@pytest.mark.parametrize("snow_scheme", ["bulk", "layered"])
def test_dry_ground_evaporates_steadily_and_closes(snow_scheme):
    """Constant weather on dry ground.  With the humidity of the start of the step the two
    columns gave 11 / 0 and 19 / 3 W/m2 in turn; with that of the end they fall steadily.
    (Once dry, that is: steps of 300 s dry the top layer 1 to 2 steps later.)"""
    cfg = _config(snow_scheme)
    le, water, vapour, *heat = _run(cfg, 1800.0, 48)
    change = np.diff(le[4:], axis=0)
    turned = (change[1:] * change[:-1] < 0) & (np.abs(change[1:]) > 0.5)
    assert not turned.any(), le[4:12]
    assert (le[-1] > 2.0).all(), le[-1]
    if snow_scheme == "bulk":           # main: 16 and 11 % too much against 300 s
        short = _run(cfg, 300.0, 288)[0].reshape(48, 6, _N).mean(1)
        np.testing.assert_allclose(le[24:].mean(0), short[24:].mean(0), rtol=0.02)
    # one number leaves the soil, reaches the air and carries the latent heat
    assert np.abs(water).max() < 1e-10, np.abs(water).max()
    assert np.abs(vapour).max() < 1e-9, np.abs(vapour).max()
    if snow_scheme == "layered":
        assert np.abs(heat[0]).max() < 1e-9, np.abs(heat[0]).max()


def test_evaporation_is_differentiable_in_the_soil_water():
    """d(evaporation) / d(water of the top layer) against central differences, in a column
    that alternated and in a calm one."""
    cfg = _config()
    s0 = _state(cfg, jnp.array([0.06, 0.18]))

    def evaporation(extra):
        theta = s0.theta_soil.at[:, 0].add(extra)
        s = s0._replace(theta_soil=theta, psi_soil=psi_from_theta(theta, cfg.hydraulics))
        return step_multilayer_land_with_diagnostics(
            s, _weather(), cfg, 1.0, 1800.0, lat=jnp.full(_N, 0.3))[1].lhflx

    zero, eps = jnp.zeros(_N), 1e-5
    slope = jax.jit(jax.grad(lambda x: jnp.sum(evaporation(x))))(zero)
    f = jax.jit(evaporation)
    central = (f(zero + eps) - f(zero - eps)) / (2 * eps)
    assert (jnp.abs(slope) > 1.0).all(), slope
    np.testing.assert_allclose(slope, central, rtol=1e-3)


def test_solver_takes_the_humidity_it_ends_with():
    """``flux_top`` of the solve = the one given, its evaporation moved to the new pore
    humidity; the column loses exactly that; a slope of zero changes nothing."""
    hyd, grid = SoilHydraulicsConfig(), make_soil_grid(_GRID)
    theta = jnp.max(dry_floor(hyd)[1]) + _WET[:, None] * jnp.ones((1, _GRID.n_layers))
    psi, T, dt = psi_from_theta(theta, hyd), jnp.full(_N, 300.0), 1800.0
    slope = jnp.full(_N, 3.0e-7)    # [m/s]: empties the top layer at the humidity it starts with
    flux = -slope * pore_humidity(psi[:, 0], T)
    cfg, dry = RichardsConfig(bottom_bc="zero_flux"), jnp.zeros_like(theta)
    out = solve_richards(psi, theta, grid, hyd, cfg, flux, dry, dt, evap_slope=slope, T_top=T)
    np.testing.assert_allclose(
        out.flux_top, -slope * pore_humidity(out.psi_new[:, 0], T), rtol=1e-3)
    lost = (out.theta_new - theta) @ jnp.asarray(grid.dz)
    np.testing.assert_allclose(lost, out.flux_top * dt + out.refill, atol=1e-15)
    assert (jnp.abs(out.flux_top) < 0.7 * jnp.abs(flux)).all()
    plain = solve_richards(psi, theta, grid, hyd, cfg, flux, dry, dt)
    zero = solve_richards(psi, theta, grid, hyd, cfg, flux, dry, dt,
                          evap_slope=jnp.zeros(_N), T_top=T)
    np.testing.assert_array_equal(plain.flux_top, flux)
    np.testing.assert_array_equal(plain.theta_new, zero.theta_new)


def test_very_dry_ground_does_not_cycle():
    """Top layers with little water under a demand of 600 W/m2: the tangent leads past the dry
    floor and the next iterate back to the start.  Without the halving of the reach the solve
    kept the start's evaporation, up to 0.43 kg/m2, and took its water from the whole column;
    180 steps of 10 s give 0.01 to 0.06."""
    hyd, grid, cfg = SoilHydraulicsConfig(), make_soil_grid(_GRID), RichardsConfig(bottom_bc="zero_flux")
    floor = jnp.max(dry_floor(hyd)[1])
    span = hyd.theta_sat - floor
    theta = floor + span * jnp.full((3, _GRID.n_layers), 0.01).at[:, 0].set(
        jnp.array([0.01, 0.03, 0.06]))
    psi, T, slope = psi_from_theta(theta, hyd), jnp.full(3, 305.0), jnp.full(3, 2.5e-7)
    none = jnp.zeros_like(theta)

    def short(c, _):
        o = solve_richards(*c, grid, hyd, cfg, -slope * pore_humidity(c[0][:, 0], T), none, 10.0)
        return (o.psi_new, o.theta_new), -o.flux_top * 10.0 - o.refill
    truth = jax.jit(lambda c: jnp.sum(jax.lax.scan(short, c, None, length=180)[1], 0))((psi, theta))
    out = solve_richards(psi, theta, grid, hyd, cfg, -slope * pore_humidity(psi[:, 0], T),
                         none, 1800.0, evap_slope=slope, T_top=T)
    assert out.converged.all()
    # 4, 2 and 1 % too little; with the humidity of the start 138, 45 and 21 % too much.
    np.testing.assert_allclose(-out.flux_top * 1800.0 - out.refill, truth, rtol=0.06)

    # The solution does not know the path of the iterates: its derivative is that of the balance.
    def evaporation(extra):
        t = theta.at[:, 0].add(extra)
        p = psi_from_theta(t, hyd)
        o = solve_richards(p, t, grid, hyd, cfg, -slope * pore_humidity(p[:, 0], T),
                           none, 1800.0, evap_slope=slope, T_top=T)
        return -o.flux_top * 1800.0 * 1e3

    zero, eps = jnp.zeros(3), 1e-6
    central = (evaporation(zero + eps) - evaporation(zero - eps)) / (2 * eps)
    assert (jnp.abs(central) > 0.1).all(), central
    np.testing.assert_allclose(
        jax.grad(lambda x: jnp.sum(evaporation(x)))(zero), central, rtol=1e-2)


def test_capped_evaporation_does_not_turn_into_dew():
    """A column 3 cm thick asked in three hours for more than all its water: the evaporation
    is capped, and only the capped part falls with the humidity.  With the slope of the whole
    demand the bare ground took up vapour, and three hours evaporated less than one."""
    cfg = _config()._replace(soil_grid=SoilGridConfig(n_layers=6, total_depth=0.03))
    s = _state(cfg, jnp.array([0.005, 0.01]))
    dz = jnp.asarray(make_soil_grid(cfg.soil_grid).dz) * constants.rho_water
    lost = []
    for dt in (3600.0, 10800.0):
        n, r = step_multilayer_land_with_diagnostics(
            s, _weather(), cfg, 1.0, dt, lat=jnp.full(_N, 0.3))[:2]
        lost.append(r.surface_mass_flux * dt)
        np.testing.assert_allclose((s.theta_soil - n.theta_soil) @ dz, lost[-1], atol=1e-10)
    assert (lost[1] > lost[0]).all(), lost


def test_water_standing_on_saturated_soil_pays_for_its_evaporation():
    """The solve offers the top layer the whole pond and what has no room flows back: the water
    stays as it was, the step of the suction is large, and so was what the straight line of the
    humidity debited beyond the flux on record: 0.02 kg/m2 here, 0.004 in the coupled model.
    A layer with room takes the difference back, a saturated column lost it."""
    hyd, grid = SoilHydraulicsConfig(), make_soil_grid(_GRID)
    head = jnp.array([-0.02, 0.0, 0.0, 0.0])             # first column: just below saturation
    psi = head[:, None] + jnp.asarray(grid.z_node)
    psi = psi.at[0].set(-0.02)
    pond = jnp.array([0.05, 0.05, 0.02, 0.045])                                   # [m]
    theta, T, dt = theta_from_psi(psi, hyd), jnp.full(4, 300.0), 1800.0
    dry, slope = jnp.zeros_like(theta), jnp.full(4, 4.5e-7)
    for rain in (0.0, 1.0e-7, 3.0e-6):
        out = solve_richards(psi, theta, grid, hyd, RichardsConfig(),
                             rain - slope * pore_humidity(psi[:, 0], T), dry, dt,
                             surface_water=pond, evap_slope=slope, T_top=T)
        gained = (out.theta_new - theta) @ jnp.asarray(grid.dz) + out.surface_water - pond
        runoff = (out.runoff_surface + out.runoff_subsurface) / constants.rho_water
        np.testing.assert_allclose(gained, (out.flux_top - runoff) * dt + out.refill, atol=1e-13)
        np.testing.assert_allclose(
            rain - out.flux_top, slope * pore_humidity(out.psi_new[:, 0], T), rtol=1e-3)


def test_an_open_budget_makes_no_dew():
    """No iteration at all on saturated soil that drains: ground that evaporates less than is
    open, or nothing, gives up its evaporation at most; the rest stays on record."""
    hyd, grid = SoilHydraulicsConfig(), make_soil_grid(_GRID)
    psi = jnp.zeros((2, 1)) + jnp.asarray(grid.z_node)
    theta, slope = theta_from_psi(psi, hyd), jnp.array([0.0, 1.0e-9])
    out = solve_richards(psi, theta, grid, hyd, RichardsConfig(max_iter=0), -slope,
                         jnp.zeros_like(theta), 1800.0, surface_water=jnp.zeros(2),
                         evap_slope=slope, T_top=jnp.full(2, 300.0))
    np.testing.assert_allclose(out.flux_top, 0.0, atol=1e-12)
    assert (out.water_created > 1e-6).all(), out


@pytest.mark.parametrize("option", ["none", "split", "split and own heat"])
def test_sleet_on_dry_ground_closes(option):
    """Precipitation at 0.8 degC on dry, partly snow-covered ground that evaporates, as the air
    delivers it (rain) and sorted into rain and snow by the land: water,
    the surface and the heat of pack and soil close, and the split's heat of fusion
    reaches the air once.  Last case: the CAM6-like deck's land, snow and bare soil each with
    its own sunlight and heat, bare cells."""
    lp, n, cfg = None, _N, _config("layered")
    cfg = cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=True))
    if option == "split and own heat":
        n, cfg = 3, _snowy(2)._replace(snow_ground_heat="own", richards=cfg.richards)
        lp = _lp(2, _surface(({_BARE: 1.0},) * n))
    split = "air" if option == "none" else "clm5"
    cfg, o, dt = cfg._replace(rain_snow_split=split), jnp.ones(n), 1800.0
    air = jax.tree.map(lambda x: x[0] * o, _weather())._replace(T_lowest=273.95 * o, q_lowest=0.002 * o, precip_total=1e-5 * o)
    theta = jnp.max(dry_floor(cfg.hydraulics)[1]) + 0.06 * jnp.ones((n, cfg.soil_grid.n_layers))
    s = init_multilayer_land_state(n, cfg, T_init=280.0, theta_init=0.2)._replace(
        theta_soil=theta, psi_soil=psi_from_theta(theta, cfg.hydraulics),
        snow_depth=jnp.arange(n) * 1.0)
    s = seed_snow_layers(s, cfg)
    dz, L_f = jnp.asarray(make_soil_grid(cfg.soil_grid).dz), constants.L_f      # latent-ok: the snow's reference energy

    def stores(s):
        soil = soil_layer_enthalpy(s.T_soil, s.theta_soil, dz, cfg.hydraulics, cfg.thermal)
        pack = column_enthalpy(SnowColumnState(
            s.snow_ice_layers, s.snow_liq_layers, s.snow_T_layers, s.snow_rho_layers))
        water = (s.theta_soil @ dz + s.surface_water) * constants.rho_water + s.snow_depth
        return water, (soil - constants.rho_water * L_f * dz * s.theta_soil).sum(1) + pack

    def step(s, _):
        n, r, _, d = step_multilayer_land_with_diagnostics(s, air, cfg, 1.0, dt, lat=0.3 * o, land_params=lp)
        (w1, e1), (w0, e0) = stores(n), stores(s)
        fusion = 0.0 if split == "air" else resort_precipitation(air, cfg)[1]
        liquid = r.surface_mass_flux - r.frozen_mass_flux
        return n, dict(
            water=w1 - w0 + dt * (r.surface_mass_flux + r.freshwater_flux - air.precip_total),
            surface=d.sw_net + d.lw_net - (r.shflx - fusion) - r.lhflx - d.snow_ground_heat_applied,
            heat=e1 - e0 - dt * (d.snow_ground_heat_applied + cfg.thermal.Q_geothermal)
            - d.snow_advected_heat, evaporated=liquid, held=d.held * 1.0, fusion=fusion + 0.0 * o)

    out = jax.jit(lambda s: jax.lax.scan(step, s, None, length=24)[1])(s)
    out = {k: np.asarray(v) for k, v in out.items()}
    assert (out["evaporated"][:, 0] > 1e-6).any() and not out["held"].any()
    assert (np.abs(out["fusion"]) > 1.0).all() == (split == "clm5")
    for k, most in dict(water=1e-10, surface=1e-9, heat=1e-3).items():
        assert np.abs(out[k]).max() < most, (k, np.abs(out[k]).max())
