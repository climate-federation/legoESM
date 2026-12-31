"""Layered snowpack wired into the multilayer land (``snow_scheme="layered"``).

The pack (``legoesm.land.snow_column``) and the soil are ONE implicit heat
column (``soil_thermal.solve_snow_soil_thermal``); the ground flux is split by the
snow-covered fraction; melt / refreeze is the pack's enthalpy re-equilibration;
drainage feeds the soil.  Run with ``JAX_ENABLE_X64=1``.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.boundary_data.gap_fill import bare_canopy_params
from legoesm.land.clm_surface_map import (
    calibrated_organic_soil_thermal_config, clm5_soil_hydraulics_config, with_clm5_bedrock)
from legoesm.land.multilayer_land import (
    MultiLayerLandConfig, init_multilayer_land_state, seed_snow_layers,
    step_multilayer_land_with_diagnostics)
from legoesm.land.richards import dry_floor
from legoesm.land.snow_bands import ElevationSnowBandConfig
from legoesm.land.snow_column import (
    SnowColumnConfig, SnowColumnState, column_enthalpy, new_snow_bulk_density, seed_snow_state,
    snow_add_base_ice, snow_add_mass,
    snow_phase_and_percolate, snow_remap_compact, snow_thermal_props,
    total_water)
from legoesm.land.soil_grid import CLM5_GRID, SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.land.soil_thermal import (
    CLM5_FREEZE_CURVE_WIDTH_K, SoilThermalConfig, _soil_heat_system, add_moved_water_heat, compute_apparent_heat_capacity,
    compute_heat_capacity, invert_soil_layer_enthalpy, liquid_water_content,
    moisture_fusion_heat_source, robin_ground_flux,
    snow_skin_cap, soil_layer_enthalpy, solve_snow_soil_thermal, solve_soil_thermal)
from legoesm.land.surface_scheme import SimpleSEBConfig, TwoLeafCanopyConfig
from legoesm.surface_albedo import snow_cover_fraction

jax.config.update("jax_enable_x64", True)

TF = constants.T_freeze
_CRIT = MultiLayerLandConfig().land_albedo.snow_depth_crit
RHO_W = constants.rho_water


def _forcing(n, *, T_air, snow=0.0, rain=0.0, sw=50.0, lw=230.0, q=0.001, wind=4.0):
    o = jnp.ones(n)
    return AtmToSurface(
        sw_down=sw * o, lw_down=lw * o, precip_total=(snow + rain) * o,
        precip_snow=snow * o, T_lowest=T_air * o, q_lowest=q * o,
        u_lowest=wind * o, v_lowest=0.0 * o, p_lowest=95000.0 * o,
        p_surface=1.0e5 * o, rho_lowest=1.0e5 / (constants.R_d * T_air) * o,
        cos_zenith=0.4 * o, co2_ppmv=400.0 * o, has_radiation=o,
        has_precipitation=o)


def _cfg(snow_scheme="layered", scheme=None, **kw):
    return MultiLayerLandConfig(surface_scheme=scheme or SimpleSEBConfig(),
                                snow_scheme=snow_scheme, **kw)


def _clm5_soil(cfg, n):
    """``cfg`` with CLM5's soil water: peat over loam, supercooled water, limits by suction."""
    levels = dict(pct_sand_levels=np.full((n, 10), 40.0), pct_clay_levels=np.full((n, 10), 20.0),
                  organic=np.tile(np.linspace(100.0, 0.0, 10), (n, 1)), glacier_frac=np.zeros(n))
    soil = clm5_soil_hydraulics_config(levels, make_soil_grid(cfg.soil_grid).z_interface, cfg.hydraulics)
    return cfg._replace(hydraulics=soil, plant_water_limits="suction", thermal=cfg.thermal._replace(
        enable_freeze_thaw=True, scheme="clm5", supercooled=soil, freeze_curve_width_K=CLM5_FREEZE_CURVE_WIDTH_K))


def _organic_soil(cfg, n, density=100.0):
    """``cfg`` with ``density`` kg/m3 of organic matter at the top, none at depth, on the calibrated minerals."""
    pft = np.zeros((n, 17))
    pft[:, 2] = 1.0
    soil = calibrated_organic_soil_thermal_config(dict(
        pft_fractions=pft, pct_sand=np.full(n, 40.0), pct_clay=np.full(n, 20.0), glacier_frac=np.zeros(n),
        organic=np.tile(np.linspace(density, 0.0, 10), (n, 1))), make_soil_grid(cfg.soil_grid).z_interface)
    return cfg._replace(thermal=soil._replace(enable_freeze_thaw=True))


def _state(cfg, n, *, T_soil, swe):
    st = init_multilayer_land_state(n, cfg, T_init=T_soil)
    st = st._replace(snow_depth=jnp.full(n, float(swe)))
    return seed_snow_layers(st, cfg) if cfg.snow_scheme == "layered" else st


def _pack(st):
    return SnowColumnState(st.snow_ice_layers, st.snow_liq_layers, st.snow_T_layers,
                           st.snow_rho_layers)


def _run(cfg, st, forcing, n_steps, dt, lp=None, lat=0.9):
    n = st.T_soil.shape[0]
    step = jax.jit(lambda s: step_multilayer_land_with_diagnostics(
        s, forcing, cfg, 1.0, dt, lat=jnp.full(n, lat), land_params=lp))
    out = []
    for _ in range(n_steps):
        st, resp, _, sfc = step(st)
        out.append((st, resp, sfc))
    return st, out


def _soil_water(cfg, st):
    dz = make_soil_grid(cfg.soil_grid).dz
    return (jnp.sum(st.theta_soil * dz, -1) + st.surface_water) * RHO_W


def _soil_dE(s, s_new, grid, hc, tc):
    """Soil energy change [J/m2] in the closure's convention.  Freeze/thaw off:
    sensible at the start-of-step water (moved water carries no heat).  On: the
    exact layer enthalpy, minus the water Richards moved booked as liquid at
    T_freeze (rho_w L_f per m3)."""
    if not tc.enable_freeze_thaw:
        C = compute_heat_capacity(s.theta_soil, hc, tc) * grid.dz
        return jnp.sum(C * (s_new.T_soil - s.T_soil), -1)
    E = lambda st: soil_layer_enthalpy(st.T_soil, st.theta_soil, grid.dz, hc, tc)
    W = RHO_W * constants.L_f * grid.dz * (s_new.theta_soil - s.theta_soil)
    return jnp.sum(E(s_new) - E(s) - W, -1)


# ---------------------------------------------------------------------------
# combined solve
# ---------------------------------------------------------------------------

def _column_inputs(ft=False):
    grid = make_soil_grid(MultiLayerLandConfig().soil_grid)
    n = grid.dz.shape[0]
    T = jnp.linspace(262.0, 276.0, 4)[:, None] + jnp.linspace(0.0, 4.0, n)[None, :]
    theta = jnp.full((4, n), 0.3)
    return grid, T, theta, SoilHydraulicsConfig(), SoilThermalConfig(enable_freeze_thaw=ft)


def test_soil_solve_matches_dense_backward_euler():
    """The refactored soil solve IS backward Euler with Neumann G, Robin lambda
    and geothermal flux: pinned against an independently assembled dense matrix."""
    grid, T, theta, hc, tc = _column_inputs()
    G = jnp.array([-60.0, 5.0, 120.0, 0.0])
    lam = jnp.array([4.0, 10.0, 0.0, 2.0])
    dt = 1800.0
    got = solve_soil_thermal(T, theta, grid, hc, tc, G, dt, surface_conductance=lam)
    C = np.asarray(compute_heat_capacity(theta, hc, tc) * grid.dz)
    from legoesm.land.soil_thermal import compute_thermal_conductivity
    k = np.asarray(compute_thermal_conductivity(theta, hc, tc))
    dzi = np.asarray(grid.dz_interface)
    for c in range(4):
        kh = 2 * k[c, :-1] * k[c, 1:] / (k[c, :-1] + k[c, 1:] + 1e-20) / dzi
        A = np.diag(C[c] / dt)
        for i, g in enumerate(kh):
            A[i, i] += g; A[i + 1, i + 1] += g; A[i, i + 1] -= g; A[i + 1, i] -= g
        A[0, 0] += lam[c]
        b = C[c] / dt * np.asarray(T[c])
        b[0] += G[c] + lam[c] * T[c, 0]
        b[-1] += tc.Q_geothermal
        np.testing.assert_allclose(got[c], np.linalg.solve(A, b), rtol=0, atol=1e-9)


@pytest.mark.parametrize("ft", [False, True])
def test_combined_solve_conserves_energy_with_split_flux_and_robin(ft):
    """Pack + soil sensible energy (soil at its apparent heat capacity when
    freeze/thaw is on) changes by exactly the split ground flux, the split Robin
    term and the geothermal flux — deep pack included."""
    grid, T, theta, hc, tc = _column_inputs(ft)
    swe = jnp.array([0.0, 3.0, 40.0, 200.0])
    pack = seed_snow_state(swe, T[:, 0] - 8.0)
    f = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo)
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    G = jnp.array([-80.0, 10.0, 150.0, 30.0])
    lam = jnp.array([5.0, 12.0, 0.0, 3.0])
    dt = 1800.0
    # linear: the layered lane's own call (it re-equilibrates afterwards); with
    # freeze/thaw the enthalpy-exact variant refuses a Robin surface.
    Ts, Tg = solve_snow_soil_thermal(pack.T, C, coeff, rb, f, T, theta, grid, hc, tc,
                                     G, dt, surface_conductance=lam, linear=True)
    if ft:
        with pytest.raises(ValueError, match="linear=True"):
            solve_snow_soil_thermal(pack.T, C, coeff, rb, f, T, theta, grid, hc, tc,
                                    G, dt, surface_conductance=lam)
    Cg = (compute_apparent_heat_capacity(T, theta, hc, tc) if ft
          else compute_heat_capacity(theta, hc, tc)) * grid.dz
    dE = jnp.sum(C * (Ts - pack.T), -1) + jnp.sum(Cg * (Tg - T), -1)
    src = dt * (G - lam * (f * (Ts[:, 0] - pack.T[:, 0])
                           + (1 - f) * (Tg[:, 0] - T[:, 0])) + tc.Q_geothermal)
    np.testing.assert_allclose(dE, src, rtol=1e-11, atol=1e-5)
    # f splits the flux: an all-snow flux reaches the soil only through the pack.
    assert float(f[3]) > 0.9 and float(f[0]) == 0.0


def _through_water(water, cover, k, z, k_water):
    """Resistance [m2 K/W] between standing water and the top soil node: SoilTemperatureMod.F90 of
    CLM5, ``dzm / tk_h2osfc`` with ``zh2osfc`` from the mean and ``dz_h2osfc`` from the local depth."""
    zh2osfc = 0.5 * water
    tk_h2osfc = k_water * k * (z + zh2osfc) / (k_water * z + k * zh2osfc)
    return (0.5 * (water / cover) + z) / tk_h2osfc


@pytest.mark.parametrize("smoothing", [0.0, 0.1])
def test_standing_water_freezes_by_the_heat_the_soil_draws(smoothing):
    """Water at freezing on part of the ground: the heat it gives equals what the solved
    top layer draws through it (hard limit) and what the column gains; it is never more
    than all of it can give, and nothing over thawed ground."""
    grid, T, theta, hc, tc = _column_inputs()
    swe = jnp.array([0.0, 3.0, 40.0, 0.0])
    pack = seed_snow_state(swe, T[:, 0] - 8.0)
    f = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo)
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    water, cover, dt = jnp.array([2e-2, 2e-2, 1e-6, 2e-2]), jnp.array([0.3, 0.2, 0.01, 0.3]), 1800.0
    run = lambda **kw: solve_snow_soil_thermal(
        pack.T, C, coeff, rb, f, T, theta, grid, hc, tc, jnp.full(4, -20.0), dt, linear=True, **kw)
    (Ts0, Tg0), (Ts, Tg, left) = run(), run(pond=(water, cover, smoothing, None))
    heat = RHO_W * constants.L_f * (water - left) / dt                      # W/m2
    Cg = compute_heat_capacity(theta, hc, tc) * grid.dz
    np.testing.assert_allclose(
        jnp.sum(C * (Ts - Ts0), -1) + jnp.sum(Cg * (Tg - Tg0), -1), heat * dt, rtol=1e-9, atol=1e-5)
    from legoesm.land.soil_thermal import compute_thermal_conductivity
    k = compute_thermal_conductivity(theta, hc, tc)[:, 0]
    draws = cover * (TF - Tg[:, 0]) / _through_water(water, cover, k, grid.z_node[0], tc.k_water)
    assert float(T[3, 0]) > TF + 2 and float(heat[3]) == 0.0
    np.testing.assert_allclose(heat[:2], draws[:2], rtol=1e-10 if smoothing == 0 else 0.03)
    assert (heat[:2] > 1.0).all() and (left >= 0.0).all()
    if smoothing == 0:
        assert float(left[2]) == 0.0 and float(heat[2]) < float(draws[2])


def _light_moved(f, ns, top, second):
    """``own_light`` [W/m2]: ``top`` f (1 - f) into the top layer, ``second`` f (1 - f) into the next, the rest into the soil."""
    w = f * (1.0 - f)
    return jnp.zeros((f.size, ns + 1)).at[:, 0].set(top * w).at[:, 1].set(second * w).at[:, ns].set(-(top + second) * w)


def _freezing_under_a_flux(canopy_skin, own=False, n=4800):
    """Water on frozen ground under surface fluxes from -20 to 1500 W/m2, over no, little and
    much snow, one step: the solve with and without the water, and what a check needs.  The
    skin's cap is made narrow (1e-3 K), so that the heat of the water can cross it."""
    grid, T, theta, hc, tc = _column_inputs()
    tc = tc._replace(snow_skin_cap_width_K=1e-3)
    T, theta = jnp.tile(T[1], (n, 1)), jnp.full((n, theta.shape[1]), 0.3)
    swe = jnp.tile(jnp.array([0.0, 3.0, 8.0, 40.0]), n // 4)
    pack = seed_snow_state(swe, T[:, 0] - 2.0)
    f = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo)
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    water, cover, dt, lam = jnp.full(n, 6e-3), jnp.full(n, 0.3), 450.0, 15.0
    G, ref = jnp.linspace(-20.0, 1500.0, n), T[:, 0]
    to_air = jnp.where(jnp.arange(n) % 3 == 0, -60.0, 90.0) if own else None
    run = lambda **kw: solve_snow_soil_thermal(
        pack.T, C, coeff, rb, f, T, theta, grid, hc, tc, G, dt, linear=True,
        surface_conductance=jnp.full(n, lam), return_robin_flux=True,
        T_snow_top_ref=ref, skin_ref=ref if canopy_skin else None,
        own_light=_light_moved(f, pack.T.shape[1], -80.0, 5.0) if own else None, **kw)
    dry, (Ts, Tg, robin, left) = run(), run(pond=(water, cover, 0.0, to_air))
    heat = RHO_W * constants.L_f * (water - left) / dt
    Cg = compute_heat_capacity(theta, hc, tc) * grid.dz
    gained = jnp.sum(C * (Ts - pack.T), -1) + jnp.sum(Cg * (Tg - T), -1)
    top = snow_skin_cap(Ts[:, 0], tc.snow_skin_cap_width_K) if canopy_skin else Ts[:, 0]
    from legoesm.land.soil_thermal import compute_thermal_conductivity
    k = compute_thermal_conductivity(theta, hc, tc)[:, 0]
    resists = _through_water(water, cover, k, grid.z_node[0], tc.k_water)
    draws = cover * jnp.maximum((TF - Tg[:, 0]) / resists + (to_air if own else 0.0), 0.0)
    if own:                                   # each part of the ground at its own temperature
        snow = jnp.minimum(f, 1.0 - cover)
        wet_at = jnp.where(T[:, 0] < TF, TF, Tg[:, 0])
        skin = snow * snow_skin_cap(Ts[:, 0], tc.snow_skin_cap_width_K) + cover * wet_at + (1.0 - snow - cover) * Tg[:, 0]
    else:
        skin = f * top + (1.0 - f) * Tg[:, 0]
    return dict(heat=heat, draws=draws, gained=gained, given=(G - robin + heat + tc.Q_geothermal) * dt,
                robin=robin, skin=lam * (skin - ref),
                dry_top=dry[0][:, 0], top=Ts[:, 0], swe=swe)


@pytest.mark.parametrize("canopy_skin, own", [(False, False), (True, False), (True, True)])
def test_heat_of_freezing_water_and_the_surface_flux_answer_each_other(canopy_skin, own):
    """With a surface flux that depends on the temperature the freezing water has warmed: the
    column gains what the flux it took and the water give, the flux is the one of the final
    skin, held at freezing over melting snow, and the water gives what the final soil draws,
    also where its heat takes the snow top, which gets less of the flux, off the cap.  ``own``:
    also with surfaces of their own for snow, soil and the water, which loses heat to the air."""
    x = _freezing_under_a_flux(canopy_skin, own)
    np.testing.assert_allclose(x["gained"], x["given"], rtol=1e-9, atol=1e-4)
    np.testing.assert_allclose(x["robin"], x["skin"], rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(x["heat"], x["draws"], rtol=1e-6, atol=1e-6)
    freezes = np.asarray(x["heat"]) > 5.0
    crosses = freezes & (np.asarray(x["swe"]) > 0) & (np.asarray(x["dry_top"]) > TF) & (np.asarray(x["top"]) < TF - 1e-3)
    # with surfaces of their own the soil's warmth takes nothing from the flux into the snow
    assert freezes.sum() > 1000 and (crosses.sum() > 5 or own or not canopy_skin), (freezes.sum(), crosses.sum())


def test_what_the_water_loses_to_the_air_does_not_reach_the_soil():
    """Areas written out by hand, water at freezing beside colder soil, cold air: the column gains the
    snow's and the bare soil's own flux and what the water conducts into the soil; the rest of what
    freezes went to the air.  Also where snow leaves the water no room (it takes 1 % from the snow)."""
    grid, T, theta, hc, tc = _column_inputs()
    T, theta = jnp.tile(T[1], (3, 1)), jnp.full((3, theta.shape[1]), 0.3)
    swe = jnp.array([0.0, 8.0, 400.0])
    pack = seed_snow_state(swe, T[:, 0] - 2.0)
    f, cover = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo).at[2].set(1.0), jnp.array([0.3, 0.2, 0.01])
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    lam, ref, G, dt, water = 15.0, jnp.full(3, TF - 9.0), jnp.full(3, 20.0), 450.0, jnp.full(3, 2e-2)
    to_air = lam * (TF - ref) - G
    Ts, Tg, robin, left = solve_snow_soil_thermal(
        pack.T, C, coeff, rb, f, T, theta, grid, hc, tc, G, dt, linear=True, surface_conductance=jnp.full(3, lam),
        return_robin_flux=True, skin_ref=ref, own_light=jnp.zeros((3, pack.T.shape[1] + 1)), pond=(water, cover, 0.0, to_air))
    from legoesm.land.soil_thermal import compute_thermal_conductivity
    into_soil = cover * (TF - Tg[:, 0]) / _through_water(
        water, cover, compute_thermal_conductivity(theta, hc, tc)[:, 0], grid.z_node[0], tc.k_water)
    snow = jnp.minimum(f, 1.0 - cover)
    own = snow * (G - lam * (Ts[:, 0] - ref)) + (1.0 - snow - cover) * (G - lam * (Tg[:, 0] - ref))
    gained = jnp.sum(C * (Ts - pack.T), -1) + jnp.sum(compute_heat_capacity(theta, hc, tc) * grid.dz * (Tg - T), -1)
    np.testing.assert_allclose(gained, dt * (own + into_soil + tc.Q_geothermal), rtol=1e-9, atol=1e-6)
    np.testing.assert_allclose(RHO_W * constants.L_f * (water - left) / dt, into_soil + cover * to_air, rtol=1e-9)
    np.testing.assert_allclose(G - robin, own - cover * to_air, rtol=1e-9)              # what the air gave the cell
    assert (T[:, 0] < TF).all() and (Ts[:, 0] < TF).all() and (cover * to_air > 1.0).all()


@pytest.mark.parametrize("soil", [TF - 1.0, TF + 1.0])
def test_water_over_all_of_the_ground_leaves_the_snow_no_negative_surface(soil):
    """A last crumb of snow beside water over almost all of the ground, smooth switches: the rounded
    minimum of snow and free ground went below zero, and where that cancelled the crumb's heat
    capacity it cooled without end (-19000 K, Alaska in July)."""
    grid, _, theta, hc, tc = _column_inputs()
    swe, cover = (x.reshape(-1) for x in jnp.meshgrid(jnp.logspace(-5.0, 0.0, 41), 1.0 - jnp.logspace(-5.0, -1.0, 9)))
    n = swe.size
    f = jnp.tanh(swe / 15.0)
    T, theta = jnp.full((n, theta.shape[1]), soil), jnp.full((n, theta.shape[1]), 0.3)
    pack = seed_snow_state(swe, jnp.full(n, TF - 2.0))
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    lam, ref, G, water = jnp.full(n, 15.0), jnp.full(n, TF - 9.0), jnp.full(n, 20.0), jnp.full(n, 0.05)
    Ts, Tg, robin, left = solve_snow_soil_thermal(
        pack.T, C, coeff, rb, f, T, theta, grid, hc, tc, G, 1800.0, linear=True, surface_conductance=lam, n_substeps=4,
        return_robin_flux=True, skin_ref=ref, own_light=jnp.zeros((n, pack.T.shape[1] + 1)),
        pond=(water, cover, 0.1, lam * (TF - ref) - G))
    # between the air's side (ref + G / lam) and the warmest of water, soil and pack
    assert ((Ts > TF - 9.0) & (Ts < TF + 1.1)).all() and ((Tg > TF - 9.0) & (Tg < TF + 1.1)).all()
    gained = jnp.sum(C * (Ts - pack.T), -1) + jnp.sum(compute_heat_capacity(theta, hc, tc) * grid.dz * (Tg - T), -1)
    np.testing.assert_allclose(gained, 1800.0 * (G - robin + tc.Q_geothermal) + RHO_W * constants.L_f * (water - left), atol=1e-3)


def test_the_area_of_the_water_goes_with_the_water():
    """Water that is all frozen in the first of four sub-steps: the others are those of ground
    without water; where it lasts, those of ground with it."""
    grid, T, theta, hc, tc = _column_inputs()
    T, theta = jnp.tile(T[1], (3, 1)), jnp.full((3, theta.shape[1]), 0.3)
    swe = jnp.array([0.0, 8.0, 400.0])
    pack = seed_snow_state(swe, T[:, 0] - 2.0)
    f, cover = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo).at[2].set(1.0), jnp.array([0.3, 0.2, 0.01])
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    lam, ref, G = jnp.full(3, 15.0), jnp.full(3, TF - 9.0), jnp.full(3, 20.0)
    run = lambda Ts, Tg, n, pond: solve_snow_soil_thermal(                     # noqa: E731
        Ts, C, coeff, rb, f, Tg, theta, grid, hc, tc, G, 450.0 * n, linear=True, surface_conductance=lam, n_substeps=n,
        return_robin_flux=True, skin_ref=ref, own_light=jnp.zeros((3, pack.T.shape[1] + 1)), pond=pond)
    to_air = lam * (TF - ref) - G
    for water in (jnp.full(3, 1e-6), jnp.full(3, 2e-2)):
        Ts, Tg, robin, left = run(pack.T, T, 4, (water, cover, 0.0, to_air))
        gone = float(water[0]) < 1e-3
        assert (left == 0.0).all() if gone else (left > 0.0).all()
        s, g, mean, now = pack.T, T, 0.0, water
        for k in range(4):
            out = run(s, g, 1, (now, cover, 0.0, to_air) if k == 0 or not gone else None)
            s, g, mean, now = out[0], out[1], mean + out[2] / 4.0, out[3] if len(out) > 3 else now
        np.testing.assert_allclose(Ts, s, rtol=0, atol=1e-10)
        np.testing.assert_allclose(Tg, g, rtol=0, atol=1e-10)
        np.testing.assert_allclose(robin, mean, rtol=1e-9)


def test_ice_joins_the_base_of_the_pack_with_its_mass_heat_and_thickness():
    pack = seed_snow_state(jnp.array([0.0, 40.0]), jnp.full(2, TF - 6.0))
    got = snow_add_base_ice(pack, jnp.array([2.0, 2.0]))
    np.testing.assert_allclose(total_water(got) - total_water(pack), 2.0, rtol=1e-12)
    np.testing.assert_allclose(column_enthalpy(got), column_enthalpy(pack), rtol=1e-12, atol=1e-6)
    thick = lambda p: (p.swe_ice[1, -1] + p.swe_liq[1, -1]) / p.density[1, -1]
    np.testing.assert_allclose(thick(got) - thick(pack), 2.0 / constants.rho_ice, rtol=1e-10)
    np.testing.assert_allclose(got.density[0, -1], constants.rho_ice, rtol=1e-9)
    same = snow_add_base_ice(pack, jnp.zeros(2))
    for a, b in zip(same[:4], pack[:4]):
        np.testing.assert_allclose(a, b, rtol=1e-14)


def test_column_step_closes_energy_with_rain_sublimation_and_melt():
    """The land step's pack sequence (snowfall -> remap/compaction -> sublimation
    -> rain -> combined solve -> phase/percolation) closes pack+soil energy to
    roundoff, counting the REPORTED drainage enthalpy (incl. any liquid above
    T_freeze) and the sensible enthalpy of the sublimated ice."""
    grid, T, theta, hc, tc = _column_inputs(ft=True)
    dt = 1800.0
    pack0 = seed_snow_state(jnp.array([20.0, 10.0, 60.0, 0.5]), T[:, 0] - 3.0)
    snowfall = jnp.array([0.0, 0.5, 2.0, 0.0])
    T_air = jnp.array([280.0, 271.0, 250.0, 283.0])
    rain = jnp.array([3.0, 0.0, 0.0, 6.0])
    sub = jnp.array([0.2, -0.05, 0.1, 0.1])            # kg/m2 (negative = frost)
    G = jnp.array([1500.0, -40.0, -20.0, 300.0])      # col 0: f*G melts through the cold content
    p = snow_add_mass(pack0, snowfall, T_air, rho_fresh=new_snow_bulk_density(T_air, 4.0))
    p = snow_remap_compact(p, dt, 4.0)
    sub = jnp.minimum(sub, p.swe_ice[:, 0])
    H_sub = sub * constants.c_pi * (p.T[:, 0] - TF)
    p = p._replace(swe_ice=p.swe_ice.at[:, 0].add(-sub))
    f = snow_cover_fraction(total_water(p), MultiLayerLandConfig().land_albedo)
    p = snow_add_mass(p, 0.0, T_air, rain=f * rain, T_rain=T_air)
    C, coeff, rb = snow_thermal_props(p, SnowColumnConfig(), f, _CRIT)
    Ts, Tg = solve_snow_soil_thermal(p.T, C, coeff, rb, f, T, theta, grid, hc, tc, G, dt)
    p2, drain, drain_H = snow_phase_and_percolate(p._replace(T=Ts))
    dE = (column_enthalpy(p2) - column_enthalpy(pack0)) + jnp.sum(
        soil_layer_enthalpy(Tg, theta, grid.dz, hc, tc)
        - soil_layer_enthalpy(T, theta, grid.dz, hc, tc), -1)
    inputs = (snowfall * constants.c_pi * (jnp.minimum(T_air, TF) - TF)
              + f * rain * (constants.c_pw * (jnp.maximum(T_air, TF) - TF) + constants.L_f)
              - H_sub + dt * (G + tc.Q_geothermal) - drain_H)
    np.testing.assert_allclose(dE, inputs, rtol=1e-10, atol=1e-4)
    # water
    np.testing.assert_allclose(total_water(p2), total_water(pack0) + snowfall - sub
                               + f * rain - drain, atol=1e-10)
    assert float(drain[0]) > 0.0                      # the warm column drains
    ice_left = p2.swe_ice > 0.0
    assert bool(jnp.all(jnp.where(ice_left, p2.T <= TF + 1e-9, jnp.isfinite(p2.T))))


def test_rain_on_cold_pack_refreezes_and_warms():
    pack = seed_snow_state(jnp.array([40.0]), jnp.array([250.0]))
    # 0.5 kg of rain into an 8 kg top layer at 250 K: its fusion heat (1.7e5 J)
    # is well below the layer's cold content (3.9e5 J), so it all refreezes.
    p = snow_add_mass(pack, 0.0, jnp.array([276.0]), rain=jnp.array([0.5]),
                      T_rain=jnp.array([276.0]))
    assert float(p.swe_liq[0, 0]) == 0.0                # all refrozen
    assert float(p.T[0, 0]) > 250.0 + 5.0               # L_f warmed the top layer


# ---------------------------------------------------------------------------
# land step
# ---------------------------------------------------------------------------

def test_insulation_bulk_vs_layered():
    """SWE 75 (f = 75/85 = 0.88) over 270 K soil under 240 K air for 10 days: the
    layered pack's thermal resistance keeps the top soil well above the bulk
    pack's, which has no thermal body (its skin IS the soil top).  Measured
    2026-09-26: layered 248.9 K, bulk 240.3 K — the pack compacts toward 450
    kg/m3 (k ~ 0.58 W/m/K) so it is a weak insulator after 10 days, and 12% of
    the ground flux bypasses it.  Non-vacuity of the whole wiring."""
    f = _forcing(1, T_air=240.0, lw=170.0, sw=0.0, q=0.0002)
    top = {}
    for scheme in ("bulk", "layered"):
        cfg = _cfg(scheme)
        st, _ = _run(cfg, _state(cfg, 1, T_soil=270.0, swe=75.0), f, 240, 3600.0)
        top[scheme] = float(st.T_soil[0, 0])
    assert float(snow_cover_fraction(jnp.array(75.0), cfg.land_albedo)) == pytest.approx(
        0.9051, abs=1e-3)                     # tanh(75/50), the physical cover
    assert top["layered"] > top["bulk"] + 5.0, top


@pytest.mark.parametrize("clm5_soil", [False, True])
def test_water_closes_and_albedo_contract_holds_through_melt_and_refreeze(clm5_soil):
    """d(SWE + soil + pond) = (P - evap - runoff) dt over cold snowfall, rain on
    snow and melt; snow_depth is the total pack water after every step."""
    cfg = _clm5_soil(_cfg(), 2) if clm5_soil else _cfg()
    st = _state(cfg, 2, T_soil=271.0, swe=20.0)
    W0 = st.snow_depth + _soil_water(cfg, st)
    dt = 1800.0
    P = E = R = 0.0
    for forcing, nstep in ((_forcing(2, T_air=258.0, snow=3e-4), 24),
                           (_forcing(2, T_air=276.0, rain=4e-4, sw=300.0, lw=320.0), 24),
                           (_forcing(2, T_air=283.0, sw=600.0, lw=330.0, q=0.004), 48)):
        st, out = _run(cfg, st, forcing, nstep, dt)
        for s, resp, _ in out:
            np.testing.assert_allclose(s.snow_depth, total_water(_pack(s)), atol=1e-10)
            P = P + forcing.precip_total * dt
            E = E + resp.surface_mass_flux * dt
            R = R + resp.freshwater_flux * dt
    W1 = st.snow_depth + _soil_water(cfg, st)
    np.testing.assert_allclose(W1 - W0, P - E - R, atol=2e-3)
    assert float(st.snow_depth[0]) < 20.0             # the pack melted
    assert bool(jnp.all(jnp.isfinite(st.T_soil)))


@pytest.mark.parametrize("scheme, ft", [
    # The LAI-2 two-leaf column is the case #1808 recorded as non-converging; it
    # must converge (n_held == 0) with freeze/thaw off AND on.
    ("two_leaf", False),
    ("seb", False),
    ("two_leaf", True),
    ("two_leaf_implicit", False),
    ("two_leaf_implicit", True),
    ("seb", True),
    ("two_leaf_implicit", "clm5_soil"),
    ("seb", "clm5_soil"),
    ("two_leaf_implicit", "organic"),
    ("seb", "organic")])
def test_land_step_closes_pack_plus_soil_energy(scheme, ft):
    """Full land step, both surface schemes, through cold snowfall, rain on snow
    and a warm melt: pack enthalpy + soil energy change by exactly
    dt*(applied ground flux + geothermal) + the enthalpy carried by mass
    (snowfall, frost, rain in; sublimated ice, drainage out)."""
    two, implicit = scheme != "seb", scheme == "two_leaf_implicit"
    cfg = _cfg(scheme=TwoLeafCanopyConfig(implicit_ground_flux=implicit) if two else None)
    n = 2
    cfg = (_clm5_soil(cfg, n) if ft == "clm5_soil" else _organic_soil(cfg, n) if ft == "organic"
           else cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=ft)))
    lp = bare_canopy_params(n)._replace(LAI=jnp.asarray([0.3, 2.0])) if two else None
    s = _state(cfg, n, T_soil=270.0, swe=15.0)
    grid = make_soil_grid(cfg.soil_grid)
    tc, hc = cfg.thermal, cfg.hydraulics
    dt = 1800.0
    saw = {"drain": False, "rain": False}
    moved = False
    for forcing, nstep in ((_forcing(n, T_air=255.0, snow=2e-4, q=0.0015), 8),
                           (_forcing(n, T_air=276.0, rain=5e-4, lw=320.0), 8),
                           (_forcing(n, T_air=283.0, sw=600.0, lw=330.0, q=0.004), 16)):
        _, out = _run(cfg, s, forcing, nstep, dt, lp=lp)
        for s_new, resp, sfc in out:
            dE = column_enthalpy(_pack(s_new)) - column_enthalpy(_pack(s)) + _soil_dE(
                s, s_new, grid, hc, tc)
            src = dt * (sfc.snow_ground_heat_applied + tc.Q_geothermal) + sfc.snow_advected_heat
            np.testing.assert_allclose(dE, src, rtol=1e-9, atol=1e-3)
            if implicit:
                # the same with the canopy's own net radiation and residual
                np.testing.assert_allclose(
                    sfc.Rn_ext - resp.shflx - resp.lhflx - sfc.residual_ext,
                    sfc.snow_ground_heat_applied, rtol=0, atol=1e-8)
            if not two:
                # ... and that applied ground flux is what the atmosphere was
                # NOT handed: Rn - SH_atm - LE_atm (#2542; SimpleSEB's Robin
                # correction leaves as sensible heat).  W/m2, into the land.
                np.testing.assert_allclose(
                    sfc.sw_net + sfc.lw_net - resp.shflx - resp.lhflx,
                    sfc.snow_ground_heat_applied, rtol=0, atol=1e-8)
            assert int(sfc.n_held) == 0
            moved |= bool(jnp.any(jnp.abs(s_new.theta_soil - s.theta_soil) > 1e-4))
            saw["drain"] |= bool(jnp.any(s_new.snow_depth < s.snow_depth - 1e-3))
            saw["rain"] |= float(forcing.precip_total[0]) > float(forcing.precip_snow[0])
            s = s_new
    assert all(saw.values()), saw
    assert moved          # water moved through the (frozen) soil


def test_restart_from_a_soil_without_organic_matter():
    """A state made before the soil had its organic matter (``calibrated``) goes on with it: temperature and water
    stay, so the heat stored changes by the new heat capacity times the distance to freezing, exactly, once; from
    then on every step closes."""
    n, dt = 2, 1800.0
    old, new = (_organic_soil(_cfg(), n, d) for d in (0.0, 100.0))
    grid, hc = make_soil_grid(old.soil_grid), old.hydraulics
    s, _ = _run(old, _state(old, n, T_soil=272.0, swe=15.0), _forcing(n, T_air=262.0, q=0.0015), 6, dt)
    E = lambda st, cfg: soil_layer_enthalpy(st.T_soil, st.theta_soil, grid.dz, hc, cfg.thermal)   # noqa: E731
    solids = (1.0 - hc.theta_sat) * (new.thermal.C_soil - old.thermal.C_soil) * grid.dz
    jump = E(s, new) - E(s, old)
    np.testing.assert_allclose(jump, solids * (s.T_soil - TF), rtol=0, atol=1e-6)
    assert float(jnp.abs(jump.sum(-1)).min()) > 1e3                                 # J/m2: not nothing
    for _ in range(4):
        s1, ((_, _, sfc),) = _run(new, s, _forcing(n, T_air=276.0, rain=5e-4, lw=320.0), 1, dt)
        dE = column_enthalpy(_pack(s1)) - column_enthalpy(_pack(s)) + _soil_dE(s, s1, grid, hc, new.thermal)
        np.testing.assert_allclose(dE, dt * (sfc.snow_ground_heat_applied + new.thermal.Q_geothermal)
                                   + sfc.snow_advected_heat, rtol=1e-9, atol=1e-3)
        s = s1


def test_bare_frozen_ground_evaporates_its_ice_and_closes():
    """No snow, -8 C, dry wind and some sun: half a day of evaporation from CLM5's frozen soil takes
    ice from the top layer, water closes, and the soil pays vaporisation and the fusion of the ice."""
    n, dt = 2, 1800.0
    cfg = _clm5_soil(_cfg(scheme=TwoLeafCanopyConfig(implicit_ground_flux=True)), n)
    lp = bare_canopy_params(n)._replace(LAI=jnp.asarray([0.1, 0.3]))
    s, grid, tc, hc = _state(cfg, n, T_soil=265.0, swe=0.0), make_soil_grid(cfg.soil_grid), cfg.thermal, cfg.hydraulics
    top_ice = lambda x: (x.theta_soil - liquid_water_content(x.T_soil, x.theta_soil, tc)[0])[:, 0]     # noqa: E731
    before, lost = top_ice(s), 0.0
    _, out = _run(cfg, s, _forcing(n, T_air=265.0, sw=200.0, lw=230.0, q=5e-4), 24, dt, lp=lp)
    for new, resp, sfc in out:
        gone = _soil_water(cfg, s) - _soil_water(cfg, new) + s.snow_depth - new.snow_depth
        np.testing.assert_allclose(gone, dt * (resp.surface_mass_flux + resp.freshwater_flux), rtol=0, atol=1e-9)
        dE = column_enthalpy(_pack(new)) - column_enthalpy(_pack(s)) + _soil_dE(s, new, grid, hc, tc)
        np.testing.assert_allclose(
            dE, dt * (sfc.snow_ground_heat_applied + tc.Q_geothermal) + sfc.snow_advected_heat, rtol=1e-9, atol=1e-3)
        lost, s = lost + dt * resp.surface_mass_flux, new
        assert (s.T_soil[:, 0] < constants.T_freeze - 1.0).all()
    assert (lost > 0.03).all() and (before - top_ice(s) > 0.005).all(), (lost, before, top_ice(s))


def test_melt_is_dt_converged_and_overshoot_is_first_order():
    """A pack under strong sun through the full two-leaf step: the first day's
    melt (pack still present) changes < 5% when dt is halved; ice-bearing layers
    stay <= T_freeze; the pre-equilibration overshoot of the top layer (sensible
    solve, melt applied after, as CLM5's post-solve phase change) is a
    time-discretisation error: it shrinks with dt.  Measured 2026-09-27: melt
    129.9 vs 130.9 kg/m2, overshoot 31.9 K vs 19.9 K."""
    cfg = _cfg(scheme=TwoLeafCanopyConfig(implicit_ground_flux=False))
    lp = bare_canopy_params(1)._replace(LAI=jnp.asarray([0.3]))
    f = _forcing(1, T_air=279.0, sw=700.0, lw=320.0, q=0.004)
    melt, over = {}, {}
    for dt in (1800.0, 900.0):
        nstep = int(86400 / dt)
        st0 = _state(cfg, 1, T_soil=273.0, swe=150.0)
        st, out = _run(cfg, st0, f, nstep, dt, lp=lp)
        melt[dt] = float(st0.snow_depth[0] - st.snow_depth[0])
        over[dt] = max(float(sfc.snow_T_top_excess[0]) for _, _, sfc in out)
        assert float(st.snow_depth[0]) > 5.0                   # the pack survives the day
        for s, _, _ in out:
            ice = s.snow_ice_layers > 0.0
            assert bool(jnp.all(jnp.where(ice, s.snow_T_layers <= TF + 1e-9,
                                          jnp.isfinite(s.snow_T_layers))))
    assert melt[1800.0] > 50.0, melt
    assert abs(melt[1800.0] - melt[900.0]) < 0.05 * melt[900.0], melt
    assert 0.0 < over[900.0] < 0.75 * over[1800.0], over


# 5.654 K measured (2026-10-16, float64, CPU, 288 melt steps) + 0.1 K: the same
# 0.1 K slack the former bulk-relative bound allowed.  The worst step is the first
# step after the switch to snowfall; it was 5.409 K at 72 melt steps, and the
# longer melt leaves warmer bare soil at the switch (72 steps with the CLM5
# compaction: 5.362 K).  The slack only absorbs small numerical changes; a
# regression toward the bulk pack's old one-step melt-out (~8 K) still fails.
_LAYERED_MAX_SKIN_JUMP_K = 5.75


def test_melt_out_and_reaccumulation_stay_finite_and_continuous():
    """A thin pack melts down to a trace (< 0.01 kg/m2; the bulk pack to zero),
    then snow re-accumulates: no NaN, and the layered pack's skin temperature
    handed to the atmosphere never jumps more than ``_LAYERED_MAX_SKIN_JUMP_K``
    between consecutive steps WITHIN a forcing segment (the step across the
    forcing switch is not measured).  The bound is absolute because the bulk
    pack is no longer a fixed reference."""
    # 384 melt steps: under partial cover only f*G reaches a thin pack, and this
    # model's cover is tanh(SWE/snow_depth_crit) in melt as in accumulation, so a
    # thin pack decays exponentially (e-folding ~1.2 days here; measured 2026-12-27:
    # 0.96 kg/m2 left after 72 steps, 0.025 after 288, 0.005 after 384).  CLM5 instead melts with
    # the Swenson-Lawrence depletion curve (f ~ sqrt(SWE) near zero: finite-time
    # melt-out); this test pins the model's own behaviour, not CLM5 fidelity.
    seq = ((_forcing(1, T_air=282.0, sw=500.0, lw=330.0, q=0.004), 384),
           (_forcing(1, T_air=266.0, snow=3e-4, sw=0.0, lw=250.0), 48))
    jumps = {}
    for scheme in ("bulk", "layered"):     # bulk: finiteness + re-accumulation only
        cfg = _cfg(scheme)
        st = _state(cfg, 1, T_soil=273.5, swe=3.0)
        saw_bare = False
        worst = 0.0
        for forcing, nstep in seq:
            st, out = _run(cfg, st, forcing, nstep, 1800.0)
            T = np.array([float(r.T_sfc[0]) for _, r, _ in out])
            assert np.all(np.isfinite(T))
            worst = max(worst, float(np.max(np.abs(np.diff(T)))))
            for s, _, _ in out:
                saw_bare = saw_bare or float(s.snow_depth[0]) < 1e-2
                if scheme == "layered":
                    assert bool(jnp.all(jnp.isfinite(s.snow_T_layers)))
        jumps[scheme] = worst
        assert saw_bare and float(st.snow_depth[0]) > 3.0
    assert jumps["layered"] <= _LAYERED_MAX_SKIN_JUMP_K, jumps


def test_sublimation_clamped_to_top_layer_and_water_closes():
    """Dry windy air over a thin pack at a 6-hour step: the pack's share of the
    sublimation demand exceeds the top layer's ice, is clamped to it (never a
    negative pack), the unmet latent flux is not reported to the atmosphere as
    vapour, and water closes."""
    # snow_depth_crit 2 kg/m2: a thin pack at near-full cover, so the pack's
    # share of the demand can exceed the top layer (at the default 50 kg/m2 the
    # cover of a 2 kg/m2 pack is 0.04 and the clamp cannot bind).
    cfg = _cfg()
    cfg = cfg._replace(land_albedo=cfg.land_albedo._replace(snow_depth_crit=2.0))
    dt = 21600.0
    st = _state(cfg, 1, T_soil=272.0, swe=2.0)
    f = _forcing(1, T_air=271.0, sw=400.0, lw=300.0, q=1e-5, wind=12.0)
    W0 = st.snow_depth + _soil_water(cfg, st)
    st1, out = _run(cfg, st, f, 1, dt)
    _, resp, sfc = out[0]
    p = snow_remap_compact(snow_add_mass(_pack(st), 0.0, 271.0), dt, 12.0)
    assert int(sfc.n_held) == 0
    demand = float(sfc.LE_snow[0]) / constants.L_s * dt        # the pack's own share
    assert demand > float(p.swe_ice[0, 0]), (demand, float(p.swe_ice[0, 0]))  # clamp binds
    assert bool(jnp.all(st1.snow_ice_layers >= 0.0))
    assert float(resp.lhflx[0]) < float(sfc.lhflx[0])
    W1 = st1.snow_depth + _soil_water(cfg, st1)
    np.testing.assert_allclose(W1 - W0, -(resp.surface_mass_flux + resp.freshwater_flux)
                               * dt, atol=1e-6)


def test_moved_water_heat_conducts_and_closes():
    """Water drawn from below into a frozen top layer: the column's enthalpy rises by
    the top heat only (no water crossed its boundary), and the freed fusion heat has left
    the 3 mm layer instead of warming it."""
    _, _, _, hc, tc = _column_inputs(True)
    grid = make_soil_grid(_PROD_GRID)
    T = jnp.full((1, 10), TF - 6.0)
    th0 = jnp.full_like(T, 0.25)
    up = 0.02 * grid.dz[0]                                           # m of water
    th1 = th0.at[0, 0].add(0.02).at[0, 3].add(-up / grid.dz[3])
    E = lambda t, th: jnp.sum(soil_layer_enthalpy(t, th, grid.dz, hc, tc), -1)   # noqa: E731
    for heat_top in (0.0, 5.0e3):
        T1, sensible = add_moved_water_heat(T, th0, th1, jnp.zeros(1), jnp.zeros_like(T),
                                            jnp.full(1, heat_top), grid, hc, tc, 1800.0)
        np.testing.assert_allclose(sensible, 0.0, atol=1e-6)
        np.testing.assert_allclose(E(T1, th1) - E(T, th0), heat_top, atol=1e-3)
        if heat_top == 0.0:
            in_place = invert_soil_layer_enthalpy(
                soil_layer_enthalpy(T, th1, grid.dz, hc, tc) + 1800.0 * moisture_fusion_heat_source(
                    T, th0, th1, grid.dz, tc, 1800.0), T, th1, grid.dz, hc, tc)
            assert float(in_place[0, 0] - T[0, 0]) > 1.5                  # left in its layer
            assert 0.0 < float(T1[0, 0] - T[0, 0]) < 0.3 * float(in_place[0, 0] - T[0, 0])


@pytest.mark.parametrize("carrier", ["soil", "roots"])
@pytest.mark.parametrize("T_top, T_below", [(300.0, 290.0), (290.0, 300.0), (TF - 4.0, TF + 6.0)])
def test_water_moving_inside_the_column_makes_no_heat(T_top, T_below, carrier):
    """1 kg/m2 moves from the fourth layer into the top one and back, across a step of
    10 K: nothing crossed the boundary, so the column's enthalpy stays (it changed by
    42 kJ/m2 while water took the temperature of its new layer), and the top layer goes
    towards the temperature of the water that arrives."""
    _, _, _, hc, tc = _column_inputs(True)
    grid = make_soil_grid(_PROD_GRID)
    T = jnp.full((1, 10), T_below).at[0, 0].set(T_top)
    lo = jnp.full_like(T, 0.2)
    hi = lo.at[0, 0].add(1e-3 / grid.dz[0]).at[0, 3].add(-1e-3 / grid.dz[3])
    E = lambda t, th: float(jnp.sum(soil_layer_enthalpy(t, th, grid.dz, hc, tc)))   # noqa: E731
    for old, new in ((lo, hi), (hi, lo)):
        draw = RHO_W * grid.dz * (old - new) if carrier == "roots" else jnp.zeros_like(T)
        T1, sensible = add_moved_water_heat(T, old, new, jnp.zeros(1), draw,
                                            jnp.zeros(1), grid, hc, tc, 1800.0)
        assert float(sensible[0]) == pytest.approx(0.0, abs=1e-6)
        assert E(T1, new) - E(T, old) == pytest.approx(0.0, abs=1e-3)
        if new is hi and T_top > TF:
            assert (float(T1[0, 0]) - T_top) * (T_below - T_top) > 0.0


def test_roots_turn_from_drawing_to_giving_smoothly():
    """The top layer, 15 K above the third that gives 0.5 kg/m2, turns from giving to getting: the books
    close on the way and the derivative of the heat that leaves does not jump (by 4188 x 15 J/kg if the
    water took the temperature of its source at once)."""
    _, _, _, hc, tc = _column_inputs(True)
    grid = make_soil_grid(_PROD_GRID)
    T = jnp.full((1, 10), 285.0).at[0, 0].set(300.0)
    old = jnp.full_like(T, 0.2)

    def step(d):
        draw = jnp.zeros_like(T).at[0, 0].set(d).at[0, 2].set(0.5)
        new = old - draw / (RHO_W * grid.dz)
        return (new, *add_moved_water_heat(T, old, new, jnp.zeros(1), draw, jnp.zeros(1), grid, hc, tc, 1800.0))
    for d in (-0.2, -1e-4, -3e-5, 0.0, 3e-5, 0.2):
        new, T1, sensible = step(d)
        gained = float(jnp.sum(soil_layer_enthalpy(T1, new, grid.dz, hc, tc) - soil_layer_enthalpy(T, old, grid.dz, hc, tc)))
        assert gained == pytest.approx(-constants.L_f * (0.5 + d) + float(sensible[0]), abs=1e-3)   # latent-ok: reference energy
    slope = jax.grad(lambda d: step(d)[2][0])
    jump = 4188.0 * 15.0
    assert abs(float(slope(1e-9) - slope(-1e-9))) < 1e-3 * jump
    assert abs(float(slope(1e-3) - slope(-1e-3))) > 0.5 * jump                  # both sides are there


def test_water_crossing_the_boundary_brings_the_heat_of_its_layer():
    """2 kg/m2 of rain in, 0.5 to the roots of the third layer, 0.5 out at the base, 1
    stays in the top layer: enthalpy gained = L_f x 1 kg + the reported heat, which is
    c_w x (2 x_top - 0.5 x_third - 0.5 x_base) by hand.  The hand reckons with the
    temperatures at the end of the step, 0.01 K above those of the mixing (the freezing
    curve's tail in the 1 kg that stayed)."""
    _, _, _, hc, tc = _column_inputs(True)
    grid = make_soil_grid(_PROD_GRID)
    T = jnp.linspace(303.0, 285.0, 10)[None, :]
    old = jnp.full_like(T, 0.2)
    new = old.at[0, 0].add(1e-3 / grid.dz[0])
    draw = jnp.zeros_like(T).at[0, 2].set(0.5)
    T1, sensible = add_moved_water_heat(T, old, new, jnp.full(1, 2.0), draw, jnp.zeros(1),
                                        grid, hc, tc, 1800.0)
    x, c_w = np.asarray(T1[0]) - TF, tc.C_water_vol / constants.rho_water
    want = c_w * (2.0 * x[0] - 0.5 * x[2] - 0.5 * x[-1])
    np.testing.assert_allclose(float(sensible[0]), want, rtol=1e-3)
    E = lambda t, th: float(jnp.sum(soil_layer_enthalpy(t, th, grid.dz, hc, tc)))   # noqa: E731
    assert E(T1, new) - E(T, old) == pytest.approx(constants.L_f * 1.0 + float(sensible[0]), rel=1e-9)   # latent-ok: reference energy


@pytest.mark.parametrize("water_in", [50.0, 1.0, 1e-4, -1e-4, -1.0, -50.0])
def test_water_flowing_through_makes_no_new_extremes(water_in):
    """Water runs down (or up) through the whole column, whose water does not change:
    no layer gets warmer than the warmest or colder than the coldest was (it did with the
    mean temperature of two layers at their face, and with conduction in the same matrix),
    and the column gains what enters less what leaves."""
    _, _, _, hc, tc = _column_inputs(True)
    grid = make_soil_grid(_PROD_GRID)
    theta, E = jnp.full((1, 10), 0.2), lambda t: float(jnp.sum(soil_layer_enthalpy(t, theta, grid.dz, hc, tc)))
    for T in (jnp.full((1, 10), 290.0).at[0, 0].set(300.0), jnp.full((1, 10), 290.0).at[0, -1].set(300.0),
              jnp.linspace(300.0, 280.0, 10)[None, :]):
        T1, sensible = add_moved_water_heat(T, theta, theta, jnp.full(1, water_in), jnp.zeros_like(T),
                                            jnp.zeros(1), grid, hc, tc, 1800.0)
        assert float(T1.max()) < float(T.max()) + 1e-9 and float(T1.min()) > float(T.min()) - 1e-9
        c_w = tc.C_water_vol / constants.rho_water
        assert float(sensible[0]) == pytest.approx(c_w * water_in * float(T1[0, 0] - T1[0, -1]), rel=1e-6)
        assert E(T1) - E(T) == pytest.approx(float(sensible[0]), rel=1e-9, abs=1e-3)


def test_gradient_through_the_turn_of_the_flow():
    """d(second layer's temperature)/d(water through the surface) at no flow and on either
    side of it."""
    _, _, _, hc, tc = _column_inputs(True)
    grid, theta = make_soil_grid(_PROD_GRID), jnp.full((1, 10), 0.2)
    T = jnp.linspace(300.0, 280.0, 10)[None, :]
    second = lambda w: add_moved_water_heat(T, theta, theta, w * jnp.ones(1), jnp.zeros_like(T),   # noqa: E731
                                            jnp.zeros(1), grid, hc, tc, 1800.0)[0][0, 1]
    for w in (0.0, 2.0e-4, -2.0e-4, 1.0):
        g, h = float(jax.grad(second)(w)), 1.0e-6
        assert g == pytest.approx(float(second(w + h) - second(w - h)) / (2 * h), rel=1e-3) and abs(g) > 1e-6


def test_canopy_flux_needs_its_conductance_and_returns_what_was_not_taken():
    grid, T, theta, hc, tc = _column_inputs(True)
    pack = seed_snow_state(jnp.zeros(4), T[:, 0])
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), jnp.zeros(4), _CRIT)
    for kw in (dict(return_robin_flux=True), dict(surface_conductance=jnp.ones(4), linear=True)):
        with pytest.raises(ValueError, match="skin_ref needs"):
            solve_snow_soil_thermal(pack.T, C, coeff, rb, jnp.zeros(4), T, theta, grid, hc, tc,
                                    jnp.zeros(4), 1800.0, skin_ref=T[:, 0], **kw)


def test_held_column_reports_the_heat_of_its_unchanged_state():
    """A rejected step restores pack and soil, so the reported ledger must give zero."""
    cfg = _cfg()
    st = _state(cfg, 2, T_soil=268.0, swe=30.0)
    f = _forcing(2, T_air=265.0, snow=1e-4)
    f = f._replace(T_lowest=f.T_lowest.at[0].set(jnp.nan))
    new, _, _, sfc = step_multilayer_land_with_diagnostics(
        st, f, cfg, 1.0, 1800.0, lat=jnp.full(2, 0.9))
    assert np.asarray(sfc.held).tolist() == [True, False]
    np.testing.assert_array_equal(new.T_soil[0], st.T_soil[0])
    ledger = 1800.0 * (sfc.snow_ground_heat_applied + cfg.thermal.Q_geothermal) + sfc.snow_advected_heat
    assert float(ledger[0]) == 0.0 and np.isfinite(float(ledger[1])) and float(ledger[1]) != 0.0


@pytest.mark.parametrize("scheme, nstep", [("seb", 3), ("two_leaf", 1), ("two_leaf_implicit", 1)])
def test_grad_through_snow_active_step_matches_finite_difference(scheme, nstep):
    """d(pack-top T after n steps)/d(snow emissivity) is finite, nonzero and
    agrees with a central difference, through both surface schemes.  Jitted:
    the EAGER two-leaf gradient's compile exhausts the node's memory-map limit
    (vm.max_map_count 65530) on Levante, not RAM."""
    two = scheme != "seb"
    cfg0 = _cfg(scheme=TwoLeafCanopyConfig(
        implicit_ground_flux=scheme == "two_leaf_implicit") if two else None)
    lp = bare_canopy_params(1)._replace(LAI=jnp.asarray([0.5])) if two else None
    st0 = _state(cfg0, 1, T_soil=268.0, swe=30.0)
    f = _forcing(1, T_air=258.0, lw=200.0, sw=0.0)

    @jax.jit
    def loss(eps):
        cfg = cfg0._replace(snow_column=cfg0.snow_column._replace(emissivity_snow=eps))
        s = st0
        for _ in range(nstep):
            s, _, _, _ = step_multilayer_land_with_diagnostics(
                s, f, cfg, 1.0, 1800.0, lat=jnp.full(1, 0.9), land_params=lp)
        return jnp.sum(s.snow_T_layers[:, 0])

    g = float(jax.jit(jax.grad(loss))(0.97))
    h = 1e-4
    fd = float((loss(0.97 + h) - loss(0.97 - h)) / (2 * h))
    assert np.isfinite(g) and abs(g) > 1e-3, g
    assert g == pytest.approx(fd, rel=1e-3)


# ---------------------------------------------------------------------------
# two-leaf canopy with the semi-implicit ground flux
# ---------------------------------------------------------------------------

def _canopy_step(scheme, implicit, *, swe, T_soil, forcing, theta=None, **thermal):
    n = 1
    cfg = _cfg(scheme, TwoLeafCanopyConfig(implicit_ground_flux=implicit),
               soil_grid=SoilGridConfig(n_layers=10, dz_top=0.025, growth_factor=2.0,
                                        total_depth=3.0))
    cfg = cfg._replace(thermal=cfg.thermal._replace(**thermal))
    st = init_multilayer_land_state(n, cfg, T_init=T_soil, theta_init=theta)
    st = st._replace(snow_depth=jnp.full(n, float(swe)))
    st = seed_snow_layers(st, cfg) if scheme == "layered" else st
    lp = bare_canopy_params(n)._replace(LAI=jnp.full(n, 0.5))
    new, resp, _, sfc = jax.jit(lambda s: step_multilayer_land_with_diagnostics(
        s, forcing, cfg, 1.0, 1800.0, lat=jnp.full(n, 0.9), land_params=lp))(st)
    assert int(sfc.n_held) == 0 and bool(jnp.all(sfc.converged))
    return cfg, st, new, resp, sfc


def test_snow_free_layered_land_warms_as_the_bulk_one():
    """Hot, dry, poorly conducting soil under a sparse canopy (60 W/m2 of the latent
    demand unmet): without snow both snow schemes book the same fluxes, so the 3 mm top layer
    warms alike.  It did not while the layered one kept the unmet demand in that layer."""
    f = _forcing(1, T_air=300.0, sw=900.0, lw=400.0, q=0.008, wind=0.7)._replace(
        cos_zenith=jnp.full(1, 0.85))
    rise = {}
    for k in (("bulk", True), ("layered", True), ("layered", False)):
        _, st, new, resp, sfc = _canopy_step(*k, swe=0.0, T_soil=307.0, theta=0.08, forcing=f,
                                             k_solid=0.5, C_soil=1.0e6)
        assert float((sfc.lhflx - resp.lhflx)[0]) > 30.0
        rise[k] = float((new.T_soil - st.T_soil)[0, 0])
    assert abs(rise["layered", True] - rise["bulk", True]) < 0.03, rise
    assert rise["layered", False] > rise["layered", True] + 0.1, rise   # the flux is the implicit one


@pytest.mark.parametrize("T0, sw, T_air", [(272.95, 900.0, 278.0), (273.35, 0.0, 255.0)])
def test_top_layer_does_not_overshoot_across_freezing(T0, sw, T_air):
    """Snow-free moist soil near 0 C, midday sun or a cold night, soil freeze/thaw on:
    the 3 mm top layer crosses 0 C as the bulk solve does (to 288.3 and 264.0 K with
    60 s steps).  One whole step at its starting apparent heat capacity jumped by
    20-40 K; one with the phase change booked afterwards (CLM5's order) stayed
    12 and 9 K short."""
    f = _forcing(1, T_air=T_air, sw=sw, lw=220.0, q=0.002, wind=1.0)
    d = {}
    for scheme in ("bulk", "layered"):
        _, st, new, _, _ = _canopy_step(scheme, True, swe=0.0, T_soil=T0, theta=0.12, forcing=f,
                                        enable_freeze_thaw=True)
        d[scheme] = float((new.T_soil - st.T_soil)[0, 0])
    assert abs(d["layered"]) > 5.0 and abs(d["layered"] - d["bulk"]) < 3.0, d


def test_moist_cold_night_follows_the_short_step_solution():
    """Six half hours of a cold night over moist soil at 0.2 C, freeze/thaw on: water
    drawn into the frozen top layer frees fusion heat there.  Left in that layer it
    kept it 2 K too warm; conducted, the 1800 s steps end where 300 s steps do."""
    cfg = _cfg("layered", TwoLeafCanopyConfig(implicit_ground_flux=True))
    cfg = cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=True))
    st0 = seed_snow_layers(init_multilayer_land_state(1, cfg, T_init=273.35, theta_init=0.12), cfg)
    f = _forcing(1, T_air=255.0, sw=0.0, lw=220.0, q=0.002, wind=1.0)
    lp = bare_canopy_params(1)._replace(LAI=jnp.full(1, 0.5))
    end = {}
    for dt in (1800.0, 300.0):
        st, _ = _run(cfg, st0, f, int(6 * 1800 / dt), dt, lp=lp)
        end[dt] = float(st.T_soil[0, 0])
    assert end[300.0] < TF - 8.0 and abs(end[1800.0] - end[300.0]) < 0.5, end


def test_rain_on_hot_soil_does_not_chill_it_to_freezing_water():
    """Two hours of rain on soil at 317 K: it enters at the temperature of the top layer
    and carries its heat down.  Top layer -13.24 K with 60 s steps, -13.09 K here; -19.4 K
    while moved water was booked at 0 C, -12.6 K where water takes the temperature of its
    new layer, as in CLM5."""
    cfg = _cfg_ft(scheme=TwoLeafCanopyConfig(implicit_ground_flux=True))
    st0 = seed_snow_layers(init_multilayer_land_state(1, cfg, T_init=317.0, theta_init=0.12), cfg)
    f = _forcing(1, T_air=303.0, rain=2e-3, sw=0.0, lw=400.0, q=0.015)
    st, _ = _run(cfg, st0, f, 4, 1800.0, lp=bare_canopy_params(1)._replace(LAI=jnp.full(1, 0.5)))
    assert float((st.theta_soil - st0.theta_soil)[0, 0]) > 0.05                  # it soaked in
    assert float((st.T_soil - st0.T_soil)[0, 0]) == pytest.approx(-13.24, abs=0.3)


def test_gradient_through_the_sub_stepped_canopy_flux_matches_fd():
    """Production's combination: canopy flux implicit, freeze/thaw on, thin melting pack,
    water moving; d(top soil and pack temperature)/d(snow emissivity)."""
    cfg0 = _cfg_ft(scheme=TwoLeafCanopyConfig(implicit_ground_flux=True))
    st = _state(cfg0, 1, T_soil=TF - 0.3, swe=8.0)
    f = _forcing(1, T_air=278.0, rain=3e-4, sw=300.0, lw=300.0, q=0.004)
    lp = bare_canopy_params(1)._replace(LAI=jnp.asarray([0.5]))

    @jax.jit
    def loss(eps):
        cfg = cfg0._replace(snow_column=cfg0.snow_column._replace(emissivity_snow=eps))
        new, _, _, _ = step_multilayer_land_with_diagnostics(
            st, f, cfg, 1.0, 1800.0, lat=jnp.full(1, 0.9), land_params=lp)
        return jnp.sum(new.T_soil[:, :3]) + jnp.sum(new.snow_T_layers[:, 0])

    g, h = float(jax.jit(jax.grad(loss))(0.97)), 1e-4
    fd = float((loss(0.97 + h) - loss(0.97 - h)) / (2 * h))
    assert np.isfinite(g) and abs(g) > 1e-3, g
    assert g == pytest.approx(fd, rel=1e-3)


@pytest.mark.parametrize("ft", [False, True])
def test_sub_stepped_canopy_flux_is_the_mean_of_its_sub_steps(ft):
    """No pack, partial and full cover, the snow top crossing 0 C: energy closes with
    the returned flux, which is the mean over sub-steps, each the root of
    G = G0 - lambda (cover-blended capped skin - reference)."""
    grid, T, theta, hc, tc = _column_inputs(ft)
    swe = jnp.array([0.0, 3.0, 40.0, 400.0])
    pack = seed_snow_state(swe, jnp.full(4, TF - 0.5))
    f = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo).at[3].set(1.0)
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    G0, lam, ref = jnp.full(4, 400.0), jnp.array([20.0, 12.0, 25.0, 15.0]), jnp.full(4, 272.0)
    call = lambda Ts, Tg, dt, **kw: solve_snow_soil_thermal(              # noqa: E731
        Ts, C, coeff, rb, f, Tg, theta, grid, hc, tc, G0, dt, surface_conductance=lam,
        skin_ref=ref, return_robin_flux=True, **kw)
    Ts, Tg, robin = call(pack.T, T, 1800.0, n_substeps=6)
    E = (lambda t: soil_layer_enthalpy(t, theta, grid.dz, hc, tc)) if ft else (
        lambda t: compute_heat_capacity(theta, hc, tc) * grid.dz * t)
    dE = jnp.sum(C * (Ts - pack.T), -1) + jnp.sum(E(Tg) - E(T), -1)
    np.testing.assert_allclose(dE, 1800.0 * (G0 - robin + tc.Q_geothermal), rtol=1e-9, atol=1e-3)
    s, g, mean, w = pack.T, T, 0.0, tc.snow_skin_cap_width_K
    for _ in range(6):
        s_lin, g_lin, r = call(s, g, 300.0, linear=True)
        skin = f * snow_skin_cap(s_lin[:, 0], w) + (1.0 - f) * g_lin[:, 0]
        np.testing.assert_allclose(r, lam * (skin - ref), rtol=1e-9, atol=1e-8)
        s, g, r2 = call(s, g, 300.0)
        np.testing.assert_allclose(r2, r, rtol=1e-12)
        mean = mean + r / 6.0
    np.testing.assert_allclose(robin, mean, rtol=1e-12)
    assert float(Ts[3, 0]) > TF + 0.5 and float(jnp.max(jnp.abs(robin))) > 5.0


@pytest.mark.parametrize("T_pack, G", [(TF - 12.0, 40.0), (TF - 0.5, 400.0)])
def test_snow_and_bare_soil_with_surfaces_of_their_own(T_pack, G):
    """``own_light``: against the tile equations solved here with dense matrices (each part's flux
    linear in its own temperature, the snow's capped at freezing), cold and melting: same
    temperatures, and the column receives what is returned.  No snow, or no bare soil: as with
    shared heat.  Light that the snow leaves to the soil cools the one and warms the other; the
    surfaces' own temperatures draw the two together."""
    grid, T, theta, hc, tc = _column_inputs(False)
    tc = tc._replace(snow_skin_cap_width_K=0.0)
    swe = jnp.array([0.0, 3.0, 40.0, 400.0])
    pack = seed_snow_state(swe, jnp.full(4, T_pack))
    f = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo).at[3].set(1.0)
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)
    lam, ref = jnp.array([20.0, 12.0, 25.0, 15.0]), jnp.full(4, 268.0)
    light = _light_moved(f, pack.T.shape[1], -150.0, 12.0)
    run = lambda **kw: solve_snow_soil_thermal(                           # noqa: E731
        pack.T, C, coeff, rb, f, T, theta, grid, hc, tc, jnp.full(4, G), 1800.0,
        surface_conductance=lam, skin_ref=ref, return_robin_flux=True, **kw)
    Ts, Tg, robin = run(own_light=light)
    Cg = compute_heat_capacity(theta, hc, tc) * grid.dz
    taken = jnp.sum(C * (Ts - pack.T), -1) + jnp.sum(Cg * (Tg - T), -1)
    np.testing.assert_allclose(taken, 1800.0 * (G - robin + tc.Q_geothermal), rtol=1e-9, atol=1e-3)
    ns = Ts.shape[1]
    d_soil, c_soil, r_soil, k_soil = _soil_heat_system(T, theta, grid, hc, tc, 1800.0)
    for i in range(1, 4):
        link = np.concatenate([coeff[i], [f[i] / (rb[i] + grid.z_node[0] / k_soil[i, 0])], c_soil[i]])
        A = np.diag(np.concatenate([C[i] / 1800.0, d_soil[i]]))
        A[np.arange(ns), np.arange(ns)] += np.concatenate([[0.0], link[:ns - 1]]) + link[:ns]
        A[ns, ns] += link[ns - 1]
        A += np.diag(-link, 1) + np.diag(-link, -1)
        b = np.concatenate([C[i] * pack.T[i] / 1800.0, r_soil[i]])
        b[-1] += tc.Q_geothermal
        A[ns, ns] += (1 - f[i]) * lam[i]
        b[ns] += (1 - f[i]) * (G + lam[i] * ref[i])
        b[:ns + 1] += light[i]
        free, melt = A.copy(), b.copy()
        free[0, 0] += f[i] * lam[i]
        b[0] += f[i] * (G + lam[i] * ref[i])
        x = np.linalg.solve(free, b)
        if x[0] > TF:                                     # the surface stays at freezing
            melt[0] += f[i] * (G - lam[i] * (TF - ref[i]))
            x = np.linalg.solve(A, melt)
        np.testing.assert_allclose(np.concatenate([Ts[i], Tg[i]]), x, rtol=1e-11)
    assert (float(Ts[2, 0]) > TF) == (G > 100.0)
    Ts0, Tg0, robin0 = run()
    for i in (0, 3):
        np.testing.assert_allclose(Tg[i], Tg0[i], rtol=1e-12)
        np.testing.assert_allclose(robin[i], robin0[i], rtol=1e-9, atol=1e-9)
    Ts1, Tg1, _ = run(own_light=0.0 * light)
    assert (Ts[1:3, 0] < Ts1[1:3, 0]).all() and (Tg[1:3, 0] > Tg1[1:3, 0]).all()
    apart = lambda s, g: abs(jnp.minimum(s[1:3, 0], TF) - g[1:3, 0])      # noqa: E731
    assert (apart(Ts1, Tg1) < apart(Ts0, Tg0)).all()


def test_light_below_the_top_layer_melts_there():
    """Closed cover, a cold night's flux at the surface and strong light in the second layer and the
    soil: that layer melts beneath a dry top below freezing, the soil warms, water and heat close."""
    grid, T, theta, hc, tc = _column_inputs(False)
    T, theta = T[1:2], theta[1:2]
    pack = seed_snow_state(jnp.full(1, 60.0), jnp.full(1, TF - 0.5))
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), jnp.ones(1), _CRIT)
    ns = pack.T.shape[1]
    light = jnp.zeros((1, ns + 1)).at[0, jnp.array([0, 1, ns])].set(jnp.array([-330.0, 300.0, 30.0]))
    run = lambda x: solve_snow_soil_thermal(                              # noqa: E731
        pack.T, C, coeff, rb, jnp.ones(1), T, theta, grid, hc, tc, jnp.full(1, 270.0), 1800.0, linear=True,
        surface_conductance=jnp.full(1, 15.0), skin_ref=jnp.full(1, TF - 5.0), return_robin_flux=True, own_light=x)
    (Ts, Tg, robin), (Ts0, Tg0, _) = run(light), run(0.0 * light)
    after, drained, heat = snow_phase_and_percolate(pack._replace(T=Ts))
    assert float(after.T[0, 0]) < TF - 0.05 and float(after.swe_liq[0, 0]) == 0.0
    assert float(Ts[0, 1]) > TF and float(jnp.sum(after.swe_liq) + drained[0]) > 0.2
    assert float(Ts[0, 0]) < float(Ts0[0, 0]) and float(Tg[0, 0]) > float(Tg0[0, 0])
    np.testing.assert_allclose(total_water(after) + drained, total_water(pack), rtol=1e-12)
    Cg = compute_heat_capacity(theta, hc, tc) * grid.dz
    gained = column_enthalpy(after) + heat - column_enthalpy(pack) + jnp.sum(Cg * (Tg - T), -1)
    np.testing.assert_allclose(gained, 1800.0 * (270.0 - robin + tc.Q_geothermal), rtol=1e-9, atol=1e-3)


def test_own_surfaces_have_the_slopes_of_their_values():
    grid, T, theta, hc, tc = _column_inputs(True)
    swe = jnp.array([0.0, 3.0, 40.0, 400.0])
    pack = seed_snow_state(swe, jnp.full(4, TF - 1.0))
    f = snow_cover_fraction(swe, MultiLayerLandConfig().land_albedo)
    C, coeff, rb = snow_thermal_props(pack, SnowColumnConfig(), f, _CRIT)

    def out(G, more, lam):
        Ts, Tg, robin = solve_snow_soil_thermal(
            pack.T, C, coeff, rb, f, T, theta, grid, hc, tc, G * jnp.ones(4), 1800.0,
            surface_conductance=lam * jnp.ones(4), skin_ref=jnp.full(4, 270.0),
            return_robin_flux=True, own_light=_light_moved(f, pack.T.shape[1], more, -0.1 * more), n_substeps=2)
        return Ts[:, 0], Tg[:, 0], robin
    check_grads(out, (150.0, -80.0, 15.0), order=1, modes=("rev",), rtol=1e-5, eps=1e-4)


@pytest.mark.parametrize("weather", [
    dict(T_air=250.0, snow=3e-4, q=0.0002), dict(T_air=283.0, rain=6e-4, lw=330.0, q=0.006),
    dict(T_air=258.0, q=0.0001)], ids=["snowfall", "rain_on_snow", "sublimation"])
@pytest.mark.parametrize("implicit", [True, False])
def test_the_air_pays_the_heat_its_water_brings_to_the_snow(weather, implicit):
    """Air plus land, counted from liquid water at 0 degC: the land gains what the radiation,
    the sensible and the latent heat bring, and the ice that falls or leaves, at -L_f.  Snow
    colder than 0 degC, warm rain and the cold of sublimated ice are in the sensible heat."""
    cfg, st, new, r, o = _canopy_step("layered", implicit, swe=40.0, T_soil=262.0,
                                      forcing=_forcing(1, **weather))
    grid = make_soil_grid(cfg.soil_grid)
    dE = (column_enthalpy(_pack(new)) - column_enthalpy(_pack(st))
          - constants.L_f * (new.snow_depth - st.snow_depth)
          + _soil_dE(st, new, grid, cfg.hydraulics, cfg.thermal))
    from_air = o.Rn_ext - o.residual_ext - r.shflx - r.lhflx
    ice = weather.get("snow", 0.0) - r.frozen_mass_flux
    np.testing.assert_allclose(dE / 1800.0, from_air + cfg.thermal.Q_geothermal - constants.L_f * ice,
                               rtol=0, atol=1e-8)


def _vapour_cold(st, resp):
    """Heat [W/m2] a pack at one temperature gains as its ice sublimates and takes its cold along."""
    return -resp.frozen_mass_flux * constants.c_pi * (st.snow_T_layers[:, 0] - TF)


def _consistent_flux(cfg, st, sfc, T_top):
    """G at the skin the step ended with: snow top ``T_top``, linear about T_ref."""
    f = snow_cover_fraction(st.snow_depth, cfg.land_albedo)
    lam, ref = sfc.surface_conductance, sfc.surface_conductance_T_ref
    return f, lam, ref, lambda G0, T_g: G0 - lam * (f * T_top + (1.0 - f) * T_g - ref)


def test_cold_pack_takes_the_flux_of_its_own_final_skin():
    f = _forcing(1, T_air=258.0, lw=200.0, sw=0.0)
    out = {}
    for implicit in (True, False):
        cfg, st, new, resp, sfc = _canopy_step("layered", implicit, swe=30.0, T_soil=268.0, forcing=f)
        out[implicit] = float(sfc.snow_ground_heat_applied[0])
        if implicit:
            assert float(new.snow_T_layers[0, 0]) < TF - 1.0       # nothing melted
            _, lam, _, flux = _consistent_flux(cfg, st, sfc, new.snow_T_layers[:, 0])
            assert float(lam[0]) > 1.0
            np.testing.assert_allclose(sfc.snow_ground_heat_applied - _vapour_cold(st, resp), flux(
                sfc.Rn_ext - sfc.residual_ext - sfc.shflx - resp.lhflx, new.T_soil[:, 0]), atol=1e-6)
    assert abs(out[True] - out[False]) > 1e-3


# Ground flux [W/m2] at the default cap width minus at the hard cap, uncapped snow top
# this many cap widths from freezing (linear pack: 1 K per 100 W/m2, 20 W/m2/K, cover 0.8).
_CAP_GAP_W_M2 = {-2.0: 0.0, -0.75: -0.06199649216216585, -0.5: -0.1664880312457342, -0.25: -0.19842921917987155, 0.5: 0.0}


@pytest.mark.parametrize("widths", sorted(_CAP_GAP_W_M2))
def test_smooth_cap_gap_of_the_ground_flux(widths):
    """KNOWN DIFFERENCE of the smooth skin cap (width 0 is the hard one)."""
    w = _cfg().thermal.snow_skin_cap_width_K
    tops = lambda G: (TF - 1.0 + 0.01 * G, 270.0 + 0.0 * G)      # noqa: E731
    G_free = 100.0 * (1.0 + widths * w)                           # snow top at TF + widths*w
    G0 = jnp.asarray([G_free + 20.0 * 0.8 * (TF - 1.0 + 0.01 * G_free - 270.0)])
    lam, ref, cover = jnp.asarray([20.0]), jnp.asarray([270.0]), jnp.asarray([0.8])
    smooth, res = robin_ground_flux(G0, lam, ref, tops, cover, w)
    hard, _ = robin_ground_flux(G0, lam, ref, tops, cover, 0.0)
    assert abs(float(res[0])) < 1e-9
    assert float((smooth - hard)[0]) == pytest.approx(_CAP_GAP_W_M2[widths], rel=1e-6, abs=1e-12)


def test_melting_pack_keeps_the_flux_of_a_surface_at_freezing():
    """Heat that would lift the pack above 0 C is melt: the flux is the one of a
    skin AT freezing (hard cap), not of the warmer uncapped solve."""
    f = _forcing(1, T_air=283.0, sw=600.0, lw=330.0, q=0.004)
    cfg, st, new, resp, sfc = _canopy_step("layered", True, swe=200.0, T_soil=272.0, forcing=f,
                                          snow_skin_cap_width_K=0.0)
    assert float(sfc.snow_T_top_excess[0]) > 1.0 and float(new.snow_liq_layers.sum()) > 1.0
    cover, lam, _, flux = _consistent_flux(cfg, st, sfc, TF)
    G0 = sfc.Rn_ext - sfc.residual_ext - sfc.shflx - resp.lhflx
    np.testing.assert_allclose(sfc.snow_ground_heat_applied - _vapour_cold(st, resp),
                               flux(G0, new.T_soil[:, 0]), atol=1e-6)
    lost = lam * cover * sfc.snow_T_top_excess
    assert float(lost[0]) > 10.0, lost                 # what an uncapped term would withhold
    smooth = _canopy_step("layered", True, swe=200.0, T_soil=272.0, forcing=f)[-1]
    np.testing.assert_allclose(            # 10 K past the switch both caps agree
        smooth.snow_ground_heat_applied, sfc.snow_ground_heat_applied, rtol=0, atol=1e-9)


def test_jit_matches_eager():
    cfg = _cfg()
    st = _state(cfg, 2, T_soil=271.0, swe=25.0)
    f = _forcing(2, T_air=262.0, snow=1e-4, rain=5e-5)
    a = step_multilayer_land_with_diagnostics(st, f, cfg, 1.0, 1800.0, lat=jnp.full(2, 0.9))
    b = jax.jit(lambda s: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.full(2, 0.9)))(st)
    for x, y in zip(jax.tree.leaves(a[0]), jax.tree.leaves(b[0])):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-10)


# ---------------------------------------------------------------------------
# dispatch, state, restart
# ---------------------------------------------------------------------------

def test_unknown_or_unsupported_snow_scheme_raises():
    f = _forcing(1, T_air=260.0)
    cfg = _cfg("lyered")
    st = init_multilayer_land_state(1, _cfg("bulk"), T_init=270.0)
    with pytest.raises(ValueError, match="snow_scheme"):
        step_multilayer_land_with_diagnostics(st, f, cfg, 1.0, 1800.0)
    with pytest.raises(ValueError, match="snow-layer state"):
        step_multilayer_land_with_diagnostics(st, f, _cfg(), 1.0, 1800.0)
    banded = _cfg(elev_bands=ElevationSnowBandConfig(band_dz=jnp.zeros((1, 3))))
    with pytest.raises(ValueError, match="elev_bands"):
        step_multilayer_land_with_diagnostics(
            init_multilayer_land_state(1, banded, T_init=270.0), f, banded, 1.0, 1800.0)


def test_init_allocates_layers_only_for_layered():
    assert init_multilayer_land_state(3, _cfg("bulk")).snow_T_layers is None
    st = init_multilayer_land_state(3, _cfg(), T_init=280.0)
    assert st.snow_T_layers.shape == (3, 5)
    np.testing.assert_allclose(st.snow_T_layers, TF)            # min(T_soil, Tf)
    st = seed_snow_layers(st._replace(snow_depth=jnp.array([0.0, 5.0, 50.0])), _cfg())
    np.testing.assert_allclose(total_water(_pack(st)), [0.0, 5.0, 50.0])


@pytest.mark.parametrize("albedo", ["age", "snicar"])
def test_bulk_checkpoint_into_layered_run_seeds_the_pack(albedo):
    """A bulk-snow checkpoint restarting a layered run builds the pack from the
    checkpoint's snow water (user 2026-10-06); without the run's land config to
    seed from, it is still refused."""
    from legoesm.driver.model_driver import ModelDriver
    cfg = _cfg(snow_column=SnowColumnConfig(albedo=albedo))
    bulk = init_multilayer_land_state(2, _cfg("bulk"), T_init=268.0)
    bulk = bulk._replace(snow_depth=jnp.array([12.0, 0.0]))
    layered = init_multilayer_land_state(2, cfg)
    aux = {f"land_ml_{k}": np.asarray(v) for k, v in bulk._asdict().items()
           if v is not None and k != "canopy_x"}
    dst = SimpleNamespace(_check_land_soil_dz=lambda dz: None, _carry_aux=dict(aux),
                          config=SimpleNamespace(land_ice_sheet_firn_density_kg_m3=None),
                          _land_ml_state=layered,
                          physics=SimpleNamespace(land_ml_cfg=cfg))
    ModelDriver._restore_land_ml_from_carry_aux(dst)
    st = dst._land_ml_state
    want = seed_snow_layers(bulk, cfg)
    np.testing.assert_array_equal(st.snow_ice_layers, want.snow_ice_layers)
    np.testing.assert_array_equal(st.snow_T_layers, want.snow_T_layers)
    np.testing.assert_allclose(jnp.sum(st.snow_ice_layers, -1), [12.0, 0.0])
    np.testing.assert_array_equal(st.T_soil, bulk.T_soil)
    no_cfg = SimpleNamespace(_check_land_soil_dz=lambda dz: None, _carry_aux=dict(aux),
                             config=SimpleNamespace(land_ice_sheet_firn_density_kg_m3=None),
                             _land_ml_state=layered)
    with pytest.raises(ValueError, match="land_snow_scheme: bulk"):
        ModelDriver._restore_land_ml_from_carry_aux(no_cfg)


def test_layered_checkpoint_without_grains_starts_with_clean_small_ones():
    """The snow brightness by grains switched on at a restart: the pack is the checkpoint's."""
    from legoesm.driver.model_driver import ModelDriver
    cfg = _cfg(snow_column=SnowColumnConfig(albedo="snicar"))
    old = _state(_cfg(), 2, T_soil=268.0, swe=12.0)
    saved = {f"land_ml_{k}": np.asarray(v) for k, v in old._asdict().items() if v is not None and k != "canopy_x"}
    run = SimpleNamespace(_check_land_soil_dz=lambda dz: None,
                          config=SimpleNamespace(land_ice_sheet_firn_density_kg_m3=None),
                          _carry_aux=dict(saved),
                          _land_ml_state=init_multilayer_land_state(2, cfg),
                          physics=SimpleNamespace(land_ml_cfg=cfg))
    ModelDriver._restore_land_ml_from_carry_aux(run)
    np.testing.assert_array_equal(run._land_ml_state.snow_ice_layers, old.snow_ice_layers)
    np.testing.assert_allclose(run._land_ml_state.snow_radius_layers, 54.526)
    assert float(jnp.sum(run._land_ml_state.snow_soot_layers + run._land_ml_state.snow_dust_layers)) == 0.0
    run._carry_aux = {**saved, "land_ml_snow_radius_layers": np.full((2, 5), 300.0)}      # some of the three only
    with pytest.raises(ValueError, match="missing=.'snow_dust_layers', 'snow_soot_layers'"):
        ModelDriver._restore_land_ml_from_carry_aux(run)


def test_land_restart_round_trips_snow_layers(tmp_path):
    from legoesm.land.restart import (
        load_land_restart, merge_land_restart_into_template, save_land_restart)
    cfg = _cfg(snow_column=SnowColumnConfig(albedo="snicar"))
    st = seed_snow_layers(init_multilayer_land_state(2, cfg, T_init=265.0)._replace(
        snow_depth=jnp.array([4.0, 30.0])), cfg)
    st = st._replace(snow_radius_layers=st.snow_radius_layers + 40.0, snow_soot_layers=st.snow_ice_layers * 1e-7,
                     snow_dust_layers=st.snow_ice_layers * 1e-6)
    path = save_land_restart(tmp_path / "r.npz", st, land_mode="multilayer",
                             t_end_s=0.0, n_steps_completed=0)
    loaded, _ = load_land_restart(path, expected_land_mode="multilayer", expected_ncol=2)
    merged = merge_land_restart_into_template(
        loaded, init_multilayer_land_state(2, cfg, T_init=280.0))
    for k in ("snow_ice_layers", "snow_liq_layers", "snow_T_layers", "snow_rho_layers",
              "snow_radius_layers", "snow_soot_layers", "snow_dust_layers"):
        np.testing.assert_allclose(getattr(merged, k), getattr(st, k))


def test_a_land_restart_changes_the_snow_scheme_one_way_only():
    """A state without layers starts them from its own snow, as cold as its own soil and at most at
    freezing, not from the template's.  The other way the layers' heat and liquid water would be
    lost: refused."""
    from legoesm.land.restart import merge_land_restart_into_template
    cfg = _cfg()
    bulk = init_multilayer_land_state(3, _cfg("bulk"), T_init=265.0)
    bulk = bulk._replace(snow_depth=jnp.array([4.0, 30.0, 7.0]),
                         T_soil=bulk.T_soil.at[2].set(276.0))
    template = init_multilayer_land_state(3, cfg, T_init=280.0)
    merged = merge_land_restart_into_template(bulk, template, cfg)
    np.testing.assert_allclose(jnp.sum(merged.snow_ice_layers + merged.snow_liq_layers, -1),
                               [4.0, 30.0, 7.0], rtol=1e-14)
    np.testing.assert_array_equal(merged.snow_T_layers[:, 0], [265.0, 265.0, constants.T_freeze])
    np.testing.assert_array_equal(merged.snow_depth, bulk.snow_depth)
    with pytest.raises(ValueError, match="layers of snow"):
        merge_land_restart_into_template(merged, bulk)


@pytest.mark.parametrize("drop", ["snow_ice_layers", "snow_rho_layers"])
def test_partial_snow_layer_restart_is_refused(tmp_path, drop):
    """A restart (file or in-memory state) carrying only some of the four pack
    fields is refused: the template would fill the rest with its cold-start pack
    and the next step would rebuild SWE from that mix, losing the loaded water."""
    from legoesm.land.restart import (
        load_land_restart, merge_land_restart_into_template, save_land_restart)
    cfg = _cfg()
    st = seed_snow_layers(init_multilayer_land_state(2, cfg, T_init=265.0)._replace(
        snow_depth=jnp.array([4.0, 30.0])), cfg)
    path = save_land_restart(tmp_path / "r.npz", st, land_mode="multilayer",
                             t_end_s=0.0, n_steps_completed=0)
    d = dict(np.load(path))
    d.pop(drop)
    np.savez(tmp_path / "part.npz", **d)
    with pytest.raises(ValueError, match="partial layered snowpack"):
        load_land_restart(tmp_path / "part.npz", expected_land_mode="multilayer",
                          expected_ncol=2)
    with pytest.raises(ValueError, match="partial layered snowpack"):
        merge_land_restart_into_template(
            st._replace(**{drop: None}), init_multilayer_land_state(2, cfg, T_init=280.0))


def test_rain_on_snow_enters_the_pack_in_the_land_step():
    """Rain on a cold pack: the snow-covered fraction of it is held by the pack
    (refrozen), only the rest reaches the soil."""
    cfg = _cfg()
    st = _state(cfg, 1, T_soil=268.0, swe=40.0)
    st = st._replace(snow_T_layers=jnp.full_like(st.snow_T_layers, 255.0))
    rain = 1e-3
    st1, out = _run(cfg, st, _forcing(1, T_air=275.0, rain=rain, lw=300.0), 1, 1800.0)
    f = float(snow_cover_fraction(jnp.asarray(40.0), cfg.land_albedo))
    gained = float(st1.snow_depth[0] - st.snow_depth[0])
    sub = float(out[0][1].surface_mass_flux[0]) * 1800.0     # upper bound on vapour loss
    assert gained == pytest.approx(f * rain * 1800.0, abs=abs(sub) + 1e-6)


def test_trace_pack_does_not_block_ground_evaporation():
    """Two-leaf over a trace pack (SWE 0.01, f = 0.001): only f of the ground
    latent is the pack's, so the reported latent flux matches the snow-free
    column's.  A binary split sent ALL ground latent to the pack, whose
    top-layer clamp returned it to the ground heat flux."""
    cfg = _cfg(scheme=TwoLeafCanopyConfig(implicit_ground_flux=False))
    lp = bare_canopy_params(1)._replace(LAI=jnp.asarray([0.3]))
    f = _forcing(1, T_air=285.0, sw=500.0, lw=330.0, q=0.004)
    lh = {}
    for swe in (0.0, 0.01):
        st = _state(cfg, 1, T_soil=288.0, swe=swe)
        _, out = _run(cfg, st, f, 1, 1800.0, lp=lp)
        lh[swe] = float(out[0][1].lhflx[0])
    assert lh[0.0] > 50.0, lh
    assert lh[0.01] == pytest.approx(lh[0.0], rel=0.05), lh


@pytest.mark.parametrize("q_air", [0.0005, 0.002])
@pytest.mark.parametrize("scheme", ["two_leaf", "seb"])
def test_exported_humidity_agrees_with_latent_flux_sign(scheme, q_air):
    """Cold pack under sun (canopy or bare): the exported surface humidity sits
    on the same side of the air humidity as the reported latent flux, for thin
    and deep packs, so a humidity-based consumer infers the realised exchange."""
    two = scheme == "two_leaf"
    cfg = _cfg(scheme=TwoLeafCanopyConfig(implicit_ground_flux=False) if two else None)
    n = 3
    lp = bare_canopy_params(n)._replace(LAI=jnp.asarray([0.5, 2.0, 4.0])) if two else None
    st = _state(cfg, n, T_soil=268.0, swe=40.0)
    st = st._replace(snow_depth=jnp.array([0.5, 40.0, 150.0]))
    st = seed_snow_layers(st, cfg)
    st = st._replace(snow_T_layers=jnp.full_like(st.snow_T_layers, 255.0))
    f = _forcing(n, T_air=272.0, sw=600.0, lw=260.0, q=q_air)
    _, out = _run(cfg, st, f, 2, 300.0, lp=lp)
    for _, resp, sfc in out:
        if two:   # the exported humidity IS the one the canopy solved its flux with
            np.testing.assert_allclose(resp.q_surface, sfc.q_surface, rtol=0, atol=0)
        # SimpleSEB exports the humidity of the REALISED vapour flux (its sign is
        # the vapour flux's; see the mixed-sign test below)
        lh = np.asarray(resp.lhflx if two else resp.surface_mass_flux)
        dq = np.asarray(resp.q_surface) - q_air
        big = np.abs(lh) > (0.1 if two else 0.1 / constants.L_s)   # 0.1 W/m2
        assert big.any()
        assert np.all(np.sign(lh[big]) == np.sign(dq[big])), (lh, dq)


@pytest.mark.parametrize("ft", [False, True])
def test_layered_step_closes_energy_against_realised_latent_on_dry_soil(ft):
    """Trace pack (0.05 kg/m2) on a hot soil at its dry floor (two-leaf, no
    Robin term): the latent demand the soil cannot supply is only known after hydrology (the Richards
    refill).  Every step, the energy the column receives equals net radiation
    minus the sensible and latent heat REPORTED to the atmosphere (the unmet
    demand leaves as sensible heat), and pack + soil energy closes against it."""
    from legoesm.land.richards import psi_dry_floor
    from legoesm.land.soil_hydraulics import psi_from_theta, theta_from_psi
    cfg = _cfg(scheme=TwoLeafCanopyConfig(implicit_ground_flux=False),
               soil_grid=SoilGridConfig(n_layers=8, total_depth=3.0))
    cfg = cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=ft))
    hc, tc = cfg.hydraulics, cfg.thermal
    n = 1
    tfl = float(jnp.max(theta_from_psi(psi_dry_floor(hc), hc)))
    s = init_multilayer_land_state(n, cfg, T_init=300.0, theta_init=tfl + 5.0e-3)
    s = s._replace(psi_soil=psi_from_theta(s.theta_soil, hc),
                   snow_depth=jnp.full(n, 0.05))
    s = seed_snow_layers(s, cfg)
    lp = bare_canopy_params(n)._replace(LAI=jnp.asarray([0.3]))
    grid = make_soil_grid(cfg.soil_grid)
    dt = 1800.0
    _, out = _run(cfg, s, _forcing(n, T_air=305.0, sw=600.0, lw=380.0, q=0.002),
                  24, dt, lp=lp)
    unmet = 0.0
    for s_new, resp, sfc in out:
        assert int(sfc.n_held) == 0
        # what the air did not take, unmet demand included, went into the column
        want = sfc.Rn_ext - sfc.residual_ext - resp.shflx - resp.lhflx
        np.testing.assert_allclose(sfc.snow_ground_heat_applied, want, rtol=0, atol=1e-6)
        # ... and all of the unmet demand (no canopy dew here) left as sensible heat
        np.testing.assert_allclose(resp.shflx - sfc.shflx, sfc.lhflx - resp.lhflx,
                                   rtol=0, atol=1e-9)
        dE = (column_enthalpy(_pack(s_new)) - column_enthalpy(_pack(s))
              + _soil_dE(s, s_new, grid, hc, tc))
        src = dt * (sfc.snow_ground_heat_applied + tc.Q_geothermal) + sfc.snow_advected_heat
        np.testing.assert_allclose(dE, src, rtol=1e-9, atol=1e-3)
        unmet = max(unmet, float(jnp.max(sfc.lhflx - resp.lhflx)))
        s = s_new
    # the soil really fell short of the demand (peak 4.8 W/m2 measured, on step 1;
    # 25 W/m2 under the former fixed-count solve, whose top layer cycled on and off
    # the dry floor every other step).
    assert unmet > 1.0, unmet


@pytest.mark.parametrize("swe", [5.0, 15.0, 40.0])
def test_partial_cover_sublimation_scales_with_f_not_f_squared(swe):
    """SimpleSEB over a partial layered pack on a soil at its dry floor: the snow
    exchanges as an ice-saturated surface over the fraction f and the pack
    supplies that whole share (the dry soil gives ~nothing of its own).  The
    f-blended surface gave the pack only f of an already f-weighted demand (f^2):
    measured reported latent 1.5 / 8.7 / 39.9 W/m2 at f = 0.10 / 0.29 / 0.66,
    against pack shares of 8.9 / 26.0 / 59.2 now."""
    from legoesm.land.richards import psi_dry_floor
    from legoesm.land.soil_grid import SoilGridConfig
    from legoesm.land.soil_hydraulics import psi_from_theta, theta_from_psi
    from legoesm.land.surface_scheme.simple_seb import compute_simple_seb_fluxes
    cfg = _cfg(soil_grid=SoilGridConfig(n_layers=8, total_depth=3.0))
    hc = cfg.hydraulics
    tfl = float(jnp.max(theta_from_psi(psi_dry_floor(hc), hc)))
    s = init_multilayer_land_state(1, cfg, T_init=268.0, theta_init=tfl + 1.0e-3)
    s = seed_snow_layers(s._replace(psi_soil=psi_from_theta(s.theta_soil, hc),
                                    snow_depth=jnp.full(1, swe)), cfg)
    f = float(snow_cover_fraction(jnp.full(1, swe), cfg.land_albedo)[0])
    fo = _forcing(1, T_air=270.0, sw=200.0, lw=250.0, q=0.0005)
    _, out = _run(cfg, s, fo, 1, 1800.0)
    _, resp, sfc = out[0]
    demand, reported = float(sfc.lhflx[0]), float(resp.lhflx[0])
    le_snow = float(sfc.LE_snow[0])
    assert le_snow > 5.0 and le_snow <= demand, (f, le_snow, demand)
    assert reported >= le_snow * (1.0 - 1e-9), (f, le_snow, reported)
    # the scheme itself: snow and soil exchange separately, area-weighted
    kw = dict(T_surface=s.T_soil[:, 0], snow=s.snow_depth, snow_age=s.snow_age,
              beta_soil=jnp.zeros(1), forcing=fo, land_config=cfg, U_min=1.0, lat=None,
              carbon_state=None, dt=1800.0, land_params=None, albedo_land=0.2,
              emissivity=0.97, z0=0.01)
    lh = {c: compute_simple_seb_fluxes(**kw, snow_cover=jnp.full(1, c)) for c in (f, 1.0, 0.0)}
    np.testing.assert_allclose(lh[f].lhflx, f * lh[1.0].lhflx + (1 - f) * lh[0.0].lhflx,
                               rtol=1e-12)
    np.testing.assert_allclose(lh[f].LE_snow, f * lh[1.0].lhflx, rtol=1e-12)


@pytest.mark.parametrize("frac", [0.2, 0.5, 0.8])
@pytest.mark.parametrize("dry", [False, True])
def test_exported_humidity_implies_realised_vapour_flux_mixed_sign(frac, dry):
    """SimpleSEB, partial pack, air humidity BETWEEN ice and liquid saturation at
    the skin: the snow frosts while the soil evaporates, so the vapour and the
    latent-energy fluxes can differ in sign, and a dry soil can turn a net
    evaporation demand into net frost.  The exported humidity must sit on the
    side of the air humidity given by the REALISED vapour flux (the area-mean
    demand humidity did not, once the dry soil failed to supply its share)."""
    from legoesm.land.richards import psi_dry_floor
    from legoesm.land.soil_grid import SoilGridConfig
    from legoesm.land.soil_hydraulics import psi_from_theta, theta_from_psi
    from legoesm.thermo import saturation_mixing_ratio, saturation_mixing_ratio_ice
    cfg = _cfg(soil_grid=SoilGridConfig(n_layers=8, total_depth=3.0))
    hc = cfg.hydraulics
    tfl = float(jnp.max(theta_from_psi(psi_dry_floor(hc), hc)))
    s = init_multilayer_land_state(1, cfg, T_init=268.0,
                                   theta_init=(tfl + 1.0e-3) if dry else 0.3)
    s = seed_snow_layers(s._replace(psi_soil=psi_from_theta(s.theta_soil, hc),
                                    snow_depth=jnp.full(1, 15.0)), cfg)
    T_skin, p = s.T_soil[:, 0], jnp.full(1, 1.0e5)
    q_ice = float(saturation_mixing_ratio_ice(T_skin, p)[0])
    q_liq = float(saturation_mixing_ratio(T_skin, p)[0])
    q_air = q_ice + frac * (q_liq - q_ice)
    _, out = _run(cfg, s, _forcing(1, T_air=268.0, sw=0.0, lw=280.0, q=q_air), 1, 1800.0)
    _, resp, sfc = out[0]
    E = float(resp.surface_mass_flux[0])
    dq = float(resp.q_surface[0]) - q_air
    assert abs(E) > 1e-9, E
    assert np.sign(dq) == np.sign(E), (frac, dry, E, dq)
    # and the magnitude, through the scheme's own (positive) vapour conductance
    g = float(sfc.vapour_conductance[0])
    assert g > 0.0
    np.testing.assert_allclose(g * dq, E, rtol=1e-9)


def test_wet_leaves_over_dry_soil_and_a_trace_pack_close_water_and_energy():
    """Leaf interception together with layered snow, the freeze/thaw energy bookkeeping
    (this warm soil never freezes) and the implicit canopy flux: rain, then sun over soil
    at its dry floor.  Column water, the ground's heat and the reported fluxes close every
    step; dropping the leaves' water from the rebuilt evaporation fails it."""
    from legoesm.land.canopy.interception import InterceptionConfig
    from legoesm.land.richards import dry_floor
    cfg = _cfg_ft(scheme=TwoLeafCanopyConfig(implicit_ground_flux=True))._replace(
        interception=InterceptionConfig())
    n, dt, grid = 2, 1800.0, make_soil_grid(cfg.soil_grid)
    lp = bare_canopy_params(n)._replace(LAI=jnp.asarray([1.0, 4.0]))
    s = init_multilayer_land_state(n, cfg, T_init=290.0,
                                   theta_init=dry_floor(cfg.hydraulics)[1])
    s = seed_snow_layers(s._replace(snow_depth=jnp.full(n, 0.05)), cfg)
    water = lambda s: s.snow_depth + s.W_canopy + _soil_water(cfg, s)
    wetted = dried = 0.0
    for f, k in ((_forcing(n, T_air=288.0, rain=1e-4, sw=0.0, lw=340.0, q=0.009), 4),
                 (_forcing(n, T_air=295.0, sw=500.0, lw=340.0, q=0.004), 12)):
        _, out = _run(cfg, s, f, k, dt, lp=lp)
        for s1, r, o in out:
            assert int(o.n_held) == 0
            np.testing.assert_allclose(
                water(s1) - water(s),
                (f.precip_total - r.surface_mass_flux - r.freshwater_flux) * dt, atol=1e-6)
            np.testing.assert_allclose(o.Rn_ext - o.residual_ext - r.shflx - r.lhflx,
                                       o.snow_ground_heat_applied, rtol=0, atol=1e-8)
            dE = (column_enthalpy(_pack(s1)) - column_enthalpy(_pack(s))
                  + _soil_dE(s, s1, grid, cfg.hydraulics, cfg.thermal))
            np.testing.assert_allclose(
                dE, dt * (o.snow_ground_heat_applied + cfg.thermal.Q_geothermal)
                + o.snow_advected_heat, rtol=1e-9, atol=1e-3)
            dW = np.asarray(s1.W_canopy - s.W_canopy)
            wetted, dried = np.maximum(wetted, dW), np.maximum(dried, -dW)
            s = s1
    assert (wetted > 0.01).all() and (dried > 0.01).all(), (wetted, dried)


def _water_on_the_ground():
    cfg = _cfg_ft(scheme=TwoLeafCanopyConfig(implicit_ground_flux=True),
                  surface_water_scheme="clm5", ground_exchange="clm5")
    n = 3
    s = init_multilayer_land_state(n, cfg, T_init=272.0, theta_init=0.35)
    s = seed_snow_layers(s._replace(snow_depth=jnp.array([0.0, 30.0, 0.0]),
                                    surface_water=jnp.array([0.02, 0.02, 0.0])), cfg)
    return cfg, s, bare_canopy_params(n, canopy_structure=True)._replace(
        saturated_area=jnp.array([0.0, 0.3, 0.3]), topographic_slope_deg=jnp.array([0.2, 2.0, 0.2]))


def _assert_store_step_closes(cfg, s, s1, r, o, f, dt=1800.0):
    """Water [kg/m2] and energy [J/m2] of pack, soil and store over one step."""
    assert int(o.n_held) == 0
    water = lambda s: s.snow_depth + _soil_water(cfg, s)
    np.testing.assert_allclose(
        water(s1) - water(s),
        (f.precip_total - r.surface_mass_flux - r.freshwater_flux) * dt, atol=1e-9)
    dE = (column_enthalpy(_pack(s1)) - column_enthalpy(_pack(s))
          + _soil_dE(s, s1, make_soil_grid(cfg.soil_grid), cfg.hydraulics, cfg.thermal))
    np.testing.assert_allclose(
        dE, dt * (o.snow_ground_heat_applied + cfg.thermal.Q_geothermal)
        + o.snow_advected_heat, rtol=1e-9, atol=1e-3)


def test_water_on_the_ground_freezes_into_the_pack_and_closes():
    """CLM5's store through frost, rain on frozen ground and sun: water and energy of
    pack, soil and store close every step; the frost turns standing water into snow."""
    cfg, s, lp = _water_on_the_ground()
    n, dt = 3, 1800.0
    frost = _forcing(n, T_air=255.0, sw=0.0, lw=170.0, q=0.0005)
    wet = _forcing(n, T_air=276.0, rain=1e-3, sw=0.0, lw=300.0, q=0.0045)
    sun = _forcing(n, T_air=285.0, sw=500.0, lw=320.0, q=0.004)
    store, snow, ran = [s.surface_water], [s.snow_depth], jnp.zeros(n)
    for f, k in ((frost, 6), (wet, 6), (sun, 6)):
        _, out = _run(cfg, s, f, k, dt, lp=lp)
        for s1, r, o in out:
            _assert_store_step_closes(cfg, s, s1, r, o, f)
            ran = ran + s1.runoff_surface * dt
            s = s1
        store.append(s.surface_water)
        snow.append(s.snow_depth)
    frozen = RHO_W * (store[0] - store[1])
    assert (frozen[:2] > 0.4).all() and (snow[1] - snow[0] > 0.4)[:2].all(), (frozen, snow)
    assert (store[2] > store[1])[jnp.array([0, 2])].all() and (ran[1:] > 1.0).all(), (store, ran)


def test_a_store_that_freezes_away_under_a_dry_wind_closes():
    """The evaporation is set before the heat solve freezes the whole store (CLM5's order),
    over soil that has nothing to give: what neither can supply is not evaporated."""
    cfg, _, lp = _water_on_the_ground()
    s = init_multilayer_land_state(3, cfg, T_init=255.0, theta_init=dry_floor(cfg.hydraulics)[1])
    s = seed_snow_layers(s._replace(surface_water=jnp.array([4e-4, 2e-4, 1e-4])), cfg)
    f = _forcing(3, T_air=268.0, sw=100.0, lw=230.0, q=0.0002, wind=12.0)
    _, out = _run(cfg, s, f, 3, 1800.0, lp=lp._replace(
        saturated_area=jnp.zeros(3), topographic_slope_deg=jnp.full(3, 8.0)))
    s1, _, o = out[0]
    assert (o.LE_soil > 0.1).all() and (s1.surface_water == 0.0).all(), (o.LE_soil, s1.surface_water)
    assert (s1.snow_depth > 0.05).all(), s1.snow_depth
    for s1, r, o in out:
        _assert_store_step_closes(cfg, s, s1, r, o, f)
        s = s1


def test_soil_column_on_bedrock_drains_sideways_and_closes():
    """CLM5's 25 layers on rock at 1, 3 and 50 m, full below 2 m, warm rain and then frost: water and
    energy close every step with the water that leaves sideways, the rock takes none, and the steep
    columns drain what their water table asks for (0.001 mm/s x slope x saturated metres)."""
    cfg, _, lp = _water_on_the_ground()
    cfg = with_clm5_bedrock(_clm5_soil(cfg._replace(soil_grid=CLM5_GRID), 3), dict(bedrock_depth=np.array([1.0, 3.0, 50.0])))
    rock, z = cfg.thermal.bedrock, make_soil_grid(cfg.soil_grid).z_node
    pores = jnp.broadcast_to(cfg.hydraulics.theta_sat, rock.shape)
    s = init_multilayer_land_state(3, cfg, T_init=283.0, theta_init=jnp.where(z > 2.0, 1.0, 0.7) * pores)
    s = seed_snow_layers(s, cfg)
    assert (s.theta_soil[rock] < 1e-5).all()
    lp = lp._replace(topographic_slope_deg=jnp.array([0.2, 5.0, 10.0]))
    first = None
    for f, k in ((_forcing(3, T_air=284.0, rain=3e-4, sw=100.0, lw=330.0, q=0.007), 8),
                 (_forcing(3, T_air=262.0, sw=0.0, lw=200.0, q=0.001), 8)):
        _, out = _run(cfg, s, f, k, 1800.0, lp=lp)
        for s1, r, o in out:
            _assert_store_step_closes(cfg, s, s1, r, o, f)
            np.testing.assert_allclose(s1.theta_soil[rock], s.theta_soil[rock], rtol=1e-9)
            first, s = s1.runoff_subsurface if first is None else first, s1
    # table at 1.95 m, between the middles of the last layer 70 % full and the first full one
    np.testing.assert_allclose(first[1:], 1e-3 * np.tan(np.radians([5.0, 10.0])) * (np.array([3.26, 8.60]) - 1.95), rtol=0.01)


def _wet_soil_that_freezes():
    """Nearly full soils just above freezing under four frosty days, no rain: ice needs 9 % more room
    and pushes liquid up onto the ground, where it freezes."""
    cfg, _, lp = _water_on_the_ground()
    cfg = _clm5_soil(cfg, 3)
    s = init_multilayer_land_state(3, cfg, T_init=274.0, theta_init=0.98 * jnp.broadcast_to(
        cfg.hydraulics.theta_sat, (3, cfg.soil_grid.n_layers)))
    return (cfg, seed_snow_layers(s, cfg), _forcing(3, T_air=258.0, sw=0.0, lw=190.0, q=0.0008),
            lp._replace(saturated_area=jnp.zeros(3), topographic_slope_deg=jnp.full(3, 0.2)))


def test_a_wet_soil_that_freezes_lifts_water_and_closes():
    """Water and energy close in every step.  The water on the ground is no more than the expansion
    of the ice, grows with a shorter step (the drainage between two lifts is split from the freezing,
    as in CLM5) and hardly depends on the smooth band.  Measured [kg/m2], of 118 that freeze: 0.15 at
    1800 s, 1.65 at 900 s, 2.10 at 450 s: the model's step misses 2 kg/m2 of a soaked soil's
    freeze-up.  In real weather (October 1979, 82 columns) 1800 s and 450 s differ by 0.6 mm (rms)
    in the top 6 cm and 0.6 kg/m2 of snow."""
    cfg, s0, f, lp = _wet_soil_that_freezes()

    def lifted(cfg, dt, days=4):
        s = s0
        _, out = _run(cfg, s, f, int(days * 86400 / dt), dt, lp=lp)
        for s1, r, o in out:
            _assert_store_step_closes(cfg, s, s1, r, o, f, dt)
            s = s1
        on_ground = lambda s: s.snow_depth + RHO_W * s.surface_water  # noqa: E731
        ice = lambda s: RHO_W * jnp.sum((s.theta_soil - liquid_water_content(  # noqa: E731
            s.T_soil, s.theta_soil, cfg.thermal)[0]) * make_soil_grid(cfg.soil_grid).dz, 1)
        return np.asarray(on_ground(s) - on_ground(s0)), np.asarray(ice(s) - ice(s0))
    (up, ice), (half, _), (quarter, _) = (lifted(cfg, dt) for dt in (1800.0, 900.0, 450.0))
    hard, _ = lifted(cfg._replace(richards=cfg.richards._replace(ice_smoothing=1e-6)), 1800.0)
    room = (constants.rho_water / constants.rho_ice - 1.0) * ice
    assert (up > 0.0).all() and (quarter <= room).all(), (up, quarter, room)
    assert (half >= up).all() and (quarter >= half).all() and (quarter < 1.5 * half).all(), (up, half, quarter)
    np.testing.assert_allclose(up, hard, rtol=0.1)


def test_gradient_of_the_water_a_freezing_soil_lifts():
    """d(water and snow on the ground after two steps)/d(soil temperature [K], soil water [share])
    from the step of the first two days that lifts most: a wetter soil lifts more, and both slopes
    equal central differences."""
    from legoesm.land.soil_hydraulics import psi_from_theta
    cfg, s, f, lp = _wet_soil_that_freezes()
    step = jax.jit(lambda s: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, 1800.0, lat=jnp.full(3, 0.9), land_params=lp)[0])
    on_ground = lambda s: jnp.sum(s.snow_depth + RHO_W * s.surface_water)  # noqa: E731
    states = [s]
    for _ in range(96):
        states.append(step(states[-1]))
    lifted = np.diff([float(on_ground(s)) for s in states])
    s = states[int(lifted.argmax())]
    assert lifted.max() > 0.01, lifted

    def after(x):
        theta = s.theta_soil * (1.0 + x[1])
        new = s._replace(T_soil=s.T_soil + x[0], theta_soil=theta, psi_soil=psi_from_theta(theta, cfg.hydraulics))
        return on_ground(step(step(new)))
    g, h = np.asarray(jax.grad(after)(jnp.zeros(2))), 1e-5
    fd = np.asarray([(after(h * e) - after(-h * e)) / (2 * h) for e in jnp.eye(2)])
    assert np.isfinite(g).all() and abs(g[0]) > 1e-3 and g[1] > 0.1, (g, fd, lifted.argmax(), lifted.max())
    np.testing.assert_allclose(g, fd, rtol=1e-3)


def test_the_store_needs_its_inputs():
    cfg, s, lp = _water_on_the_ground()
    f = _forcing(3, T_air=270.0)
    for bad_cfg, bad_lp in ((cfg, lp._replace(saturated_area=None)),
                            (cfg._replace(surface_water_scheme="clm"), lp),
                            (cfg._replace(ground_exchange="sellers"), lp),
                            (cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=False)), lp)):
        with pytest.raises(ValueError, match="surface_water_scheme"):
            step_multilayer_land_with_diagnostics(s, f, bad_cfg, 1.0, 1800.0, lat=jnp.full(3, 0.9),
                                                  land_params=bad_lp)


@pytest.mark.parametrize("cover, q_air", [(0.0, 0.001), (1.0, 0.0005), (0.0, 0.009)])
def test_vapour_conductance_reproduces_the_scheme_flux_under_most(cover, q_air):
    """The layered SimpleSEB's exported conductance is the exchange coefficient AT
    the solved humidity: g * (q_surface - q_air) recomputes the scheme's own vapour
    flux (MOST, default).  A local slope dE/dq does not, because the MOST
    coefficient depends on humidity through stability (codex round 3)."""
    from legoesm.land.surface_scheme.simple_seb import compute_simple_seb_fluxes
    from legoesm.thermo import latent_heat_sublimation, latent_heat_vaporization
    cfg = _cfg()
    assert cfg.bulk_scheme == "most"
    s = _state(cfg, 1, T_soil=285.0 if cover == 0.0 else 268.0, swe=15.0)
    fo = _forcing(1, T_air=280.0 if cover == 0.0 else 265.0, sw=300.0, q=q_air, wind=3.0)
    out = compute_simple_seb_fluxes(
        T_surface=s.T_soil[:, 0], snow=s.snow_depth, snow_age=s.snow_age,
        beta_soil=jnp.ones(1), forcing=fo, land_config=cfg, U_min=1.0, lat=None,
        carbon_state=None, dt=1800.0, land_params=None, albedo_land=0.2,
        emissivity=0.97, z0=0.01, snow_cover=jnp.full(1, cover))
    L = (latent_heat_sublimation if cover == 1.0 else latent_heat_vaporization)(
        s.T_soil[:, 0])
    E = float((out.lhflx / L)[0])
    assert abs(E) > 1e-7, E
    np.testing.assert_allclose(
        float(out.vapour_conductance[0]) * (float(out.q_surface[0]) - q_air), E, rtol=1e-9)


# ---------------------------------------------------------------------------
# soil freeze/thaw under the layered pack
# ---------------------------------------------------------------------------
# Production soil column: 10 layers to 3 m, top layer ~2.9 mm.
_PROD_GRID = SoilGridConfig(n_layers=10, total_depth=3.0)
_FT = SoilThermalConfig(enable_freeze_thaw=True)
_HC = SoilHydraulicsConfig()


def _cfg_ft(scheme=None, **kw):
    cfg = _cfg(scheme=scheme, soil_grid=_PROD_GRID, **kw)
    return cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=True))


def _ice(T, th):
    return th - liquid_water_content(T, th, _FT)[0]


def test_soil_layer_enthalpy_derivative_is_the_apparent_heat_capacity():
    T = TF + jnp.linspace(-6.0, 4.0, 401)
    dz = jnp.asarray(0.003)
    for th in (0.05, 0.25, 0.45):
        th_a = jnp.full_like(T, th)
        dEdT = jax.vmap(jax.grad(lambda t, w: soil_layer_enthalpy(t, w, dz, _HC, _FT)))(
            T, th_a)
        C = compute_apparent_heat_capacity(T, th_a, _HC, _FT) * dz
        np.testing.assert_allclose(dEdT, C, rtol=1e-12)
    # Reference: ice at T_freeze is zero; liquid at T_freeze carries rho_w L_f.
    th0 = jnp.asarray(0.3)
    E_f = soil_layer_enthalpy(jnp.asarray(TF), th0, 1.0, _HC, _FT)
    np.testing.assert_allclose(E_f, RHO_W * constants.L_f * liquid_water_content(
        jnp.asarray(TF), th0, _FT)[0], rtol=1e-12)


def test_enthalpy_inversion_round_trips_and_carries_the_implicit_gradient():
    dz = jnp.asarray([0.003, 0.05, 0.4])
    th = jnp.asarray([0.30, 0.20, 0.40])
    for T_true in (TF - 8.0, TF - 0.3, TF + 0.05, TF + 3.0):
        Tt = jnp.full(3, T_true)
        E = soil_layer_enthalpy(Tt, th, dz, _HC, _FT)
        T = invert_soil_layer_enthalpy(E, Tt + 5.0, th, dz, _HC, _FT)
        np.testing.assert_allclose(T, Tt, rtol=0, atol=1e-9)
    E0 = soil_layer_enthalpy(jnp.full(3, TF - 0.2), th, dz, _HC, _FT)
    g = jax.grad(lambda e: jnp.sum(invert_soil_layer_enthalpy(
        e, jnp.full(3, TF), th, dz, _HC, _FT)))(E0)
    T0 = invert_soil_layer_enthalpy(E0, jnp.full(3, TF), th, dz, _HC, _FT)
    np.testing.assert_allclose(
        g, 1.0 / (compute_apparent_heat_capacity(T0, th, _HC, _FT) * dz), rtol=1e-8)


def test_liquid_water_into_a_frozen_layer_freezes_and_stops_on_the_curtain():
    """0.6 kg/m2 of liquid at T_freeze into a -4 C, 2.9 mm layer.  Freezing it
    releases ~2e5 J/m2 against ~5e3 J/m2/K of sensible capacity: charged as a
    sensible source this would be ~+40 K; re-equilibrated it warms the layer to
    the curtain and only part of the water freezes."""
    dz = jnp.asarray(0.0029)
    th0, T0 = jnp.asarray(0.15), jnp.asarray(TF - 4.0)
    th1 = th0 + 0.6 / (RHO_W * dz)
    E = (soil_layer_enthalpy(T0, th0, dz, _HC, _FT)
         + RHO_W * constants.L_f * dz * (th1 - th0))
    T1 = invert_soil_layer_enthalpy(E, T0, th1, dz, _HC, _FT)
    assert TF - 1.0 < float(T1) <= TF + _FT.freeze_curve_width_K, float(T1)
    assert float(_ice(T1, th1)) > float(_ice(T0, th0))          # some of it froze
    assert float(_ice(T1, th1)) < float(_ice(T0, th0)) + float(th1 - th0)



def test_liquid_water_into_a_warm_layer_only_mixes_sensibly():
    """Water at T_freeze into a +5 C layer: no ice forms (fusion ~ 0); the layer
    cools by sensible mixing, staying between T_freeze and its start."""
    dz = jnp.asarray(0.05)
    th0, T0 = jnp.asarray(0.20), jnp.asarray(TF + 5.0)
    th1 = th0 + 0.05
    E = (soil_layer_enthalpy(T0, th0, dz, _HC, _FT)
         + RHO_W * constants.L_f * dz * (th1 - th0))
    T1 = invert_soil_layer_enthalpy(E, T0, th1, dz, _HC, _FT)
    assert TF + 3.0 < float(T1) < float(T0), float(T1)
    assert float(_ice(T1, th1)) < 1e-4

def _closure_run(cfg, st, seq, dt=1800.0, lp=None):
    """Run ``seq`` and assert pack + soil energy closure every step; returns the
    list of (old, new) states."""
    grid = make_soil_grid(cfg.soil_grid)
    tc, hc = cfg.thermal, cfg.hydraulics
    pairs = []
    for forcing, nstep in seq:
        _, out = _run(cfg, st, forcing, nstep, dt, lp=lp)
        for s_new, _, sfc in out:
            dE = column_enthalpy(_pack(s_new)) - column_enthalpy(_pack(st)) + _soil_dE(
                st, s_new, grid, hc, tc)
            src = dt * (sfc.snow_ground_heat_applied + tc.Q_geothermal) + sfc.snow_advected_heat
            np.testing.assert_allclose(dE, src, rtol=1e-9, atol=1e-3)
            assert int(sfc.n_held) == 0
            pairs.append((st, s_new))
            st = s_new
    return pairs


@pytest.mark.parametrize("case", ["freeze_wet_soil", "evaporate_frozen_top",
                                  "rain_on_frozen"])
def test_freeze_thaw_closes_energy_in_both_directions(case):
    """Snow-free (empty pack) columns on the production grid: a cold clear night
    over wet thawed soil (ice created by cooling), dry sunny air over a frozen
    top (water leaves a frozen layer), rain onto frozen soil (water arrives and
    freezes).  Exact closure every step, and the process actually happened."""
    cfg = _cfg_ft()
    T0, theta0 = {"freeze_wet_soil": (275.0, 0.40), "evaporate_frozen_top": (272.0, 0.30),
                  "rain_on_frozen": (269.0, 0.15)}[case]
    st = init_multilayer_land_state(1, cfg, T_init=T0, theta_init=theta0)
    st = seed_snow_layers(st, cfg)
    f = {"freeze_wet_soil": _forcing(1, T_air=250.0, lw=170.0, sw=0.0, q=0.0005),
         # Since #1815 (user 2026-10-06) only liquid water evaporates, so a hard-
         # frozen top delivers no vapour and the old 268 K / 400 W/m2 case thawed
         # the top instead (273.98 K after 12 steps).  272 K / 300 W/m2 (measured
         # 2026-12-27): top <= 273.07 K with ice >= 0.153, 1.5e-3 of top-layer
         # water evaporated (Richards redistribution alone moves ~5e-6).
         "evaporate_frozen_top": _forcing(1, T_air=271.0, sw=300.0, lw=230.0, q=0.0002,
                                          wind=8.0),
         "rain_on_frozen": _forcing(1, T_air=276.0, rain=1e-3, sw=0.0, lw=300.0,
                                    q=0.005)}[case]
    pairs = _closure_run(cfg, st, ((f, 12),))
    s0, s1 = pairs[0][0], pairs[-1][1]
    ice0, ice1 = _ice(s0.T_soil, s0.theta_soil), _ice(s1.T_soil, s1.theta_soil)
    if case == "freeze_wet_soil":
        assert float(ice1[0, 0]) > float(ice0[0, 0]) + 0.05
    elif case == "evaporate_frozen_top":
        assert float(s0.theta_soil[0, 0] - s1.theta_soil[0, 0]) > 5e-4
        # No rain or snow: the column's water loss is the delivered vapour
        # (0.0055 kg/m2 measured; 0 at the sw 200 forcing that delivered none).
        assert float((_soil_water(cfg, s0) - _soil_water(cfg, s1))[0]) > 1e-3
        for _, b in pairs:                       # frozen at EVERY step
            assert float(b.T_soil[0, 0]) < TF
            assert float(_ice(b.T_soil, b.theta_soil)[0, 0]) > 0.05
    else:
        # The first step's rain soaks in and part of it freezes (measured: top
        # two layers +0.013 / +0.006 ice); the warm rain then thaws the top.
        a, b = pairs[0]
        d_ice = _ice(b.T_soil, b.theta_soil) - _ice(a.T_soil, a.theta_soil)
        assert float(b.theta_soil[0, 0] - a.theta_soil[0, 0]) > 0.1
        assert float(d_ice[0, 0]) > 0.005 and float(d_ice[0, 1]) > 0.0


def test_meltwater_into_frozen_soil_closes_and_converges_in_dt():
    """A melting pack over -4 C soil (production grid, two-leaf): exact closure
    at 1800 s and 900 s, and the day-end soil and pack agree between the two.
    150 kg/m2 so the pack covers the cell (f = 0.995): under a partial pack the
    bare fraction thaws the top soil before any meltwater arrives.  Measured
    2026-10-06: dt gap 0.25 kg/m2 in pack, <= 0.16 K in the top four layers."""
    cfg = _cfg_ft(scheme=TwoLeafCanopyConfig(implicit_ground_flux=False))
    lp = bare_canopy_params(1)._replace(LAI=jnp.asarray([0.5]))
    f = _forcing(1, T_air=281.0, sw=600.0, lw=320.0, q=0.004)
    end = {}
    for dt in (1800.0, 900.0):
        st = _state(cfg, 1, T_soil=TF - 4.0, swe=150.0)
        pairs = _closure_run(cfg, st, ((f, int(86400 / dt)),), dt=dt, lp=lp)
        end[dt] = pairs[-1][1]
        # Meltwater reaches the frozen soil under the pack and part of it freezes:
        # some step gains soil water AND top-two-layer ice while snow is present.
        froze = [float(jnp.sum(n.theta_soil - o.theta_soil)) > 0.0
                 and float(jnp.sum((_ice(n.T_soil, n.theta_soil)
                                    - _ice(o.T_soil, o.theta_soil))[0, :2])) > 0.0
                 and float(o.snow_depth[0]) > 1.0 for o, n in pairs]
        assert any(froze)
    a, b = end[1800.0], end[900.0]
    assert float(a.snow_depth[0]) < 150.0                      # it melted
    np.testing.assert_allclose(a.snow_depth, b.snow_depth, atol=1.0)   # kg/m2
    np.testing.assert_allclose(a.T_soil[:, :4], b.T_soil[:, :4], atol=0.5)


def test_diurnal_freeze_thaw_does_not_ring_at_1800_s():
    """Three days of warm days / cold nights over moist bare soil at 1800 s on
    the 2.9 mm top layer: the top layer crosses the curtain about twice a day,
    never flip-flopping step to step."""
    cfg = _cfg_ft()
    st = seed_snow_layers(init_multilayer_land_state(1, cfg, T_init=TF + 0.5,
                                                     theta_init=0.35), cfg)
    day = _forcing(1, T_air=280.0, sw=450.0, lw=290.0, q=0.003)
    night = _forcing(1, T_air=262.0, sw=0.0, lw=200.0, q=0.001)
    pairs = _closure_run(cfg, st, ((day, 24), (night, 24)) * 3)
    x = np.array([float(n.T_soil[0, 0]) for _, n in pairs]) - TF
    sign = np.sign(np.where(np.abs(x) > _FT.freeze_curve_width_K, x, 0.0))
    s = sign[sign != 0]
    flips = int(np.sum(s[1:] != s[:-1]))
    assert 2 <= flips <= 7, (flips, x)                        # ~1 freeze + 1 thaw a day
    # No adjacent-step reversal: a crossing is never undone on the next step.
    bounce = (sign[:-2] != 0) & (sign[1:-1] == -sign[:-2]) & (sign[2:] == sign[:-2])
    assert not bool(np.any(bounce)), np.nonzero(bounce)
    assert bool(np.all(np.isfinite(x)))


def test_freeze_thaw_layered_jit_matches_eager_and_gradient_matches_fd():
    cfg0 = _cfg_ft()
    st = _state(cfg0, 2, T_soil=TF - 0.3, swe=8.0)
    f = _forcing(2, T_air=278.0, rain=3e-4, sw=300.0, lw=300.0, q=0.004)
    lat = jnp.full(2, 0.9)
    a = step_multilayer_land_with_diagnostics(st, f, cfg0, 1.0, 1800.0, lat=lat)
    b = jax.jit(lambda s: step_multilayer_land_with_diagnostics(
        s, f, cfg0, 1.0, 1800.0, lat=lat))(st)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):     # state AND diagnostics
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-10)

    @jax.jit
    def loss(r):
        cfg = cfg0._replace(thermal=cfg0.thermal._replace(theta_liq_residual_frac=r))
        s = st
        for _ in range(3):
            s, _, _, _ = step_multilayer_land_with_diagnostics(s, f, cfg, 1.0, 1800.0,
                                                               lat=lat)
        return jnp.sum(s.T_soil[:, :3])

    g = float(jax.grad(loss)(0.05))
    h = 1e-5
    fd = float((loss(0.05 + h) - loss(0.05 - h)) / (2 * h))
    assert np.isfinite(g) and abs(g) > 1e-3, g
    assert g == pytest.approx(fd, rel=1e-3)


def test_warm_drainage_sensible_heat_enters_the_soil(monkeypatch):
    """A pack that holds only warm liquid (ice all melted, 280 K) drains with
    sensible heat c_liq (T - T_freeze) on top of L_f: that heat is handed to the
    top soil layer, and pack + soil energy still closes exactly."""
    from legoesm.land import multilayer_land as ml
    rec = []
    real = ml.snow_phase_and_percolate

    def spy(pack, scc):
        out = real(pack, scc)
        jax.debug.callback(lambda d, h: rec.append(float(np.sum(h - constants.L_f * d))),
                           out[1], out[2])
        return out

    monkeypatch.setattr(ml, "snow_phase_and_percolate", spy)
    cfg = _cfg_ft()
    st = _state(cfg, 1, T_soil=TF + 1.0, swe=0.0)
    liq = jnp.full_like(st.snow_liq_layers, 0.2)
    st = st._replace(snow_liq_layers=liq, snow_T_layers=jnp.full_like(liq, 280.0),
                     snow_depth=jnp.sum(liq, -1))
    f = _forcing(1, T_air=280.0, sw=0.0, lw=320.0, q=0.005)
    _closure_run(cfg, st, ((f, 2),))
    assert max(rec) > 1.0, rec                     # J/m2 of sensible drainage heat


def test_drainage_heat_follows_the_water_to_soil_or_runoff():
    from legoesm.land.multilayer_land import drainage_heat_to_soil
    got = drainage_heat_to_soil(jnp.array([10.0, 10.0, 10.0, 0.0]),
                                jnp.array([0.0, 0.25, 2.0, 0.0]),
                                jnp.array([1.0, 1.0, 1.0, 0.0]))
    np.testing.assert_allclose(got, [10.0, 7.5, 0.0, 0.0], rtol=1e-15)


def test_warm_drainage_onto_a_full_pond_leaves_with_the_runoff(monkeypatch):
    """Saturated soil under a full pond, 100 mm of warm liquid draining in one
    step (far above what the soil can take): most of it runs off, and so does
    its share of the sensible heat; pack + soil energy still closes."""
    from legoesm.land import multilayer_land as ml
    rec = []
    real = ml.drainage_heat_to_soil

    def spy(s, ro, w):
        out = real(s, ro, w)
        jax.debug.callback(lambda *a: rec.append([float(np.sum(x)) for x in a]),
                           s, ro, w, out)
        return out

    monkeypatch.setattr(ml, "drainage_heat_to_soil", spy)
    cfg = _cfg_ft()
    st = _state(cfg, 1, T_soil=TF + 1.0, swe=0.0)
    liq = jnp.full_like(st.snow_liq_layers, 100.0 / st.snow_liq_layers.shape[-1])
    st = st._replace(snow_liq_layers=liq, snow_T_layers=jnp.full_like(liq, 280.0),
                     snow_depth=jnp.sum(liq, -1),
                     theta_soil=jnp.full_like(st.theta_soil, cfg.hydraulics.theta_sat),
                     surface_water=jnp.full_like(st.surface_water, 0.05))
    f = _forcing(1, T_air=280.0, sw=0.0, lw=320.0, q=0.005)
    _closure_run(cfg, st, ((f, 2),))
    hot = [r for r in rec if r[0] > 1.0]                 # J/m2 sensible drained
    assert hot, rec
    s, ro, w, out = max(hot)
    assert 0.5 * w < ro < w, (ro, w)                     # most, not all, overflows
    np.testing.assert_allclose(out, s * (1.0 - ro / w), rtol=1e-9)


# ---------------------------------------------------------------------------
# the pack lies on the snow-covered fraction (CLM5 frac_sno)
# ---------------------------------------------------------------------------

def test_pack_conducts_over_the_covered_area_only():
    """A pack on fraction f of the cell is, per unit CELL area, f times the same
    pack per unit COVERED area (mass / f, same density): heat capacity and every
    conductance scale by f, the base resistance is the covered one (CTSM solves
    the snow rows per covered area and gives the soil frac_sno * fn)."""
    cfg = SnowColumnConfig()
    pack = seed_snow_state(jnp.array([4.0, 30.0]), jnp.array([265.0, 260.0]))
    f = jnp.array([0.3, 0.8])
    cov = pack._replace(swe_ice=pack.swe_ice / f[:, None], swe_liq=pack.swe_liq / f[:, None])
    C, coeff, rb = snow_thermal_props(pack, cfg, f, _CRIT)
    C1, coeff1, rb1 = snow_thermal_props(cov, cfg, 1.0, 0.0)
    np.testing.assert_allclose(C, f[:, None] * C1, rtol=1e-12)
    np.testing.assert_allclose(coeff, f[:, None] * coeff1, rtol=1e-12)
    np.testing.assert_allclose(rb, rb1, rtol=1e-12)
    # the snow-soil interface: f / (r_base + z0 / k0) (zero flux through bare ground)
    grid, T, theta, hc, tc = _column_inputs()
    T, theta = T[:2], theta[:2]
    Ts, Tg = solve_snow_soil_thermal(pack.T, C, coeff, rb, f, T, theta, grid, hc, tc,
                                     jnp.zeros(2), 1800.0)
    Ts1, Tg1 = solve_snow_soil_thermal(pack.T, C, coeff, rb, jnp.ones(2), T, theta, grid,
                                       hc, tc, jnp.zeros(2), 1800.0)
    # soil under a partial pack warms less than under a whole-cell pack (pack colder)
    assert bool(jnp.all(jnp.abs(Tg[:, 0] - T[:, 0]) < jnp.abs(Tg1[:, 0] - T[:, 0])))


def test_trace_pack_keeps_a_finite_covered_thickness_and_gradient():
    """As SWE -> 0 the cover f ~ SWE / snow_depth_crit, so the covered thickness
    tends to share * snow_depth_crit / rho, not to 0: base resistance stays
    finite and continuous down to the empty pack, with a finite gradient."""
    from legoesm.surface_albedo import snow_cover_fraction
    alb = MultiLayerLandConfig().land_albedo
    cfg = SnowColumnConfig()

    def rb_of(swe):
        p = seed_snow_state(jnp.atleast_1d(swe), jnp.array([265.0]))
        return snow_thermal_props(p, cfg, snow_cover_fraction(jnp.atleast_1d(swe), alb),
                                  alb.snow_depth_crit)[2][0]

    # f = 1e-12 at SWE ~ 5e-11 (crit 50): sample both sides of it
    rbs = [float(rb_of(s)) for s in (1e-13, 1e-11, 4e-11, 6e-11, 1e-9, 1e-6, 1e-3)]
    rb0 = float(rb_of(0.0))
    assert np.all(np.isfinite(rbs + [rb0])) and rb0 > 0.0, (rbs, rb0)
    np.testing.assert_allclose(rbs, rb0, rtol=1e-3)
    g = [float(jax.grad(rb_of)(s)) for s in (0.0, 1e-6)]
    assert np.all(np.isfinite(g)), g


def test_physical_cover_ignores_the_albedo_snow_scale_at_night():
    """With no sunlight the albedo cannot matter, so a per-cell snow_cover_scale
    (an albedo brightness calibration) must leave every physical result of a
    layered step unchanged: ground-flux split, latent split, thickness, skin."""
    out = {}
    for scale in (None, jnp.array([0.4])):
        cfg = _cfg_ft()
        cfg = cfg._replace(land_albedo=cfg.land_albedo._replace(snow_cover_scale=scale))
        st = _state(cfg, 1, T_soil=TF - 2.0, swe=12.0)
        st, _ = _run(cfg, st, _forcing(1, T_air=255.0, sw=0.0, lw=200.0, snow=1e-4), 4,
                     1800.0)
        out[scale is None] = st
    for name in ("T_soil", "theta_soil", "snow_depth", "snow_T_layers", "snow_rho_layers"):
        np.testing.assert_array_equal(getattr(out[True], name), getattr(out[False], name))
