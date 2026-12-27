"""Soil freeze/thaw (apparent-heat-capacity) validation.

Covers: default-off bit-identity, freezing-curve properties, enthalpy closure to
round-off (solver, one-node snow pack, whole land step), the zero-curtain
plateau, config validation, and differentiability.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.core.coupling_fields import AtmToSurface
from legoesm.land.boundary_data.gap_fill import bare_canopy_params
from legoesm.land.multilayer_land import (
    FINAL_THERMAL_SUBSTEPS,
    MultiLayerLandConfig,
    init_multilayer_land_state,
    step_multilayer_land_with_diagnostics,
)
from legoesm.land.soil_grid import SoilGridConfig, make_soil_grid
from legoesm.land.soil_hydraulics import SoilHydraulicsConfig
from legoesm.land.soil_thermal import (
    SoilThermalConfig,
    compute_apparent_heat_capacity,
    compute_heat_capacity,
    liquid_water_content,
    soil_layer_enthalpy,
    solve_snow_node_soil_thermal,
    solve_soil_thermal,
)
from legoesm.land.surface_scheme import SimpleSEBConfig, TwoLeafCanopyConfig

jax.config.update("jax_enable_x64", True)

HYDRO = SoilHydraulicsConfig()


def _column(ncol=1, T0=274.0, theta_frac=0.9):
    grid = make_soil_grid()
    n = grid.dz.shape[0]
    T = jnp.full((ncol, n), T0)
    theta = jnp.full((ncol, n), theta_frac * HYDRO.theta_sat)
    return grid, T, theta, n


def test_default_off_is_sensible_only():
    """enable_freeze_thaw=False is bit-identical sensible-heat diffusion:
    C_eff equals the sensible formula, the solve is INDEPENDENT of the
    freeze/thaw params, and it DIFFERS from the on-path below freezing."""
    grid, T, theta, _ = _column(T0=272.0)  # below freezing: latent would bite if on
    G = jnp.array([10.0])
    off = SoilThermalConfig(enable_freeze_thaw=False)
    # C_eff exactly the sensible-only mixing formula.
    assert jnp.array_equal(
        compute_heat_capacity(theta, HYDRO, off),
        (1.0 - HYDRO.theta_sat) * off.C_soil + theta * off.C_water_vol
        + (HYDRO.theta_sat - theta) * off.C_air,
    )
    T_ref = solve_soil_thermal(T, theta, grid, HYDRO, off, G, dt=3600.0)
    # Off-path output is inert to the freeze/thaw params (proves the gate).
    off2 = SoilThermalConfig(enable_freeze_thaw=False, freeze_curve_width_K=2.0,
                             theta_liq_residual_frac=0.5)
    assert jnp.array_equal(T_ref, solve_soil_thermal(T, theta, grid, HYDRO, off2, G, dt=3600.0))
    # On-path genuinely differs below freezing (the branch does something).
    on = SoilThermalConfig(enable_freeze_thaw=True)
    T_on = solve_soil_thermal(T, theta, grid, HYDRO, on, G, dt=3600.0)
    assert not bool(jnp.allclose(T_ref, T_on))


def test_liquid_curve_properties():
    """theta_liq -> theta warm, -> theta_min cold, monotone, derivative >= 0."""
    cfg = SoilThermalConfig(enable_freeze_thaw=True)
    theta = jnp.full((1, 5), 0.9 * HYDRO.theta_sat)
    # +10 K = 20 sigmoid widths above freezing -> frozen tail ~2e-9 << atol.
    T_warm = jnp.full((1, 5), constants.T_freeze + 10.0)
    T_cold = jnp.full((1, 5), constants.T_freeze - 10.0)
    liq_w, d_w = liquid_water_content(T_warm, theta, cfg)
    liq_c, d_c = liquid_water_content(T_cold, theta, cfg)
    theta_min = cfg.theta_liq_residual_frac * theta
    assert jnp.allclose(liq_w, theta, atol=1e-6)
    assert jnp.allclose(liq_c, theta_min, atol=1e-6)
    assert jnp.all(d_w >= 0.0) and jnp.all(d_c >= 0.0)
    Ts = jnp.linspace(constants.T_freeze - 3.0, constants.T_freeze + 3.0, 40)
    liq = jax.vmap(lambda t: liquid_water_content(
        jnp.full((1,), t), jnp.full((1,), 0.9 * HYDRO.theta_sat), cfg)[0])(Ts)
    assert jnp.all(jnp.diff(liq[:, 0]) >= -1e-12)


def test_latent_enthalpy_total():
    """Total fusion enthalpy = rho_water*L_f*(theta - theta_min), independent of
    the curve width (the latent apparent-HC integrates to the full L_f)."""
    theta = jnp.array([[0.9 * HYDRO.theta_sat]])
    for w in (0.25, 0.5, 1.0):
        cfg = SoilThermalConfig(enable_freeze_thaw=True, freeze_curve_width_K=w)
        Ts = jnp.linspace(constants.T_freeze - 8.0 * w, constants.T_freeze + 8.0 * w, 200000)
        dT = Ts[1] - Ts[0]
        dliq = jax.vmap(lambda t: liquid_water_content(
            jnp.full((1, 1), t), theta, cfg)[1][0, 0])(Ts)
        integral = jnp.sum(dliq) * dT * constants.rho_water * constants.L_f
        expected = constants.rho_water * constants.L_f * (
            theta[0, 0] - cfg.theta_liq_residual_frac * theta[0, 0])
        assert jnp.abs(integral - expected) / expected < 1e-3


def _held(T0, T1, theta, grid, cfg):
    """Heat [J/m2, + = gained] the column holds more at T1 than at T0."""
    E = lambda T: soil_layer_enthalpy(T, theta, grid.dz, HYDRO, cfg)
    return jnp.sum(E(T1) - E(T0), axis=1)


@pytest.mark.parametrize("lam", [None, 8.0])
@pytest.mark.parametrize("n_substeps", [1, FINAL_THERMAL_SUBSTEPS])
def test_solve_stores_exactly_the_heat_it_applies(n_substeps, lam):
    """Net boundary flux (ground flux + into the soil, minus the Robin flux that
    leaves upward, plus geothermal) x dt = change of the TRUE enthalpy, across the
    curtain.  The plain linear solve closes only in its own metric."""
    grid, T, theta, _ = _column(T0=constants.T_freeze + 0.8)
    G, dt = jnp.array([-120.0]), 1800.0
    cfg = SoilThermalConfig(enable_freeze_thaw=True)
    kw = dict(dt=dt, n_substeps=n_substeps, return_robin_flux=True,
              surface_conductance=None if lam is None else jnp.array([lam]))
    T_new, robin = solve_soil_thermal(T, theta, grid, HYDRO, cfg, G, **kw)
    got = _held(T, T_new, theta, grid, cfg) / dt
    np.testing.assert_allclose(got, G - robin + cfg.Q_geothermal, rtol=0, atol=1e-7)
    assert float(T[0, 0] - T_new[0, 0]) > 0.1                 # it cooled into the curtain
    T_lin, robin = solve_soil_thermal(T, theta, grid, HYDRO, cfg, G, linear=True, **kw)
    leak = _held(T, T_lin, theta, grid, cfg) / dt - (G - robin + cfg.Q_geothermal)
    assert abs(float(leak[0])) > 1.0                          # W/m2: the old defect
    if n_substeps == 1:
        C = compute_apparent_heat_capacity(T, theta, HYDRO, cfg) * grid.dz
        np.testing.assert_allclose(jnp.sum(C * (T_lin - T), axis=1) / dt,
                                   G - robin + cfg.Q_geothermal, rtol=0, atol=1e-7)


def test_insulated_column_keeps_its_enthalpy():
    """No flux at either end: the enthalpy stays at any step while the plain
    linear solve drifts."""
    grid, _, theta, n = _column(theta_frac=1.0)
    T0 = jnp.linspace(constants.T_freeze - 1.0, constants.T_freeze + 1.0, n)[None, :]
    cfg = SoilThermalConfig(enable_freeze_thaw=True, Q_geothermal=0.0)
    drift = {}
    for linear in (False, True):
        T = T0
        for _ in range(12):
            T = solve_soil_thermal(T, theta, grid, HYDRO, cfg, jnp.zeros(1), dt=1800.0,
                                   linear=linear)
        drift[linear] = abs(float(_held(T0, T, theta, grid, cfg)[0]))    # J/m2
    assert drift[False] < 1e-4 and drift[True] > 100.0, drift


@pytest.mark.parametrize("cover", [1.0, 0.4])
def test_snow_node_solve_stores_exactly_the_heat_it_applies(cover):
    """One-node snow pack over wet soil at the curtain, next to a bare column: node
    + soil enthalpy changes by ground flux + geothermal + layer source (all + =
    into the column)."""
    grid, T, theta, n = _column(ncol=2, T0=constants.T_freeze + 0.3)
    cfg = SoilThermalConfig(enable_freeze_thaw=True)
    swe, T_node, G, dt = jnp.array([12.0, 0.0]), jnp.full(2, 258.0), jnp.full(2, -90.0), 1800.0
    source = jnp.zeros((2, n)).at[:, 1].set(15.0)
    T_s, T_g = solve_snow_node_soil_thermal(
        T_node, swe, T, theta, grid, HYDRO, cfg, G, dt, layer_source=source,
        n_substeps=FINAL_THERMAL_SUBSTEPS, snow_cover=jnp.array([cover, 0.0]),
        empty_cover_swe=0.0)
    got = (constants.c_pi * swe * (T_s - T_node) + _held(T, T_g, theta, grid, cfg)) / dt
    np.testing.assert_allclose(got, G + cfg.Q_geothermal + 15.0, rtol=0, atol=1e-7)
    assert float(jnp.min(jnp.max(jnp.abs(T_g - T), axis=1))) > 0.05


def test_zero_curtain_plateau():
    """A saturated column cooled through freezing lingers near T_freeze WITH
    freeze/thaw (latent release) vs cooling straight through WITHOUT it."""
    grid, T, theta, _ = _column(T0=constants.T_freeze + 0.5, theta_frac=1.0)
    G = jnp.array([-40.0])
    dt = 1800.0
    on = SoilThermalConfig(enable_freeze_thaw=True, Q_geothermal=0.0)
    off = SoilThermalConfig(enable_freeze_thaw=False, Q_geothermal=0.0)
    T_on, T_off = T, T
    for _ in range(40):
        T_on = solve_soil_thermal(T_on, theta, grid, HYDRO, on, G, dt=dt)
        T_off = solve_soil_thermal(T_off, theta, grid, HYDRO, off, G, dt=dt)
    assert T_on[0, 0] > T_off[0, 0] + 1.0
    assert jnp.abs(T_on[0, 0] - constants.T_freeze) < 3.0
    liq, _ = liquid_water_content(T_on, theta, on)
    assert jnp.any(theta - liq > 1e-3)


@pytest.mark.parametrize("T0,G", [(275.0, -30.0), (275.0, -100.0),
                                  (275.0, -270.0), (262.0, 100.0)])
def test_production_grid_curtain_crossing_energy(T0, G):
    """AMIP production soil (10 layers to 3 m, 2.9 mm top layer), land step
    300 s, 10 days of one-signed forcing through the curtain (freeze and thaw):
    every single step stores what it is given.  Kept at the linear temperature a
    step missed up to 2 / 28 / 319 W/m2 at |G| = 30 / 100 / 270."""
    grid = make_soil_grid(SoilGridConfig(n_layers=10, total_depth=3.0))
    theta = jnp.full((1, grid.dz.shape[0]), 0.30)
    cfg = SoilThermalConfig(enable_freeze_thaw=True)
    dt, nsteps = 300.0, 12 * 24 * 10

    def body(T, _):
        Tn = solve_soil_thermal(T, theta, grid, HYDRO, cfg, jnp.array([G]), dt=dt)
        return Tn, _held(T, Tn, theta, grid, cfg)[0] / dt - (G + cfg.Q_geothermal)

    T_end, errs = jax.jit(lambda T: jax.lax.scan(body, T, None, length=nsteps))(
        jnp.full(theta.shape, T0))
    # the episode really crossed the curtain in the top layers
    assert (T_end[0, 0] - constants.T_freeze) * (T0 - constants.T_freeze) < 0
    assert float(jnp.max(jnp.abs(errs))) < 1e-6                       # W/m2


@pytest.mark.parametrize("scheme", ["seb", "two_leaf"])
def test_bulk_land_step_closes_energy_through_freezing(scheme):
    """Whole land step, bulk-snow lane, no snow: a cold night freezes wet soil, a
    mild wet day thaws it.  Rn - SH - LE + geothermal (W/m2, + = into the soil)
    = change of the soil enthalpy, minus the L_f of the water Richards moved
    (booked as liquid), minus the sensible heat moving water leaves behind (the
    documented convention).  Without the enthalpy-exact step single steps miss
    several W/m2."""
    n, dt = 2, 1800.0
    two = scheme == "two_leaf"
    cfg = MultiLayerLandConfig(surface_scheme=TwoLeafCanopyConfig() if two else SimpleSEBConfig(),
                               snow_scheme="bulk")
    cfg = cfg._replace(thermal=cfg.thermal._replace(enable_freeze_thaw=True))
    lp = bare_canopy_params(n)._replace(LAI=jnp.array([0.3, 2.0])) if two else None
    grid, hc, tc = make_soil_grid(cfg.soil_grid), cfg.hydraulics, cfg.thermal
    o = jnp.ones(n)

    def forcing(T_air, sw, lw, q, rain):
        return AtmToSurface(
            sw_down=sw * o, lw_down=lw * o, precip_total=rain * o, precip_snow=0.0 * o,
            T_lowest=T_air * o, q_lowest=q * o, u_lowest=4.0 * o, v_lowest=0.0 * o,
            p_lowest=95000.0 * o, p_surface=1.0e5 * o,
            rho_lowest=1.0e5 / (constants.R_d * T_air) * o, cos_zenith=0.4 * o,
            co2_ppmv=400.0 * o, has_radiation=o, has_precipitation=o)

    step = jax.jit(lambda s, f: step_multilayer_land_with_diagnostics(
        s, f, cfg, 1.0, dt, lat=jnp.full(n, 0.9), land_params=lp))
    E = lambda T, th: soil_layer_enthalpy(T, th, grid.dz, hc, tc)
    liq = lambda T, th: constants.rho_water * constants.L_f * grid.dz * (
        liquid_water_content(T, th, tc)[0])
    s = init_multilayer_land_state(n, cfg, T_init=275.0, theta_init=0.35)
    ice, moved = [], 0.0
    for f, nstep in ((forcing(262.0, 0.0, 190.0, 0.001, 0.0), 24),
                     (forcing(281.0, 350.0, 320.0, 0.005, 2e-4), 24)):
        for _ in range(nstep):
            s1, resp, _, sfc = step(s, f)
            assert int(sfc.n_held) == 0 and float(s1.snow_depth.max()) == 0.0
            T0, th0, T1, th1 = s.T_soil, s.theta_soil, s1.T_soil, s1.theta_soil
            W = constants.rho_water * constants.L_f * grid.dz * (th1 - th0)
            left_behind = E(T0, th1) - E(T0, th0) - (liq(T0, th1) - liq(T0, th0))
            got = jnp.sum(E(T1, th1) - E(T0, th0) - W - left_behind, axis=1) / dt
            Rn = sfc.Rn_ext if two else sfc.sw_net + sfc.lw_net
            np.testing.assert_allclose(got, Rn - resp.shflx - resp.lhflx + tc.Q_geothermal,
                                       rtol=0, atol=1e-6)
            moved = max(moved, float(jnp.max(jnp.abs(th1 - th0))))
            s = s1
        ice.append(float(jnp.sum((s.theta_soil - liquid_water_content(
            s.T_soil, s.theta_soil, tc)[0]) * grid.dz, axis=1).min()))
    assert ice[0] > 1e-3 and ice[1] < 0.8 * ice[0] and moved > 1e-3, (ice, moved)


def test_config_validation():
    """freeze_curve_width_K <= 0 raises (div-by-zero / sign-reversal guard)."""
    theta = jnp.full((1, 3), 0.3)
    T = jnp.full((1, 3), constants.T_freeze)
    with pytest.raises(ValueError):
        liquid_water_content(T, theta, SoilThermalConfig(freeze_curve_width_K=0.0))
    with pytest.raises(ValueError):
        liquid_water_content(T, theta, SoilThermalConfig(freeze_curve_width_K=-1.0))


def test_gradient_through_the_curtain_matches_finite_difference():
    """d(top temperature)/dG and /dT0 through the sub-stepped, enthalpy-exact solve."""
    grid, T, theta, _ = _column(T0=constants.T_freeze + 0.6)
    cfg = SoilThermalConfig(enable_freeze_thaw=True)

    def top(x):
        return solve_soil_thermal(T + x[1], theta, grid, HYDRO, cfg, x[0][None], dt=1800.0,
                                  n_substeps=FINAL_THERMAL_SUBSTEPS)[0, :3].sum()

    x = jnp.array([-90.0, 0.0])
    g = jax.grad(top)(x)
    for k, h in ((0, 1e-3), (1, 1e-5)):
        e = jnp.zeros(2).at[k].set(h)
        fd = (top(x + e) - top(x - e)) / (2 * h)
        np.testing.assert_allclose(g[k], fd, rtol=1e-5)
        assert abs(float(fd)) > 1e-4


if __name__ == "__main__":
    pytest.main([__file__, "-q"])
