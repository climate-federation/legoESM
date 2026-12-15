"""Lat-lon C-grid frictional heating of the explicit momentum damping.

``CGridLatLonPrimitiveEquationConfig.frictional_heating`` (DEFAULT True, user
decision 2026-11-28): the KE removed by the momentum damping of
``latlon_dissipation`` (A_h del-2, del-4, div-4, top sponge) returns as local
heating dT = -dK/c_pd, dK the directional derivative of the TRiSK cell KE.
With it the damping conserves the discrete total energy
sum(area * ((c_pd T + K) dp/g + phis p_s/g)) (``dycore_column_energy`` with
the TRiSK KE, the matrix's lat-lon energy) to roundoff.
"""
from __future__ import annotations

import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy


@pytest.fixture(autouse=True)
def _fp64_policy():
    prev = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        yield
    finally:
        set_policy(prev)


_NLEV = 8


def _coord(name, nlev=_NLEV):
    from legoesm.grids.vertical import (create_sigma_coordinate,
                                        standard_hybrid_levels)
    return (standard_hybrid_levels if name == "hybrid"
            else create_sigma_coordinate)(nlev)


def _random_state(seed=0, n_lat=18, n_lon=36):
    """Random face winds, T, rough terrain p_s (+-10 %) and phis."""
    import jax.numpy as jnp
    from legoesm.grids.latlon import create_latlon_grid
    rng = np.random.default_rng(seed)
    grid = create_latlon_grid(n_lat, n_lon)
    u = rng.standard_normal((n_lat, n_lon + 1, _NLEV)) * 20.0
    u[:, -1] = u[:, 0]                       # periodic duplicate face
    v = rng.standard_normal((n_lat + 1, n_lon, _NLEV)) * 20.0
    v[0] = v[-1] = 0.0                       # pole walls
    T = 250.0 + 20.0 * rng.standard_normal((n_lat, n_lon, _NLEV))
    p_s = 9.0e4 + 8.0e3 * rng.standard_normal((n_lat, n_lon))
    phis = 9.81 * 2000.0 * rng.random((n_lat, n_lon))
    return grid, *(jnp.asarray(x) for x in (u, v, T, p_s, phis))


def _cfg(heating, **kw):
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig)
    base = dict(A_h=1.0e6, frictional_heating=heating)
    base.update(kw)
    return CGridLatLonPrimitiveEquationConfig(**base)


def _energy(grid, coord, u, v, T, p_s, phis):
    """Global total energy [J] with the TRiSK KE on the operators' own face
    weights (``latlon_face_metrics``, independent of the heating's)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.core.conservation import dycore_column_energy
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid,
                                             latlon_sw_grid_operators(grid))
    area = jnp.asarray(grid.area)
    ke = latlon_trisk_kinetic_energy(u, v, l_u * d_u, l_v * d_v, area)
    ph = coord.pressure_at_half(p_s)
    e = dycore_column_energy(T, ke, ph[..., 1:] - ph[..., :-1], phis, p_s)
    return jnp.sum(area * e)


def _energy_rate(cfg, coord_name, seed=0):
    """d/dt of the global total energy under the damping tendencies alone,
    exactly (jvp of the energy along the tendency; p_s unchanged), and a
    scale: the KE term's magnitude."""
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_dissipation)
    grid, u, v, T, p_s, phis = _random_state(seed)
    coord = _coord(coord_name)
    z = jnp.zeros_like
    du, dv, dT = latlon_dissipation(z(u), z(v), z(T), u, v, T, p_s, grid,
                                    coord, cfg, 300.0,
                                    coord_name == "hybrid")
    dv = dv.at[0].set(0.0).at[-1].set(0.0)   # the wall (latlon_pole_bc)

    def E(uu, vv, TT):
        return _energy(grid, coord, uu, vv, TT, p_s, phis)
    _, dE = jax.jvp(E, (u, v, T), (du, dv, dT))
    _, dE_ke = jax.jvp(E, (u, v, T), (du, dv, z(T)))
    return float(dE), abs(float(dE_ke))


_DAMPING = {
    "A_h": dict(),
    "del4": dict(A_h=0.0, nu_del4=1.0e15),
    "div4": dict(A_h=0.0, nu_div4_scale=1.0),
    "sponge": dict(A_h=0.0, sponge_coeff=1.0e-4),
    "all": dict(nu_del4=1.0e15, nu_div4_scale=1.0, sponge_coeff=1.0e-4),
}


@pytest.mark.parametrize("coord_name", ["hybrid", "sigma"])
@pytest.mark.parametrize("damping", sorted(_DAMPING))
def test_damping_plus_heating_conserves_total_energy(coord_name, damping):
    """Random winds / T over terrain: the damping's total-energy tendency is
    zero to roundoff with the heating (measured |rel| ~1e-16), and is the
    full KE sink without it (non-vacuity: fails with the heating reverted)."""
    kw = _DAMPING[damping]
    dE, scale = _energy_rate(_cfg(True, **kw), coord_name)
    assert scale > 0.0
    assert abs(dE) / scale < 1e-12, dE / scale
    dE_off, scale_off = _energy_rate(_cfg(False, **kw), coord_name)
    assert abs(dE_off / scale_off + 1.0) < 1e-12, dE_off / scale_off


def test_face_weights_equal_operator_metrics():
    """The band-local weights equal ``latlon_face_metrics`` (serial)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_face_ke_weights)
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    grid = create_latlon_grid(18, 36)
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid,
                                             latlon_sw_grid_operators(grid))
    A_u, A_v = latlon_face_ke_weights(grid)
    np.testing.assert_allclose(A_u, l_u * d_u, rtol=1e-13)
    np.testing.assert_allclose(A_v, l_v * d_v, rtol=1e-13,
                               atol=1e-13 * float(np.max(A_v)))


def test_heating_heats_and_off_is_unchanged():
    """The heating is positive on the global mean (damping removes KE) and
    ``frictional_heating=False`` leaves the tendencies of the open-budget
    form untouched (momentum identical either way)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_dissipation)
    grid, u, v, T, p_s, phis = _random_state(1)
    coord = _coord("hybrid")
    z = jnp.zeros_like
    on = latlon_dissipation(z(u), z(v), z(T), u, v, T, p_s, grid, coord,
                            _cfg(True), 300.0, True)
    off = latlon_dissipation(z(u), z(v), z(T), u, v, T, p_s, grid, coord,
                             _cfg(False), 300.0, True)
    np.testing.assert_allclose(on[0], off[0], rtol=1e-14, atol=1e-20)
    np.testing.assert_allclose(on[1], off[1], rtol=1e-14, atol=1e-20)
    # off: dT is the T diffusion alone (no stray heating / cooling)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_mass_flux_T_diffusion)
    t_diff = np.asarray(latlon_mass_flux_T_diffusion(
        T, p_s, grid, coord, True, 1.0e6, pressure_surfaces=False))
    np.testing.assert_allclose(off[2], t_diff, rtol=1e-12,
                               atol=1e-14 * np.abs(t_diff).max())
    heat = np.asarray(on[2] - off[2])
    w = np.asarray(grid.area)[..., None]
    assert float(np.sum(w * heat)) > 0.0


def test_default_on_and_driver_wiring():
    """Default True on the dycore config and through the production factory;
    the DycoreConfig field reaches the dycore."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig)
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    from legoesm.driver.component_factory import create_atmosphere_dycore
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    assert CGridLatLonPrimitiveEquationConfig().frictional_heating is True
    assert DycoreConfig().latlon_frictional_heating is True
    for flag in (True, False):
        cfg = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=24, nlev=_NLEV),
            dycore=DycoreConfig(model_type="hydrostatic",
                                discretization="latlon_cgrid",
                                energy_fixer=False, dt=300.0,
                                latlon_frictional_heating=flag))
        grid = create_grid(cfg.grid.grid_type, cfg.grid.resolution)
        dyn = create_atmosphere_dycore(cfg, grid,
                                       create_sigma_coordinate(_NLEV))
        assert dyn.config.frictional_heating is flag


def test_run_amip_cli_and_yaml_round_trip():
    """``--[no-]latlon-frictional-heating`` and the YAML key set the
    DycoreConfig field; the default is on; the manifest records it."""
    from legoesm.driver.restart import resolved_config_record
    from legoesm.driver.run_config_yaml import load_yaml_config
    from scripts.run import run_amip
    f = "latlon_frictional_heating"
    build = run_amip.build_config_from_args
    assert getattr(build(run_amip.build_arg_parser().parse_args([])).dycore,
                   f) is True
    off = build(run_amip.build_arg_parser().parse_args(
        ["--no-latlon-frictional-heating"]))
    assert getattr(off.dycore, f) is False
    assert resolved_config_record(off)["dycore"][f] is False
    import tempfile, pathlib
    with tempfile.TemporaryDirectory() as d:
        deck = pathlib.Path(d) / "deck.yaml"
        deck.write_text(f"{f}: false\n")
        p2 = run_amip.build_arg_parser()
        p2.set_defaults(**load_yaml_config(deck, p2))
        assert getattr(build(p2.parse_args([])).dycore, f) is False


@pytest.mark.parametrize("policy", ["fp64", "mixed_fp64_storage"])
def test_polar_filter_heat_matches_delivered_damping(policy):
    """Under the polar filter the heat returns the KE the FILTERED damping
    removes (codex r1 HIGH, r2 MEDIUM), band-limited like every other T
    tendency (#2819): a k = 1 (kept) + k = 6 (removed) zonal wind in the
    polar rows, damped by the top sponge only, with a tracer (tracer-mass RK
    wrapper).  One small RK3 step:
    (a) budget: heat energy H = E(heat on) - E(heat off) cancels the damping
        work W = KE(damping, heat off) - KE(no damping) to O(dt);
    (b) placement: T(heat on) - T(heat off) = dt * the polar-filtered heat
        of the filtered damping increment (flat p_s: the row-heat
        correction of ``polar_band_limit_heat`` is zero); the cellwise
        unfiltered heat (the pre-#2819 placement), or heat of the raw
        increment, misses by > 10 %."""
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.operators_latlon_cgrid import pad_lon_cgrid
    from legoesm.grids.polar_filter import fourier_filter_3d
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState, CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel, latlon_frictional_heating,
        latlon_dissipation)
    set_policy(getattr(PrecisionPolicy, policy)())
    n_lat, n_lon, nlev = 18, 36, 8
    grid = create_latlon_grid(n_lat, n_lon)
    coord = _coord("sigma", nlev)
    lon = np.asarray(grid.lon)
    lon_u = np.concatenate([lon - 0.5 * grid.dlon,
                            [lon[-1] + 0.5 * grid.dlon]])
    u = np.zeros((n_lat, n_lon + 1, nlev))
    # the two polar rows each side (mask keeps k <= 1 / k <= 4 there at
    # dt = 1800 s): k = 1 survives the filter, k = 6 is removed
    polar = np.abs(np.degrees(np.asarray(grid.lat))) > 70.0
    u[polar] = (20.0 * (np.cos(lon_u) + np.cos(6 * lon_u)))[:, None]
    u[:, -1] = u[:, 0]
    st = CGridLatLonHydrostaticState(
        u=jnp.asarray(u), v=jnp.zeros((n_lat + 1, n_lon, nlev)),
        T=jnp.full((n_lat, n_lon, nlev), 250.0),
        p_s=jnp.full((n_lat, n_lon), 1.0e5), phis=jnp.zeros((n_lat, n_lon)),
        tracers={"q": jnp.full((n_lat, n_lon, nlev), 1.0e-3)})
    common = dict(A_h=0.0, use_polar_filter=True, fix_mass=False,
                  sponge_width_m=60000.0)
    dt = 1.0

    def run(sponge, heat):
        cfg = CGridLatLonPrimitiveEquationConfig(
            sponge_coeff=sponge, frictional_heating=heat, **common)
        # mask built for a production-like dt (the filter scales with it)
        m = CGridLatLonPrimitiveEquationModel(grid, coord, cfg, dt=1800.0)
        return m, m.step(st, dt)
    m, s_on = run(1.0e-3, True)
    _, s_off = run(1.0e-3, False)
    _, s_none = run(0.0, False)
    assert m.config.tracer_mass_weighted_rk and s_on.tracers
    # (a) field differences (no cancellation against the ~1e24 J total)
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid,
                                             latlon_sw_grid_operators(grid))
    w_m = jnp.asarray(grid.area)[..., None] * s_off.p_s[..., None] \
        * coord.dsigma / constants.g

    def KE(s):
        return float(jnp.sum(w_m * latlon_trisk_kinetic_energy(
            jnp.asarray(s.u, jnp.float64), jnp.asarray(s.v, jnp.float64),
            l_u * d_u, l_v * d_v, jnp.asarray(grid.area))))
    dT_step = np.asarray(s_on.T, np.float64) - np.asarray(s_off.T, np.float64)
    H = constants.c_pd * float(jnp.sum(w_m * dT_step))
    W = KE(s_off) - KE(s_none)
    assert W < 0.0
    assert abs(H + W) / abs(W) < 1e-3, (H, W)
    # (b) placement against the filtered damping increment
    z = jnp.zeros_like
    st64 = jax_tree_f64(st)
    D_u, D_v, _ = latlon_dissipation(
        z(st64.u), z(st64.v), z(st64.T), st64.u, st64.v, st64.T, st64.p_s,
        grid, coord, m.config._replace(frictional_heating=False), dt, False)
    D_v = D_v.at[0].set(0.0).at[-1].set(0.0)
    du_int = fourier_filter_3d(D_u[:, :-1], grid, m._polar_mask)
    F_u = jnp.concatenate([du_int, pad_lon_cgrid(du_int, halo=1)[:, -1:]],
                          axis=1)
    F_v = fourier_filter_3d(D_v, grid, m._polar_mask_v)
    cellwise = dt * np.asarray(latlon_frictional_heating(st64.u, st64.v,
                                                         F_u, F_v, grid))
    want = dt * np.asarray(fourier_filter_3d(
        jnp.asarray(cellwise / dt), grid, m._polar_mask))
    scale = np.abs(want).max()
    assert scale > 0.0
    np.testing.assert_allclose(dT_step, want, rtol=0, atol=1e-3 * scale)
    assert np.abs(cellwise - want).max() > 0.1 * scale
    raw = dt * np.asarray(latlon_frictional_heating(st64.u, st64.v, D_u, D_v,
                                                    grid))
    assert np.abs(raw - want).max() > 0.1 * scale


def test_polar_filtered_heat_stays_band_limited():
    """#2819: with the polar filter on, every T tendency is filtered, so
    nothing damps T power above a row's cutoff; the frictional heat must not
    inject any.  Full model steps (dynamics + del-4 + div-4 + sponge +
    heating, hybrid levels over zonally varying terrain) from a T, u, v, p_s
    band-limited to the masks: T power above the cutoff stays at round-off.
    Pre-fix (cellwise unfiltered heat) it reaches ~1e-4 K here."""
    import jax.numpy as jnp
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonHydrostaticState, CGridLatLonPrimitiveEquationConfig,
        CGridLatLonPrimitiveEquationModel)
    n_lat, n_lon, nlev = 18, 36, _NLEV
    grid = create_latlon_grid(n_lat, n_lon)
    coord = _coord("hybrid")
    lon = np.asarray(grid.lon)
    lat = np.asarray(grid.lat)
    lon_u = np.concatenate([lon - 0.5 * grid.dlon,
                            [lon[-1] + 0.5 * grid.dlon]])
    lon_v_lat = np.concatenate([[-np.pi / 2], 0.5 * (lat[1:] + lat[:-1]),
                                [np.pi / 2]])
    # k <= 1 everywhere: inside every row's kept band (the mask keeps k <= 1
    # in the polar rows at dt = 1800 s)
    jet = np.cos(lat)[:, None, None]
    u = 30.0 * jet * (1.0 + 0.3 * np.cos(lon_u))[None, :, None] \
        * np.ones((1, 1, nlev))
    u[:, -1] = u[:, 0]
    v = (5.0 * np.cos(lon_v_lat)[:, None, None]
         * np.sin(lon)[None, :, None] * np.ones((1, 1, nlev)))
    v[0] = v[-1] = 0.0
    T = 250.0 + 5.0 * np.cos(lon)[None, :, None] * np.ones((n_lat, 1, nlev))
    p_s = 9.5e4 * (1.0 + 0.05 * np.cos(lon))[None, :] * np.ones((n_lat, 1))
    st = CGridLatLonHydrostaticState(
        u=jnp.asarray(u), v=jnp.asarray(v), T=jnp.asarray(T),
        p_s=jnp.asarray(p_s), phis=jnp.zeros((n_lat, n_lon)), tracers={})
    dt = 300.0
    cfg = CGridLatLonPrimitiveEquationConfig(
        A_h=0.0, nu_del4=1.0e15, nu_div4_scale=1.0, sponge_coeff=1.0e-4,
        sponge_width_m=60000.0, use_polar_filter=True, fix_mass=False,
        frictional_heating=True)
    m = CGridLatLonPrimitiveEquationModel(grid, coord, cfg, dt=1800.0)
    out = 1.0 - np.asarray(m._polar_mask)[:, :, None]
    assert out.sum() > 0.0

    def above_cutoff(T_):
        hat = np.fft.rfft(np.asarray(T_, np.float64), axis=1)
        return float(np.abs(hat * out).max()) * 2.0 / n_lon   # [K] amplitude
    assert above_cutoff(st.T) < 1e-10
    s = st
    for _ in range(4):
        s = m.step(s, dt)
    assert np.all(np.isfinite(np.asarray(s.T)))
    assert np.abs(np.asarray(s.T) - T).max() > 1e-3   # the step did act
    assert above_cutoff(s.T) < 1e-10, above_cutoff(s.T)


def test_band_limit_projection_keeps_row_heat_over_terrain():
    """``polar_band_limit_heat`` keeps each row's layer heat sum(dp H) where
    dp correlates with a removed mode (plain F(H) loses it: the test fails
    on that form) and leaves no power above the cutoff."""
    import jax.numpy as jnp
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.polar_filter import (compute_polar_filter_mask,
                                            fourier_filter_3d)
    from legoesm.grids.vertical import dp_from_hybrid
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        polar_band_limit_heat)
    n_lat, n_lon = 18, 36
    grid = create_latlon_grid(n_lat, n_lon)
    coord = _coord("hybrid")
    mask = compute_polar_filter_mask(grid, dt=1800.0)
    lon = np.asarray(grid.lon)
    # terrain carrying k = 6, removed in the polar rows
    p_s = 9.0e4 * (1.0 + 0.1 * np.cos(6 * lon))[None, :] * np.ones((n_lat, 1))
    dp = dp_from_hybrid(coord, jnp.asarray(p_s))
    rng = np.random.default_rng(0)
    H = jnp.asarray(rng.standard_normal((n_lat, n_lon, _NLEV))
                    + np.cos(6 * lon)[None, :, None])
    P = polar_band_limit_heat(H, dp, grid, mask)
    row = lambda x: np.asarray(jnp.sum(dp * x, axis=1))
    np.testing.assert_allclose(row(P), row(H), rtol=1e-13,
                               atol=1e-13 * np.abs(row(H)).max())
    F = fourier_filter_3d(H, grid, mask)
    assert np.abs(row(F) - row(H)).max() > 1e-3 * np.abs(row(H)).max()
    hat = np.fft.rfft(np.asarray(P), axis=1) * (1.0 - np.asarray(mask))[..., None]
    assert np.abs(hat).max() < 1e-10 * np.abs(np.asarray(H)).max() * n_lon
    # differentiable in the heat and in the layer masses (GLM r1)
    from jax.test_util import check_grads
    check_grads(lambda h, d: polar_band_limit_heat(h, d, grid, mask),
                (H, dp), order=2, modes=("fwd", "rev"))


def jax_tree_f64(st):
    import jax
    import jax.numpy as jnp
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), st)


# ---------------------------------------------------------------------------
# Finite-step closure (codex HIGH 1, 2026-11-29): the heat is the ACTUAL
# discrete KE change of the step's damping increment, not only the stage-wise
# instantaneous work (RK-truncation budget error, KE is quadratic).
# ---------------------------------------------------------------------------

_FINITE = {
    # isolated linear sponge, rate 1e-3 /s at the lid, dt = 300 s
    "sponge": dict(A_h=0.0, sponge_coeff=1.0e-3, sponge_width_m=60000.0),
    "del2": dict(A_h=2.0e6),
    "del4+sponge+polar": dict(A_h=0.0, nu_del4=1.0e15, sponge_coeff=1.0e-3,
                              sponge_width_m=60000.0, use_polar_filter=True),
}


def _isolated_damping_step(monkeypatch, kw, heat, coord_name, *, seed=3,
                           dt=300.0, state_dtype=None, integrator="ssp_rk3",
                           accel=0.0, n_steps=1):
    """One real model step (``_step_cgrid_impl``, the production step) with
    the dynamics' own tendencies zeroed, so the step is damping (+ heating)
    alone: p_s fixed, total energy must be invariant with the heating.
    Returns (E0, E1, KE0, KE1, mass) [J, J, J, J, kg]."""
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_generic import (
        latlon_face_metrics, latlon_trisk_kinetic_energy)
    from legoesm.grids.operator_adapters import latlon_sw_grid_operators
    from legoesm import constants
    grid, u, v, T, p_s, phis = _random_state(seed)
    coord = _coord(coord_name)

    def dissipation_only(s, grid_, sc, cfg, *, geom_pads=None, dt=None,
                         vertical_form=None):
        z = jnp.zeros_like
        def diss(c):
            return M.latlon_dissipation(
                z(s.u), z(s.v), z(s.T), s.u, s.v, s.T, s.p_s, grid_, sc, c,
                dt, coord_name == "hybrid")
        du, dv, dT = diss(cfg)
        # momentum damping (+ any tendency-level heating cfg carries) only:
        # the T diffusion is energy-neutral but its polar-filtered form is
        # not over terrain (dp varies zonally), a separate budget
        dT = dT - diss(cfg._replace(frictional_heating=False))[2]
        # optional constant non-damping acceleration on u (forced case)
        return (du + accel, M.latlon_pole_bc(dv, cfg), dT, z(s.p_s),
                {k: z(q) for k, q in s.tracers.items()})
    monkeypatch.setattr(M, "cgrid_latlon_pe_tendencies", dissipation_only)
    cfg = _cfg(heat, fix_mass=False, energy_fixer=False,
               time_integrator=integrator, **kw)
    m = M.CGridLatLonPrimitiveEquationModel(grid, coord, cfg, dt=dt)
    st = M.CGridLatLonHydrostaticState(u=u, v=v, T=T, p_s=p_s, phis=phis,
                                       tracers={})
    if state_dtype is not None:
        st = jax.tree.map(lambda x: x.astype(state_dtype), st)
    st1 = st
    for _ in range(n_steps):
        st1, _ = m._step_cgrid_impl(st1, dt)
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid,
                                             latlon_sw_grid_operators(grid))
    area = jnp.asarray(grid.area)
    ph = coord.pressure_at_half(p_s)
    w = area[..., None] * (ph[..., 1:] - ph[..., :-1]) / constants.g

    def parts(s):
        f = jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), s)
        ke = jnp.sum(w * latlon_trisk_kinetic_energy(
            f.u, f.v, l_u * d_u, l_v * d_v, area))
        return float(ke), f.T

    ke0, T0 = parts(st)
    ke1, T1 = parts(st1)
    heat = constants.c_pd * float(jnp.sum(w * (T1 - T0)))
    if accel != 0.0:
        return heat, ke1 - ke0, float(jnp.sum(w))
    # energy change as a field difference (no cancellation against c_pd*T)
    return (ke1 - ke0) + heat, ke1 - ke0, float(jnp.sum(w))


@pytest.mark.parametrize("coord_name", ["hybrid", "sigma"])
@pytest.mark.parametrize("damping", sorted(_FINITE))
def test_finite_step_damping_conserves_total_energy(monkeypatch, damping,
                                                    coord_name):
    """A full SSP-RK3 step at dt = 300 s of strong damping alone keeps the
    discrete total energy to round-off.  The stage-wise heat alone (the
    pre-fix code) left |dE/W| 2e-4 - 3e-3 here (W the KE the step removes;
    0.45-0.54 J/kg for the sponge: RK truncation of the quadratic KE),
    so this fails on it."""
    dE, W, mass = _isolated_damping_step(monkeypatch, _FINITE[damping], True,
                                         coord_name)
    assert W < 0.0
    assert abs(dE) / abs(W) < 1e-11, (dE / abs(W), dE / mass)
    dE_off, W_off, _ = _isolated_damping_step(
        monkeypatch, _FINITE[damping], False, coord_name)
    assert abs(dE_off / W_off - 1.0) < 1e-12   # off: the whole KE is lost


@pytest.mark.parametrize("integrator", ["ssp_rk3_scan", "rk4", "ssp_rk54"])
def test_finite_step_closure_any_integrator(monkeypatch, integrator):
    """The closure is integrator-agnostic (aux leaves are blended exactly
    like the state)."""
    dE, W, _ = _isolated_damping_step(monkeypatch, _FINITE["sponge"], True,
                                      "hybrid", integrator=integrator)
    assert W < 0.0
    assert abs(dE) / abs(W) < 1e-11, dE / abs(W)


@pytest.mark.parametrize("rate", [1.0e-6, 1.0e-3])
def test_fp32_storage_loss_bound(monkeypatch, rate):
    """Pure fp32 STORAGE (codex HIGH 2; author + codex vote: accept the
    intrinsic loss, no new prognostic leaf, no fixer): every rounding of the
    absolute T in the SSP-RK3 update (axpy + increment blend per stage, the
    closure add; ~3.7 half-ulps with the blend weights) can drop heat below
    an ulp of T, so a step's energy error is bounded by the c_pd*T fp32
    resolution, |dE|/M <= 2 c_pd ulp(T) (+ the fp32 KE rounding; ulp at the
    largest T any stage rounds), and
    NOT by the heat itself (a weak sponge's whole heat is far below it, a
    strong one's far above).  ``mixed_fp64_storage`` (fp64 state, fp32
    kernels -- the existing remedy) closes the same step to round-off."""
    import jax.numpy as jnp
    from legoesm import constants
    kw = dict(A_h=0.0, sponge_coeff=rate, sponge_width_m=60000.0)
    _, _, _, T, _, _ = _random_state(3)
    # spacing bound over every rounded stage value (a stage may cross a
    # power of two; the heat here is << 1 % of T, codex r3)
    ulp = float(np.spacing(np.float32(1.01 * np.max(np.asarray(T)))))
    set_policy(PrecisionPolicy.fp32())
    dE, W, mass = _isolated_damping_step(monkeypatch, kw, True, "hybrid",
                                         state_dtype=jnp.float32)
    assert abs(dE) / mass <= 2.0 * constants.c_pd * ulp + 1e-6 * abs(W) / mass
    set_policy(PrecisionPolicy.mixed_fp64_storage())
    dE64, W64, mass = _isolated_damping_step(monkeypatch, kw, True, "hybrid")
    assert abs(dE64) < 1e-9 * abs(W64), dE64 / abs(W64)


@pytest.mark.parametrize("damping", ["sponge", "del4+sponge+polar"])
def test_forced_damping_heat_matches_coupled_work(monkeypatch, damping):
    """Damping WITH a non-damping forcing (codex r2 HIGH): the step's heat
    must converge to the coupled damping work -int D.u dt at second order.
    The endpoint KE gap K(u1) - K(u1 - dD) charges the damping the whole
    forcing x damping cross term (first order); the trapezoidal partition
    dD . (u0 + u1)/2 splits it (second order; in a face whose wind reverses
    within the step its share can still be ~0 or slightly negative: that
    is the damping's share of the discrete KE change there, codex r4).
    Reference: the same model at dt = 10 s (30 steps).  Measured (sponge):
    A = -0.01 m/s^2 (A dt = 3 m/s): trapezoid |rel| 2.2e-4, endpoint
    3.3e-3; A = -0.1 m/s^2 (A dt = 30 m/s, reverses part of the 20 m/s
    winds): error ratio dt 300 / 150 s = 4.0 trapezoid, 1.6 endpoint
    (del4+sponge+polar: 4.2 vs 1.6)."""
    kw = _FINITE[damping]

    def rel(accel, dt):
        H, _, _ = _isolated_damping_step(monkeypatch, kw, True, "hybrid",
                                         accel=accel, dt=dt,
                                         n_steps=int(300.0 / dt))
        H_ref, _, _ = _isolated_damping_step(monkeypatch, kw, True, "hybrid",
                                             accel=accel, dt=10.0,
                                             n_steps=30)
        assert H_ref > 0.0
        return H / H_ref - 1.0
    if damping == "sponge":   # (del4 near its stability cap: stiff)
        assert abs(rel(-0.01, 300.0)) < 1e-3
    e300, e150 = rel(-0.1, 300.0), rel(-0.1, 150.0)
    assert abs(e300 / e150) > 3.0, (e300, e150)    # second order


# ---------------------------------------------------------------------------
# Energy fixer x frictional heating (codex merge review MEDIUM, 2026-11-29):
# with a native face carry the fixer measures the window in the TRiSK norm
# the heating returns, so a damping-only step's local heat survives it.
# ---------------------------------------------------------------------------

def _damping_only_fixer_step(monkeypatch, energy_pre_mode, fixer=True):
    """One real model step (as83 default, hybrid = fixed lid, del-2 damping
    alone) on random grid-scale face winds.  ``energy_pre_mode``: "none" (the
    face carry's TRiSK window) or "cell" (the cell-centre view of the face
    carry as energy_pre, the pre-fix driver behaviour).  Returns (T0, T1)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    grid, u, v, T, p_s, phis = _random_state(5)
    coord = _coord("hybrid")

    def dissipation_only(s, grid_, sc, cfg, *, geom_pads=None, dt=None,
                         vertical_form=None):
        z = jnp.zeros_like
        def diss(c):
            return M.latlon_dissipation(
                z(s.u), z(s.v), z(s.T), s.u, s.v, s.T, s.p_s, grid_, sc, c,
                dt, True)
        du, dv, dT = diss(cfg)
        dT = dT - diss(cfg._replace(frictional_heating=False))[2]
        return (du, M.latlon_pole_bc(dv, cfg), dT, z(s.p_s),
                {k: z(q) for k, q in s.tracers.items()})
    monkeypatch.setattr(M, "cgrid_latlon_pe_tendencies", dissipation_only)
    cfg = _cfg(True, fix_mass=False, energy_fixer=fixer, A_h=2.0e6)
    m = M.CGridLatLonPrimitiveEquationModel(grid, coord, cfg, dt=300.0)
    assert m.config.vertical_form.startswith("as83")
    st = M.CGridLatLonHydrostaticState(u=u, v=v, T=T, p_s=p_s, phis=phis,
                                       tracers={})
    ep = None
    if energy_pre_mode == "cell":
        ep = (T, M._face_to_cell_u(u), M._face_to_cell_v(v), p_s, phis)
    st1, _ = m._step_cgrid_impl(st, 300.0, energy_pre=ep)
    return np.asarray(T), np.asarray(st1.T)


def test_damping_heat_survives_the_energy_fixer(monkeypatch):
    """Face-norm window (energy_pre=None): the fixer adds ~nothing on top of
    the heating (the damping+heating step already closes the TRiSK energy).
    Non-vacuity: the former cell-centre window of the same face carry cools
    a sizeable fraction of the heat back out globally."""
    T0, T_nofix = _damping_only_fixer_step(monkeypatch, "none", fixer=False)
    _, T_none = _damping_only_fixer_step(monkeypatch, "none")
    _, T_cell = _damping_only_fixer_step(monkeypatch, "cell")
    heat = np.abs(T_nofix - T0).mean()
    assert heat > 0.0
    assert np.abs(T_none - T_nofix).max() < 1e-9 * heat, (
        np.abs(T_none - T_nofix).max() / heat)
    assert np.abs(T_cell - T_nofix).mean() > 0.05 * heat, (
        np.abs(T_cell - T_nofix).mean() / heat)


def test_driver_fixer_window_is_the_face_norm_for_a_face_carry():
    """The operator-split driver hands the fixer ``energy_pre=None`` (TRiSK
    window) for a native face carry under as83, and keeps the cell-centre
    window for a cell-centre carry and for the legacy form."""
    import types
    from legoesm.driver.sharded_operator_split_step import _fixer_energy_pre
    carry = types.SimpleNamespace(T=1, p_s=2, phis=3)
    def model(form):
        return types.SimpleNamespace(config=types.SimpleNamespace(
            vertical_form=form))
    assert _fixer_energy_pre(model("as83"), True, carry, 4, 5) is None
    assert _fixer_energy_pre(model("as83_logmean"), True, carry, 4, 5) is None
    assert _fixer_energy_pre(model("as83"), False, carry, 4, 5) == (1, 4, 5, 2, 3)
    assert _fixer_energy_pre(model("legacy"), True, carry, 4, 5) == (1, 4, 5, 2, 3)


@pytest.mark.parametrize("form, heating, match", [
    ("auto", True, "vertical_form='legacy'.*frictional_heating=False"),
    ("legacy", True, "frictional heating.*frictional_heating=False"),
    ("as83", False, "Arakawa-Suarez.*vertical_form='legacy'"),
])
def test_rich_geometry_refused_at_construction(form, heating, match):
    """A real stored-metric grid (Cartesian beta-plane): the model refuses at
    construction with the explicit opt-outs it needs (codex merge review
    MEDIUM) instead of failing in the first tendency / heating call; the full
    fallback (legacy + heating off) builds and steps; the heating flag is
    accepted when no damping is active (inert)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    from legoesm.grids.latlon import create_beta_plane_cgrid_geometry
    from legoesm.grids.operators_latlon_cgrid import reads_stored_vface_metric
    nj, ni, nl = 12, 16, 6
    grid = create_beta_plane_cgrid_geometry(nj, ni, dx_m=1.0e5, f0=1.0e-4,
                                            beta=1.0e-11)
    assert reads_stored_vface_metric(grid)
    coord = _coord("hybrid", nl)
    with pytest.raises(ValueError, match=match):
        M.CGridLatLonPrimitiveEquationModel(
            grid, coord, _cfg(heating, vertical_form=form, A_h=1.0e5))
    M.CGridLatLonPrimitiveEquationModel(
        grid, coord, _cfg(True, vertical_form="legacy", A_h=0.0))
    m = M.CGridLatLonPrimitiveEquationModel(
        grid, coord, _cfg(False, vertical_form="legacy", A_h=1.0e5))
    st = M.CGridLatLonHydrostaticState(
        u=jnp.ones((nj, ni + 1, nl)), v=jnp.zeros((nj + 1, ni, nl)),
        T=jnp.full((nj, ni, nl), 260.0), p_s=jnp.full((nj, ni), 1.0e5),
        phis=jnp.zeros((nj, ni)), tracers={})
    st1, _ = m._step_cgrid_impl(st, 60.0)
    assert bool(jnp.all(jnp.isfinite(st1.T)))


def test_rich_geometry_physics_lift_known_gap():
    """#2862 vote D7 (author B / codex A / GLM B): on a stored-metric grid the
    physics wind lift has no face-KE metrics, so it warns and returns zero
    heating (KNOWN NON-CONSERVING), but still lifts momentum mass-weighted
    and runs (no NotImplementedError from the KE helper)."""
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm import primitive_eq_latlon_cgrid as M
    from legoesm.grids.latlon import create_beta_plane_cgrid_geometry
    from legoesm.grids.operators_latlon_cgrid import interp_cell_to_uface
    nj, ni, nl = 12, 16, 6
    grid = create_beta_plane_cgrid_geometry(nj, ni, dx_m=1.0e5, f0=1.0e-4,
                                            beta=1.0e-11)
    coord = _coord("hybrid", nl)
    m = M.CGridLatLonPrimitiveEquationModel(
        grid, coord, _cfg(False, vertical_form="legacy", A_h=1.0e5))
    p_s = 1.0e5 + 500.0 * jnp.sin(jnp.arange(ni))[None, :] * jnp.ones((nj, 1))
    du_c = (jnp.cos(jnp.arange(ni))[None, :, None]
            * jnp.ones((nj, ni, nl)) * jnp.linspace(1.0, -1.0, nl))
    with pytest.warns(UserWarning, match="WITHOUT the face-KE heating"):
        du, dv, dT = m.lift_wind_increment(
            du_c, jnp.zeros_like(du_c), jnp.zeros((nj, ni + 1, nl)),
            jnp.zeros((nj + 1, ni, nl)), p_s)
    assert float(jnp.max(jnp.abs(dT))) == 0.0
    dp = coord.layer_thickness_dp(p_s)
    want = interp_cell_to_uface(du_c * dp) / interp_cell_to_uface(dp)
    assert float(jnp.max(jnp.abs(du - want))) < 1e-12
    assert float(jnp.max(jnp.abs(du - interp_cell_to_uface(du_c)))) > 1e-6
