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
    removes, placed cell by cell and not re-filtered (codex r1 HIGH, r2
    MEDIUM): a k = 1 (kept) + k = 6 (removed) zonal wind in the polar rows,
    damped by the top sponge only, with a tracer (tracer-mass RK wrapper).
    One small RK3 step:
    (a) budget: heat energy H = E(heat on) - E(heat off) cancels the damping
        work W = KE(damping, heat off) - KE(no damping) to O(dt);
    (b) placement: T(heat on) - T(heat off) = dt * heat of the filtered
        damping increment, cellwise; the same heat passed through the dT
        filter, or heat of the raw increment, misses by > 10 %."""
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
    want = dt * np.asarray(latlon_frictional_heating(st64.u, st64.v, F_u, F_v,
                                                     grid))
    scale = np.abs(want).max()
    assert scale > 0.0
    np.testing.assert_allclose(dT_step, want, rtol=0, atol=1e-3 * scale)
    refiltered = dt * np.asarray(fourier_filter_3d(
        jnp.asarray(want / dt), grid, m._polar_mask))
    assert np.abs(refiltered - want).max() > 0.1 * scale
    raw = dt * np.asarray(latlon_frictional_heating(st64.u, st64.v, D_u, D_v,
                                                    grid))
    assert np.abs(raw - want).max() > 0.1 * scale


def jax_tree_f64(st):
    import jax
    import jax.numpy as jnp
    return jax.tree.map(lambda x: jnp.asarray(x, jnp.float64), st)
