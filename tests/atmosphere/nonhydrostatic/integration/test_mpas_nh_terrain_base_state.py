"""MPAS NH terrain (MPAS-A design): physical-height base state and its guards."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import pytest

from legoesm.core.operators_voronoi import mpas_advection_coefficients
from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
    MPASCompressibleEulerConfig,
    MPASCompressibleEulerModel,
    cross_surface_velocity,
)
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import isothermal_theta_ref
from legoesm.grids.vertical import (
    compute_base_state_3d,
    compute_terrain_metric,
    create_height_coordinate,
)
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import (
    legoesm_tc2_init_mpas,
)

THETA = isothermal_theta_ref(T0=250.0)


@pytest.mark.parametrize("nlev", [20, 48, 88])
def test_flat_base_state_reproduces_1d_reference_exactly(nlev):
    hc = create_height_coordinate(nlev, 30000.0, THETA)
    tm = compute_terrain_metric(jnp.zeros(4), hc)
    b = compute_base_state_3d(hc, tm, THETA)
    for got, ref in ((b.theta, hc.theta_ref), (b.rho, hc.rho_ref),
                     (b.exner, hc.exner_ref)):
        assert bool(jnp.all(got == ref[None, :]))


def test_base_state_refuses_a_different_reference_profile():
    hc = create_height_coordinate(20, 30000.0, THETA)
    tm = compute_terrain_metric(jnp.array([0.0, 1000.0]), hc)
    with pytest.raises(ValueError, match="do not reproduce"):
        compute_base_state_3d(hc, tm, isothermal_theta_ref(T0=260.0))


def test_base_state_refuses_surface_anchored_reference_with_terrain():
    hc = create_height_coordinate(20, 30000.0, THETA, p_sfc=100000.0)
    tm = compute_terrain_metric(jnp.array([0.0, 1000.0]), hc)
    with pytest.raises(ValueError, match="do not reproduce"):
        compute_base_state_3d(hc, tm, THETA)
    with pytest.raises(ValueError, match="below the terrain"):
        compute_base_state_3d(hc, tm, THETA, p_sfc=100000.0)


def test_model_refuses_terrain_without_base_state():
    state, hc, tm, mesh, base = legoesm_tc2_init_mpas(
        create_voronoi_mesh(3), n_levels=10, subcase="b")
    assert float(jnp.max(tm.z_s)) > 100.0
    with pytest.raises(ValueError, match="base state"):
        MPASCompressibleEulerModel(mesh, hc, tm, MPASCompressibleEulerConfig())


def test_terrain_step_gradient_is_finite_and_nonzero():
    state, hc, tm, mesh, base = legoesm_tc2_init_mpas(
        create_voronoi_mesh(3), n_levels=10, subcase="b")
    model = MPASCompressibleEulerModel(
        mesh, hc, tm,
        MPASCompressibleEulerConfig(n_acoustic_substeps=4, fix_mass=False),
        base_state=base)

    def loss(theta_p):
        s = state._replace(theta_prime=state.theta_prime.replace(data=theta_p))
        out = model.step(s, 2.0)
        return jnp.sum(out.u.data ** 2) + jnp.sum(out.w.data ** 2)

    grad = jax.grad(loss)(state.theta_prime.data + 0.1)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.max(jnp.abs(grad))) > 0.0


def test_model_refuses_terrain_with_fewer_than_three_levels():
    mesh = create_voronoi_mesh(3)
    hc = create_height_coordinate(2, 30000.0, THETA)
    tm = compute_terrain_metric(
        1000.0 * (mesh.lonCell > jnp.pi).astype(jnp.float64), hc)
    base = compute_base_state_3d(hc, tm, THETA)
    with pytest.raises(ValueError, match=">= 3 levels"):
        MPASCompressibleEulerModel(
            mesh, hc, tm, MPASCompressibleEulerConfig(), base_state=base)


def test_cross_surface_velocity_is_w_on_flat_terrain():
    mesh = create_voronoi_mesh(3)
    hc = create_height_coordinate(6, 30000.0, THETA)
    tm = compute_terrain_metric(jnp.zeros(mesh.nCells), hc)
    key = jax.random.PRNGKey(0)
    u = jax.random.normal(key, (mesh.nEdges, 6))
    w = jax.random.normal(key, (mesh.nCells, 7)).at[:, (0, -1)].set(0.0)
    rho = jnp.broadcast_to(hc.rho_ref, (mesh.nCells, 6))
    omega, w_sfc, P = cross_surface_velocity(u, w, rho, tm.z_half_3d, hc.dz, mesh)
    assert bool(jnp.all(P == 0.0)) and bool(jnp.all(w_sfc == 0.0))
    assert bool(jnp.all(omega == w))


def test_flat_tendency_and_acoustic_jit_with_default_terrain_flag():
    """terrain=None is derived from the concrete z_s outside the trace."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        mpas_acoustic_substeps, mpas_compressible_euler_slow_tendencies)
    from legoesm.timestepping.split_explicit import SplitExplicitConfig
    state, hc, tm, mesh, base = legoesm_tc2_init_mpas(
        create_voronoi_mesh(3), n_levels=10, subcase="b",
        params={"mountain_h0": 0.0})
    assert float(jnp.max(jnp.abs(tm.z_s))) == 0.0
    state = state._replace(u=state.u.replace(data=state.u.data.astype(jnp.float64)))
    cfg = MPASCompressibleEulerConfig()
    coefs = mpas_advection_coefficients(mesh)
    f = jax.jit(lambda s: mpas_compressible_euler_slow_tendencies(
        s, mesh, hc, tm, cfg, theta_coefs=coefs).du_dt.data)
    assert bool(jnp.all(jnp.isfinite(f(state))))
    a = jax.jit(lambda s: mpas_acoustic_substeps(
        s, None, 1.0, 1, SplitExplicitConfig(), hc, tm, cfg, mesh, coefs).w.data)
    assert bool(jnp.all(jnp.isfinite(a(state))))
    # Metric as a traced jit ARGUMENT: terrain path, equal to the flat path.
    g = jax.jit(lambda s, m: mpas_compressible_euler_slow_tendencies(
        s, mesh, hc, m, cfg, theta_coefs=coefs).du_dt.data)
    assert bool(jnp.all(g(state, tm) == f(state)))



def _tc2b(level, **params):
    return legoesm_tc2_init_mpas(
        create_voronoi_mesh(level), n_levels=30, subcase="b", params=params)


def test_resting_atmosphere_over_mountain_stays_at_rest():
    """Physically resting, hydrostatic atmosphere over the 2 km TC2b
    mountain whose theta follows the 280 K isothermal profile (the base
    state follows the 250 K one); both are uniform at constant physical z.  Measured max|u| after 150 x 6 s steps:
    0.020 m/s; without the slope term 6.1; before the MPAS-A port 21.
    Limit 0.1 m/s (user 2026-10-24)."""
    state, hc, tm, mesh, base = _tc2b(4, u0=0.0)
    theta_fn = isothermal_theta_ref(T0=280.0)
    hc_phys = create_height_coordinate(hc.n_levels, hc.H, theta_fn)
    assert bool(jnp.all(hc_phys.z_full == hc.z_full))
    phys = compute_base_state_3d(
        hc_phys, compute_terrain_metric(tm.z_s, hc_phys), theta_fn)
    state = state._replace(
        theta_prime=state.theta_prime.replace(data=phys.theta - base.theta),
        rho_prime=state.rho_prime.replace(data=phys.rho - base.rho))
    dx = float(jnp.sqrt(4 * jnp.pi * mesh.radius ** 2 / mesh.nCells))
    model = MPASCompressibleEulerModel(
        mesh, hc, tm,
        MPASCompressibleEulerConfig(
            n_acoustic_substeps=20, sponge_width=15000.0,
            sponge_coeff=1.0 / (0.1 * 86400.0),
            nu_del4=dx ** 4 / (12.0 * 3600.0), fix_mass=False),
        base_state=base)
    for _ in range(150):
        state = model.step(state, 6.0)
    assert float(jnp.max(jnp.abs(state.u.data))) < 0.1


def test_ground_w_matches_analytic_upslope_wind():
    """Ground w (u.grad z_s, MPAS-A zb projection) vs jax.grad of the TC2b
    mountain under the 20 m/s eastward init wind, cells with z_s > 200 m.
    Measured max relative error 15.6 / 4.1 / 0.99 % at dx 22 / 11 / 5.6 km.
    Limit 6 % at 11 km (user 2026-10-24)."""
    from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import (
        LEGOESM_TC2_PARAMS, _gaussian_mountain_mpas,
    )
    p = LEGOESM_TC2_PARAMS
    state, hc, tm, mesh, base = _tc2b(5)

    def z_s(lat, lon):
        return _gaussian_mountain_mpas(
            lat, lon, mesh.radius, p["mountain_h0"], p["mountain_d"],
            p["mountain_lat"], p["mountain_lon"])

    exact = p["u0"] / mesh.radius * jax.vmap(
        jax.grad(z_s, argnums=1))(mesh.latCell, mesh.lonCell)
    sel = tm.z_s > 200.0
    # w is on half levels top-to-bottom: w[:, -1] is the ground.
    err = jnp.max(jnp.abs(state.w.data[:, -1] - exact)[sel])
    assert float(err / jnp.max(jnp.abs(exact))) < 0.06


def test_flat_step_with_base_state_is_bitwise_the_1d_path():
    """Flat terrain: passing the (broadcast) base state changes nothing."""
    state, hc, tm, mesh, base = legoesm_tc2_init_mpas(
        create_voronoi_mesh(3), n_levels=48, subcase="b",
        params={"mountain_h0": 0.0})
    cfg = MPASCompressibleEulerConfig(n_acoustic_substeps=4, fix_mass=False)
    a = MPASCompressibleEulerModel(mesh, hc, tm, cfg).step(state, 5.0)
    b = MPASCompressibleEulerModel(mesh, hc, tm, cfg,
                                   base_state=base).step(state, 5.0)
    for f in ("u", "w", "theta_prime", "rho_prime"):
        assert bool(jnp.all(getattr(a, f).data == getattr(b, f).data)), f


def test_traced_terrain_metric_takes_the_terrain_path():
    """Non-flat metric as a jit argument == explicit terrain=True (the slope
    pressure force acts on u in the acoustic loop)."""
    from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
        mpas_acoustic_substeps)
    from legoesm.timestepping.split_explicit import SplitExplicitConfig
    state, hc, tm, mesh, base = legoesm_tc2_init_mpas(
        create_voronoi_mesh(3), n_levels=10, subcase="b")
    hc3 = hc._replace(rho_ref=base.rho, theta_ref=base.theta,
                      exner_ref=base.exner)
    cfg = MPASCompressibleEulerConfig()
    state = state._replace(
        u=state.u.replace(data=state.u.data.astype(jnp.float64)),
        theta_prime=state.theta_prime.replace(data=state.theta_prime.data + 0.5))
    coefs = mpas_advection_coefficients(mesh)

    def tend(m, terrain=None):
        out = mpas_acoustic_substeps(
            state, None, 1.0, 1, SplitExplicitConfig(), hc3, m, cfg, mesh,
            coefs, terrain=terrain)
        return out.u.data - state.u.data

    # All three compiled, so only the path selection differs.
    traced = jax.jit(tend)(tm)
    on = jax.jit(lambda m: tend(m, True))(tm)
    off = jax.jit(lambda m: tend(m, False))(tm)
    assert float(jnp.max(jnp.abs(on - off))) > 1e-6
    assert bool(jnp.all(traced == on))


def test_base_state_differentiable_in_terrain_height():
    hc = create_height_coordinate(10, 30000.0, THETA)

    def f(h):
        tm = compute_terrain_metric(h * jnp.array([0.0, 1.0]), hc)
        return jnp.sum(compute_base_state_3d(hc, tm, THETA).rho)

    g = jax.grad(f)(500.0)
    assert bool(jnp.isfinite(g)) and float(jnp.abs(g)) > 0.0
    assert bool(jnp.allclose(jax.jit(jax.grad(f))(500.0), g, rtol=1e-12))
    assert bool(jnp.allclose(jax.jit(f)(500.0), f(500.0), rtol=1e-14))
