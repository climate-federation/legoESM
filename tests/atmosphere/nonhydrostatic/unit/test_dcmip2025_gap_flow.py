"""DCMIP-2025 gap flow as published (Andrews et al. 2026, GMD 19, 12089; #3119)."""
from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
    MPASCompressibleEulerConfig, MPASCompressibleEulerModel, cross_surface_velocity)
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
    DCMIP2025_GAP_FLOW_PARAMS as P, dcmip2025_gap_flow_orography,
    dcmip2025_gap_flow_z_half, isothermal_solid_body_pressure, isothermal_theta_ref)
from legoesm.atmosphere.idealized.dcmip2025_tc2_mpas import (
    dcmip2025_gap_flow_damping, dcmip2025_gap_flow_init_mpas)
from legoesm.grids.vertical import compute_reference_state
from legoesm.grids.voronoi import create_voronoi_mesh

RADIUS = constants.R_earth / P["small_earth_factor"]


@pytest.fixture(autouse=True)
def _fp64(float64):
    pass


def _case(**params):
    return dcmip2025_gap_flow_init_mpas(create_voronoi_mesh(4), params)


def test_orography_has_the_published_height_and_widths():
    """The extents are full widths at 10 % height; the gap is centred on the equator."""
    z = lambda x, y: float(dcmip2025_gap_flow_orography(  # noqa: E731
        jnp.asarray(y / RADIUS), jnp.asarray(np.pi + x / RADIUS), RADIUS, P)) / P["h0"]
    assert P["h0"] == 1500.0 and z(0.0, 0.0) == 0.0
    np.testing.assert_allclose(z(0.0, 80.0e3), 1.0, atol=0.01)      # the crest
    np.testing.assert_allclose(z(20.0e3, 80.0e3), 0.1 * z(0.0, 80.0e3), rtol=1e-12)
    np.testing.assert_allclose(z(0.0, 150.0e3), 0.1, rtol=1e-12)    # outer end
    np.testing.assert_allclose(z(0.0, 25.0e3), 0.9, rtol=1e-6)      # edge of the gap
    assert z(-15.0e3, -40.0e3) == pytest.approx(z(15.0e3, 40.0e3), rel=1e-12)
    # one mountain only, also across the date line
    assert float(dcmip2025_gap_flow_orography(
        jnp.asarray(80.0e3 / RADIUS), jnp.asarray(0.0), RADIUS, P)) == 0.0


def test_levels_follow_the_published_rule():
    dz = np.diff(np.asarray(dcmip2025_gap_flow_z_half(P))[::-1])
    assert dz.size == 57                                            # the paper's count
    np.testing.assert_allclose(dz[:10], 100.0, rtol=1e-12)          # up to 1 km
    np.testing.assert_allclose(dz[10], 100.0 ** 1.01679, rtol=1e-12)
    np.testing.assert_allclose(dz[11], dz[10] ** 1.01679, rtol=1e-12)
    assert np.all(np.diff(dz) > -1e-9) and dz[-1] == pytest.approx(500.0)
    assert 20000.0 <= dz.sum() < 20500.0


def test_an_anchor_at_the_profile_temperature_gives_the_isothermal_atmosphere():
    z = dcmip2025_gap_flow_z_half(P)
    exact = np.exp(-constants.g * np.asarray(z) / (constants.R_d * P["T0"]))
    for anchor, limit in ((P["T0"], 1e-3), (250.0, None)):
        _, _, exner = compute_reference_state(
            z, isothermal_theta_ref(T0=P["T0"]), T_anchor=anchor)
        error = np.abs(np.asarray(exner) ** (constants.c_pd / constants.R_d) / exact - 1.0).max()
        assert error < limit if limit else error > 0.2, (anchor, error)


@pytest.mark.parametrize("rotating", [True, False])
def test_initial_state_is_the_published_isothermal_balance(rotating):
    state, hc, tm, mesh, base = _case(rotating=rotating)
    omega = constants.Omega * P["small_earth_factor"] * rotating
    np.testing.assert_allclose(mesh.radius, RADIUS)
    rho = base.rho + state.rho_prime.data
    theta = base.theta + state.theta_prime.data
    p = constants.p_ref * (constants.R_d * rho * theta / constants.p_ref) ** (
        constants.c_pd / constants.c_vd)
    np.testing.assert_allclose(p / (rho * constants.R_d), 288.0, rtol=1e-12)
    np.testing.assert_allclose(p, isothermal_solid_body_pressure(
        mesh.latCell[:, None], tm.z_full_3d, mesh.radius, omega, P), rtol=1e-12)
    # the ground w is the one the core itself derives from the wind
    _, w_ground, _ = cross_surface_velocity(
        state.u.data, state.w.data, rho, tm.z_half_3d, hc.dz, mesh)
    assert float(jnp.max(jnp.abs(w_ground))) > 0.1
    np.testing.assert_allclose(state.w.data[:, -1], w_ground, rtol=0, atol=1e-13)
    # Eq. 2: at sea level the pressure of the poles is 1000 hPa and rises towards
    # the equator by exp(u0 (u0 + 2 Omega a) / (2 R T))
    at = lambda lat: float(isothermal_solid_body_pressure(lat, 0.0, RADIUS, omega, P))  # noqa: E731
    np.testing.assert_allclose(at(np.pi / 2), 1.0e5, rtol=1e-12)
    np.testing.assert_allclose(np.log(at(0.0) / 1.0e5), 10.0 * (
        10.0 + 2.0 * omega * RADIUS) / (2.0 * constants.R_d * 288.0), rtol=1e-10)


@pytest.mark.parametrize("rotating", [True, False])
def test_without_the_mountain_the_wind_is_steady(rotating):
    """The pressure balances the wind: without orography and damping the wind keeps
    its value to the mesh's truncation error; without the balance it does not."""
    state, hc, tm, mesh, base = _case(rotating=rotating, h0=0.0)
    model = MPASCompressibleEulerModel(mesh, hc, tm, MPASCompressibleEulerConfig(
        n_acoustic_substeps=30, sponge_coeff=0.0, fix_mass=False), base_state=base)

    def change(s):
        s0 = s
        for _ in range(20):
            s = model.step(s, 6.0)
        return float(jnp.sqrt(jnp.mean((s.u.data - s0.u.data) ** 2)))

    unbalanced = state._replace(
        rho_prime=state.rho_prime.replace(data=0.0 * state.rho_prime.data),
        theta_prime=state.theta_prime.replace(data=0.0 * state.theta_prime.data))
    steady, moving = change(state), change(unbalanced)
    print("rms wind change after 120 s, balanced / not:", steady, moving)
    # m/s; measured 0.0026 and 0.89, without rotation 0.00017 and 0.0095
    limit = 0.005 if rotating else 0.0005
    assert steady < limit and moving > 10.0 * limit


def test_damping_is_the_published_one_and_acts_on_the_horizontal_wind_only():
    state, _, tm, mesh, _ = _case()
    damping = dcmip2025_gap_flow_damping(state, mesh, tm)
    moved = state._replace(u=state.u.replace(data=state.u.data + 3.0),
                           w=state.w.replace(data=state.w.data + 1.0),
                           theta_prime=state.theta_prime.replace(data=state.theta_prime.data + 1.0))
    t = damping(moved)
    rate = -np.asarray(t.du_dt.data) / 3.0                          # towards the initial wind
    c1, c2 = mesh.cellsOnEdge
    z = np.asarray(0.5 * (tm.z_full_3d[c1] + tm.z_full_3d[c2]))
    want = np.where(z > 10.0e3, np.sin(0.5 * np.pi * (z - 10.0e3) / 10.0e3) ** 2 / 100.0, 0.0)
    np.testing.assert_allclose(rate, want, atol=1e-14)
    assert rate.max() > 0.0099 and np.all(rate[z < 10.0e3] == 0.0)
    for name in ("dw_dt", "dtheta_prime_dt", "drho_prime_dt", "dphis_dt", "dtracers_dt"):
        assert not np.any(np.asarray(getattr(t, name).data)), name
    assert not np.any(np.asarray(damping(state).du_dt.data))


def test_the_model_applies_the_damping():
    """Twice the initial wind: one step takes off k dt of the surplus above 10 km
    and nothing far below it."""
    state, hc, tm, mesh, base = _case(h0=0.0)
    model = MPASCompressibleEulerModel(mesh, hc, tm, MPASCompressibleEulerConfig(
        n_acoustic_substeps=30, sponge_coeff=0.0, fix_mass=False), base_state=base)
    u0, dt = state.u.data, 6.0
    twice = state._replace(u=state.u.replace(data=2.0 * u0))
    damped, free = (model.step(twice, dt, physics_fn=f).u.data
                    for f in (dcmip2025_gap_flow_damping(state, mesh, tm), None))
    lost = np.asarray(jnp.sum((free - damped) * u0, 0) / jnp.sum(u0 * u0, 0))
    z = np.asarray(tm.z_full_3d[0])
    k = np.where(z > 10.0e3, np.sin(0.5 * np.pi * (z - 10.0e3) / 10.0e3) ** 2 / 100.0, 0.0)
    assert k.max() * dt > 0.059
    np.testing.assert_allclose(lost, k * dt, rtol=0, atol=0.003)


def test_the_case_runs_over_the_mountain_and_keeps_its_dry_mass():
    state, hc, tm, mesh, base = _case()
    assert 900.0 < float(jnp.max(tm.z_s)) <= 1500.0
    model = MPASCompressibleEulerModel(mesh, hc, tm, MPASCompressibleEulerConfig(
        n_acoustic_substeps=30, sponge_coeff=0.0, fix_mass=False), base_state=base)
    damping = dcmip2025_gap_flow_damping(state, mesh, tm)
    out = state
    for _ in range(5):
        out = model.step(out, 6.0, physics_fn=damping)
    m0, m1 = (float(model.compute_dry_mass(s)) for s in (state, out))
    assert abs(m1 / m0 - 1.0) < 1e-13
    assert 0.01 < float(jnp.max(jnp.abs(out.u.data - state.u.data))) < 20.0
