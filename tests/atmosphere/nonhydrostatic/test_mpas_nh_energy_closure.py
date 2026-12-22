"""MPAS NH core: total energy closes every step.

Budget: E(after) - E(before) - (work done by physics) = 0 to round-off, with
damping, moisture, terrain and the dry-mass fixer on.  E is recomputed here in
NumPy with exact summation, not with the model's own routine.
"""

from __future__ import annotations

from math import fsum

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm import constants as c
from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d
from legoesm.core.state import MPASNonHydrostaticTendencies
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a

DAMPED = {"sponge_coeff": 0.02, "sponge_width": 15000.0, "nu_del2": 1.0e4,
          "energy_fixer": True}


def _energy(model, s):
    """Per-cell total energy [J] (flattened, for exact differences)."""
    hc, tm = model._hc_dyn, model.terrain_metric
    f = lambda x: np.asarray(x, np.float64)  # noqa: E731
    rho, th = f(hc.rho_ref) + f(s.rho_prime.data), f(hc.theta_ref) + f(s.theta_prime.data)
    q, load = 0.0, 0.0
    if s.tracers.data.shape[-1] and model.config.water_vapour_slot is not None:
        q = f(s.tracers.data[..., 0])
        load = f(s.tracers.data).sum(-1)
    th_m = th * (1.0 + c.R_v / c.R_d * q)
    p = c.p_ref * (c.R_d * rho * th_m / c.p_ref) ** (c.c_pd / c.c_vd)
    zh, w = f(tm.z_half_3d), f(s.w.data)
    ke = f(kinetic_energy_cell_3d(s.u.data, model.mesh)) + 0.25 * (
        w[:, 1:] ** 2 + w[:, :-1] ** 2)
    vol = f(model.mesh.areaCell)[:, None] * f(tm.jacobian)[:, None] * f(hc.dz)
    return (vol * (rho * (1.0 + load) * (ke + c.g * 0.5 * (zh[:, 1:] + zh[:, :-1]))
                   + p * c.c_vd / c.R_d)).ravel()


def _change(model, a, b):
    ea, eb = _energy(model, a), _energy(model, b)
    return fsum(np.concatenate([eb, -ea])) / fsum(ea)


def _run(model, state, steps=20, **kw):
    for _ in range(steps):
        state = model.step(state, 6.0, **kw)
    return state


def _wet(state):
    q = jnp.zeros((*state.rho_prime.data.shape, 2), jnp.float64)
    q = q.at[..., 0].set(1e-2 + 1e-4 * state.theta_prime.data).at[..., 1].set(1e-3)
    return state._replace(tracers=state.tracers.replace(data=q))


@pytest.mark.parametrize("wet", [False, True])
@pytest.mark.parametrize("extra", [
    {}, {"outer_integrator": "ssp_rk34"},
    {"fix_mass": True, "anchor_mass_to_initial": True}])
def test_energy_closes_over_mountain_with_damping(wet, extra):
    rel = {}
    for on in (True, False):
        model, state = _tc2a(3, 12, cfg={**DAMPED, "condensate_slots": (1,), **extra,
                                         "energy_fixer": on})
        state = _wet(state) if wet else state
        rel[on] = abs(_change(model, state, _run(model, state)))
    assert rel[False] > 1e-7, rel              # the leak is there without it
    assert rel[True] < 1e-14, rel


def test_energy_closes_across_a_real_mass_correction():
    model, state = _tc2a(3, 12, cfg={**DAMPED, "fix_mass": True,
                                     "anchor_mass_to_initial": True})
    dry0 = model.compute_dry_mass(state)
    model._target_mass = dry0 * (1.0 + 1e-4)
    out = model.step(state, 6.0)
    assert abs(float(model.compute_dry_mass(out) / dry0) - 1.0 - 1e-4) < 1e-12
    assert abs(_change(model, state, out)) < 1e-14


def test_energy_closes_across_tracer_positivity():
    model, state = _tc2a(3, 12, cfg={**DAMPED, "condensate_slots": (1,)})
    q = jnp.concatenate([_wet(state).tracers.data,
                         jnp.zeros((*state.rho_prime.data.shape, 1))], axis=-1)
    q = q.at[:, 5, 2].set(2e-3).at[:, 2, 2].set(-1e-3)       # layer to refill
    state = state._replace(tracers=state.tracers.replace(data=q))
    model = nh.MPASCompressibleEulerModel(
        model.mesh, model.height_coord, model.terrain_metric,
        model.config._replace(condensate_slots=(1, 2)), base_state=nh.BaseState3D(
            rho=model._hc_dyn.rho_ref, theta=model._hc_dyn.theta_ref,
            exner=model._hc_dyn.exner_ref))

    def physics(s, *_):
        z = jax.tree.map(jnp.zeros_like, s)
        return MPASNonHydrostaticTendencies(
            du_dt=z.u, dw_dt=z.w, dtheta_prime_dt=z.theta_prime,
            drho_prime_dt=z.rho_prime, dphis_dt=z.phis, dtracers_dt=z.tracers)

    physics.option_tracer_slots = {"q_h": 2}
    out = model.step(state, 6.0, physics_fn=physics)
    assert float(jnp.min(out.tracers.data[..., 2])) >= 0.0
    assert abs(_change(model, state, out)) < 1e-14


def test_forcing_the_diagnosed_ground_w_does_no_work():
    model, state = _tc2a(3, 12, cfg=DAMPED)
    state = model.step(state, 6.0)

    def physics(s, *_):
        z = jax.tree.map(jnp.zeros_like, s)
        return MPASNonHydrostaticTendencies(
            du_dt=z.u, dw_dt=z.w.replace(data=z.w.data.at[:, -1].set(
                0.01 * s.w.data[:, -1])), dtheta_prime_dt=z.theta_prime,
            drho_prime_dt=z.rho_prime, dphis_dt=z.phis, dtracers_dt=z.tracers)

    assert float(jnp.max(jnp.abs(state.w.data[:, -1]))) > 1e-2
    assert abs(_change(model, state, model.step(state, 6.0, physics_fn=physics))) < 1e-14


def test_rank_local_partition_is_refused(monkeypatch):
    from legoesm.parallel import voronoi_mpi
    model, state = _tc2a(2, 6, cfg={"energy_fixer": True})
    monkeypatch.setattr(voronoi_mpi, "get_matching_voronoi_layout", lambda mesh: object())
    with pytest.raises(ValueError, match="one rank's Voronoi partition"):
        model.step(state, 6.0)


def test_only_temperature_is_touched():
    (on, state), (off, _) = (_tc2a(3, 12, cfg={**DAMPED, "energy_fixer": e})
                             for e in (True, False))
    a, b = on.step(state, 6.0), off.step(state, 6.0)
    for f in ("u", "w", "rho_prime", "tracers"):
        np.testing.assert_array_equal(getattr(a, f).data, getattr(b, f).data, err_msg=f)
    # The heating is the same dT everywhere.
    T = [(on._hc_dyn.theta_ref + s.theta_prime.data) * (
        c.R_d * (on._hc_dyn.rho_ref + s.rho_prime.data)
        * (on._hc_dyn.theta_ref + s.theta_prime.data) / c.p_ref) ** (c.R_d / c.c_vd)
        for s in (a, b)]
    dT = np.asarray(T[0] - T[1])
    assert dT.min() > 0.0
    np.testing.assert_allclose(dT, dT.mean(), atol=1e-12)


def test_rest_stays_at_rest_exactly():
    model, state = _tc2a(3, 12, cfg={"energy_fixer": True}, u0=0.0, chain_h0=0.0)
    out = _run(model, state, 3)
    np.testing.assert_array_equal(out.theta_prime.data, state.theta_prime.data)


SOURCES = {"heat": ("theta_prime", 1.0e-3), "vapour": ("tracers", 1.0e-7),
           "air": ("rho_prime", 1.0e-7), "wind": ("u", 1.0e-3)}


@pytest.mark.parametrize("integrator", ["ssp_rk3", "ssp_rk34"])
@pytest.mark.parametrize("name", SOURCES)
def test_physics_work_is_kept(name, integrator):
    """The energy a physics source brings stays in; the fixer must not undo it.

    Reference: the source applied alone to the initial state (NumPy energy).
    """
    field, rate = SOURCES[name]
    model, state = _tc2a(3, 12, cfg={**DAMPED, "outer_integrator": integrator,
                                     "condensate_slots": (1,)})
    state = _wet(state)

    def source(s):
        z = jax.tree.map(jnp.zeros_like, s)
        x = getattr(z, field).data
        x = x.at[..., 0].set(rate) if field == "tracers" else x + rate
        if field == "u":
            x = 1.0e-4 * s.u.data                 # speeds the wind up everywhere
        return z._replace(**{field: getattr(z, field).replace(data=x)})

    def physics(s, *_):
        d = source(s)
        return MPASNonHydrostaticTendencies(
            du_dt=d.u, dw_dt=d.w, dtheta_prime_dt=d.theta_prime,
            drho_prime_dt=d.rho_prime, dphis_dt=d.phis, dtracers_dt=d.tracers)

    alone = jax.tree.map(lambda a, b: a + 6.0 * b, state, source(state))
    if field == "rho_prime":                      # water mass does not change
        r = model._hc_dyn.rho_ref
        ratio = (r + state.rho_prime.data) / (r + alone.rho_prime.data)
        alone = alone._replace(tracers=alone.tracers.replace(
            data=state.tracers.data * ratio[..., None]))
    expect = _change(model, state, alone)
    assert expect > 1e-9
    np.testing.assert_allclose(
        _change(model, state, _run(model, state, 1, physics_fn=physics)),
        expect, rtol=1e-2)


@pytest.mark.parametrize("old_form", [False, True])
def test_vertical_wind_transport_keeps_column_momentum_and_energy(old_form):
    """sum_k d(rho J dz u) and d(rho J dz u^2/2) vanish with continuity's flux."""
    model, state = _tc2a(3, 12)
    noise = np.random.default_rng(4).standard_normal
    mesh, dz = model.mesh, np.asarray(model._hc_dyn.dz, np.float64)
    c1, c2 = np.asarray(mesh.cellsOnEdge)
    u = noise(state.u.data.shape)
    omega = np.pad(noise((mesh.nCells, 11)), ((0, 0), (1, 1)))
    rho = np.asarray(model._hc_dyn.rho_ref + state.rho_prime.data)
    J = np.asarray(model.terrain_metric.jacobian, np.float64)
    J_e = 0.5 * (J[c1] + J[c2])
    if old_form:                      # planted violation: gradient times mean Omega
        du = nh._vertical_advection_height_1d(
            u, 0.5 * (omega[c1] + omega[c2]), dz, model._hc_dyn.dz_half, J_e)
    else:
        du = nh._vertical_momentum_transport(u, omega, rho, dz, J_e, c1, c2)
    F = np.pad(0.5 * (rho[:, 1:] + rho[:, :-1]) * omega[:, 1:-1], ((0, 0), (1, 1)))
    F = 0.5 * (F[c1] + F[c2])
    dm = -(F[:, :-1] - F[:, 1:])                          # d(rho J dz)/dt, vertical
    m_du = J_e[:, None] * 0.5 * (rho[c1] + rho[c2]) * dz * np.asarray(du)
    for per_level in (m_du + u * dm, u * m_du + 0.5 * u**2 * dm):
        rel = np.abs(per_level.sum(-1)).max() / np.abs(per_level).max()
        assert rel > 1e-2 if old_form else rel < 1e-14, rel


def test_gradient_through_the_fixer():
    model, state = _tc2a(2, 6, cfg={**DAMPED, "n_acoustic_substeps": 3})
    noise = np.random.default_rng(3).standard_normal
    weight = jnp.asarray(noise(state.theta_prime.data.shape))

    def loss(u):
        out = model._step_jit(state._replace(u=state.u.replace(data=u)), 6.0, None, None)
        return jnp.sum(weight * out.theta_prime.data)

    assert float(jnp.max(jnp.abs(jax.grad(loss)(state.u.data)))) > 0.0
    check_grads(loss, (state.u.data,), order=1, modes=("rev",), eps=1e-4)
