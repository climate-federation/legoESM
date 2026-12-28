"""MPAS NH core: total energy closes every step, cell by cell
(``conserve_energy``) or, without it, by a uniform heating (``energy_fixer``).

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
from legoesm.core.operators_voronoi import divergence_cell_3d, kinetic_energy_cell_3d
from legoesm.core.state import MPASNonHydrostaticTendencies
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a

DAMPED = {"sponge_coeff": 0.02, "sponge_width": 15000.0, "nu_del2": 1.0e4,
          "conserve_energy": True}
CLOSURES = {"local": {"conserve_energy": True},
            "uniform": {"conserve_energy": False, "energy_fixer": True},
            "none": {"conserve_energy": False, "energy_fixer": False}}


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
    {"outer_integrator": "ws_rk3", "n_acoustic_substeps": 24},
    {"fix_mass": True, "anchor_mass_to_initial": True}])
def test_energy_closes_over_mountain_with_damping(wet, extra):
    rel = {}
    for name, closure in CLOSURES.items():
        model, state = _tc2a(3, 12, cfg={**DAMPED, "condensate_slots": (1,), **extra,
                                         **closure})
        state = _wet(state) if wet else state
        rel[name] = abs(_change(model, state, _run(model, state)))
    assert rel["none"] > 1e-8, rel              # the leak is there without it
    assert rel["local"] < 1e-14 and rel["uniform"] < 1e-14, rel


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
    model, state = _tc2a(2, 6, cfg={"conserve_energy": True})
    monkeypatch.setattr(nh, "get_matching_voronoi_layout", lambda mesh: object())
    with pytest.raises(ValueError, match="one rank's Voronoi partition"):
        model.step(state, 6.0)


@pytest.mark.parametrize("closure", ["local", "uniform"])
def test_only_temperature_is_touched(closure):
    (on, state), (off, _) = (_tc2a(3, 12, cfg={**DAMPED, **CLOSURES[e]})
                             for e in (closure, "none"))
    a, b = on.step(state, 6.0), off.step(state, 6.0)
    for f in ("u", "w", "rho_prime", "tracers"):    # two programs: to rounding
        np.testing.assert_allclose(getattr(a, f).data, getattr(b, f).data,
                                   rtol=0, atol=1e-13, err_msg=f)
    T = [(on._hc_dyn.theta_ref + s.theta_prime.data) * (
        c.R_d * (on._hc_dyn.rho_ref + s.rho_prime.data)
        * (on._hc_dyn.theta_ref + s.theta_prime.data) / c.p_ref) ** (c.R_d / c.c_vd)
        for s in (a, b)]
    dT = np.asarray(T[0] - T[1])
    if closure == "uniform":        # the same dT everywhere, of either sign
        assert np.abs(dT).min() > 1e-7
        np.testing.assert_allclose(dT, dT.mean(), atol=1e-12)
    else:                           # heat where the loss is, none far from it
        assert np.abs(dT).max() > 10.0 * np.median(np.abs(dT)) > 0.0


def _heating_linear_in_w(wet, drop_water=False, monkeypatch=None, **cfg):
    """Largest part [K] of one step's closing heat that changes sign with ``w``:
    a slow wave of vertical wind in a column at rest."""
    model, state = _tc2a(2, 12, cfg={"condensate_slots": (1,), "conserve_energy": True, **cfg},
                         u0=0.0, chain_h0=0.0)
    lat, lon = model.mesh.latCell, model.mesh.lonCell
    z = model.height_coord.z_half / model.height_coord.H
    w = 0.01 * (jnp.cos(lat) * jnp.sin(2.0 * lon))[:, None] * jnp.sin(jnp.pi * z)
    if wet:         # vapour and the condensate that cancels its buoyancy, at
        r = c.R_v / c.R_d                                # the dry air's pressure
        q = jnp.broadcast_to(jnp.linspace(1e-3, 2e-2, 12), state.rho_prime.data.shape)
        state = state._replace(
            tracers=state.tracers.replace(data=jnp.stack([q, (r - 1.0) * q], -1)),
            rho_prime=state.rho_prime.replace(
                data=-model._hc_dyn.rho_ref * r * q / (1.0 + r * q)))
    if drop_water:                  # planted: the budget forgets the water flux
        real = nh.mpas_stage_energy_outflow
        monkeypatch.setattr(nh, "mpas_stage_energy_outflow", lambda *a: real(
            *a[:-1], a[-1]._replace(water_vapour_slot=None)))
    off = nh.MPASCompressibleEulerModel(
        model.mesh, model.height_coord, model.terrain_metric,
        model.config._replace(**CLOSURES["none"]))

    def heat(sign):
        s = state._replace(w=state.w.replace(data=sign * w))
        return np.asarray(model.step(s, 6.0).theta_prime.data
                          - off.step(s, 6.0).theta_prime.data)

    assert np.abs(heat(1.0)).max() > 0.0
    return np.abs(heat(1.0) - heat(-1.0)).max() / 2.0


@pytest.mark.parametrize("cfg", [
    {}, {"outer_integrator": "ssp_rk34"},       # its stages step dt / 2
    {"outer_integrator": "ws_rk3", "n_acoustic_substeps": 24}])
def test_no_flux_error_heats_a_cell(cfg, monkeypatch):
    """The budget's height and enthalpy terms (1e5 J/kg) must cancel cell by cell,
    not only in the sum.  Kinetic energy is quadratic in the wind; a mismatch
    between the budget's fluxes and those that moved the mass is linear."""
    dry, wet = _heating_linear_in_w(False, **cfg), _heating_linear_in_w(True, **cfg)
    planted = _heating_linear_in_w(True, True, monkeypatch, **cfg)
    print("K/day dry %.2e wet %.2e planted %.2e" % tuple(
        x / 6.0 * 86400.0 for x in (dry, wet, planted)))
    assert max(dry, wet) < 0.05 * planted


def test_rest_stays_at_rest_exactly():
    model, state = _tc2a(3, 12, cfg={"conserve_energy": True}, u0=0.0, chain_h0=0.0)
    out = _run(model, state, 3)
    np.testing.assert_array_equal(out.theta_prime.data, state.theta_prime.data)


def test_the_ledger_sums_flux_times_pressure_over_the_sound_steps():
    """Work of each substep's theta fluxes at that substep's face pressure; over
    a sound wave it is not the summed flux at the mean pressure."""
    from legoesm.timestepping.split_explicit import SplitExplicitConfig
    model, state = _tc2a(2, 8, u0=0.0, chain_h0=0.0)
    noise = np.random.default_rng(5).standard_normal
    start = state._replace(theta_prime=state.theta_prime.replace(
        data=jnp.asarray(noise(state.theta_prime.data.shape))))

    def run(s, n):
        return nh.mpas_acoustic_substeps(
            s, None, 6.0, n, SplitExplicitConfig(), model._hc_dyn,
            model.terrain_metric, model.config, model.mesh, model._theta_coefs,
            theta_eval=start.theta_prime.data, return_energy_fluxes=True)
    c1, c2 = model.mesh.cellsOnEdge

    def edge(x):
        return 0.5 * (x[c1] + x[c2])

    def half(x):
        return np.pad(0.5 * (x[:, 1:] + x[:, :-1]), ((0, 0), (1, 1)))
    s, sums, last = start, [0.0] * 4, None
    for _ in range(20):
        out, air, (theta, up_air, up_theta, *_) = run(s, 1)
        pi = np.asarray(nh.compute_exner_perturbation(
            s.rho_prime.data, s.theta_prime.data, model._hc_dyn))
        sums = [a + f * p for a, f, p in zip(
            sums, (theta, up_theta, air, up_air), (edge(pi), half(pi)) * 2)]
        s, last = out, pi
    _, air, (theta, up_air, up_theta, *work) = run(start, 20)
    for got, want, flux, p in zip(work, sums, (theta, up_theta, air, up_air),
                                  (edge(last), half(last)) * 2, strict=True):
        size = float(jnp.max(jnp.abs(want)))
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-9 * size)
        assert float(jnp.max(jnp.abs(flux * p - want))) > 0.05 * size


def test_vapour_carries_the_pressure_work_of_its_own_flux():
    """Sound waves that move no net air still move vapour's share of the enthalpy."""
    model, state = _tc2a(2, 8, u0=0.0, chain_h0=0.0)
    state, mesh = _wet(state), model.mesh
    c1, c2 = mesh.cellsOnEdge
    zero_e, zero_h = jnp.zeros_like(state.u.data), jnp.zeros_like(state.w.data)
    work = jnp.asarray(np.random.default_rng(6).standard_normal(zero_e.shape))
    got = nh.mpas_stage_energy_outflow(
        state, state, state, zero_e, (zero_e, zero_h, zero_h, zero_e, zero_h, work, zero_h),
        model._hc_dyn, model.terrain_metric, mesh, model.config)
    theta = model._hc_dyn.theta_ref + state.theta_prime.data
    q_v = state.tracers.data[..., model.config.water_vapour_slot]
    want = divergence_cell_3d(c.c_pd * c.R_v / c.R_d * 0.25 * (theta[c1] + theta[c2]) * (
        q_v[c1] + q_v[c2]) * work, mesh)
    assert float(jnp.max(jnp.abs(want))) > 0.0
    np.testing.assert_allclose(got, want, rtol=0, atol=1e-12 * float(jnp.max(jnp.abs(want))))


SOURCES = {"heat": ("theta_prime", 1.0e-3), "vapour": ("tracers", 1.0e-7),
           "air": ("rho_prime", 1.0e-7), "wind": ("u", 1.0e-3)}


@pytest.mark.parametrize("integrator", ["ssp_rk3", "ssp_rk34", "ws_rk3"])
@pytest.mark.parametrize("name", SOURCES)
def test_physics_work_is_kept(name, integrator):
    """The energy a physics source brings stays in; the closure must not undo it.

    Reference: the source applied alone to the initial state (NumPy energy).
    """
    field, rate = SOURCES[name]
    model, state = _tc2a(3, 12, cfg={**DAMPED, "outer_integrator": integrator,
                                     "condensate_slots": (1,),
                                     **({"n_acoustic_substeps": 24}
                                        if integrator == "ws_rk3" else {})})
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
def test_vertical_wind_transport_conserves_over_terrain(old_form, monkeypatch):
    """Edge momentum and the core's own (TRiSK) kinetic energy, with d(J rho)
    from the vertical part of the acoustic loop's continuity."""
    model, state = _tc2a(3, 12)
    if old_form:                      # planted violation: gradient times mean Omega
        monkeypatch.setattr(nh, "_vertical_momentum_transport",
                            lambda u, om, rho, dz, J, c1, c2:
                            nh._vertical_advection_height_1d(
                                u, 0.5 * (om[c1] + om[c2]), dz,
                                model._hc_dyn.dz_half, 0.5 * (J[c1] + J[c2])))
    noise = np.random.default_rng(4).standard_normal
    mesh, dz = model.mesh, jnp.asarray(model._hc_dyn.dz, jnp.float64)
    c1, c2 = mesh.cellsOnEdge
    J = jnp.exp(0.2 * noise(mesh.nCells))                        # steep terrain
    rho = jnp.exp(0.2 * noise(state.rho_prime.data.shape))
    u = jnp.asarray(noise(state.u.data.shape))
    omega = jnp.pad(noise((mesh.nCells, 11)), ((0, 0), (1, 1)))
    du = nh._vertical_momentum_transport(u, omega, rho, dz, J, c1, c2)
    F = jnp.pad(0.5 * (rho[:, 1:] + rho[:, :-1]) * omega[:, 1:-1], ((0, 0), (1, 1)))
    m = J[:, None] * rho * dz                                    # cell mass [kg/m^2]
    dm = -(F[:, :-1] - F[:, 1:])

    edge = lambda x: 0.5 * (x[c1] + x[c2])  # noqa: E731
    momentum = np.asarray(edge(m) * du + u * edge(dm))
    area = jnp.asarray(mesh.areaCell, jnp.float64)[:, None]
    ke = jax.jvp(lambda m_, u_: area * m_ * kinetic_energy_cell_3d(u_, mesh),
                 (m, u), (dm, du))[1]
    rel = (np.abs(momentum.sum(-1)).max() / np.abs(momentum).max(),
           abs(float(ke.sum())) / float(jnp.abs(ke).sum()))
    if old_form:
        assert min(rel) > 1e-3, rel
    else:
        assert max(rel) < 1e-12, rel


def test_the_core_uses_the_conserving_wind_transport(monkeypatch):
    model, state = _tc2a(3, 12)
    state = model.step(state, 6.0)
    noise = np.random.default_rng(2).standard_normal(state.u.data.shape)
    state = state._replace(u=state.u.replace(data=state.u.data + noise))
    seen, real = [], nh._vertical_momentum_transport
    full = model.tendencies(state).du_dt.data
    monkeypatch.setattr(nh, "_vertical_momentum_transport",
                        lambda *a: seen.append(real(*a)) or jnp.zeros_like(a[0]))
    without = model.tendencies(state).du_dt.data
    assert len(seen) == 1 and float(jnp.max(jnp.abs(seen[0]))) > 1e-6
    np.testing.assert_allclose(full - without, seen[0], atol=1e-14)


def test_gradient_through_the_fixer():
    model, state = _tc2a(2, 6, cfg={**DAMPED, "n_acoustic_substeps": 3})
    noise = np.random.default_rng(3).standard_normal
    weight = jnp.asarray(noise(state.theta_prime.data.shape))

    def loss(u):
        out = model._step_jit(state._replace(u=state.u.replace(data=u)), 6.0, None, None)
        return jnp.sum(weight * out.theta_prime.data)

    assert float(jnp.max(jnp.abs(jax.grad(loss)(state.u.data)))) > 0.0
    check_grads(loss, (state.u.data,), order=1, modes=("rev",), eps=1e-4)
