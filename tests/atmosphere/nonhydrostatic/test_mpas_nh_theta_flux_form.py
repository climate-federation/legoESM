"""MPAS NH core: theta rides the acoustic mass flux in flux form.

Budget: with no physics, damping or momentum return, sum(area J dz rho) and
sum(area J dz rho theta) are constant to round-off (fp64), over terrain too.
"""

from __future__ import annotations

from math import fsum

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a


def _heat(model, s):
    # fp64 weights: the fp32 geometry product alone fakes a 1e-12 drift.
    hc = model._hc_dyn
    area, jac, dz, rho_ref, rho_p, theta_ref, theta_p = (
        np.asarray(x, np.float64) for x in (
            model.mesh.areaCell, model.terrain_metric.jacobian, hc.dz, hc.rho_ref,
            s.rho_prime.data, hc.theta_ref, s.theta_prime.data))
    return fsum(((area * jac)[:, None] * dz * (rho_ref + rho_p)
                 * (theta_ref + theta_p)).ravel())


def _drift(model, state, steps=20):
    """Relative change of total heat; theta must have moved."""
    h0, th0 = _heat(model, state), state.theta_prime.data
    for _ in range(steps):
        state = model.step(state, 6.0)
    assert float(jnp.max(jnp.abs(state.theta_prime.data - th0))) > 1e-2
    return abs(_heat(model, state) / h0 - 1.0)


@pytest.mark.parametrize("cfg", [
    {}, {"outer_integrator": "ssp_rk34"},
    {"outer_integrator": "ssp_rk3"}])
@pytest.mark.parametrize("n_tracers", [0, 1])
def test_heat_closes_over_mountain(cfg, n_tracers):
    model, state = _tc2a(3, 12, cfg={**cfg, "water_vapour_slot": None,
                                     "condensate_slots": ()})
    q = jnp.full((*state.rho_prime.data.shape, n_tracers), 0.3, jnp.float64)
    state = state._replace(tracers=state.tracers.replace(data=q))
    assert _drift(model, state) < 1e-14


def test_diffusive_flux_keeps_heat_over_mountain():
    """The K_h flux of the acoustic loop alone; the step also returns its work as
    heat (test_mpas_damping_energy.py)."""
    model, state = _tc2a(3, 12)
    h0, out = _heat(model, state), []
    for K_h in (0.0, 1.0e5):
        s = state
        for _ in range(20):
            s = nh.mpas_acoustic_substeps(
                s, None, 0.3, 20, nh.SplitExplicitConfig(), model._hc_dyn,
                model.terrain_metric, model.config._replace(K_h=K_h), model.mesh,
                model._theta_coefs)
        assert abs(_heat(model, s) / h0 - 1.0) < 1e-14
        out.append(s.theta_prime.data)
    assert float(jnp.max(jnp.abs(out[1] - out[0]))) > 1e-3


def test_unweighted_stage_blend_is_caught(monkeypatch):
    """Planted violation: blending theta instead of rho*theta breaks closure."""
    hooks = nh.TracerMassHooks
    monkeypatch.setattr(nh, "TracerMassHooks", lambda density, **kw: hooks(
        density=lambda s: jnp.ones_like(density(s)), **kw))
    model, state = _tc2a(3, 12, cfg={"outer_integrator": "ssp_rk3"})   # ws_rk3 blends nothing
    assert _drift(model, state) > 1e-12


def test_uniform_theta_stays_uniform_over_mountain():
    model, state = _tc2a(3, 12)
    theta_ref = model._hc_dyn.theta_ref
    state = state._replace(theta_prime=state.theta_prime.replace(
        data=jnp.broadcast_to(300.0 - theta_ref, state.theta_prime.data.shape)))
    u0 = state.u.data
    state = model.step(state, 1.0)
    assert float(jnp.max(jnp.abs(state.u.data - u0))) > 1e-2
    np.testing.assert_allclose(theta_ref + state.theta_prime.data, 300.0, rtol=1e-13)


def test_mass_fixer_holds_heat():
    model, state = _tc2a(3, 12, cfg={"fix_mass": True, "anchor_mass_to_initial": True})
    dry0 = model.compute_dry_mass(state)
    model._target_mass = dry0 * (1.0 + 1e-4)          # force a real correction
    out = model.step(state, 6.0)
    assert abs(float(model.compute_dry_mass(out) / dry0) - 1.0 - 1e-4) < 1e-12
    assert abs(_heat(model, out) / _heat(model, state) - 1.0) < 1e-13


def test_upwind_part_removes_theta_variance_for_both_wind_signs():
    """Upwind minus centred substep: damps theta noise whichever way it blows."""
    model, state = _tc2a(3, 12, u0=0.0, chain_h0=0.0)
    noise = jnp.asarray(np.random.default_rng(1).standard_normal(
        state.theta_prime.data.shape))
    state = state._replace(theta_prime=state.theta_prime.replace(data=noise))
    mass = (model.mesh.areaCell[:, None] * model.height_coord.dz
            * (model._hc_dyn.rho_ref + state.rho_prime.data))
    for u in (20.0, -20.0):
        s = state._replace(u=state.u.replace(data=jnp.full_like(state.u.data, u)))
        th = [nh.mpas_acoustic_substeps(
            s, None, 0.1, 1, nh.SplitExplicitConfig(), model._hc_dyn,
            model.terrain_metric, model.config._replace(theta_coef_3rd_order=c),
            model.mesh, model._theta_coefs).theta_prime.data for c in (0.25, 0.0)]
        assert float(jnp.sum(mass * noise * (th[0] - th[1]))) < 0.0


@pytest.mark.parametrize("integrator, order", [("ssp_rk3", 3), ("ssp_rk34", 3),
                                              ("ws_rk3", 3)])
def test_edge_theta_comes_from_the_evaluation_state(integrator, order):
    """Linear transport with a frozen tendency operator keeps the RK order."""
    lam = -1.0

    def step(y, h):
        # acoustic stand-in: y advances with lam * (evaluation state)
        return nh.split_explicit_step(
            {"y": y}, lambda s: {"y": 0.0 * s["y"]},
            lambda s, t, dt_s, n, c, eval_state: {
                "y": s["y"] + n * dt_s * lam * eval_state["y"]},
            h, nh.SplitExplicitConfig(outer_integrator=integrator),
            tracer_mass=nh.TracerMassHooks(
                density=lambda s: jnp.ones(1), tracers=lambda s: s["y"][:, None],
                with_tracers=lambda s, q: {"y": q[:, 0]},
                finish_stage=lambda b, e, sl, out, t, d: out,
                acoustic_eval_state=True))["y"]

    err = [abs(float(step(jnp.ones(1), h)[0]) - np.exp(lam * h)) for h in (0.2, 0.1)]
    assert np.log2(err[0] / err[1]) > order + 0.8        # local error h^(p+1)


def test_fp32_dynamics_stay_fp32_with_fp64_water():
    model, state = _tc2a(2, 6, cfg={"energy_fixer": True})
    to32 = lambda tree: jax.tree.map(  # noqa: E731
        lambda x: x.astype(jnp.float32)
        if getattr(x, "dtype", None) == jnp.float64 else x, tree)
    q = jnp.full((*state.rho_prime.data.shape, 1), 1e-3, jnp.float64)
    state = to32(state)._replace(tracers=state.tracers.replace(data=q))
    model._hc_dyn, model.terrain_metric, model.mesh = map(
        to32, (model._hc_dyn, model.terrain_metric, model.mesh))
    out = jax.eval_shape(lambda s: model._step_jit(s, 6.0, None, None), state)
    for f in ("u", "w", "theta_prime", "rho_prime"):
        assert getattr(out, f).data.dtype == jnp.float32, f


def test_diffusion_at_rest_is_kh_laplacian():
    """Density is uniform along a level here, so the mass weights cancel."""
    model, state = _tc2a(3, 12, u0=0.0, chain_h0=0.0)
    noise = jnp.asarray(np.random.default_rng(1).standard_normal(
        state.theta_prime.data.shape))
    state = state._replace(theta_prime=state.theta_prime.replace(data=noise))
    th = [nh.mpas_acoustic_substeps(
        state, None, 0.1, 1, nh.SplitExplicitConfig(), model._hc_dyn,
        model.terrain_metric, model.config._replace(K_h=k), model.mesh,
        model._theta_coefs).theta_prime.data for k in (1.0e5, 0.0)]
    lap = nh.divergence_cell_3d(nh.gradient_edge_3d(noise, model.mesh), model.mesh)
    expect = 0.1 * 1.0e5 * lap
    np.testing.assert_allclose(th[0] - th[1], expect,
                               atol=1e-3 * float(jnp.max(jnp.abs(expect))))


def test_model_hands_the_evaluation_state_to_the_acoustic_loop(monkeypatch):
    """ssp_rk34 stage 3 starts from a blend but evaluates at another state."""
    gaps, real = [], nh.mpas_acoustic_substeps

    def spy(s, *args, theta_eval, **kw):
        jax.debug.callback(lambda g: gaps.append(float(g)),
                           jnp.max(jnp.abs(theta_eval - s.theta_prime.data)), ordered=True)
        return real(s, *args, theta_eval=theta_eval, **kw)

    monkeypatch.setattr(nh, "mpas_acoustic_substeps", spy)
    model, state = _tc2a(3, 12, cfg={"outer_integrator": "ssp_rk34"})
    model.step(state, 6.0)
    jax.effects_barrier()
    assert len(gaps) == 4 and gaps[2] > 1e-6
    assert gaps[0] == gaps[1] == gaps[3] == 0.0       # no slow theta source here


def test_five_stage_integrator_is_refused():
    model, state = _tc2a(2, 6, cfg={"outer_integrator": "ssp_rk54"})
    with pytest.raises(ValueError, match="ssp_rk3 and ssp_rk34"):
        model.step(state, 6.0)


def test_step_gradient_through_theta_flux_and_flow_reversal():
    model, state = _tc2a(2, 6, cfg={"n_acoustic_substeps": 6,
                                    "theta_upwind_width_ms": 1.0})
    noise = np.random.default_rng(2).standard_normal
    # winds around zero: both upwind directions and the switch itself
    u = jnp.asarray(0.5 * noise(state.u.data.shape))
    th = state.theta_prime.data + jnp.asarray(0.1 * noise(state.theta_prime.data.shape))
    weight = jnp.asarray(noise(th.shape))

    def loss(u, th):
        out = model._step_jit(
            state._replace(u=state.u.replace(data=u),
                           theta_prime=state.theta_prime.replace(data=th)),
            6.0, None, None)
        return jnp.sum(weight * out.theta_prime.data)

    assert all(float(jnp.max(jnp.abs(g))) > 0.0
               for g in jax.grad(loss, argnums=(0, 1))(u, th))
    check_grads(loss, (u, th), order=1, modes=("rev",), eps=1e-5)
