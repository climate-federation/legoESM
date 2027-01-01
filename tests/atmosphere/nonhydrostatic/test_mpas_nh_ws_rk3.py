"""MPAS NH core: the MPAS-A (Wicker-Skamarock) time split, ``ws_rk3``.

With the horizontal acoustics in the substeps (#3028), the SSP-RK3
split has an inviscid total-energy error of FIRST order in the large step
and independent of the substep count: the Shu-Osher blends are third order
only for forward-Euler stages, and the slow tendency is added once before
the substeps.  ``ws_rk3`` (stages from time n over dt/3, dt/2, dt, slow
tendency in every substep, as MPAS-A atm_srk3) removes it; on this deck
the error left falls with the substep length.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh

from tests.atmosphere.nonhydrostatic.test_mpas_nh_energy_closure import _change
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a


def _drift(integrator, n_sub, dt=6.0, t_end=120.0):
    """|E(t_end)/E(0) - 1|, flat, inviscid, no fixers (NumPy exact energy)."""
    model, state = _tc2a(3, 12, chain_h0=0.0, cfg={
        "outer_integrator": integrator, "n_acoustic_substeps": n_sub,
        "sound_damping": 0.0,                    # the split alone
        "water_vapour_slot": None, "condensate_slots": ()})
    s = state
    for _ in range(round(t_end / dt)):
        s = model.step(s, dt)
    return abs(_change(model, state, s))


def test_ssp_rk3_energy_error_is_first_order_in_the_large_step():
    """The defect ws_rk3 removes: halving dt halves it, more substeps do not."""
    e = _drift("ssp_rk3", 12), _drift("ssp_rk3", 24), _drift("ssp_rk3", 12, dt=3.0)
    assert 0.9 < e[0] / e[1] < 1.1, e
    assert 1.8 < e[0] / e[2] < 2.2, e


def test_ws_rk3_energy_error_falls_with_the_substep():
    e = _drift("ws_rk3", 12), _drift("ws_rk3", 24), _drift("ws_rk3", 12, dt=3.0)
    assert 1.8 < e[0] / e[1] < 2.2, e            # O(dt / n_substeps)
    assert 1.8 < e[0] / e[2] < 2.2, e
    # and it is the scheme the model takes when none is named
    default = nh.MPASCompressibleEulerConfig().outer_integrator
    assert _drift(default, 12) < 0.2 * _drift("ssp_rk3", 12), e


@pytest.mark.parametrize("n", [0, -6])
def test_ws_rk3_needs_a_positive_number_of_substeps(n):
    model, state = _tc2a(2, 6, cfg={"outer_integrator": "ws_rk3",
                                    "n_acoustic_substeps": n})
    with pytest.raises(ValueError, match="positive integer"):
        model.step(state, 6.0)


def test_ws_rk3_stages_never_take_a_longer_substep():
    """10 is no multiple of 6: the dt/3 and dt/2 stages round their count up."""
    from legoesm.timestepping.split_explicit import (
        SplitExplicitConfig, split_explicit_step)
    seen = []

    def sound(state, tend, dt_s, n, config):
        seen.append((n, dt_s * n))
        assert dt_s <= 6.0 / 10
        return state
    split_explicit_step(jnp.zeros(2), jnp.zeros_like, sound, 6.0,
                        SplitExplicitConfig(10, "ws_rk3"))
    assert [n for n, _ in seen] == [4, 5, 10]
    np.testing.assert_allclose([t for _, t in seen], [2.0, 3.0, 6.0])


def _one_substep(model, state, slow, in_loop, n=1, **kw):
    cfg = nh.SplitExplicitConfig(slow_in_acoustic=in_loop)
    s = state if in_loop else jax.tree.map(lambda x, d: x + 0.5 * n * d, state, slow)
    return nh.mpas_acoustic_substeps(
        s, slow, 0.5, n, cfg, model._hc_dyn, model.terrain_metric,
        model.config, model.mesh, model._theta_coefs, **kw)


def test_slow_sources_enter_their_own_update():
    """MPAS-A: the wind is pushed by the OLD pressure; heating and a density
    source enter the backward update, so from rest one substep of
    nonuniform heating moves no wind, and rho*theta gains exactly
    rho s_theta + theta s_rho (without the sound filter, which answers to the
    change of rho*theta at the end of the same substep)."""
    model, state = _tc2a(3, 12, u0=0.0, chain_h0=0.0, cfg={"sound_damping": 0.0})
    zero = jax.tree.map(jnp.zeros_like, state)
    rng = np.random.default_rng(2)
    heat = jnp.asarray(rng.standard_normal(state.theta_prime.data.shape))
    drho = 1e-4 * jnp.asarray(rng.standard_normal(state.rho_prime.data.shape))
    slow = zero._replace(theta_prime=zero.theta_prime.replace(data=heat),
                         rho_prime=zero.rho_prime.replace(data=drho))
    rest = _one_substep(model, state, zero, True)
    out = _one_substep(model, state, slow, True)
    assert float(jnp.max(jnp.abs(out.u.data - rest.u.data))) == 0.0
    # the front-loaded order does push the wind: the check can fail
    old = _one_substep(model, state, slow, False)
    assert float(jnp.max(jnp.abs(old.u.data - rest.u.data))) > 1e-6
    r0, t0 = model._hc_dyn.rho_ref, model._hc_dyn.theta_ref
    rt = lambda s: (r0 + s.rho_prime.data) * (t0 + s.theta_prime.data)  # noqa: E731
    np.testing.assert_allclose(
        rt(out) - rt(rest),
        0.5 * ((r0 + state.rho_prime.data) * heat
               + (t0 + state.theta_prime.data) * drho),
        rtol=1e-10, atol=1e-12)          # rho*theta ~ 400: a few ulps


def test_heat_source_is_frozen_at_the_evaluation_state():
    """MPAS-A forms tend_rt once per stage: over several substeps of a moving
    flow the column-integrated rho*theta gains exactly dt * (rho s_theta +
    theta s_rho) of the EVALUATION state, not of the evolving one."""
    model, state = _tc2a(3, 12)
    rng = np.random.default_rng(3)
    shape = state.theta_prime.data.shape
    heat = jnp.asarray(rng.standard_normal(shape))
    drho = 1e-4 * jnp.asarray(rng.standard_normal(shape))
    zero = jax.tree.map(jnp.zeros_like, state)
    slow = zero._replace(theta_prime=zero.theta_prime.replace(data=heat),
                         rho_prime=zero.rho_prime.replace(data=drho))
    th_e = state.theta_prime.data + 0.3 * jnp.asarray(rng.standard_normal(shape))
    rho_e = state.rho_prime.data * 1.05
    hc, tm = model._hc_dyn, model.terrain_metric
    vol = (np.asarray(model.mesh.areaCell)[:, None] * np.asarray(tm.jacobian)[:, None]
           * np.asarray(hc.dz))
    heat_tot = lambda s: float(np.sum(vol * np.asarray(  # noqa: E731
        (hc.rho_ref + s.rho_prime.data) * (hc.theta_ref + s.theta_prime.data))))
    n = 8
    gain = [heat_tot(_one_substep(model, state, x, True, n=n, theta_eval=th_e,
                                  rho_eval=rho_e)) for x in (slow, zero)]
    expect = n * 0.5 * float(np.sum(vol * np.asarray(
        (hc.rho_ref + rho_e) * heat + (hc.theta_ref + th_e) * drho)))
    assert abs((gain[0] - gain[1]) / expect - 1.0) < 1e-9


def test_lid_and_ground_w_take_no_slow_tendency():
    model, state = _tc2a(3, 12, u0=0.0, chain_h0=0.0)
    zero = jax.tree.map(jnp.zeros_like, state)
    s_w = jnp.ones_like(state.w.data)
    out = _one_substep(model, state, zero._replace(w=zero.w.replace(data=s_w)),
                       True, n=4)
    w0 = state.w.data
    assert float(jnp.max(jnp.abs(out.w.data[:, [0, -1]] - w0[:, [0, -1]]))) == 0.0
    assert float(jnp.min(out.w.data[:, 1:-1] - w0[:, 1:-1])) > 0.0


def test_step_passes_each_stage_its_evaluation_density(monkeypatch):
    """ws_rk3 stages start at time n; the rho*theta source must still come
    from the previous stage's state (rho_eval), not the stage start."""
    calls = []
    real = nh.mpas_acoustic_substeps

    outs = []

    def spy(s, *a, **kw):
        calls.append((s.rho_prime.data, kw.get("rho_eval"), kw.get("theta_eval")))
        out = real(s, *a, **kw)
        outs.append(out[0] if isinstance(out, tuple) else out)
        return out

    monkeypatch.setattr(nh, "mpas_acoustic_substeps", spy)
    model, state = _tc2a(3, 12, cfg={"outer_integrator": "ws_rk3",
                                     "n_acoustic_substeps": 12})
    model._step_jit.__wrapped__(model, state, 6.0, None, None)
    assert len(calls) == 3
    for k, (start, rho_e, th_e) in enumerate(calls):
        assert rho_e is not None and th_e is not None
        assert float(jnp.max(jnp.abs(start - state.rho_prime.data))) == 0.0
        # the evaluation state is the previous stage's output (dry: no
        # tracer re-transport), time n for stage 1
        prev = state if k == 0 else outs[k - 1]
        assert bool(jnp.all(rho_e == prev.rho_prime.data)), k
        assert bool(jnp.all(th_e == prev.theta_prime.data)), k
    assert float(jnp.max(jnp.abs(outs[1].rho_prime.data - outs[0].rho_prime.data))) > 0
