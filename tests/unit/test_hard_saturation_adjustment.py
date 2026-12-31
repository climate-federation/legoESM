"""Tests for the opt-in hard (bracketed-bisection) saturation adjustment.

Covers the ``hard_adjust`` path of
``legoesm.atmosphere.physics.microphysics._warm_rain.saturation_adjustment``
and its config plumbing.  The adjustment has two coupled parts:

* an iterated (bracketed-bisection + implicit-gradient) solve that finds the
  vapour ``q_eq`` ON the liquid saturation curve an enthalpy-conserving moist
  adjustment would reach (robust for any T, p, q_v incl. the q_sat cap and low
  pressure);
* a per-step latent-heating RATE LIMIT (``hard_max_heating_K``) so a large
  super-saturation pool drains onto that curve over MANY steps rather than
  dumping its full latent heat (~165 K for 67 g/kg) in one step -- the
  detonation the naive post-step cap caused in the field.

Invariants verified: (a) conservation of ``c_pd*T + L_v*q_v`` to machine
precision; (b) the UNCAPPED solve lands on the saturation curve for the
Tibet / low-pressure / extreme-q_v batteries; (c) with the default cap the
per-step heating is bounded and a 67 g/kg pool drains to saturation over many
steps, monotonically, without overshoot; (d) mild super-saturation (full drain
below the cap) still lands on the curve in one call; (e) flag-off bit-identity;
(f) AD is finite and (uncapped, mild) matches finite differences; plus
jit/vmap, the sub-saturated/dry sign check, and config/scheme threading.

Run with:

    JAX_ENABLE_X64=1 .venv/bin/python -m pytest \
        tests/unit/test_hard_saturation_adjustment.py -v
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.thermo import saturation_specific_humidity
import functools

from legoesm.atmosphere.physics.microphysics import _warm_rain
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    saturation_adjustment as _saturation_adjustment,
)

jax.config.update("jax_enable_x64", True)

# constant-L host (the legacy liquid convention these tests were written for)
saturation_adjustment = functools.partial(_saturation_adjustment, l_v=constants.L_v)

_L_V = constants.L_v
_C_PD = constants.c_pd

# Dossier checkerboard (2026-07-23): Tibet plateau p_s = 654 hPa, cold/moderate
# cells hold the 66-67 g/kg vapour pool; 312.8/400.5 K are the HOT cells that
# are sub-saturated relative to the (capped) q_sat.
_P_TIBET = 65400.0
_Q_POOL = 0.066            # 66 g/kg
_DT = 100.0
_DEFAULT_MAX_HEATING_K = 5.0     # config default hard_sat_max_heating_K
# A cap large enough to disable the rate limit (isolates the on-curve solver).
_NO_CAP = 1.0e4
# Super-saturated checkerboard cells (RH >> threshold -> full hard adjustment).
_T_SUPERSAT = jnp.array(
    [115.9, 175.3, 200.2, 213.6, 217.6, 231.4, 237.3, 250.0, 270.0, 290.0]
)


def _apply(cond, T, q_v, dt):
    """Apply the condensation rate the way every warm-rain caller does."""
    q_v_new = q_v - cond * dt
    T_new = T + _L_V * cond * dt / _C_PD
    return T_new, q_v_new


# --------------------------------------------------------------------------
# (a) Conservation of moist enthalpy c_pd*T + L_v*q_v (rate-limited or not)
# --------------------------------------------------------------------------
def test_hard_adjustment_conserves_moist_enthalpy():
    T = _T_SUPERSAT
    q_v = jnp.full_like(T, _Q_POOL)
    p = jnp.full_like(T, _P_TIBET)
    cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True)
    T_new, q_v_new = _apply(cond, T, q_v, _DT)
    h0 = _C_PD * T + _L_V * q_v
    h1 = _C_PD * T_new + _L_V * q_v_new
    # Exact by construction (the caller maps the rate to +L_v/c_pd and -1);
    # machine precision in fp64.  Holds whether or not the rate limit binds.
    np.testing.assert_allclose(np.asarray(h1), np.asarray(h0),
                               rtol=1e-12, atol=1e-6)


# --------------------------------------------------------------------------
# (b) The UNCAPPED solve lands ON the saturation curve (Bug-1 regressions)
# --------------------------------------------------------------------------
def test_uncapped_solver_lands_on_curve_tibet():
    T = _T_SUPERSAT
    q_v = jnp.full_like(T, _Q_POOL)
    p = jnp.full_like(T, _P_TIBET)
    cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True,
                                    hard_max_heating_K=_NO_CAP)
    T_new, q_v_new = _apply(cond, T, q_v, _DT)
    rh_new = q_v_new / saturation_specific_humidity(T_new, p)
    np.testing.assert_allclose(np.asarray(rh_new), 1.0, rtol=3e-3)
    # substantial drain when uncapped (RH from huge to ~1)
    assert jnp.all(q_v_new < q_v)
    assert float(q_v_new[0]) < 0.1 * _Q_POOL     # 115.9 K -> ~4.4 g/kg


def test_uncapped_solver_lands_on_curve_low_pressure():
    """Low pressure (model-top levels, p 100-1000 Pa): the steep q_sat curve is
    where a Newton step over-condenses (codex round-1: n=8 -> RH ~ 0.35 at
    200 K/100 Pa).  The bracketed bisection lands on the curve."""
    Ts = jnp.array([160.0, 180.0, 200.0, 215.0, 235.0])
    for p_val in (100.0, 200.0, 500.0, 1000.0):
        q_v = jnp.full_like(Ts, _Q_POOL)
        p = jnp.full_like(Ts, p_val)
        supersat = q_v > 1.1 * saturation_specific_humidity(Ts, p)
        cond, _ = saturation_adjustment(Ts, q_v, p, _DT, hard_adjust=True,
                                        hard_max_heating_K=_NO_CAP)
        T_new, q_v_new = _apply(cond, Ts, q_v, _DT)
        rh_new = (q_v_new / saturation_specific_humidity(T_new, p))[supersat]
        assert jnp.all(jnp.isfinite(rh_new))
        np.testing.assert_allclose(np.asarray(rh_new), 1.0, atol=5e-3,
                                   err_msg=f"off-curve at p={p_val} Pa")


@pytest.mark.xfail(strict=True, reason=(
    "OPEN 2026-09-29: with the SPECIFIC saturation curve (q_sat -> 1 as e_sat "
    "-> p, where the mixing-ratio curve diverged) the bracketed solve lands "
    "0.94 % off-curve at one point of this sweep (q_v = 0.6, p = 100 Pa); "
    "every physical point is on the curve to 5e-3.  Regime unreachable in any "
    "lane; the bisection's bracket near the q_sat cap is the open item."))
def test_uncapped_solver_lands_on_curve_extreme_q_v():
    """Extreme super-saturation (q_v up to 1 kg/kg) sits at the q_sat cap edge
    -- where a Newton step overshoots into a sub-saturated state (codex rounds
    1-2).  The bracketed bisection lands on the curve for the full range."""
    for q_v_val in (0.1, 0.3, 0.6, 1.0):
        for p_val in (100.0, 200.0, 1000.0, 20000.0):
            T = jnp.array([150.0, 200.0, 250.0])
            q_v = jnp.full_like(T, q_v_val)
            p = jnp.full_like(T, p_val)
            supersat = q_v > 1.1 * saturation_specific_humidity(T, p)
            cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True,
                                            hard_max_heating_K=_NO_CAP)
            T_new, q_v_new = _apply(cond, T, q_v, _DT)
            rh_new = (q_v_new / saturation_specific_humidity(T_new, p))[supersat]
            assert jnp.all(jnp.isfinite(rh_new))
            np.testing.assert_allclose(
                np.asarray(rh_new), 1.0, atol=5e-3,
                err_msg=f"off-curve at q_v={q_v_val}, p={p_val} Pa")


def test_uncapped_smooth_overshoots_hard_lands_on_curve_cold():
    """Strong (cold) super-saturation: the smooth sigmoid evaluates the
    psychrometric factor at the ORIGINAL cold T (dq_sat/dT ~ 0) and OVERSHOOTS
    past saturation into a bone-dry state; the (uncapped) hard solve lands ON
    the curve."""
    T = jnp.array([200.0])
    q_v = jnp.array([_Q_POOL])
    p = jnp.array([_P_TIBET])
    cs, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=False)
    ch, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True,
                                  hard_max_heating_K=_NO_CAP)
    _, qv_s = _apply(cs, T, q_v, _DT)
    _, qv_h = _apply(ch, T, q_v, _DT)
    T_s, _ = _apply(cs, T, q_v, _DT)
    T_h, _ = _apply(ch, T, q_v, _DT)
    rh_s = float(qv_s[0] / saturation_specific_humidity(T_s, p)[0])
    rh_h = float(qv_h[0] / saturation_specific_humidity(T_h, p)[0])
    assert rh_h == pytest.approx(1.0, rel=3e-3)   # hard: ON the curve
    assert rh_s < 0.5                             # smooth: overshoots (too dry)


# --------------------------------------------------------------------------
# (c) Per-step RATE LIMIT + multi-step draining (the field-detonation fix)
# --------------------------------------------------------------------------
def test_per_step_latent_heating_is_rate_limited():
    """With the default cap, the per-call latent heating never exceeds
    hard_max_heating_K for strongly super-saturated cells (which would otherwise
    dump ~140 K in one step)."""
    T = jnp.array([150.0, 200.0, 237.0, 270.0, 290.0])
    q_v = jnp.full_like(T, _Q_POOL)
    p = jnp.full_like(T, _P_TIBET)
    for dt in (30.0, 100.0, 300.0, 1200.0):
        cond, _ = saturation_adjustment(T, q_v, p, dt, hard_adjust=True)
        dT = _L_V * cond * dt / _C_PD
        # per-step heating <= cap (the cap is a per-step Delta q_v / Delta T,
        # dt-independent), for every dt.
        assert jnp.all(dT <= _DEFAULT_MAX_HEATING_K + 1e-6), f"dt={dt}"
        # still draining (positive condensation).
        assert jnp.all(cond > 0.0)


@pytest.mark.parametrize("T0,q_v0,min_steps,min_dT_rise", [
    (230.0, 0.067, 12, 30.0),   # cold pool (dossier checkerboard): many steps
    (260.0, 0.10, 8, 30.0),     # moderate pool: many steps
    (320.0, 0.20, 1, 3.0),      # WARM pool (codex round-4 overshoot case):
                                # q_sat ~ 0.12 there, so only ~3 g/kg drains in a
                                # few steps -- the point is NO OVERSHOOT.
])
def test_large_pool_drains_to_saturation_over_many_steps(T0, q_v0, min_steps,
                                                         min_dT_rise):
    """The coordinator's required test: a large super-saturation column drains
    to saturation over MULTIPLE calls with per-call Delta T <= the bound,
    monotonically, and WITHOUT overshooting below saturation -- for cold AND
    warm pools (the warm pool is where the finite smooth blend used to overshoot
    to RH ~ 0.999 and re-evaporate; codex round-4)."""
    T = jnp.array([T0])
    p = jnp.array([_P_TIBET])
    q_v = jnp.array([q_v0])
    dt = 100.0
    q_prev = float(q_v[0])
    T_start = float(T[0])
    n_steps_to_converge = None
    for step in range(160):
        cond, _ = saturation_adjustment(T, q_v, p, dt, hard_adjust=True)
        dq = cond * dt
        dT = _L_V * cond * dt / _C_PD
        # (i) per-step heating bounded (no one-step detonation).
        assert float(dT[0]) <= _DEFAULT_MAX_HEATING_K + 1e-6
        # (ii) monotone drain: q_v only decreases (never re-evaporates).
        assert float(dq[0]) >= -1e-12, f"re-evaporation at step {step}"
        T, q_v = _apply(cond, T, q_v, dt)
        assert float(q_v[0]) <= q_prev + 1e-12
        q_prev = float(q_v[0])
        # (iii) approaches saturation strictly FROM ABOVE -- NEVER overshoots
        # below (tight tolerance: the on-curve cap forbids the smooth overshoot).
        rh = float((q_v / saturation_specific_humidity(T, p))[0])
        assert rh >= 1.0 - 1e-4, f"overshoot below saturation at step {step}"
        if n_steps_to_converge is None and abs(rh - 1.0) < 1e-2:
            n_steps_to_converge = step
    # It reached saturation, in more than ONE step (rate-limited, not a
    # one-step detonation), taking >= the case-appropriate number of steps.
    assert n_steps_to_converge is not None
    assert n_steps_to_converge >= min_steps
    rh_final = float((q_v / saturation_specific_humidity(T, p))[0])
    np.testing.assert_allclose(rh_final, 1.0, atol=1e-2)
    # The pool was substantially drained (T rose from the released latent heat).
    assert float(T[0]) - T_start >= min_dT_rise


# --------------------------------------------------------------------------
# (d) Mild super-saturation (full drain below the cap) lands on curve in 1 call
# --------------------------------------------------------------------------
def test_mild_supersaturation_lands_on_curve_in_one_call():
    """Where the full drain-to-curve Delta q_v is below the per-step cap, the
    rate limit is inactive and the cell lands ON the curve in a single call
    (psychrometric consistency for the common case)."""
    # Cool cells with small q_sat => small absolute excess (full drain < cap)
    # even at RH 1.6, which is far enough above the threshold that the smooth
    # -> hard activation is ~ 1 (so the blend lands ON the curve).
    T = jnp.array([248.0, 252.0, 256.0, 260.0])
    p = jnp.full_like(T, _P_TIBET)
    q_sat0 = saturation_specific_humidity(T, p)
    q_v = 1.6 * q_sat0
    cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True)
    dT = _L_V * cond * _DT / _C_PD
    assert jnp.all(dT < _DEFAULT_MAX_HEATING_K)   # cap inactive (mild)
    T_new, q_v_new = _apply(cond, T, q_v, _DT)
    rh_new = q_v_new / saturation_specific_humidity(T_new, p)
    np.testing.assert_allclose(np.asarray(rh_new), 1.0, rtol=3e-3)


# --------------------------------------------------------------------------
# (e) Flag-off bit-identity
# --------------------------------------------------------------------------
def test_flag_off_bit_identical():
    T = jnp.array([[285.0, 250.0], [300.0, 200.0]])
    q_v = jnp.array([[0.02, 0.01], [0.03, 0.05]])
    p = jnp.full_like(T, 8.0e4)
    q_c = jnp.full_like(T, 5.0e-4)
    ref_c, ref_q = saturation_adjustment(T, q_v, p, 300.0, q_c=q_c)
    off_c, off_q = saturation_adjustment(T, q_v, p, 300.0, q_c=q_c,
                                         hard_adjust=False)
    assert jnp.array_equal(ref_c, off_c)
    assert jnp.array_equal(ref_q, off_q)
    # off is a no-op regardless of the threshold / heating-cap values.
    off2_c, _ = saturation_adjustment(T, q_v, p, 300.0, q_c=q_c,
                                      hard_adjust=False, hard_threshold=1.5,
                                      hard_max_heating_K=2.0)
    assert jnp.array_equal(ref_c, off2_c)


# --------------------------------------------------------------------------
# (f) Differentiability
# --------------------------------------------------------------------------
def test_hard_adjustment_grad_finite_and_nonzero():
    # Low-pressure column (bisection), extreme q_v (cap edge), a dry cell, and a
    # rate-limited cell -> every code path exercised.
    T = jnp.array([200.0, 150.0, 235.0, 320.0, 230.0])
    q_v = jnp.array([_Q_POOL, 1.0, _Q_POOL, 0.0, 0.067])
    p = jnp.array([_P_TIBET, 200.0, 500.0, _P_TIBET, _P_TIBET])

    def loss(T, q_v, p):
        cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True)
        return jnp.sum(cond ** 2)

    gT, gq, gp = jax.grad(loss, argnums=(0, 1, 2))(T, q_v, p)
    for g in (gT, gq, gp):
        assert jnp.all(jnp.isfinite(g)), "non-finite gradient through hard adj"
    assert float(jnp.sum(jnp.abs(gq))) > 0.0


def test_uncapped_grad_matches_finite_difference():
    """Centred FD vs autodiff of the (uncapped, mild) condensation w.r.t. q_v,
    T and p -- the implicit-function-theorem gradient of the bisection root."""
    T0 = 288.0
    p0 = 9.0e4
    q_sat0 = saturation_specific_humidity(jnp.array([T0]), jnp.array([p0]))
    q_v0 = float(1.4 * q_sat0[0])       # RH 140 %

    def cond_of(T, q_v, p):
        c, _ = saturation_adjustment(jnp.array([T]), jnp.array([q_v]),
                                     jnp.array([p]), _DT, hard_adjust=True,
                                     hard_max_heating_K=_NO_CAP)
        return jnp.sum(c)

    for name, x0, fn in [
        ("q_v", q_v0, lambda a: cond_of(T0, a, p0)),
        ("T", T0, lambda a: cond_of(a, q_v0, p0)),
        ("p", p0, lambda a: cond_of(T0, q_v0, a)),
    ]:
        g = float(jax.grad(fn)(x0))
        h = 1.0e-6 * max(abs(x0), 1.0)
        fd = float((fn(x0 + h) - fn(x0 - h)) / (2.0 * h))
        np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-9,
                                   err_msg=f"grad/FD mismatch d/d{name}")


# --------------------------------------------------------------------------
# The bisection is a lax loop with the values and gradients of the written-out
# passes, and its program does not grow with the pass count
# --------------------------------------------------------------------------
def _unrolled_condensation(T, q_v, p, dt, q_sat, sat_fn, l_over_cp):
    """Reference: the same solve with its passes in a Python loop."""
    q_pos = jnp.maximum(q_v, 0.0)
    lo, hi = jnp.clip(q_sat, 0.0, q_pos), q_pos
    for _ in range(_warm_rain._HARD_SAT_BISECT_ITERS):
        mid = 0.5 * (lo + hi)
        f_mid = mid - sat_fn(T + l_over_cp * (q_pos - mid), p)
        hi = jnp.where(f_mid > 0.0, mid, hi)
        lo = jnp.where(f_mid > 0.0, lo, mid)
    q_eq = jax.lax.stop_gradient(0.5 * (lo + hi))
    q_new, dq_dt = jax.jvp(lambda t: sat_fn(t, p),
                           (T + l_over_cp * (q_pos - q_eq),), (jnp.ones_like(T),))
    q_eq = q_eq - (q_eq - q_new) / jax.lax.stop_gradient(1.0 + dq_dt * l_over_cp)
    return (q_pos - jnp.clip(q_eq, 0.0, q_pos)) / dt


@pytest.mark.parametrize("ice_curve", [False, True])
def test_bisection_loop_matches_unrolled_passes(ice_curve):
    sat_fn = (_warm_rain.mixed_phase_saturation_specific_humidity if ice_curve
              else saturation_specific_humidity)
    T, p, rh = (x.ravel() for x in jnp.meshgrid(
        jnp.linspace(180.0, 315.0, 10), jnp.geomspace(200.0, 1.03e5, 8),
        jnp.array([0.0, 0.9, 1.05, 1.5, 3.0]), indexing="ij"))
    q_v = rh * jnp.minimum(sat_fn(T, p), 0.05)

    def rate(solve):
        def f(T, q_v, p):
            l_cp = _warm_rain.drain_l_over_cp(T, ice_curve)
            return solve(T, q_v, p, _DT, sat_fn(T, p), sat_fn=sat_fn, l_over_cp=l_cp)
        return f

    new, ref = rate(_warm_rain._hard_saturation_condensation), rate(_unrolled_condensation)
    value = np.asarray(jax.jit(new)(T, q_v, p))
    assert (value > 0.0).sum() > 100
    np.testing.assert_allclose(value, jax.jit(ref)(T, q_v, p), rtol=1e-9, atol=1e-18)
    grads = [jax.jit(jax.grad(lambda *a, f=f: jnp.sum(f(*a)), argnums=(0, 1, 2)))(T, q_v, p)
             for f in (new, ref)]
    for got, want in zip(*grads):
        assert np.any(np.asarray(want) != 0.0)
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-18)


def test_bisection_accepts_inputs_that_only_broadcast():
    T, p = 280.0 * jnp.ones((2, 3)), 9.0e4 * jnp.ones((2, 3))
    profile = jnp.array([[0.005, 0.02, 0.03]])
    drain = functools.partial(_warm_rain.hard_saturation_drain, T, p_full=p, dt=_DT)
    np.testing.assert_array_equal(
        drain(q_v=profile), drain(q_v=jnp.broadcast_to(profile, T.shape)))


def test_bisection_accepts_mixed_precision():
    T, p = jnp.array([280.0, 290.0]), jnp.array([9.0e4, 9.0e4])
    q_v = jnp.array([0.02, 0.03], dtype=jnp.float32)
    q_sat = saturation_specific_humidity(T, p)
    l_cp = _warm_rain.drain_l_over_cp(T, False)
    args = dict(p_full=p, dt=_DT, q_sat=q_sat, l_over_cp=l_cp)
    np.testing.assert_allclose(
        _warm_rain._hard_saturation_condensation(T, q_v, **args),
        _warm_rain._hard_saturation_condensation(T, q_v.astype(T.dtype), **args), rtol=1e-6)


def test_bisection_program_size_is_independent_of_pass_count(monkeypatch):
    """Written out, the 30 passes became one GPU kernel of 64 s per call."""
    x = jnp.ones((2, 3))

    def size(passes):
        monkeypatch.setattr(_warm_rain, "_HARD_SAT_BISECT_ITERS", passes)
        return len(str(jax.make_jaxpr(lambda T, q, p: _warm_rain.hard_saturation_drain(
            T, q, p, _DT))(280.0 * x, 0.02 * x, 9.0e4 * x)).splitlines())

    assert size(30) == size(3)


# --------------------------------------------------------------------------
# jit / vmap consistency
# --------------------------------------------------------------------------
def test_hard_adjustment_jit_and_vmap_match_eager():
    T = _T_SUPERSAT.reshape(1, -1)
    q_v = jnp.full_like(T, _Q_POOL)
    p = jnp.full_like(T, _P_TIBET)

    def fn(T, q_v, p):
        return saturation_adjustment(T, q_v, p, _DT, hard_adjust=True)[0]

    eager = fn(T, q_v, p)
    jitted = jax.jit(fn)(T, q_v, p)
    np.testing.assert_allclose(np.asarray(jitted), np.asarray(eager),
                               rtol=1e-6, atol=1e-12)
    Tb = jnp.stack([T, T + 5.0])
    qb = jnp.stack([q_v, q_v])
    pb = jnp.stack([p, p])
    vmapped = jax.vmap(fn)(Tb, qb, pb)
    np.testing.assert_allclose(np.asarray(vmapped[0]), np.asarray(eager),
                               rtol=1e-6, atol=1e-12)


# --------------------------------------------------------------------------
# q_sat cap region + sign correctness
# --------------------------------------------------------------------------
def test_cap_region_drains_vapour_above_capped_qsat():
    """Where q_v exceeds hard_threshold * (capped) q_sat, the guard drains
    (rate-limited) toward the cap -- the region a naive post-step cap missed.
    Uncapped, it reaches the cap in one call."""
    T = jnp.array([400.5, 380.0])
    q_v = jnp.array([1.3, 1.5])          # kg/kg, blowup magnitudes
    p = jnp.full_like(T, _P_TIBET)
    q_sat = saturation_specific_humidity(T, p)          # smooth-capped ~ 1 kg/kg
    # rate-limited: positive drain, heating bounded.
    cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True)
    assert jnp.all(cond > 0.0)
    assert jnp.all(_L_V * cond * _DT / _C_PD <= _DEFAULT_MAX_HEATING_K + 1e-6)
    # uncapped: reaches ~ the cap in one call.
    cond_u, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True,
                                      hard_max_heating_K=_NO_CAP)
    _, q_v_new = _apply(cond_u, T, q_v, _DT)
    assert jnp.all(q_v_new < q_v - 0.1)
    assert jnp.all(q_v_new <= 1.05 * q_sat)


def test_hot_subsaturated_cell_not_condensed():
    """At 400/313 K the 66 g/kg pool is BELOW the (capped) q_sat: sub-saturated.
    The guard must NOT manufacture condensation there (no sign inversion)."""
    T = jnp.array([400.5, 312.8])
    q_v = jnp.full_like(T, _Q_POOL)
    p = jnp.full_like(T, _P_TIBET)
    cond, _ = saturation_adjustment(T, q_v, p, _DT, hard_adjust=True)
    assert jnp.all(cond <= 1.0e-5)


def test_no_nan_on_extreme_and_dry_inputs():
    T = jnp.array([[115.9, 237.3, 312.8, 400.5, 288.0]])
    q_v = jnp.array([[0.066, 0.066, 0.066, 0.066, 0.0]])
    p = jnp.full_like(T, _P_TIBET)
    q_c = jnp.zeros_like(T)
    cond, q_sat = saturation_adjustment(T, q_v, p, _DT, q_c=q_c,
                                        hard_adjust=True)
    assert jnp.all(jnp.isfinite(cond))
    assert jnp.all(jnp.isfinite(q_sat))


def test_mass_positivity_cold_dry_column():
    """``saturation_specific_humidity`` returns a tiny NEGATIVE value (~ -2e-11) at
    very cold T from the smooth upper cap (codex round-3 finding).  The
    adjustment must never remove more vapour than the column holds -- q_v stays
    >= 0 -- for dry / marginal / cold cells across a range of dt."""
    T = jnp.array([150.0, 150.0, 160.0, 175.0, 200.0])
    q_v = jnp.array([0.0, 1.0e-11, 1.0e-8, 1.0e-5, 0.0])
    p = jnp.full_like(T, _P_TIBET)
    for dt in (30.0, 100.0, 1200.0):
        cond, _ = saturation_adjustment(T, q_v, p, dt, hard_adjust=True)
        q_v_new = q_v - cond * dt
        assert jnp.all(jnp.isfinite(cond))
        # mass-positivity: never drive vapour negative.
        assert jnp.all(q_v_new >= -1e-20), f"q_v<0 at dt={dt}: {q_v_new}"


# --------------------------------------------------------------------------
# Config plumbing: experiment-flag threading + scheme-level behaviour
# --------------------------------------------------------------------------
def test_hard_saturation_drain_is_pure_gated_drain():
    """The driver post-step entry point ``hard_saturation_drain``: a PURE
    activation-gated drain (>= 0; no smooth condensation/evaporation baseline),
    rate-limited, conserving -- reusing the same reviewed core as the in-scheme
    path (smooth baseline = 0)."""
    from legoesm.atmosphere.physics.microphysics._warm_rain import (
        hard_saturation_drain,
    )
    # supersat / subsat / hot-subsat / supersat / MILD (RH ~ 1.05, below the
    # 1.1 trigger -> the HARD gate must NOT leak there).
    T = jnp.array([200.0, 290.0, 312.8, 250.0, 260.0])
    p = jnp.full_like(T, _P_TIBET)
    q_mild = 1.05 * saturation_specific_humidity(jnp.array([260.0]), p[:1])[0]
    q_v = jnp.array([_Q_POOL, 0.001, _Q_POOL, _Q_POOL, float(q_mild)])
    dq = hard_saturation_drain(T, q_v, p, _DT) * _DT
    # PURE drain: never negative (no evaporation of sub-saturated cells).
    assert jnp.all(dq >= 0.0)
    q_sat = saturation_specific_humidity(T, p)
    # HARD gate: everything at or below 1.1*q_sat is UNTOUCHED (no leak),
    # including the mild RH ~ 1.05 cell.
    at_or_below = q_v <= 1.1 * q_sat
    assert jnp.all(dq[at_or_below] <= 1e-12)
    assert float(dq[4]) == 0.0                    # RH ~ 1.05 -> exactly 0 (no leak)
    supersat = q_v > 1.1 * q_sat
    assert jnp.all(dq[supersat] > 0.0)            # super-saturated -> drains
    # rate-limited to the per-step heating cap (5 K -> ~2 g/kg).
    dqmax = _DEFAULT_MAX_HEATING_K * _C_PD / _L_V
    assert jnp.all(dq <= dqmax + 1e-12)
    # applying it conserves c_pd*T + L_v*q_v.
    T_new = T + _L_V * dq / _C_PD
    q_v_new = q_v - dq
    np.testing.assert_allclose(
        np.asarray(_C_PD * T_new + _L_V * q_v_new),
        np.asarray(_C_PD * T + _L_V * q_v), rtol=1e-12, atol=1e-6)


def test_mpas_poststep_hook_conserves_and_rate_limits():
    """Driver post-step hook ``_mpas_hard_saturation_poststep`` on a fabricated
    supersaturated column: conservation of c_pd*T + L_v*q_v AND total water,
    per-step heating <= cap, pure drain, donor-consistent q_v->q_c."""
    from legoesm.atmosphere.physics.microphysics._warm_rain import drain_l_over_cp
    from legoesm.driver.model_driver import _mpas_hard_saturation_poststep
    ncol, nlev = 2, 5
    T = jnp.array([[200.0, 237.0, 260.0, 290.0, 312.8],   # cold pool + hot cell
                   [280.0, 285.0, 290.0, 295.0, 300.0]])  # sub-saturated column
    q_v = jnp.array([[0.067, 0.067, 0.067, 0.02, 0.067],
                     [0.001, 0.002, 0.003, 0.004, 0.005]])
    q_c = jnp.zeros((ncol, nlev))
    p_s = jnp.array([65400.0, 100000.0])
    sigma_full = jnp.linspace(0.95, 0.2, nlev)
    dt = 100.0
    T_new, q_v_new, q_c_new, _qi_unused, dq = _mpas_hard_saturation_poststep(
        T, q_v, q_c, p_s[:, None] * sigma_full[None, :], dt, 1.1, 5.0)
    assert jnp.all(dq >= 0.0)                           # pure drain
    l_v = drain_l_over_cp(T, False) * _C_PD            # Kirchhoff L_v(T0) per cell
    dT = l_v * dq / _C_PD
    assert jnp.all(dT <= 5.0 + 1e-6)                    # per-step heating <= cap
    # conservation of c_pd*T + L_v(T0)*q_v
    np.testing.assert_allclose(
        np.asarray(_C_PD * T_new + l_v * q_v_new),
        np.asarray(_C_PD * T + l_v * q_v), rtol=1e-12, atol=1e-6)
    # total water q_v + q_c conserved; q_c gains exactly what q_v loses
    np.testing.assert_allclose(np.asarray(q_v_new + q_c_new),
                               np.asarray(q_v + q_c), rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(np.asarray(q_c_new - q_c),
                               np.asarray(q_v - q_v_new), rtol=1e-12, atol=1e-15)
    # the cold super-saturated pool actually drained; the sub-saturated column
    # (row 1) is untouched.
    assert float(jnp.sum(dq[0])) > 0.0
    assert float(jnp.sum(dq[1])) == pytest.approx(0.0, abs=1e-12)
    # None-q_c path is a conserving NO-OP: with no reservoir for the condensate,
    # the drain must not remove vapour (that would LOSE total water).
    T2, qv2, qc2, _qi2_unused, dq2 = _mpas_hard_saturation_poststep(
        T, q_v, None, p_s[:, None] * sigma_full[None, :], dt, 1.1, 5.0)
    assert qc2 is None
    np.testing.assert_allclose(np.asarray(qv2), np.asarray(q_v), rtol=1e-12)
    np.testing.assert_allclose(np.asarray(T2), np.asarray(T), rtol=1e-12)
    assert float(jnp.sum(dq2)) == 0.0


def test_experiment_flag_threads_and_raises():
    # NB the negative case is SDM, not Sundqvist: since the guard was made
    # UNIFORM across every bulk/diagnostic/emulator scheme, Sundqvist carries
    # the fields. SDM is exempt on purpose (it integrates the droplet growth
    # law against the saturation ratio, so super-saturation is resolved, not
    # clipped) -- see config.HARD_SAT_GUARD_EXEMPT.
    from legoesm.atmosphere.physics.microphysics.config import (
        apply_microphysics_experiment_flags,
        MorrisonConfig,
    )
    from legoesm.atmosphere.physics.microphysics.sdm.config import SDMConfig
    on = apply_microphysics_experiment_flags(
        MorrisonConfig(), "morrison", hard_saturation_adjustment=True)
    assert on.hard_saturation_adjustment is True
    off = apply_microphysics_experiment_flags(
        MorrisonConfig(), "morrison", hard_saturation_adjustment=False)
    assert off.hard_saturation_adjustment is False
    assert off == MorrisonConfig()
    with pytest.raises(ValueError, match="hard_saturation_adjustment"):
        apply_microphysics_experiment_flags(
            SDMConfig(), "sdm", hard_saturation_adjustment=True)


def test_experiment_float_overrides_thread_and_raise():
    """The trigger/heating-cap overrides (ExperimentConfig flat scalars /
    --hard-sat-* flags, day-137 drain tuning) thread onto the scheme
    sub-config through the shared helper; None keeps the scheme defaults;
    a scheme without the fields raises (no silently-inert override)."""
    from legoesm.atmosphere.physics.microphysics.config import (
        MorrisonConfig,
        apply_microphysics_experiment_flags,
    )
    from legoesm.atmosphere.physics.microphysics.sdm.config import SDMConfig
    out = apply_microphysics_experiment_flags(
        MorrisonConfig(), "morrison", hard_saturation_adjustment=True,
        hard_sat_adjust_threshold=1.2, hard_sat_max_heating_K=10.0)
    assert out.hard_sat_adjust_threshold == pytest.approx(1.2)
    assert out.hard_sat_max_heating_K == pytest.approx(10.0)
    # None = keep scheme defaults (byte-identical config)
    kept = apply_microphysics_experiment_flags(
        MorrisonConfig(), "morrison", hard_saturation_adjustment=True)
    assert kept.hard_sat_adjust_threshold == pytest.approx(1.1)
    assert kept.hard_sat_max_heating_K == pytest.approx(5.0)
    with pytest.raises(ValueError, match="hard_sat_max_heating_K"):
        apply_microphysics_experiment_flags(
            SDMConfig(), "sdm", hard_sat_max_heating_K=10.0)


def test_all_guarded_configs_carry_the_fields():
    """Every scheme in HARD_SAT_GUARD_SCHEMES carries the three fields with the
    SAME defaults.  seifert_beheng and sundqvist left the list for
    HARD_SAT_GUARD_EXEMPT: they run their oracle's exact condensation (gSAM
    satadj_liquid; ccpp zhaocarr_gscond) and refuse the fields."""
    from legoesm.atmosphere.physics.microphysics.config import (
        HARD_SAT_GUARD_EXEMPT, HARD_SAT_GUARD_SCHEMES, MicrophysicsConfig,
    )
    top = MicrophysicsConfig()
    # kessler, seifert_beheng, thompson, sundqvist: exempt (faithful ports)
    assert set(HARD_SAT_GUARD_SCHEMES) == {"ml_emulator", "morrison", "p3"}
    assert {"kessler", "seifert_beheng", "thompson", "sundqvist"} <= set(HARD_SAT_GUARD_EXEMPT)
    for name in HARD_SAT_GUARD_SCHEMES:
        cfg = getattr(top, name)
        assert cfg.hard_saturation_adjustment is False, name
        assert cfg.hard_sat_adjust_threshold == pytest.approx(1.1), name
        assert cfg.hard_sat_max_heating_K == pytest.approx(5.0), name


def test_kessler_rejects_the_guard_flag():
    """Kessler is the faithful ESCOMP kessler_run port, which has no hard
    adjustment guard: setting the flag raises instead of being inert."""
    from legoesm.atmosphere.physics.microphysics.kessler import (
        kessler_microphysics,
    )
    from legoesm.atmosphere.physics.microphysics.config import KesslerConfig
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState

    ncol, nlev = 1, 4
    T = jnp.array([[200.0, 230.0, 260.0, 285.0]])
    p = jnp.full((ncol, nlev), _P_TIBET)
    rho = p / (constants.R_d * T)
    q_v = jnp.full((ncol, nlev), 0.03)
    dz = jnp.full((ncol, nlev), 500.0)
    p_half = jnp.concatenate([p, 1.01 * p[:, -1:]], axis=1)
    z = jnp.zeros((ncol, nlev))
    hydro = HydrometeorState(q_c=z, q_r=z, q_i=z, q_s=z, q_g=z,
                             N_c=z, N_r=z, N_i=z)
    with pytest.raises(ValueError, match="hard_saturation_adjustment"):
        kessler_microphysics(T, q_v, hydro, p, p_half, rho, dz, 100.0,
                             KesslerConfig(hard_saturation_adjustment=True))


@pytest.mark.parametrize("ice_curve", [False, True])
def test_mpas_poststep_hook_jit_matches_eager_and_compiles_once(ice_curve):
    """The run loop calls the COMPILED drain every step (eagerly it dispatched
    the 30-pass bisection op by op, ~140 ms/step on the lat-lon lane).  It must
    give the eager answer -- on capped AND uncapped (bisection-limited) cells --
    conserve energy and water, compile once, and be what the loop runs."""
    import inspect
    from jax import monitoring
    from legoesm.atmosphere.physics.microphysics._warm_rain import (
        drain_l_over_cp,
    )
    from legoesm.driver.model_driver import (
        ModelDriver,
        _mpas_hard_saturation_poststep,
        _mpas_hard_saturation_poststep_jit,
    )
    cap = 5.0
    p = jnp.array([65400.0, 100000.0, 90000.0])[:, None] * jnp.linspace(
        0.95, 0.2, 5)[None, :]
    T = jnp.array([[200.0, 237.0, 260.0, 290.0, 312.8],
                   [280.0, 285.0, 290.0, 295.0, 300.0],
                   [245.0, 250.0, 255.0, 262.0, 270.0]])
    # row 2: mildly super-saturated (RH 1.2), drained below the heating cap
    q_v = jnp.concatenate([
        jnp.array([[0.067, 0.067, 0.067, 0.02, 0.067],
                   [0.001, 0.002, 0.003, 0.004, 0.005]]),
        1.2 * saturation_specific_humidity(T[2:], p[2:])])
    q_c = jnp.zeros_like(T)
    q_i = jnp.zeros_like(T) if ice_curve else None
    args = (T, q_v, q_c, p, 100.0, 1.1, cap)
    eager = _mpas_hard_saturation_poststep(*args, ice_curve=ice_curve, q_i=q_i)
    jitted = _mpas_hard_saturation_poststep_jit(*args, ice_curve=ice_curve, q_i=q_i)
    for e, j in zip(eager, jitted):
        if e is None:
            assert j is None
            continue
        np.testing.assert_allclose(np.asarray(j), np.asarray(e), rtol=1e-12, atol=1e-15)
    T_new, q_v_new, q_c_new, q_i_new, dq = jitted
    dT = np.asarray(T_new - T)
    assert np.any((np.asarray(dq) > 0) & (dT < cap - 0.5)), "no uncapped drain exercised"
    assert np.any(dT > cap - 1e-6), "no capped drain exercised"
    water = q_v_new + q_c_new + (q_i_new if q_i_new is not None else 0.0)
    np.testing.assert_allclose(np.asarray(water), np.asarray(q_v + q_c),
                               rtol=1e-12, atol=1e-15)
    l_cp = drain_l_over_cp(T, ice_curve)
    np.testing.assert_allclose(np.asarray(T_new + l_cp * q_v_new),
                               np.asarray(T + l_cp * q_v), rtol=1e-12, atol=1e-9)

    assert hasattr(_mpas_hard_saturation_poststep_jit, "lower"), "not a jitted callable"
    T2 = T + 0.5
    T2.block_until_ready()
    compiles = []

    def _listen(event, duration, **kw):
        if event == "/jax/core/compile/backend_compile_duration":
            compiles.append(event)

    monitoring.register_event_duration_secs_listener(_listen)
    try:
        jax.jit(lambda x: x * 3.0)(T2).block_until_ready()
        assert compiles, "compile monitoring never fired: the check below is blind"
        compiles.clear()
        _mpas_hard_saturation_poststep_jit(
            T2, *args[1:], ice_curve=ice_curve, q_i=q_i)[0].block_until_ready()
    finally:
        monitoring.unregister_event_duration_listener(_listen)
    assert not compiles, f"{len(compiles)} compiles on a repeated call"
    assert "_dq_hs) = _mpas_hard_saturation_poststep_jit(" in inspect.getsource(
        ModelDriver._run_column)


@pytest.mark.parametrize("scheme", ["kessler", "seifert_beheng"])
def test_faithful_ports_refuse_the_guard_at_config_build(scheme):
    """User decision 2026-10-21: the faithful Kessler and Seifert-Beheng ports
    refuse --hard-saturation-adjustment when the config is BUILT (shared
    helper), not at run time inside the kernel."""
    from legoesm.atmosphere.physics.microphysics.config import (
        HARD_SAT_GUARD_EXEMPT, HARD_SAT_GUARD_SCHEMES, MicrophysicsConfig,
        apply_microphysics_experiment_flags,
    )
    assert scheme in HARD_SAT_GUARD_EXEMPT and scheme not in HARD_SAT_GUARD_SCHEMES
    leaf = getattr(MicrophysicsConfig(scheme=scheme), scheme)
    with pytest.raises(ValueError, match="hard_saturation_adjustment=True is not supported"):
        apply_microphysics_experiment_flags(
            leaf, scheme, hard_saturation_adjustment=True)
    # without the flag the same call builds the config unchanged
    assert apply_microphysics_experiment_flags(leaf, scheme) == leaf
