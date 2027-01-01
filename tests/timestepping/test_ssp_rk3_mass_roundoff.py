"""SSP-RK3 must not inject a systematic roundoff mass drift.

The Shu-Osher stage blends ``a*state + b*candidate`` with stored float64
weights ``1/3 + 2/3 = 1 - 2**-54`` rescale every conserved integral by
``a + b`` each step: a mass drift LINEAR in the step count (measured
-3.26e-13/day on the lat-lon SW modon).  The shared integrator evaluates the
blends in increment form ``state + b*(candidate - state)``, whose implied
weights sum to one exactly, so a flux-form (telescoping) problem conserves
mass to a few ulp independent of N.

The test runs a periodic centered-flux advection (``sum F == 0`` up to the
roundoff of the stage updates) and checks:
  * shipped ``ssp_rk3_step`` / ``ssp_rk3_step_scan``: |drift| <= a few tens of
    eps at both N and 10N (no linear growth);
  * the old ``a*x + b*y`` form (reconstructed here) drifts >= ~O(eps) per step,
    proving the problem is sensitive enough to catch a revert.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.timestepping import semi_implicit
from legoesm.timestepping.dispatch import available_integrators, dispatch_integrator
from legoesm.timestepping.pytree_ops import pytree_axpy, pytree_linear_combination
from legoesm.timestepping.ssp_rk3 import integrate_scan, ssp_rk3_step, ssp_rk3_step_scan

_EPS = float(np.finfo(np.float64).eps)
_N_SHORT, _N_LONG = 400, 4000
_TOL_EPS = 32.0  # measured new-form |drift| <= ~4 eps at N=4000


def _old_form_step(state, tendency_fn, dt):
    k1 = pytree_axpy(state, tendency_fn(state), dt)
    k2 = pytree_linear_combination(
        state, pytree_axpy(k1, tendency_fn(k1), dt), 0.75, 0.25)
    return pytree_linear_combination(
        state, pytree_axpy(k2, tendency_fn(k2), dt), 1.0 / 3.0, 2.0 / 3.0)


def _problem():
    n = 64
    x = np.arange(n) / n
    h0 = {"h": jnp.asarray(1.0 + 0.1 * np.sin(2.0 * np.pi * x)),
          "q": jnp.asarray(2.0 + 0.3 * np.cos(4.0 * np.pi * x))}

    def tendency(s):
        # Centered flux divergence, periodic: telescopes to zero.
        return jax.tree.map(
            lambda v: -0.25 * (jnp.roll(v, -1) - jnp.roll(v, 1)), s)

    return h0, tendency


def _rel_drift_eps(step, n_steps, dtype=jnp.float64):
    s0, tend = _problem()
    s0 = {k: v.astype(dtype) for k, v in s0.items()}
    run = jax.jit(lambda s: jax.lax.fori_loop(
        0, n_steps, lambda i, x: step(x, tend, 1.0), s))
    s1 = run(s0)
    out = []
    for k in s0:
        m0 = math.fsum(np.asarray(s0[k]).tolist())
        m1 = math.fsum(np.asarray(s1[k]).tolist())
        out.append(abs(m1 - m0) / m0 / float(jnp.finfo(dtype).eps))
    return max(out)


def _ssp_rk3_step_si(state, tendency_fn, dt):
    """The semi-implicit SSP-RK3 with an identity implicit correction."""
    return semi_implicit.ssp_rk3_step_si(
        state, tendency_fn, dt, SimpleNamespace(Gamma=jnp.zeros((1, 1))), None)


@pytest.mark.parametrize("dtype", [jnp.float64, jnp.float32], ids=["fp64", "fp32"])
@pytest.mark.parametrize("name", [*available_integrators(), "ssp_rk3_si"])
def test_every_integrator_keeps_the_mass(name, dtype, monkeypatch):
    """No shared integrator may rescale the state: with stage weights that do
    not sum to one the 5-stage schemes lost 2.3e-8 of the mass per fp32 step
    and gained 1e-15 per fp64 step (the published weights sum to 1 + 9e-16)."""
    monkeypatch.setattr(semi_implicit, "si_correction", lambda y, *_: y)

    def step(state, tendency_fn, dt):
        if name == "ssp_rk3_si":
            return _ssp_rk3_step_si(state, tendency_fn, dt)
        return dispatch_integrator(state, tendency_fn, dt, name)
    assert _rel_drift_eps(step, _N_LONG, dtype) <= _TOL_EPS


@pytest.mark.parametrize("step", [ssp_rk3_step, ssp_rk3_step_scan],
                         ids=["inline", "scan"])
def test_mass_drift_bounded_independent_of_n(step):
    d_short = _rel_drift_eps(step, _N_SHORT)
    d_long = _rel_drift_eps(step, _N_LONG)
    assert d_short <= _TOL_EPS, d_short
    assert d_long <= _TOL_EPS, d_long


def test_old_weight_form_drifts_linearly():
    """Sensitivity guard: the reverted a*x + b*y form fails the bound."""
    d_short = _rel_drift_eps(_old_form_step, _N_SHORT)
    d_long = _rel_drift_eps(_old_form_step, _N_LONG)
    assert d_long > 10.0 * _TOL_EPS, d_long
    assert d_long > 5.0 * d_short, (d_short, d_long)


def test_integrate_scan_conserves_mass():
    s0, tend = _problem()
    s1, _ = integrate_scan(s0, tend, _N_LONG, 1.0, return_trajectory=False)
    for k in s0:
        m0 = math.fsum(np.asarray(s0[k]).tolist())
        m1 = math.fsum(np.asarray(s1[k]).tolist())
        assert abs(m1 - m0) / m0 / _EPS <= _TOL_EPS, k


def test_stage_one_passthrough_and_grad():
    """Scan stage 0 is bit-exact axpy; both variants stay differentiable."""
    s0, tend = _problem()
    a = ssp_rk3_step(s0, tend, 0.1)
    b = ssp_rk3_step_scan(s0, tend, 0.1)
    for k in s0:
        np.testing.assert_allclose(np.asarray(a[k]), np.asarray(b[k]),
                                   rtol=1e-13, atol=0)

    def loss(step, s):
        return jnp.sum(step(s, tend, 0.1)["h"] ** 2)

    g1 = jax.grad(lambda s: loss(ssp_rk3_step, s))(s0)
    g2 = jax.grad(lambda s: loss(ssp_rk3_step_scan, s))(s0)
    for k in s0:
        assert np.all(np.isfinite(np.asarray(g1[k])))
        np.testing.assert_allclose(np.asarray(g1[k]), np.asarray(g2[k]),
                                   rtol=1e-12, atol=1e-14)


def test_scan_stage_zero_select_mixed_precision_and_complex():
    """Scan stage 0 must return the (cast) axpy itself, not ``s + (k - s)``.

    float32 state ``r = 1`` with a float64 stage-0 tendency ``-1 + 2**-25``:
    the cast axpy is exactly ``2**-25`` but ``1 + (2**-25 - 1)`` rounds to 0
    in float32.  The stage-1 tendency distinguishes the two (7 vs 0), so
    dropping the select changes the result by O(1).  A complex128 leaf rides
    along to pin dtype preservation and AD on spectral-like leaves.
    """
    tiny = -1.0 + 2.0 ** -25

    def tend(s):
        r = s["r"].astype(jnp.float64)
        f64 = lambda v: jnp.asarray(v, jnp.float64)  # strong f64 (not weak)
        fr = jnp.where(r > 0.5, f64(tiny), jnp.where(r > 0.0, f64(7.0), f64(0.0)))
        return {"r": fr, "c": 0.1j * s["c"]}

    s0 = {"r": jnp.ones((3,), jnp.float32),
          "c": jnp.asarray([1.0 + 2.0j, -0.5 + 0.1j, 0.3 - 1.0j])}
    out = ssp_rk3_step_scan(s0, tend, 1.0)
    assert out["r"].dtype == jnp.float32
    assert out["c"].dtype == jnp.complex128
    # Independent float64 hand reference: k1 = 2**-25 -> F = 7 ->
    # k2 = 1 + (7 + 2**-25 - 1)/4 = 2.5 -> F = tiny -> k3 = 1 + 2/3*(1.5+tiny-1+...)
    k1 = 2.0 ** -25
    k2 = 1.0 + 0.25 * ((k1 + 7.0) - 1.0)
    k3 = 1.0 + (2.0 / 3.0) * ((k2 + tiny) - 1.0)
    np.testing.assert_allclose(np.asarray(out["r"]), k3, rtol=1e-6)
    ref = ssp_rk3_step(s0, tend, 1.0)
    np.testing.assert_allclose(np.asarray(out["c"]), np.asarray(ref["c"]),
                               rtol=1e-13)

    def loss(step, s):
        o = step(s, tend, 1.0)
        return jnp.sum(o["r"].astype(jnp.float64)) + jnp.sum(jnp.abs(o["c"]) ** 2)

    g_scan = jax.grad(lambda s: loss(ssp_rk3_step_scan, s))(s0)
    g_ref = jax.grad(lambda s: loss(ssp_rk3_step, s))(s0)
    for k in s0:
        assert g_scan[k].dtype == s0[k].dtype
        assert np.all(np.isfinite(np.asarray(g_scan[k])))
        np.testing.assert_allclose(np.asarray(g_scan[k]), np.asarray(g_ref[k]),
                                   rtol=1e-6, atol=1e-7)
