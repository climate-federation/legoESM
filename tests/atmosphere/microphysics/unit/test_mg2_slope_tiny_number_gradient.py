"""MG2 size-distribution slope at a tiny positive number concentration.

The slope ``lam = (pi rho N / q)^(1/3)`` has derivative ``(1/3) x^(-2/3)``
in its argument, unbounded as ``N -> 0+``.  The classical WeatherBench lane
seeds snow number at zero and transport leaves values like 1e-290; the
cube-root slope there (~1e190) leaked through the smooth lower clamp as a
~1e149 cotangent and overflowed the training adjoint.  The argument is now
floored at ``(F lam_min)^3`` (``_MG2_SLOPE_ARG_FLOOR_FRAC``), where the clamp
already pins the slope.

``frac=0`` restores the unfloored function exactly (``safe_pow(0) = 0``), so
it is both the forward reference and the reverted-fix mutation.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.atmosphere.physics.microphysics.config import (  # noqa: E402
    MorrisonConfig, resolve_unset_ice_snow_d_auto)

GRAD_BOUND = 1.0e10
FWD_RTOL = 1.0e-14
Q = 1.0e-6
TINY_N = (1.0e-290, 1.0e-200, 1.0e-30)


def _snow(q, n):
    return W.mg2_snow_slope(q, n, MorrisonConfig())


def _ice_cfg():
    return resolve_unset_ice_snow_d_auto(MorrisonConfig())


def _ice(q, n):
    cfg = _ice_cfg()
    return W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, cfg.ice_snow_d_auto,
                           log_width=cfg.mg2_ice_slope_log_width)


def _snow_hard(q, n):
    return W.mg2_snow_slope(q, n, MorrisonConfig(), psd_sharpness=jnp.inf)


def _ice_clip(q, n):
    """``log_width = 0``: the hard-clip branch of ``_mg2_size_dist_basic``."""
    cfg = _ice_cfg()
    return W.mg2_ice_slope(q, n, cfg.rho_cloud_ice, cfg.ice_snow_d_auto, log_width=0.0)


SLOPES = {"snow": _snow, "ice": _ice, "snow_hard": _snow_hard, "ice_clip": _ice_clip}


def _grads(fn, q, n):
    q = jnp.asarray(q, jnp.float64)
    n = jnp.asarray(n, jnp.float64)
    d_n = jax.grad(lambda v: fn(q, v)[0])(n)
    d_lam = jax.grad(lambda v: fn(q, v)[1])(n)
    return float(d_n), float(d_lam)


@pytest.mark.parametrize("name", sorted(SLOPES))
@pytest.mark.parametrize("n", (0.0, -1.0e-30) + TINY_N)
def test_slope_gradient_bounded_at_tiny_number(name, n):
    for g in _grads(SLOPES[name], Q, n):
        assert np.isfinite(g)
        assert abs(g) <= GRAD_BOUND, (name, n, g)


def test_unfloored_snow_slope_gradient_explodes(monkeypatch):
    """Mutation: without the floor the snow slope's N-gradient is huge."""
    monkeypatch.setattr(W, "_MG2_SLOPE_ARG_FLOOR_FRAC", 0.0)
    worst = max(abs(g) for n in TINY_N for g in _grads(_snow, Q, n))
    assert worst > GRAD_BOUND


@pytest.mark.parametrize("name", sorted(SLOPES))
@pytest.mark.parametrize("n", (0.0, -1.0e-30) + TINY_N + (1.0e2, 1.0e5, 1.0e7))
def test_floor_leaves_forward_unchanged(name, n, monkeypatch):
    floored = [float(v) for v in SLOPES[name](jnp.float64(Q), jnp.float64(n))]
    monkeypatch.setattr(W, "_MG2_SLOPE_ARG_FLOOR_FRAC", 0.0)
    ref = [float(v) for v in SLOPES[name](jnp.float64(Q), jnp.float64(n))]
    np.testing.assert_allclose(floored, ref, rtol=FWD_RTOL, atol=0.0)


@pytest.mark.parametrize("name", ("snow", "ice"))
def test_slope_continuous_across_floor(name):
    cfg = MorrisonConfig()
    if name == "snow":
        shape, lam_min = cfg.rho_snow * np.pi, cfg.lams_min
    else:
        icfg = _ice_cfg()
        shape = icfg.rho_cloud_ice * np.pi
        lam_min = W.mg2_ice_lambda_bounds(icfg.ice_snow_d_auto)[0]
    n_floor = (lam_min * W._MG2_SLOPE_ARG_FLOOR_FRAC) ** 3 * Q / shape
    lo = SLOPES[name](jnp.float64(Q), jnp.float64(n_floor * (1 - 1e-6)))
    hi = SLOPES[name](jnp.float64(Q), jnp.float64(n_floor * (1 + 1e-6)))
    np.testing.assert_allclose([float(v) for v in lo], [float(v) for v in hi],
                               rtol=1e-12, atol=0.0)
    # the N-gradient peaks just above the floor
    for n in (n_floor * (1 - 1e-6), n_floor * (1 + 1e-6)):
        for g in _grads(SLOPES[name], Q, n):
            assert np.isfinite(g) and abs(g) <= GRAD_BOUND, (name, n, g)


@pytest.mark.parametrize("name", sorted(SLOPES))
def test_gradient_finite_at_qsmall_edge(name):
    for q in (W.MG2_QSMALL * (1 - 1e-9), W.MG2_QSMALL * (1 + 1e-9)):
        for g in _grads(SLOPES[name], q, 1.0e-290):
            assert np.isfinite(g) and abs(g) <= GRAD_BOUND


@pytest.mark.parametrize("name", ("snow", "ice"))
def test_check_grads_at_regular_point(name):
    from jax.test_util import check_grads
    fn = SLOPES[name]
    # log-space arguments: one finite-difference step suits both q and N
    check_grads(lambda lq, ln: sum(jnp.log(v) for v in fn(jnp.exp(lq), jnp.exp(ln))),
                (jnp.log(1e-4), jnp.log(1e5)), order=1, modes=("rev",), rtol=1e-5)


@pytest.mark.parametrize("name", sorted(SLOPES))
def test_jit_matches_eager(name):
    fn = SLOPES[name]
    q = jnp.asarray([Q, 1e-4, W.MG2_QSMALL * 0.5], jnp.float64)
    n = jnp.asarray([1e-290, 1e5, 1e-30], jnp.float64)
    g = lambda q, n: jax.grad(lambda v: jnp.sum(sum(fn(q, v))))(n)
    np.testing.assert_allclose(np.asarray(jax.jit(g)(q, n)), np.asarray(g(q, n)),
                               rtol=1e-12, atol=0.0)


# Measured 2026-12-04 at q = 1e-6, N = 1e-290 (fp64): (N_adj, lam) relative
# change of the floored slope vs the unfloored one at non-default widths.
NON_DEFAULT_GAP = {
    "ice_log_width_1": (lambda q, n: W.mg2_ice_slope(
        q, n, _ice_cfg().rho_cloud_ice, _ice_cfg().ice_snow_d_auto, log_width=1.0),
        (3.027012247e-2, 9.989910191e-3)),
    "snow_sharpness_10": (lambda q, n: W.mg2_snow_slope(
        q, n, MorrisonConfig(), psd_sharpness=10.0),
        (1.419337786e-6, 4.731123713e-7)),
}


@pytest.mark.parametrize("name", sorted(NON_DEFAULT_GAP))
def test_floor_gap_at_non_default_width(name, monkeypatch):
    fn, gap = NON_DEFAULT_GAP[name]
    q, n = jnp.float64(Q), jnp.float64(1.0e-290)
    floored = np.array([float(v) for v in fn(q, n)])
    monkeypatch.setattr(W, "_MG2_SLOPE_ARG_FLOOR_FRAC", 0.0)
    ref = np.array([float(v) for v in fn(q, n)])
    np.testing.assert_allclose(floored / ref - 1.0, gap, rtol=1e-6, atol=1e-12)
