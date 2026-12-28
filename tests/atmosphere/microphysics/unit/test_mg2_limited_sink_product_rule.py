"""Exact derivative of an MG2 limited sink ``s * F(omsm (stock/dt + src)/snk)``
as one product rule (``mg2_limited_sink``), used by the ice-number limiter.

Measured motivation (T63 L32 ERA5 start, classical WeatherBench lane, model
step 6, 2026-12-14): a level with ``q_i = 1e-6`` and ``N_i = 0`` exactly.  The
factor's tangent was gated on the stock (``div_gated_tangent``), which closes
at ``N_i = 0``, so the limited sink kept ``F d(snk)`` without its cancelling
half; the post-process number ``(1 - omsm)(N_i + src dt)`` carried a tangent
``1/(1 - omsm) = 1e5`` too large, sized the ice fall speed, and one model step
compounded it to tangent/primal 1e13 (training gradient norm 5e18).  The
column of that call is the fixture ``data/mg2_ice_number_limiter_column.json``
with the finite differences measured on it.
"""
from __future__ import annotations

import importlib
import json
import pathlib

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.atmosphere.physics.microphysics import _warm_rain as W  # noqa: E402
from legoesm.atmosphere.physics.microphysics import morrison as M  # noqa: E402
from legoesm.atmosphere.physics.microphysics._warm_rain import (  # noqa: E402
    mg2_limited_sink,
    mg2_qi_conservation_ratio,
)

DT = 600.0
OMSM = 1.0 - 1.0e-5
WIDTH = 0.01
FIXTURE = pathlib.Path(__file__).parent / "data" / "mg2_ice_number_limiter_column.json"


def _gated(s, n, src, snk):
    """The form this replaces: the sink times the gated-tangent factor."""
    return s * mg2_qi_conservation_ratio(n, src, snk, DT, OMSM, width=WIDTH)


def _product(s, n, src, snk):
    return mg2_limited_sink(s, n, src, snk, DT, OMSM, WIDTH)


def test_forward_is_bitwise_the_sink_times_the_factor():
    rng = np.random.default_rng(0)
    n = jnp.asarray(np.where(rng.uniform(size=256) < 0.3, 0.0, 10.0 ** rng.uniform(-300, 6, 256)))
    src = jnp.asarray(np.where(rng.uniform(size=256) < 0.3, 0.0, 10.0 ** rng.uniform(-300, 2, 256)))
    snk = jnp.asarray(np.where(rng.uniform(size=256) < 0.1, 0.0, 10.0 ** rng.uniform(-300, 2, 256)))
    part = snk * jnp.asarray(rng.uniform(size=256))
    for s in (snk, part):
        new, old = _product(s, n, src, snk), _gated(s, n, src, snk)
        assert bool(jnp.all(new == old))
        assert bool(jnp.all(jax.jit(_product)(s, n, src, snk) == jax.jit(_gated)(s, n, src, snk)))


def _residue(fn, n, src, snk):
    """Post-process number of the ice-number budget: stock + (src - limited sink) dt."""
    return n + (src - fn(snk, n, src, snk)) * DT


@pytest.mark.parametrize("n", [0.0, 1.0e-30, 3.0])
def test_residue_derivative_at_a_binding_limiter_is_the_finite_difference(n):
    """Strongly binding (r << 1): the residue is (1 - omsm)(n + src dt), so its
    derivatives are 1 - omsm, (1 - omsm) dt and 0.  The gated factor's are
    1e5 times larger at zero stock: the measured defect."""
    n, src, snk = map(jnp.asarray, (n, 1.0e-3, 0.5))
    g = jax.grad(lambda *a: _residue(_product, *a), argnums=(0, 1, 2))(n, src, snk)
    exact = (1.0 - OMSM, (1.0 - OMSM) * DT, 0.0)
    np.testing.assert_allclose(np.asarray(g), exact, rtol=1e-9, atol=1e-12)
    h = 1.0e-6
    fd_src = (_residue(_product, n, src + h, snk) - _residue(_product, n, src - h, snk)) / (2 * h)
    fd_snk = (_residue(_product, n, src, snk + h) - _residue(_product, n, src, snk - h)) / (2 * h)
    np.testing.assert_allclose(float(g[1]), float(fd_src), rtol=1e-5)
    assert abs(float(fd_snk)) < 1e-9 and abs(float(g[2])) < 1e-12
    if float(n) < 1.0e-18:   # where the stock gate closes
        g_old = jax.grad(lambda *a: _residue(_gated, *a), argnums=(1, 2))(n, src, snk)
        assert float(g_old[0]) / float(g[1]) > 0.99e5
        assert abs(float(g_old[1])) > 1.0          # -dt F, with nothing to cancel it


def test_forward_and_reverse_mode_agree_and_second_order_checks():
    args = tuple(map(jnp.asarray, (0.2, 50.0, 0.1, 0.2)))       # r = 0.92: on the smooth corner
    jax.test_util.check_grads(_product, args, order=2, modes=("fwd", "rev"), rtol=1e-5, eps=1e-6)
    part = tuple(map(jnp.asarray, (0.07, 50.0, 0.1, 0.2)))      # s a part of the sink
    jax.test_util.check_grads(_product, part, order=2, modes=("fwd", "rev"), rtol=1e-5, eps=1e-6)
    free = tuple(map(jnp.asarray, (0.2, 5.0e3, 0.1, 0.2)))      # r >> 1: unlimited, d = ds
    np.testing.assert_allclose(np.asarray(jax.grad(_product, argnums=(0, 1, 2, 3))(*free)),
                               (1.0, 0.0, 0.0, 0.0), atol=1e-12)


def test_tiny_or_zero_sink_has_a_finite_derivative():
    for snk in (0.0, 1.0e-300, 1.0e-31):
        g = jax.grad(_product, argnums=(0, 1, 2, 3))(*map(jnp.asarray, (snk, 0.0, 1.0e-3, snk)))
        assert np.all(np.isfinite(np.asarray(g))), (snk, g)
    with pytest.raises(ValueError, match="smooth form only"):
        mg2_limited_sink(1.0, 1.0, 1.0, 1.0, DT, OMSM, 0.0)


def test_overflowed_ratio_gives_the_unlimited_derivative():
    """A ratio that overflows to inf (finite inputs) is far in the unlimited
    regime: the derivative is d(s), not 0 * inf."""
    for dtype, src in ((jnp.float64, 1.0e290), (jnp.float32, 1.0e10)):
        f = lambda y: mg2_limited_sink(y, jnp.zeros((), dtype), jnp.asarray(src, dtype), y,
                                       DT, OMSM, WIDTH)
        y = jnp.asarray(1.0e-29, dtype)
        assert float(f(y)) == float(y)
        assert float(jax.grad(f)(y)) == 1.0
        assert float(jax.jit(jax.grad(f))(y)) == 1.0
        assert float(jax.hessian(f)(y)) == 0.0                       # curvature of y -> y
        assert float(jax.jit(jax.hessian(f))(y)) == 0.0
        assert float(jax.jvp(jax.grad(f), (y,), (jnp.ones((), dtype),))[1]) == 0.0


def test_idle_limiter_passes_no_cotangent_to_stock_source_or_sink():
    """Zero sink (factor 1, independent of stock, source and sink): a
    non-finite incoming cotangent reaches ``s`` only, as with the plain
    product, instead of 0 * inf = NaN on the other three."""
    args = tuple(map(jnp.asarray, (0.0, 0.0, 1.0e-3, 0.0)))
    for fn in (_product, _gated):
        ct = jax.vjp(fn, *args)[1](jnp.asarray(jnp.inf))
        assert np.isposinf(float(ct[0])) and [float(c) for c in ct[1:]] == [0.0, 0.0, 0.0], (fn, ct)
    hess = jax.hessian(_product, argnums=(0, 1, 2, 3))(*args)
    assert all(np.all(np.isfinite(np.asarray(h))) for row in hess for h in row), hess
    unl = tuple(map(jnp.asarray, (0.2, 5.0e3, 0.1, 0.2)))       # sink present, r >> 1
    ct = jax.vjp(_product, *unl)[1](jnp.asarray(jnp.inf))
    assert np.isposinf(float(ct[0])) and [float(c) for c in ct[1:]] == [0.0, 0.0, 0.0], ct


# --- the scheme on the column where the blow-up started -----------------------
def _build(v):
    if isinstance(v, dict) and "__nt__" in v:
        mod, name = v["__nt__"].split(":")
        cls = getattr(importlib.import_module(mod), name)
        return cls(**{k: _build(x) for k, x in v.items() if k != "__nt__"})
    if isinstance(v, dict) and "__tuple__" in v:
        return tuple(_build(x) for x in v["__tuple__"])
    if isinstance(v, list):
        return jnp.asarray(v, jnp.float64)[None]      # one column
    return v


@pytest.fixture(scope="module")
def column():
    fix = json.loads(FIXTURE.read_text())
    return fix, [_build(a) for a in fix["args"]], {k: _build(v) for k, v in fix["kwargs"].items()}


def _dni_dt(args, kwargs, level, q_i=None, cf=None):
    args = list(args)
    if q_i is not None:
        args[2] = args[2]._replace(q_i=q_i)
    kw = dict(kwargs, **({"cloud_fraction": cf} if cf is not None else {}))
    return M.morrison_microphysics(*args, **kw).dN_i_dt[0, level:level + 2]


def test_scheme_ice_number_tendency_derivative_matches_the_finite_difference(column, monkeypatch):
    """d(dN_i/dt at the level and the one below)/d(q_i, cloud fraction at the
    level) on the saved column: AD equals the stored central differences
    (converged over six decades of step); the gated factor gave 1e5 times
    more (stored, -3.106e9 against -3.106e4).

    The sink leaves 1e-11 kg/kg of ice in this layer, so the scheme holds its
    fall speed for the gradient (MG2_TRACE_GRADIENT_FLOOR).  That hold is off
    here to see the product rule; what it drops is 2 crystals/kg per step for
    10 % more ice, next to 2e3 1/kg in the layer above."""
    monkeypatch.setattr(W, "MG2_TRACE_GRADIENT_FLOOR", 0.0)
    fix, args, kwargs = column
    k = fix["level"]
    assert float(args[2].N_i[0, k]) == 0.0 and float(args[2].q_i[0, k]) > 1.0e-7
    e = jnp.zeros_like(args[2].q_i).at[0, k].set(1.0)
    f = jax.jit(lambda q, c: _dni_dt(args, kwargs, k, q, c))
    q0, c0 = args[2].q_i, kwargs["cloud_fraction"]
    _, d_q = jax.jvp(lambda q: f(q, c0), (q0,), (e,))
    _, d_c = jax.jvp(lambda c: f(q0, c), (c0,), (e,))
    np.testing.assert_allclose(np.asarray(d_q), fix["fd_dNi_dt_27_28"]["q_i"], rtol=1e-4)
    np.testing.assert_allclose(np.asarray(d_c), fix["fd_dNi_dt_27_28"]["cloud_fraction"], rtol=1e-4)
    h = 1.0e-3 * float(q0[0, k])                      # the stored value is this difference
    fd = (np.asarray(f(q0 + h * e, c0)) - np.asarray(f(q0 - h * e, c0))) / (2 * h)
    np.testing.assert_allclose(fd, fix["fd_dNi_dt_27_28"]["q_i"], rtol=1e-4)
    assert abs(fix["gated_ad_dNi_dt_27"]["q_i"] / float(d_q[0])) > 0.9e5
