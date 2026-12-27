"""Direct unit tests for legoesm.timestepping.tridiagonal.thomas_solve.

tridiagonal.py is on the CLAUDE.md untested-but-live list; this gives the Thomas
solver a direct test: correctness vs a dense solve, the MIXED-DTYPE path (f32 RHS
/ f64 coefficients -- the implicit-vertical-mixing case under x64) that previously
emitted an implicit f64->f32 scatter FutureWarning, batched columns, and
jax.grad-safety.
"""
from __future__ import annotations

import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.timestepping.tridiagonal import thomas_solve, thomas_solve_shared


def _dense_solve(a, b, c, d):
    """Reference dense tridiagonal solve (NumPy)."""
    n = b.shape[-1]
    M = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        M[k, k] = b[k]
        if k > 0:
            M[k, k - 1] = a[k]
        if k < n - 1:
            M[k, k + 1] = c[k]
    return np.linalg.solve(M, d)


def _random_dd_system(n, rng, dtype_a=np.float64, dtype_d=np.float64):
    """A diagonally dominant (stable) tridiagonal system."""
    a = np.r_[0.0, rng.uniform(-1.0, 0.0, n - 1)].astype(dtype_a)
    c = np.r_[rng.uniform(-1.0, 0.0, n - 1), 0.0].astype(dtype_a)
    b = (3.0 + rng.uniform(0.0, 1.0, n)).astype(dtype_a)
    d = rng.uniform(-1.0, 1.0, n).astype(dtype_d)
    return a, b, c, d


def test_thomas_solve_matches_dense():
    rng = np.random.default_rng(0)
    a, b, c, d = _random_dd_system(8, rng)
    x = np.asarray(thomas_solve(jnp.asarray(a), jnp.asarray(b),
                                jnp.asarray(c), jnp.asarray(d)))
    np.testing.assert_allclose(x, _dense_solve(a, b, c, d), rtol=1e-10, atol=1e-12)


def test_thomas_solve_mixed_dtype_no_downcast_warning():
    """f32 RHS + f64 coefficients (implicit vertical mixing under x64): must NOT
    emit the f64->f32 scatter FutureWarning, must stay correct, and must return
    the solution in the RHS dtype (so callers' f32 state stores are dtype-stable)."""
    rng = np.random.default_rng(1)
    a, b, c, d = _random_dd_system(6, rng, dtype_a=np.float64, dtype_d=np.float32)
    aj, bj, cj = jnp.asarray(a), jnp.asarray(b), jnp.asarray(c)
    dj = jnp.asarray(d)  # float32
    assert dj.dtype == jnp.float32 and bj.dtype == jnp.float64
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        x = thomas_solve(aj, bj, cj, dj)
    assert x.dtype == jnp.float32, "solution should come back in the RHS dtype"
    np.testing.assert_allclose(
        np.asarray(x, np.float64),
        _dense_solve(a.astype(np.float64), b.astype(np.float64),
                     c.astype(np.float64), d.astype(np.float64)),
        rtol=1e-5, atol=1e-6)


def test_thomas_solve_batched_columns():
    """Leading dims are batched (column-parallel)."""
    rng = np.random.default_rng(2)
    B, n = 4, 6
    a = np.concatenate([np.zeros((B, 1)), rng.uniform(-1, 0, (B, n - 1))], axis=1)
    c = np.concatenate([rng.uniform(-1, 0, (B, n - 1)), np.zeros((B, 1))], axis=1)
    b = 3.0 + rng.uniform(0, 1, (B, n))
    d = rng.uniform(-1, 1, (B, n))
    x = np.asarray(thomas_solve(jnp.asarray(a), jnp.asarray(b),
                                jnp.asarray(c), jnp.asarray(d)))
    for k in range(B):
        np.testing.assert_allclose(
            x[k], _dense_solve(a[k], b[k], c[k], d[k]), rtol=1e-9, atol=1e-11)


def test_thomas_solve_grad_safe():
    """jax.grad flows through the solver and matches finite differences."""
    n = 5
    a = jnp.asarray(np.r_[0.0, -0.2 * np.ones(n - 1)])
    c = jnp.asarray(np.r_[-0.2 * np.ones(n - 1), 0.0])
    b = jnp.asarray(2.0 * np.ones(n))
    d = jnp.asarray(np.linspace(-1.0, 1.0, n))

    def loss(dd):
        return jnp.sum(thomas_solve(a, b, c, dd) ** 2)

    g = np.asarray(jax.grad(loss)(d))
    assert np.all(np.isfinite(g))
    eps = 1e-6
    fd = np.array([
        float((loss(d.at[i].add(eps)) - loss(d.at[i].add(-eps))) / (2 * eps))
        for i in range(n)
    ])
    np.testing.assert_allclose(g, fd, rtol=1e-4, atol=1e-6)


def _thomas_loop_np(a, b, c, d):
    """Reference sequential Thomas sweep in NumPy (same recurrence)."""
    n = b.shape[-1]
    cs = np.zeros(np.broadcast_shapes(a.shape, b.shape, c.shape, d.shape))
    ds = np.zeros_like(cs)
    cs[..., 0] = c[..., 0] / b[..., 0]
    ds[..., 0] = d[..., 0] / b[..., 0]
    for k in range(1, n):
        den = b[..., k] - a[..., k] * cs[..., k - 1]
        cs[..., k] = c[..., k] / den
        ds[..., k] = (d[..., k] - a[..., k] * ds[..., k - 1]) / den
    x = np.zeros_like(ds)
    x[..., -1] = ds[..., -1]
    for k in range(n - 2, -1, -1):
        x[..., k] = ds[..., k] - cs[..., k] * x[..., k + 1]
    return x


def test_thomas_solve_short_systems_and_broadcast_shapes():
    """n in {1, 2}, and a/b/c/d of different broadcast-compatible shapes
    (one operator, many right-hand sides; one RHS, many diagonals): the
    output is the full broadcast shape and matches the sequential sweep."""
    rng = np.random.default_rng(3)
    for n in (1, 2, 5):
        a, b, c, d = _random_dd_system(n, rng)
        x = np.asarray(thomas_solve(*map(jnp.asarray, (a, b, c, d))))
        np.testing.assert_allclose(x, _thomas_loop_np(a, b, c, d), rtol=1e-13, atol=1e-15)
    a, b, c, _ = _random_dd_system(6, rng)
    D = rng.uniform(-1, 1, (4, 6))
    x = np.asarray(thomas_solve(*map(jnp.asarray, (a, b, c, D))))
    assert x.shape == (4, 6)
    np.testing.assert_allclose(x, _thomas_loop_np(a, b, c, D), rtol=1e-13, atol=1e-15)
    B = 3.0 + rng.uniform(0, 1, (3, 6))
    d = rng.uniform(-1, 1, 6)
    x = np.asarray(thomas_solve(*map(jnp.asarray, (a, B, c, d))))
    assert x.shape == (3, 6)
    np.testing.assert_allclose(x, _thomas_loop_np(a, B, c, d), rtol=1e-13, atol=1e-15)


def test_thomas_solve_batched_matches_sequential_sweep_bitwise_close():
    """A (cells, levels) batch -- the ocean's implicit-mixing shape -- against
    the sequential NumPy sweep, float64."""
    rng = np.random.default_rng(4)
    shp = (257, 40)
    a = rng.uniform(-1, 0, shp); a[:, 0] = 0
    c = rng.uniform(-1, 0, shp); c[:, -1] = 0
    b = 2.5 + rng.uniform(0, 1, shp); d = rng.normal(size=shp)
    x = np.asarray(thomas_solve(*map(jnp.asarray, (a, b, c, d))))
    np.testing.assert_allclose(x, _thomas_loop_np(a, b, c, d), rtol=1e-13, atol=1e-15)


def test_thomas_sweeps_emit_levels_instead_of_writing_into_a_buffer():
    """Each sweep scans over the level axis and stacks its outputs; a per-level
    ``x.at[..., k].set`` inside a loop lowers to a scatter that XLA's CPU
    backend turns into a whole-buffer rewrite every iteration (~30% of an
    MPAS dycore step before it was removed)."""
    import jax
    import jax.numpy as jnp

    a = b = c = d = jnp.ones((7, 32))
    jaxpr = str(jax.make_jaxpr(thomas_solve)(a, b + 3.0, c, d))
    assert "scan" in jaxpr  # the solve body is printed, so the check bites
    assert "scatter" not in jaxpr and "dynamic_update_slice" not in jaxpr
    # the one-matrix, several-RHS variant used by ocean vertical mixing
    jaxpr = str(jax.make_jaxpr(
        lambda a, b, c, d: thomas_solve_shared(a, b, c, (d, 2.0 * d)))(a, b + 3.0, c, d))
    assert "scan" in jaxpr
    assert "scatter" not in jaxpr and "dynamic_update_slice" not in jaxpr


def test_thomas_single_level_without_jit():
    """n == 1 is just d/b; it must also work eagerly (zero-length scans are
    rejected outside jit)."""
    import jax
    import jax.numpy as jnp
    b = jnp.array([[2.0], [4.0]]); d = jnp.array([[1.0], [3.0]])
    z = jnp.zeros_like(b)
    with jax.disable_jit():
        x = thomas_solve(z, b, z, d)
    np.testing.assert_allclose(np.asarray(x), np.asarray(d / b), rtol=1e-6)
    with jax.disable_jit():
        x1, x2 = thomas_solve_shared(z, b, z, (d, 2.0 * d))
    np.testing.assert_allclose(np.asarray(x1), np.asarray(d / b), rtol=1e-6)
    np.testing.assert_allclose(np.asarray(x2), np.asarray(2.0 * d / b), rtol=1e-6)


def test_thomas_shared_matches_single_rhs_bitwise():
    rng = np.random.default_rng(0)
    for dtype in (np.float32, np.float64):
        a = jnp.asarray(rng.uniform(-1, 0, (5, 16)), dtype)
        c = jnp.asarray(rng.uniform(-1, 0, (5, 16)), dtype)
        b = jnp.asarray(3.0 + rng.uniform(0, 1, (5, 16)), dtype)
        d1 = jnp.asarray(rng.normal(size=(5, 16)), dtype)
        d2 = jnp.asarray(rng.normal(size=(5, 16)), dtype)
        for wrap in (lambda f: f, jax.jit):
            x1, x2 = wrap(lambda a, b, c, d1, d2: thomas_solve_shared(a, b, c, (d1, d2)))(a, b, c, d1, d2)
            single = wrap(thomas_solve)
            np.testing.assert_array_equal(np.asarray(x1), np.asarray(single(a, b, c, d1)))
            np.testing.assert_array_equal(np.asarray(x2), np.asarray(single(a, b, c, d2)))
            y1, y2 = wrap(lambda b, d1, d2: thomas_solve_shared(0 * b, b, 0 * b, (d1, d2)))(b[:, :1], d1[:, :1], d2[:, :1])
            np.testing.assert_array_equal(np.asarray(y1), np.asarray(single(0 * b[:, :1], b[:, :1], 0 * b[:, :1], d1[:, :1])))


@pytest.mark.parametrize("active", [0, 1])
def test_thomas_shared_one_active_rhs(active):
    """Close over the fixed RHS so its tangent is a symbolic zero."""
    from jax.test_util import check_grads

    rng = np.random.default_rng(0)
    a, b, c, _ = map(jnp.asarray, _random_dd_system(6, rng))
    # Keep a column batch distinct from both the vmap and RHS axes.
    b = b + jnp.arange(12).reshape(4, 3, 1)
    d, fixed = jnp.asarray(rng.normal(size=(2, 4, 3, 6)))

    def rhs(r):
        return (r, fixed) if active == 0 else (fixed, r)

    def shared(r):
        return thomas_solve_shared(a, b, c, rhs(r))

    def independent(r):
        return tuple(thomas_solve(a, b, c, x) for x in rhs(r))

    def derivatives(solve):
        x, dx = jax.jvp(solve, (d,), (fixed,))
        return x, dx, jax.vjp(solve, d)[1]((d, fixed))[0]

    mapped = jax.jit(jax.vmap(thomas_solve_shared, in_axes=(None, 0, None, 0)))
    reference = derivatives(independent)
    for solve in (shared, lambda r: mapped(a, b, c, rhs(r))):
        for got, expected in zip(derivatives(solve), reference):
            np.testing.assert_array_equal(got, expected)
    check_grads(shared, (d,), order=2)


_NEMO_ORDERS = ("nemo_unnormalised", "nemo_unnormalised_unrounded")


def _nemo_order_np(a, b, c, d):
    """NEMO's elimination and back substitution (icethd_zdf_bl99), one rounding
    per NumPy statement and no fused multiply-add."""
    a, b, c, d = (np.array(x) for x in np.broadcast_arrays(a, b, c, d))
    diag, rhs = b, d
    for k in range(1, b.shape[-1]):
        diag[..., k] = diag[..., k] - (a[..., k] * c[..., k - 1]) / diag[..., k - 1]
        rhs[..., k] = rhs[..., k] - (a[..., k] * rhs[..., k - 1]) / diag[..., k - 1]
    x = np.empty_like(rhs)
    x[..., -1] = rhs[..., -1] / diag[..., -1]
    for k in range(b.shape[-1] - 2, -1, -1):
        x[..., k] = (rhs[..., k] - c[..., k] * x[..., k + 1]) / diag[..., k]
    return x


def _bl99_like_system(shp, rng):
    """Diagonally dominant rows with the BL99 surface row's negative pivot, plus
    b = s * t and d = u * v as factors a caller could hand over unmultiplied."""
    a = rng.uniform(-2, 0, shp); a[..., 0] = 0
    c = rng.uniform(-2, 0, shp); c[..., -1] = 0
    s = 1.0 + rng.uniform(0, 1, shp) + np.abs(a) + np.abs(c)
    s[..., 0] = -rng.uniform(1, 50, shp[:-1])
    t = 1.0 + rng.uniform(0, 1e-3, shp)
    u, v = rng.normal(0, 30, shp), rng.normal(0, 10, shp)
    return a, s, t, c, u, v


def _d_cotangent(order):
    def pullback(a, b, c, d, g):
        return jax.vjp(lambda d: thomas_solve(a, b, c, d, order), d)[1](g)[0]
    return pullback


def test_nemo_order_solve_has_no_loop_over_rows():
    """The SI3 heat loop runs this solve up to 200 times per step; a loop over
    its rows launched several GPU kernels per row, so the rows are unrolled."""
    a = b = c = d = jnp.ones((7, 16))
    for order in _NEMO_ORDERS:
        def solve(a, b, c, d):
            return thomas_solve(a, b, c, d, order)
        primal = str(jax.make_jaxpr(solve)(a, b + 3.0, c, d))
        adjoint = str(jax.make_jaxpr(
            jax.grad(lambda d: solve(a, b + 3.0, c, d).sum()))(d))
        for text in (primal, adjoint):
            assert "div" in text  # the solve body is printed, so the check bites
            assert "scan" not in text and "while" not in text, order
        assert "scatter" not in primal and "dynamic_update_slice" not in primal


def test_nemo_order_solve_is_bit_exact_with_guards_live():
    """With the rounding guards live the arm reproduces NEMO's statements bit
    for bit, eagerly and under jit, and so does the adjoint's transposed solve,
    also when b, d or the cotangent are products XLA could fuse into it."""
    rng = np.random.default_rng(5)
    a, s, t, c, u, v = _bl99_like_system((33, 16), rng)
    b, d, g = s * t, u * v, v * u
    order = "nemo_unnormalised"

    def solve(a, s, t, c, u, v):
        return thomas_solve(a, s * t, c, u * v, order)

    def adjoint(a, b, c, d, u, v):
        return _d_cotangent(order)(a, b, c, d, v * u)

    aT = np.concatenate([np.zeros_like(c[:, :1]), c[:, :-1]], axis=-1)
    cT = np.concatenate([a[:, 1:], np.zeros_like(a[:, :1])], axis=-1)
    for wrap in (lambda f: f, jax.jit):
        got = wrap(solve)(*map(jnp.asarray, (a, s, t, c, u, v)))
        np.testing.assert_array_equal(np.asarray(got), _nemo_order_np(a, b, c, d))
        got = wrap(adjoint)(*map(jnp.asarray, (a, b, c, d, u, v)))
        np.testing.assert_array_equal(np.asarray(got), _nemo_order_np(aT, b, cT, g))
        for n in (1, 2):
            sub = [x[:, :n].copy() for x in (a, b, c, d)]
            sub[0][:, 0] = 0; sub[2][:, -1] = 0
            got = wrap(lambda *x: thomas_solve(*x, order))(*map(jnp.asarray, sub))
            np.testing.assert_array_equal(np.asarray(got), _nemo_order_np(*sub))


def test_nemo_order_caller_products_do_not_fuse_into_the_solve():
    """The old row loop buffered b, d and the adjoint's cotangent.  In BOTH
    orders the entry rounds must do the same while the guards are live, so a
    caller forming them as products inside the same jit gets the bits it would
    get from stored arrays (the 7-row SI3 step always uses the unrounded order)."""
    rng = np.random.default_rng(7)
    a, s, t, c, u, v = _bl99_like_system((64, 7), rng)
    b, d, g = s * t, u * v, v * u
    for order in _NEMO_ORDERS:
        fused = jax.jit(lambda a, s, t, c, u, v: thomas_solve(a, s * t, c, u * v, order))
        stored = jax.jit(lambda a, b, c, d: thomas_solve(a, b, c, d, order))
        np.testing.assert_array_equal(
            np.asarray(fused(*map(jnp.asarray, (a, s, t, c, u, v)))),
            np.asarray(stored(*map(jnp.asarray, (a, b, c, d)))))
        fused_bar = jax.jit(lambda a, b, c, d, u, v: _d_cotangent(order)(a, b, c, d, v * u))
        stored_bar = jax.jit(_d_cotangent(order))
        np.testing.assert_array_equal(
            np.asarray(fused_bar(*map(jnp.asarray, (a, b, c, d, u, v)))),
            np.asarray(stored_bar(*map(jnp.asarray, (a, b, c, d, g)))))


def test_nemo_order_solve_broadcasts_operands():
    """Like the other arms, the output is the full broadcast shape, and the row
    count is read after broadcasting."""
    rng = np.random.default_rng(8)
    a, b, c, d = _random_dd_system(16, rng)
    D = rng.uniform(-1, 1, (5, 16))
    for order in _NEMO_ORDERS:
        x = np.asarray(thomas_solve(*map(jnp.asarray, (a, b, c, D)), order))
        assert x.shape == (5, 16)
        np.testing.assert_allclose(x, _nemo_order_np(a, b, c, D), rtol=1e-13, atol=1e-15)
        one = thomas_solve(jnp.zeros((5, 1)), jnp.full((1, 1), 2.0),
                           jnp.zeros((1, 1)), jnp.ones((1, 1)), order)
        assert one.shape == (5, 1)
        np.testing.assert_array_equal(np.asarray(one), np.full((5, 1), 0.5))
        x = np.asarray(thomas_solve(*map(jnp.asarray, (a, b[:1] * 0 + 4.0, c, d)), order))
        assert x.shape == (16,)
        np.testing.assert_allclose(x, _nemo_order_np(a, np.full(16, 4.0), c, d),
                                   rtol=1e-13, atol=1e-15)


def test_nemo_order_solve_gradients():
    """Second-order reverse mode in all four operands, forward-over-reverse,
    and the unrounded order's primal, for both NEMO-order arms (plain forward
    mode stays refused by the custom_vjp)."""
    from jax.test_util import check_grads

    rng = np.random.default_rng(6)
    a, b, c, d = map(jnp.asarray, _random_dd_system(16, rng))
    for order in _NEMO_ORDERS:
        def solve(a, b, c, d):
            return thomas_solve(a, b, c, d, order)
        np.testing.assert_allclose(np.asarray(solve(a, b, c, d)),
                                   _nemo_order_np(*map(np.asarray, (a, b, c, d))),
                                   rtol=1e-13, atol=1e-15)
        check_grads(solve, (a, b, c, d), order=2, modes=["rev"])
        grad = jax.grad(lambda d: jnp.sum(solve(a, b, c, d) ** 3))
        _, hvp = jax.jvp(grad, (d,), (jnp.ones_like(d),))
        eps = 1e-6
        fd = (grad(d + eps) - grad(d - eps)) / (2 * eps)
        np.testing.assert_allclose(np.asarray(hvp), np.asarray(fd), rtol=1e-6, atol=1e-9)
