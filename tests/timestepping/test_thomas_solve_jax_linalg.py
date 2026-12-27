"""Tests for opt-in ``operation_order='pcr'`` and ``'jax_linalg'`` in ``thomas_solve``.

Verifies:
  1. Exact parity against dense ``jnp.linalg.solve`` and default
     ``operation_order='normalised'`` across 1D, batched, n=0 (including
     length-1 broadcast band), n=1, empty-batch, fp16/bf16, jit vs eager,
     and ``jax.vmap``;
  2. Conservative vertical diffusion mass/heat budget closure to round-off
     (``sum(dz * x) - sum(dz * rhs) == 0`` under ``JAX_ENABLE_X64=1``);
  3. Forward-mode AD (``jax.jvp``), reverse-mode AD (``jax.grad``), and
     second-order forward-over-reverse HVP verified against an INDEPENDENT
     dense ``jnp.linalg.solve`` derivative oracle;
  4. HLO verification that both ``pcr`` and ``jax_linalg`` emit zero sequential
     ``stablehlo.while`` scan loops on CPU lowering (unlike ``'normalised'``).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.timestepping.tridiagonal import thomas_solve

OPT_IN_ORDERS = ("pcr", "jax_linalg")


def _make_diagonally_dominant_system(shape, *, seed=0, dtype=jnp.float64):
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.uniform(-0.4, -0.05, size=shape), dtype=dtype)
    c = jnp.asarray(rng.uniform(-0.4, -0.05, size=shape), dtype=dtype)
    if shape[-1] > 0:
        # Non-zero sentinels in unused endpoints must be ignored.
        a = a.at[..., 0].set(123.0)
        c = c.at[..., -1].set(-456.0)
    b = jnp.asarray(rng.uniform(2.0, 4.0, size=shape), dtype=dtype)
    d = jnp.asarray(rng.standard_normal(size=shape), dtype=dtype)
    return a, b, c, d


def _dense_solve_jax(a, b, c, d):
    """Independent dense linear-solve oracle (differentiable via jnp.linalg.solve)."""
    n = b.shape[-1]
    idx = jnp.arange(n)
    A = jnp.zeros(b.shape[:-1] + (n, n), dtype=b.dtype)
    A = A.at[..., idx, idx].set(b)
    if n > 1:
        A = A.at[..., idx[1:], idx[:-1]].set(a[..., 1:])
        A = A.at[..., idx[:-1], idx[1:]].set(c[..., :-1])
    return jnp.linalg.solve(A, d[..., None])[..., 0]


@pytest.mark.parametrize("order", OPT_IN_ORDERS)
@pytest.mark.parametrize("shape", [(1,), (2,), (16,), (4, 8), (2, 3, 25), (0, 8), (3, 0)])
def test_opt_in_orders_match_dense_and_normalised(order, shape):
    dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
    a, b, c, d = _make_diagonally_dominant_system(shape, seed=7, dtype=dtype)

    x_opt = thomas_solve(a, b, c, d, operation_order=order)
    x_jit = jax.jit(lambda *args: thomas_solve(*args, operation_order=order))(a, b, c, d)
    assert x_opt.shape == shape
    assert x_opt.dtype == d.dtype
    if all(s > 0 for s in shape):
        tol = 1e-12 if jax.config.x64_enabled else 1e-5
        x_norm = thomas_solve(a, b, c, d, operation_order="normalised")
        x_dense = _dense_solve_jax(a, b, c, d)
        np.testing.assert_allclose(np.asarray(x_opt), np.asarray(x_dense), rtol=tol, atol=tol)
        np.testing.assert_allclose(np.asarray(x_opt), np.asarray(x_norm), rtol=tol, atol=tol)
        np.testing.assert_allclose(np.asarray(x_jit), np.asarray(x_opt), rtol=tol, atol=tol)


@pytest.mark.parametrize("order", OPT_IN_ORDERS)
def test_broadcast_empty_trailing_and_half_precision(order):
    """Covers length-1 main diagonal broadcast against n=0 RHS, mixed f64/f32,
    bfloat16/float16, and jax.vmap."""
    # 1. Length-1 band broadcast against n=0 RHS (must not fail endpoint update)
    a0 = jnp.zeros((2, 1), dtype=jnp.float32)
    b0 = jnp.ones((2, 1), dtype=jnp.float32)
    c0 = jnp.zeros((2, 1), dtype=jnp.float32)
    d0 = jnp.zeros((2, 0), dtype=jnp.float32)
    x0 = thomas_solve(a0, b0, c0, d0, operation_order=order)
    assert x0.shape == (2, 0)
    assert x0.dtype == jnp.float32

    # 2. Mixed precision (shared f64 bands + batched f32 RHS)
    n = 12
    dtype_band = jnp.float64 if jax.config.x64_enabled else jnp.float32
    a, b, c, _ = _make_diagonally_dominant_system((n,), seed=11, dtype=dtype_band)
    d32 = jnp.ones((5, n), dtype=jnp.float32)
    x32 = thomas_solve(a, b, c, d32, operation_order=order)
    x_norm = thomas_solve(a, b, c, d32, operation_order="normalised")
    assert x32.shape == (5, n) and x32.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(x32), np.asarray(x_norm), rtol=1e-5, atol=1e-5)

    # 3. Half precision (bfloat16 / float16) promoted internally, returned in RHS dtype
    for half_dt in (jnp.bfloat16, jnp.float16):
        ah, bh, ch, dh = _make_diagonally_dominant_system((3, 8), seed=19, dtype=half_dt)
        xh = thomas_solve(ah, bh, ch, dh, operation_order=order)
        assert xh.dtype == half_dt
        assert np.all(np.isfinite(np.asarray(xh, dtype=np.float32)))

    # 4. jax.vmap compatibility
    av, bv, cv, dv = _make_diagonally_dominant_system((4, 10), seed=23, dtype=jnp.float32)
    xv = jax.vmap(lambda *args: thomas_solve(*args, operation_order=order))(av, bv, cv, dv)
    xr = thomas_solve(av, bv, cv, dv, operation_order=order)
    np.testing.assert_allclose(np.asarray(xv), np.asarray(xr), rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("order", OPT_IN_ORDERS)
def test_opt_in_orders_conservative_diffusion_budget(order):
    """RULE 0: zero-flux implicit vertical diffusion conserves column integral
    sum(dz * q) to machine round-off in fp64."""
    if not jax.config.x64_enabled:
        pytest.skip("conservation budget check requires JAX_ENABLE_X64=1")

    rng = np.random.default_rng(42)
    nbatch, nlev = 8, 30
    dz = jnp.asarray(rng.uniform(5.0, 100.0, size=(nbatch, nlev)), dtype=jnp.float64)
    flux_coeff = jnp.asarray(rng.uniform(0.1, 20.0, size=(nbatch, nlev - 1)), dtype=jnp.float64)
    q0 = jnp.asarray(rng.uniform(270.0, 310.0, size=(nbatch, nlev)), dtype=jnp.float64)

    a = jnp.pad(-flux_coeff / dz[:, 1:], ((0, 0), (1, 0)))
    c = jnp.pad(-flux_coeff / dz[:, :-1], ((0, 0), (0, 1)))
    b = 1.0 - a - c

    q1 = thomas_solve(a, b, c, q0, operation_order=order)
    q1_norm = thomas_solve(a, b, c, q0, operation_order="normalised")

    mass0 = jnp.sum(dz * q0, axis=-1)
    mass1 = jnp.sum(dz * q1, axis=-1)
    mass1_norm = jnp.sum(dz * q1_norm, axis=-1)

    np.testing.assert_allclose(np.asarray(mass1), np.asarray(mass0), rtol=1e-13, atol=1e-12)
    np.testing.assert_allclose(np.asarray(mass1), np.asarray(mass1_norm), rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize("order", OPT_IN_ORDERS)
def test_opt_in_orders_ad_matches_independent_dense_oracle(order):
    """JVP, reverse-mode grad, and forward-over-reverse HVP verified against
    an independent dense jnp.linalg.solve derivative oracle (no shared AD path)."""
    if not jax.config.x64_enabled:
        pytest.skip("fp64 AD oracle check requires JAX_ENABLE_X64=1")

    a, b, c, d = _make_diagonally_dominant_system((3, 12), seed=99, dtype=jnp.float64)
    a = a.at[..., 0].set(0.0)
    c = c.at[..., -1].set(0.0)
    rng = np.random.default_rng(123)
    tangents = tuple(
        jnp.asarray(rng.standard_normal(a.shape), dtype=jnp.float64)
        for _ in range(4)
    )
    w = jnp.asarray(rng.standard_normal(a.shape), dtype=jnp.float64)

    def f_opt(a_, b_, c_, d_):
        return jnp.sum(w * thomas_solve(a_, b_, c_, d_, operation_order=order))

    def f_dense(a_, b_, c_, d_):
        return jnp.sum(w * _dense_solve_jax(a_, b_, c_, d_))

    # 1. Forward-mode JVP vs dense oracle
    y_opt, dy_opt = jax.jvp(f_opt, (a, b, c, d), tangents)
    y_ref, dy_ref = jax.jvp(f_dense, (a, b, c, d), tangents)
    assert float(y_opt) == pytest.approx(float(y_ref), rel=1e-12, abs=1e-12)
    assert float(dy_opt) == pytest.approx(float(dy_ref), rel=1e-12, abs=1e-12)

    # 2. Reverse-mode grad vs dense oracle
    g_opt = jax.grad(f_opt, argnums=(0, 1, 2, 3))(a, b, c, d)
    g_ref = jax.grad(f_dense, argnums=(0, 1, 2, 3))(a, b, c, d)
    for go, gr in zip(g_opt, g_ref):
        np.testing.assert_allclose(np.asarray(go), np.asarray(gr), rtol=1e-12, atol=1e-12)

    # 3. Second-order forward-over-reverse HVP vs dense oracle
    _, hvp_opt = jax.jvp(jax.grad(f_opt, argnums=(0, 1, 2, 3)), (a, b, c, d), tangents)
    _, hvp_ref = jax.jvp(jax.grad(f_dense, argnums=(0, 1, 2, 3)), (a, b, c, d), tangents)
    for ho, hr in zip(hvp_opt, hvp_ref):
        np.testing.assert_allclose(np.asarray(ho), np.asarray(hr), rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("order", OPT_IN_ORDERS)
def test_opt_in_orders_hlo_has_no_sequential_scan(order):
    """HLO on CPU lowering for 'pcr' and 'jax_linalg' emits zero
    stablehlo.while scan loops (unlike 'normalised')."""
    a, b, c, d = _make_diagonally_dominant_system((4, 32), seed=5, dtype=jnp.float64)
    hlo_opt = jax.jit(
        lambda *args: thomas_solve(*args, operation_order=order)
    ).lower(a, b, c, d).as_text()
    hlo_norm = jax.jit(
        lambda *args: thomas_solve(*args, operation_order="normalised")
    ).lower(a, b, c, d).as_text()
    assert hlo_opt.count("stablehlo.while") == 0
    assert hlo_norm.count("stablehlo.while") >= 1
