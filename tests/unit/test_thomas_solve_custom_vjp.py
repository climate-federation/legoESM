"""Stable adjoint of the (non-batched) ``thomas_solve``.

The reverse mode of the raw Thomas recursion divides by ``denom**2`` per pivot, so a
pivot clamped to ``_TINY`` (a near-singular system — e.g. an implicit soil-thermal
matrix whose heat capacity collapses for a stiff-clay, near-saturated land cell) gives
a FINITE forward but a NaN backward.  ``thomas_solve`` differentiates the linear solve
instead (a ``jax.lax.custom_linear_solve``; its reverse rule solves the transposed
tridiagonal system, the analytic VJP of a linear solve).

Pins: forward bit-identical to the raw sweep, gradient equal to finite-difference AND to
the raw element-wise autodiff on a well-conditioned system (no regression), and a FINITE
gradient on a near-singular pivot (the bug this fixes).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from legoesm.timestepping.tridiagonal import (  # noqa: E402
    thomas_solve,
    _thomas_solve_impl,
)


def _random_dd_system(shape, seed=0):
    """Strongly diagonally-dominant tridiagonal (well-conditioned)."""
    rng = np.random.default_rng(seed)
    a = jnp.asarray(rng.normal(size=shape) * 0.3).at[..., 0].set(0.0)
    c = jnp.asarray(rng.normal(size=shape) * 0.3).at[..., -1].set(0.0)
    b = jnp.asarray(2.0 + rng.uniform(size=shape))
    d = jnp.asarray(rng.normal(size=shape))
    return a, b, c, d


def _loss(fn):
    return lambda abcd: jnp.sum(fn(*abcd) ** 2)


def test_forward_bit_identical_to_raw_sweep():
    for shape in [(6,), (3, 6), (2, 4, 5)]:
        a, b, c, d = _random_dd_system(shape)
        assert jnp.array_equal(thomas_solve(a, b, c, d), _thomas_solve_impl(a, b, c, d))


def test_solve_residual():
    a, b, c, d = _random_dd_system((3, 7))
    x = thomas_solve(a, b, c, d)
    Ax = b * x
    Ax = Ax.at[..., 1:].add(a[..., 1:] * x[..., :-1])
    Ax = Ax.at[..., :-1].add(c[..., :-1] * x[..., 1:])
    assert float(jnp.max(jnp.abs(Ax - d))) < 1e-12


def test_grad_matches_finite_difference():
    n = 6
    a, b, c, d = _random_dd_system((3, n))
    g = jax.grad(_loss(thomas_solve))((a, b, c, d))
    eps = 1e-6
    for gi, arr, which in [(g[1], b, 1), (g[3], d, 3), (g[0], a, 0), (g[2], c, 2)]:
        flat = arr.flatten()
        for fi in (2, 9, 14):
            base = [a, b, c, d]
            pp = list(base); pp[which] = flat.at[fi].add(eps).reshape(arr.shape)
            pm = list(base); pm[which] = flat.at[fi].add(-eps).reshape(arr.shape)
            fd = float((_loss(thomas_solve)(tuple(pp)) - _loss(thomas_solve)(tuple(pm))) / (2 * eps))
            assert abs(float(gi.flatten()[fi]) - fd) < 1e-5


def test_grad_with_broadcast_inputs_matches_expanded_inputs():
    """A shared diagonal (1, n) or a 1-D band (n,) against a batched RHS must
    differentiate: the cotangent comes back in the PRIMAL's shape, equal to the
    expanded-input gradient summed over the broadcast axes.  Before the fix the
    custom_vjp raised on the shape mismatch under jax.grad."""
    a, b, c, d = _random_dd_system((4, 6))
    b1 = b[:1]                     # shared diagonal, broadcast over the batch
    c1 = c[0]                      # 1-D super-diagonal
    f = lambda b_, c_: jnp.sum(thomas_solve(a, b_, c_, d) ** 2)
    gb1, gc1 = jax.grad(f, argnums=(0, 1))(b1, c1)
    assert gb1.shape == b1.shape and gc1.shape == c1.shape
    gb, gc = jax.grad(f, argnums=(0, 1))(jnp.broadcast_to(b1, b.shape),
                                         jnp.broadcast_to(c1, c.shape))
    np.testing.assert_allclose(np.asarray(gb1), np.asarray(gb.sum(0, keepdims=True)),
                               rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(gc1), np.asarray(gc.sum(0)),
                               rtol=1e-12, atol=1e-12)


def test_grad_with_singleton_bands_matches_raw_autodiff():
    """A constant band given as shape (1,) against an n-long system: the adjoint
    must shift the band on the FULL system axis (codex: shifting before the
    broadcast dropped the repeated sub-diagonal and gave wrong gradients for
    every operand, RHS included)."""
    from legoesm.timestepping.tridiagonal import _thomas_solve_impl
    a1 = jnp.array([-0.3]); c1 = jnp.array([-0.25])
    b = jnp.array([2.0, 2.2, 2.1, 2.4]); d = jnp.array([0.3, -1.0, 0.7, 0.1])

    def f(fn):
        return lambda a_, c_, d_: jnp.sum(fn(a_, b, c_, d_) ** 3)
    got = jax.grad(f(thomas_solve), argnums=(0, 1, 2))(a1, c1, d)
    want = jax.grad(f(_thomas_solve_impl), argnums=(0, 1, 2))(a1, c1, d)
    for g, w in zip(got, want):
        assert g.shape == w.shape
        np.testing.assert_allclose(np.asarray(g), np.asarray(w), rtol=1e-10, atol=1e-12)


def test_grad_no_regression_vs_raw_autodiff():
    """On a well-conditioned system the analytic adjoint must equal the raw
    element-wise autodiff to machine precision (the existing behaviour)."""
    a, b, c, d = _random_dd_system((4, 8))
    g_new = jax.grad(_loss(thomas_solve))((a, b, c, d))
    g_raw = jax.grad(_loss(_thomas_solve_impl))((a, b, c, d))
    for i in range(4):
        assert float(jnp.max(jnp.abs(g_new[i] - g_raw[i]))) < 1e-10


def test_stiff_pivot_adjoint_finite_and_tracks_true_gradient():
    """A STIFF pivot (near-cancellation, denom ~ 1e-6) is the regime that — compounded
    over the seasonal land scan with large incoming cotangents — overflowed the raw
    1/denom**2 reverse mode to NaN.  Here the analytic transposed-solve adjoint stays
    finite and equals BOTH the raw element-wise autodiff (so no production gradient
    moved) and finite-difference (so it is the true gradient), into the stiff regime."""
    a = jnp.array([0.0, 2.0, 0.3])
    b = jnp.array([2.0, 2.0 + 1e-6, 3.0])   # row-1 pivot ~ 1e-6 after elimination
    c = jnp.array([2.0, 0.3, 0.0])
    d = jnp.array([1.0, 1.0, 1.0])
    x = thomas_solve(a, b, c, d)
    assert bool(jnp.all(jnp.isfinite(x)))
    Lb = lambda fn, B: jnp.sum(fn(a, B, c, d) ** 2)
    g_new = jax.grad(lambda B: Lb(thomas_solve, B))(b)
    g_raw = jax.grad(lambda B: Lb(_thomas_solve_impl, B))(b)
    assert bool(jnp.all(jnp.isfinite(g_new)))
    assert float(jnp.max(jnp.abs(g_new - g_raw))) < 1e-6          # no regression
    eps = 1e-3
    fd = jnp.array([(Lb(thomas_solve, b.at[i].add(eps))
                     - Lb(thomas_solve, b.at[i].add(-eps))) / (2 * eps) for i in range(3)])
    assert float(jnp.max(jnp.abs((g_new - fd) / (jnp.abs(fd) + 1.0)))) < 1e-2  # ~ true grad


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"ok  {name}")


# --- #1736: which AD modes this solver supports, pinned rather than prose ----
# Every bullet below was unpinned before this: grepping tests/, scripts/ and
# docs/ found ZERO assertions on the solver's forward-mode behaviour, so the
# docstring's claims could drift (and had -- it asserted that no path
# forward-differentiates the solver while three operators in da/curvature.py
# did exactly that, and raised).


def _banded_objective(x):
    """Scalar objective whose tridiagonal BANDS depend on the control.

    The control enters the DIAGONAL, so the solve is nonlinear in ``x`` and the
    Hessian is not the trivial one a linear-in-RHS objective would give.
    """
    n = 6
    a = jnp.concatenate([jnp.zeros(1), -jnp.ones(n - 1)])
    c = jnp.concatenate([-jnp.ones(n - 1), jnp.zeros(1)])
    b = 4.0 + x
    d = jnp.ones(n) * 2.0
    return jnp.sum(thomas_solve(a, b, c, d) ** 2)


def _dense_objective(x):
    """The same objective with the band assembled and solved densely."""
    n = 6
    A = (jnp.diag(4.0 + x)
         + jnp.diag(-jnp.ones(n - 1), -1)
         + jnp.diag(-jnp.ones(n - 1), 1))
    return jnp.sum(jnp.linalg.solve(A, jnp.ones(n) * 2.0) ** 2)


def test_forward_over_reverse_hvp_matches_a_dense_hessian():
    """FAILS on the pre-#1736 solver with TypeError; passes after.

    This is the cheap stand-in for the land-column integration test, which
    costs ~5 minutes per evaluation.  The dense reference is an independent
    implementation, not a rearrangement of the same sweep.
    """
    x0 = jnp.linspace(0.5, 1.5, 6)
    v = jnp.ones_like(x0) / jnp.sqrt(6.0)
    got = jax.jvp(jax.grad(_banded_objective), (x0,), (v,))[1]
    want = jax.jvp(jax.grad(_dense_objective), (x0,), (v,))[1]
    assert jnp.all(jnp.isfinite(got))
    assert jnp.allclose(got, want, rtol=1e-9, atol=1e-11), (
        f"forward-over-reverse HVP differs from the dense Hessian by "
        f"{float(jnp.max(jnp.abs(got - want))):.3e}")


def test_first_order_gradient_is_unchanged_by_the_1736_fix():
    """The #1736 change touches only the bwd rule's internal lambda solve, so
    the gradient itself must be bit-identical to the dense reference's."""
    x0 = jnp.linspace(0.5, 1.5, 6)
    g_band = jax.grad(_banded_objective)(x0)
    g_dense = jax.grad(_dense_objective)(x0)
    assert jnp.allclose(g_band, g_dense, rtol=1e-10, atol=1e-12)


def test_plain_forward_mode_matches_a_dense_solve():
    """``jax.jvp``/``jacfwd`` through the solver work: the solve is a
    ``custom_linear_solve``, whose tangent ``A⁻¹(ḋ − Ȧ x)`` is another solve
    with the same sweep.  This replaces the pin that plain forward mode raises
    (the custom_vjp had no JVP), which guarded against making jacfwd work by
    deleting the custom adjoint and its clamp protection; that protection now
    holds in forward mode too (float32 near-singular pivot, pinned in
    ``tests/timestepping/test_linear_solves_forward_mode.py``).
    """
    x0 = jnp.linspace(0.5, 1.5, 6)
    v = jnp.ones_like(x0) / jnp.sqrt(6.0)
    got = jax.jvp(_banded_objective, (x0,), (v,))[1]
    want = jax.jvp(_dense_objective, (x0,), (v,))[1]
    assert jnp.allclose(got, want, rtol=1e-12, atol=1e-14)
    n = 4
    a = jnp.concatenate([jnp.zeros(1), -jnp.ones(n - 1)])
    c = jnp.concatenate([-jnp.ones(n - 1), jnp.zeros(1)])
    b, d = 4.0 + jnp.arange(n), jnp.ones(n)
    off = jnp.diag(-jnp.ones(n - 1), -1) + jnp.diag(-jnp.ones(n - 1), 1)
    assert jnp.allclose(jax.jacfwd(lambda bb: thomas_solve(a, bb, c, d))(b),
                        jax.jacfwd(lambda bb: jnp.linalg.solve(off + jnp.diag(bb), d))(b),
                        rtol=1e-12, atol=1e-14)


def test_second_order_at_a_near_singular_pivot_stays_finite():
    """Second derivatives at near-singular pivots (1e-30), float64 and float32.

    The pivots here (1e-30, then ~1e30, 2e-30, 5e29) sit far above ``_TINY``
    (the float32 ulp at 1e-30 is 9e-38, so ``+ _TINY`` rounds away): the clamp
    does not bind, but the raw sweep's ``1/denom**2`` (1e60) overflows
    float32.  #1736's forward-over-reverse differentiated that raw sweep
    inside the VJP rule, finite in float64 but NaN in float32 on this system.
    Every derivative order now comes from the linear-solve rule, so both
    orders of nesting stay finite in both precisions; the first-order adjoint
    stays finite as before.  (A second derivative is still a solve of a
    solve: at a pivot near 1e-25 its intermediates reach ~1/pivot**2 and can
    overflow float32; see the ``thomas_solve`` docstring.)
    """
    n = 4
    for dtype in (jnp.float64, jnp.float32):
        def near_singular(x, dtype=dtype):
            a = jnp.concatenate([jnp.zeros(1, dtype), -jnp.ones(n - 1, dtype)])
            c = jnp.concatenate([-jnp.ones(n - 1, dtype), jnp.zeros(1, dtype)])
            b = jnp.full(n, 1e-30, dtype) * x          # near-singular pivots (above _TINY)
            return jnp.sum(thomas_solve(a, b, c, jnp.ones(n, dtype)) ** 2)

        x0 = jnp.ones((), dtype)
        g = jax.grad(near_singular)(x0)
        assert jnp.isfinite(g), "first-order adjoint must stay finite at a near-singular pivot"
        hv = jax.jvp(jax.grad(near_singular), (x0,), (jnp.ones((), dtype),))[1]
        hh = jax.grad(jax.grad(near_singular))(x0)
        assert jnp.isfinite(hv) and jnp.isfinite(hh), (
            f"{jnp.dtype(dtype).name} second order must stay finite at a clamped pivot")


def test_e3sm_vd_lu_order_solves_the_same_system_and_differentiates():
    """``operation_order="e3sm_vd_lu"`` (E3SM vd_lu_decomp/vd_lu_solve,
    bottom-up elimination) solves the same system as the default order, and
    its custom_vjp gradient passes jax.test_util.check_grads (reverse, 2nd
    order)."""
    from jax.test_util import check_grads
    a, b, c, d = _random_dd_system((3, 7))
    x = thomas_solve(a, b, c, d, "e3sm_vd_lu")
    np.testing.assert_allclose(np.asarray(x), np.asarray(thomas_solve(a, b, c, d)),
                               rtol=1e-12, atol=0.0)
    check_grads(lambda bb, dd: thomas_solve(a, bb, c, dd, "e3sm_vd_lu"), (b, d),
                order=2, modes=["rev"])


def test_thomas_solve_shared_custom_vjp_and_fp32_clamped_pivot():
    """``thomas_solve_shared`` matches per-RHS ``thomas_solve`` in forward and
    reverse mode, supports forward-over-reverse HVP, and stays finite in float32
    at a near-singular clamped pivot (where the unguarded raw scan overflowed
    ``1/denom**2`` to NaN)."""
    from jax.test_util import check_grads
    from legoesm.timestepping.tridiagonal import thomas_solve_shared

    a, b, c, d1 = _random_dd_system((4, 7), seed=11)
    _, _, _, d2 = _random_dd_system((4, 7), seed=12)

    x1, x2 = thomas_solve_shared(a, b, c, (d1, d2))
    assert jnp.array_equal(x1, thomas_solve(a, b, c, d1))
    assert jnp.array_equal(x2, thomas_solve(a, b, c, d2))

    check_grads(
        lambda aa, bb, cc, r1, r2: thomas_solve_shared(aa, bb, cc, (r1, r2)),
        (a, b, c, d1, d2),
        order=1,
        modes=["rev"],
    )

    # Forward-over-reverse HVP works
    v = jnp.ones_like(b) * 0.1
    hv = jax.jvp(
        jax.grad(lambda bb: jnp.sum(thomas_solve_shared(a, bb, c, (d1, d2))[0] ** 2)),
        (b,),
        (v,),
    )[1]
    assert jnp.all(jnp.isfinite(hv))

    # Float32 stiff-pivot regression (non-vacuous: on row 1, denom = 1e-25 > _TINY
    # with super-diagonal c[1] = 1 and x[2] = 0 gives primal x = O(1), while raw
    # scan's backward forms c_star_bar * (c_star / denom) = 0.0 * (1e25 / 1e-25)
    # = 0.0 * inf = NaN in float32; custom_vjp solves A^T and stays finite).
    from legoesm.timestepping.tridiagonal import _thomas_solve_shared_impl

    af = jnp.array([0.0, 0.0, 0.0, 0.0], dtype=jnp.float32)
    cf = jnp.array([0.0, 1.0, 0.0, 0.0], dtype=jnp.float32)
    bf = jnp.array([1.0, 1e-25, 1.0, 1.0], dtype=jnp.float32)
    df1 = jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.float32)
    df2 = jnp.array([2.0, 0.0, 0.0, 2.0], dtype=jnp.float32)
    gb_raw = jax.grad(
        lambda bb: jnp.sum(
            _thomas_solve_shared_impl(af, bb, cf, (df1, df2))[0]
            + _thomas_solve_shared_impl(af, bb, cf, (df1, df2))[1]
        )
    )(bf)
    assert not bool(jnp.all(jnp.isfinite(gb_raw))), "control: raw scan must NaN at 1e-25 fp32 pivot"
    gb = jax.grad(
        lambda bb: jnp.sum(
            thomas_solve_shared(af, bb, cf, (df1, df2))[0]
            + thomas_solve_shared(af, bb, cf, (df1, df2))[1]
        )
    )(bf)
    assert jnp.all(jnp.isfinite(gb))


def test_pcr_solve_batched_custom_vjp_and_tpu_dispatch(monkeypatch):
    """``pcr_solve_batched`` custom_vjp matches finite differences, supports HVP,
    and ``thomas_solve_batched`` dispatches to PCR on TPU."""
    from jax.test_util import check_grads
    from legoesm.timestepping import tridiagonal as tri_mod
    from legoesm.timestepping.tridiagonal import pcr_solve_batched, thomas_solve_batched

    a, b, c, d = _random_dd_system((3, 9), seed=21)
    x_pcr = pcr_solve_batched(a, b, c, d)
    x_ref = thomas_solve(a, b, c, d)
    np.testing.assert_allclose(np.asarray(x_pcr), np.asarray(x_ref), rtol=1e-11, atol=1e-12)

    check_grads(pcr_solve_batched, (a, b, c, d), order=2, modes=["rev"])

    hv = jax.jvp(
        jax.grad(lambda bb: jnp.sum(pcr_solve_batched(a, bb, c, d) ** 2)),
        (b,),
        (jnp.ones_like(b),),
    )[1]
    assert jnp.all(jnp.isfinite(hv))

    called = {"pcr": 0}
    orig_pcr = tri_mod.pcr_solve_batched

    def _spy(aa, bb, cc, dd):
        called["pcr"] += 1
        return orig_pcr(aa, bb, cc, dd)

    monkeypatch.delenv("LEGOESM_TRIDIAG", raising=False)
    monkeypatch.setattr(jax, "default_backend", lambda: "tpu")
    monkeypatch.setattr(tri_mod, "pcr_solve_batched", _spy)
    _ = thomas_solve_batched(a, b, c, d)
    assert called["pcr"] == 1
