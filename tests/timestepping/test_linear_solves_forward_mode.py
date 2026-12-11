"""Forward mode (``jax.jvp``/``jacfwd``) through every tridiagonal and banded
solve in ``legoesm.timestepping``.

Each solve is a ``jax.lax.custom_linear_solve``: the tangent is
``ẋ = A⁻¹(ḋ − Ȧ x)``, computed by the same sweep as the forward value, and the
reverse rule is its transpose.  Pinned here: the tangent matches central
differences, it is the adjoint of the gradient (dot-product test),
``jacfwd == jacrev``, forward-over-reverse equals reverse-over-reverse, the
forward value is unchanged under ``jax.jvp``, and the tangent stays correct
where differentiating the algorithm does not (a near-singular float32
pivot; the BLAS zero-skips of the band solve).

Of the parametrised tests only the central-difference one pins the band
product itself (an index error there is O(1)); the dot test, ``jacfwd ==
jacrev`` and the two Hessian-vector products derive forward and reverse from
that same product and so pin the rule's internal consistency.

float64 throughout (finite-difference and adjoint bars at roundoff level),
except the float32 near-singular-pivot case, which is the regime under test.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.timestepping import tridiagonal as tri  # noqa: E402
from legoesm.timestepping.banded import _band_solve_impl, lapack_band_solve  # noqa: E402
from legoesm.timestepping.tridiagonal import (  # noqa: E402
    _thomas_solve_impl,
    cyclic_thomas_batched,
    diffusion_thomas_solve,
    pcr_solve_batched,
    thomas_solve,
    thomas_solve_batched,
    thomas_solve_shared,
)


def _tridiagonal(shape, seed, wrap=False):
    """Diagonally dominant bands (well-conditioned); ``wrap`` keeps the periodic
    corner entries ``a[..., 0]``/``c[..., -1]`` that the cyclic solve uses."""
    rng = np.random.default_rng(seed)
    a = rng.normal(size=shape) * 0.3
    c = rng.normal(size=shape) * 0.3
    if not wrap:
        a[..., 0] = 0.0
        c[..., -1] = 0.0
    b = 2.0 + rng.uniform(size=shape)
    return tuple(jnp.asarray(v) for v in (a, b, c, rng.normal(size=shape)))


def _bands(kl, ku, batch, n, seed):
    rng = np.random.default_rng(seed)
    bands = rng.standard_normal((kl + ku + 1, *batch, n))
    bands[ku] = 1.0 + np.abs(bands).sum(axis=0)
    return jnp.asarray(bands), jnp.asarray(rng.standard_normal((*batch, n)))


def _diffusion(n, cols, seed):
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.uniform(0.1, 30.0, (n - 1, *cols))),
            jnp.asarray(1.0 / rng.uniform(5.0, 50.0, (n, *cols))),
            jnp.asarray(rng.uniform(0.0, 0.5, (n, *cols))),
            jnp.asarray(rng.standard_normal((n, *cols))))


def _shared(a, b, c, d1, d2):
    return thomas_solve_shared(a, b, c, (d1, d2))


# name -> (function of the differentiated arrays, the arrays, LEGOESM_TRIDIAG)
SOLVERS = {
    "thomas/normalised": (thomas_solve, _tridiagonal((3, 7), 0), None),
    "thomas/e3sm_vd_lu": (lambda a, b, c, d: thomas_solve(a, b, c, d, "e3sm_vd_lu"),
                          _tridiagonal((3, 7), 1), None),
    "thomas/lapack_dgtsv": (lambda a, b, c, d: thomas_solve(a, b, c, d, "lapack_dgtsv"),
                            _tridiagonal((3, 7), 2), None),
    "thomas/nemo_unnormalised": (lambda a, b, c, d: thomas_solve(a, b, c, d, "nemo_unnormalised"),
                                 _tridiagonal((3, 7), 3), None),
    "thomas/broadcast_bands": (lambda a1, b1, c1, d: thomas_solve(a1, b1, c1, d),
                               (jnp.array([-0.3]), _tridiagonal((1, 6), 4)[1],
                                _tridiagonal((6,), 5)[2], _tridiagonal((4, 6), 6)[3]), None),
    "batched/legacy": (thomas_solve_batched, _tridiagonal((5, 9), 7), "legacy"),
    "batched/pcr": (thomas_solve_batched, _tridiagonal((5, 9), 8), "pcr"),
    "batched/lapack": (thomas_solve_batched, _tridiagonal((5, 9), 9), "lapack"),
    "cyclic": (cyclic_thomas_batched, _tridiagonal((4, 8), 10, wrap=True), "legacy"),
    "pcr": (pcr_solve_batched, _tridiagonal((3, 9), 11), None),
    "shared": (_shared, _tridiagonal((3, 7), 12) + (_tridiagonal((3, 7), 13)[3],), None),
    "diffusion": (diffusion_thomas_solve, _diffusion(6, (3,), 14), None),
    # scalar ``extra`` (the ocean implicit solver's default): a 0-d array,
    # perturbed and differentiated like the other operands
    "diffusion/scalar_extra": (diffusion_thomas_solve,
                               _diffusion(6, (3,), 17)[:2] + (jnp.asarray(0.3),
                                                              _diffusion(6, (3,), 17)[3]), None),
    "band/kl2ku2": (lambda bd, r: lapack_band_solve(bd, r, 2, 2), _bands(2, 2, (2,), 9, 15), None),
    "band/kl1ku2": (lambda bd, r: lapack_band_solve(bd, r, 1, 2), _bands(1, 2, (2,), 7, 16), None),
}


@pytest.fixture(params=sorted(SOLVERS))
def solver(request, monkeypatch):
    fn, args, backend = SOLVERS[request.param]
    if backend is None:
        monkeypatch.delenv("LEGOESM_TRIDIAG", raising=False)
    else:
        monkeypatch.setenv("LEGOESM_TRIDIAG", backend)
    return fn, args


def _random_like(tree, seed):
    rng = np.random.default_rng(seed)
    return jax.tree_util.tree_map(lambda v: jnp.asarray(rng.standard_normal(v.shape)), tree)


def _vdot(x, y):
    return sum(jnp.sum(u * v) for u, v in
               zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y)))


def _max_abs(tree):
    return max(float(jnp.max(jnp.abs(v))) for v in jax.tree_util.tree_leaves(tree))


def _max_diff(x, y):
    return max(float(jnp.max(jnp.abs(u - v))) for u, v in
               zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(y)))


def test_jvp_matches_central_differences(solver):
    fn, args = solver
    v = _random_like(args, 1)
    _, tangent = jax.jvp(fn, args, v)
    h = 1e-6
    plus = fn(*(p + h * t for p, t in zip(args, v)))
    minus = fn(*(p - h * t for p, t in zip(args, v)))
    fd = jax.tree_util.tree_map(lambda p, m: (p - m) / (2 * h), plus, minus)
    assert _max_diff(tangent, fd) <= 1e-7 * _max_abs(tangent)


def test_jvp_is_the_adjoint_of_the_gradient(solver):
    """<w, J v> == <Jᵀ w, v>: forward and reverse come from one rule."""
    fn, args = solver
    v = _random_like(args, 2)
    x, tangent = jax.jvp(fn, args, v)
    w = _random_like(x, 3)
    cotangent = jax.vjp(fn, *args)[1](w)
    lhs, rhs = float(_vdot(w, tangent)), float(_vdot(cotangent, v))
    assert abs(lhs - rhs) <= 1e-12 * max(abs(lhs), abs(rhs))


def test_jacfwd_equals_jacrev(solver):
    fn, args = solver
    argnums = tuple(range(len(args)))
    jf = jax.jacfwd(fn, argnums=argnums)(*args)
    jr = jax.jacrev(fn, argnums=argnums)(*args)
    assert _max_diff(jf, jr) <= 1e-12 * _max_abs(jr)


def test_forward_over_reverse_equals_reverse_over_reverse(solver):
    fn, args = solver
    w = _random_like(fn(*args), 4)
    v = _random_like(args, 5)
    argnums = tuple(range(len(args)))

    def loss(*a):
        return _vdot(w, fn(*a)) + 0.5 * _vdot(fn(*a), fn(*a))

    grad = jax.grad(loss, argnums=argnums)
    hv_fwd = jax.jvp(grad, args, v)[1]
    hv_rev = jax.grad(lambda *a: _vdot(grad(*a), v), argnums=argnums)(*args)
    assert _max_diff(hv_fwd, hv_rev) <= 1e-10 * _max_abs(hv_rev)


def test_forward_value_is_unchanged_under_jvp(solver):
    fn, args = solver
    x = fn(*args)
    xp, _ = jax.jvp(fn, args, _random_like(args, 6))
    for u, p in zip(jax.tree_util.tree_leaves(x), jax.tree_util.tree_leaves(xp)):
        np.testing.assert_array_equal(np.asarray(u).view(np.uint64),
                                      np.asarray(p).view(np.uint64))


def test_values_are_the_undecorated_sweeps():
    """The wrappers return their primal sweeps bit for bit (the sweeps are the
    ``solve`` of the custom_linear_solve)."""
    a, b, c, d = _tridiagonal((4, 11), 20)
    for order in ("normalised", "e3sm_vd_lu", "lapack_dgtsv", "nemo_unnormalised"):
        assert jnp.array_equal(thomas_solve(a, b, c, d, order),
                               _thomas_solve_impl(a, b, c, d, order))
    assert jnp.array_equal(pcr_solve_batched(a, b, c, d),
                           tri._pcr_solve_batched_impl(a, b, c, d))
    # mixed-dtype bands: the sweep keeps each band's dtype (its level-0
    # ``-a / b_up`` runs in float32 here), as before the linear-solve wrapper
    a32, b32 = a.astype(jnp.float32), b.astype(jnp.float32)
    mixed = pcr_solve_batched(a32, b32, c, d)
    assert mixed.dtype == jnp.float64
    assert jnp.array_equal(mixed, tri._pcr_solve_batched_impl(a32, b32, c, d))
    bands, rhs = _bands(2, 2, (3,), 10, 21)
    assert jnp.array_equal(lapack_band_solve(bands, rhs, 2, 2),
                           _band_solve_impl(bands, rhs, 2, 2))


def test_f32_tangent_finite_at_a_near_singular_pivot():
    """Row 1 pivot 1e-25 (above _TINY), super-diagonal 1, x[2] = 0: the primal
    is O(1), but differentiating the sweep forms ``1/denom**2`` = inf in
    float32 and multiplies it by ``x[2] = 0`` -> NaN (the control below).  The
    linear-solve tangent ``A⁻¹(−Ȧ x)`` is another sweep: finite, and equal to
    the dense solve of the same system."""
    f32 = jnp.float32
    a = jnp.zeros(4, f32)
    c = jnp.array([0.0, 1.0, 0.0, 0.0], f32)
    b = jnp.array([1.0, 1e-25, 1.0, 1.0], f32)
    d = jnp.array([1.0, 0.0, 0.0, 1.0], f32)
    v = jnp.ones(4, f32)
    x, xt = jax.jvp(lambda bb: thomas_solve(a, bb, c, d), (b,), (v,))
    assert jnp.all(jnp.isfinite(x)) and jnp.all(jnp.isfinite(xt))
    dense = np.diag(np.asarray(b, np.float64)) + np.diag(np.asarray(c, np.float64)[:-1], 1)
    want = np.linalg.solve(dense, -np.asarray(v, np.float64) * np.asarray(x, np.float64))
    np.testing.assert_allclose(np.asarray(xt), want, rtol=1e-6, atol=1e-6)
    _, xt_raw = jax.jvp(lambda bb: _thomas_solve_impl(a, bb, c, d), (b,), (v,))
    assert not bool(jnp.all(jnp.isfinite(xt_raw))), "control: the raw sweep's tangent must overflow"


def test_band_tangent_is_not_cut_by_the_blas_zero_skips():
    """A = 2I, rhs = 0, tangent 1 in rhs: ẋ = A⁻¹ ṙ = 0.5.  The elimination
    skips exact zeros as reference BLAS does, so differentiating it returns
    ṙ itself (the control below); the linear-solve tangent does not."""
    n = 4
    bands = jnp.zeros((5, 1, n)).at[2].set(2.0)
    rhs, rdot = jnp.zeros((1, n)), jnp.ones((1, n))
    _, xt = jax.jvp(lambda r: lapack_band_solve(bands, r, 2, 2), (rhs,), (rdot,))
    np.testing.assert_array_equal(np.asarray(xt), 0.5)
    _, xt_raw = jax.jvp(lambda r: _band_solve_impl(bands, r, 2, 2), (rhs,), (rdot,))
    assert not np.allclose(np.asarray(xt_raw), 0.5), (
        "control: the skipping elimination cuts the tangent")
