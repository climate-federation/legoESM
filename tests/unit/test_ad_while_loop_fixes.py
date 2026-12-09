"""Tests for reverse-mode differentiable DA minimizers (``minimize_lbfgs``, ``minimize_cg``).

Verifies:
1. ``minimize_lbfgs(..., differentiable=True)`` and
   ``minimize_cg(..., differentiable=True)`` match ``differentiable=False``
   forward solutions to machine precision.
2. End-to-end ``jax.jit(jax.grad(...))`` wrt outer problem hyperparameters
   (bilevel / meta-optimization) matches the closed-form analytical optimum
   derivative to ``< 1e-8``.
3. Non-vacuous control: ``differentiable=False`` (the default ``lax.while_loop``
   path) raises ``ValueError`` under ``jax.grad``.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.da.minimizer import minimize_cg, minimize_lbfgs


@pytest.fixture(autouse=True)
def _enable_x64():
    jax.config.update("jax_enable_x64", True)


@pytest.mark.parametrize("solver", [minimize_lbfgs, minimize_cg])
def test_da_minimizer_differentiable_mode_matches_while_and_has_accurate_grad(solver):
    # Quadratic 4D-Var-style inner problem: min_x 0.5 * ||A x - b||^2 + 0.5 * lam * ||x||^2
    A = jnp.array(
        [[2.0, 0.3, 0.0], [0.3, 1.5, -0.2], [0.0, -0.2, 1.8]], dtype=jnp.float64
    )
    b = jnp.array([1.0, -0.5, 0.8], dtype=jnp.float64)
    x0 = jnp.zeros(3, dtype=jnp.float64)

    def _solve(lam, *, differentiable: bool):
        def cost_and_grad(x):
            r = A @ x - b
            f = 0.5 * jnp.sum(r ** 2) + 0.5 * lam * jnp.sum(x ** 2)
            g = A.T @ r + lam * x
            return f, g

        kw = {"ftol": 1e-14} if solver is minimize_lbfgs else {}
        return solver(
            cost_and_grad, x0, max_iter=35, gtol=1e-12,
            differentiable=differentiable, **kw,
        )

    lam0 = jnp.asarray(0.5, dtype=jnp.float64)
    res_while = _solve(lam0, differentiable=False)
    res_scan = _solve(lam0, differentiable=True)
    np.testing.assert_allclose(
        np.asarray(res_scan.x), np.asarray(res_while.x), rtol=1e-12, atol=1e-12,
    )

    # Non-vacuous control: while_loop path raises ValueError under jax.grad
    with pytest.raises(ValueError, match="while_loop"):
        jax.grad(lambda l: jnp.sum(_solve(l, differentiable=False).x ** 2))(lam0)

    # Differentiable scan path gives exact reverse-mode gradient wrt lam
    @jax.jit
    def _grad_outer(lam):
        return jax.grad(lambda l: jnp.sum(_solve(l, differentiable=True).x ** 2))(lam)

    g_ad = _grad_outer(lam0)
    assert jnp.isfinite(g_ad)

    # Exact closed-form optimum x*(lam) = (A^T A + lam I)^{-1} A^T b
    def _exact_loss(lam):
        x_ex = jnp.linalg.solve(A.T @ A + lam * jnp.eye(3), A.T @ b)
        return jnp.sum(x_ex ** 2)

    g_exact = jax.grad(_exact_loss)(lam0)
    np.testing.assert_allclose(float(g_ad), float(g_exact), rtol=1e-6, atol=1e-8)

    # Zero-gradient start (starting at exact optimum x* -> g == 0) must not NaN-poison grad
    x_opt = jnp.linalg.solve(A.T @ A + lam0 * jnp.eye(3), A.T @ b)

    def _loss_from_opt(lam):
        def cg_fn(x):
            r = A @ x - b
            return 0.5 * jnp.sum(r ** 2) + 0.5 * lam * jnp.sum(x ** 2), A.T @ r + lam * x

        res = solver(cg_fn, x_opt, max_iter=5, gtol=1e-12, differentiable=True)
        return jnp.sum(res.x ** 2)

    g_at_opt = jax.grad(_loss_from_opt)(lam0)
    assert jnp.isfinite(g_at_opt)


@pytest.mark.parametrize("solver", [minimize_lbfgs, minimize_cg])
def test_scan_mode_returns_every_field_of_the_while_path(solver):
    A = jnp.array([[2.0, 0.3, 0.0], [0.3, 1.5, -0.2], [0.0, -0.2, 1.8]], dtype=jnp.float64)
    b = jnp.array([1.0, -0.5, 0.8], dtype=jnp.float64)

    def cost_and_grad(x):
        r = A @ x - b
        return 0.5 * jnp.sum(r ** 2), A.T @ r

    runs = [solver(cost_and_grad, jnp.zeros(3), max_iter=35, gtol=1e-10, differentiable=d)
            for d in (False, True)]
    assert int(runs[0].n_iter) < 35  # stops early, so the scan has frozen steps
    for name in runs[0]._fields:
        np.testing.assert_allclose(np.asarray(getattr(runs[1], name)),
                                   np.asarray(getattr(runs[0], name)), rtol=1e-12, atol=1e-12,
                                   err_msg=name)


@pytest.mark.parametrize("solver", [minimize_lbfgs, minimize_cg])
def test_gradient_stays_finite_after_exact_convergence(solver):
    # f = 0.5 |x - theta|^2 from x0 = 0: the first unit step lands exactly on
    # the minimum (g = 0), so every later scan step is frozen. Running the body
    # there differentiates norm(g) at g = 0 and leaks NaN through a where-mask.
    def outer(theta):
        res = solver(lambda x: (0.5 * jnp.sum((x - theta) ** 2), x - theta),
                     jnp.zeros(3), max_iter=10, gtol=1e-10, differentiable=True)
        return jnp.sum(res.x ** 2)

    theta = jnp.asarray(0.5, dtype=jnp.float64)
    g = jax.jit(jax.grad(outer))(theta)
    np.testing.assert_allclose(float(g), 6.0 * float(theta), rtol=1e-12)


@pytest.mark.parametrize("solver", [minimize_lbfgs, minimize_cg])
@pytest.mark.parametrize("differentiable", [False, True])
def test_nan_gradient_is_never_reported_converged(solver, differentiable):
    res = solver(lambda x: (0.5 * jnp.sum(x ** 2), jnp.full_like(x, jnp.nan)),
                 jnp.ones(3), max_iter=5, gtol=1e-10, differentiable=differentiable)
    assert not bool(res.converged)
    assert not np.isfinite(float(res.grad_norm))
