"""fp64 gates: small-batch Newton solves against the one-batch solver."""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm.core.nonlinear import ROOT, make_implicit_newton_solver

pytestmark = pytest.mark.skipif(not jax.config.jax_enable_x64, reason="requires x64")


@pytest.fixture(autouse=True)
def fp64_policy():
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    before = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(before)


def _problem():
    return make_implicit_newton_solver(lambda x, p: x - p, x_scale=[1.], f_scale=[1.],
                   max_iters=50, lambda_max=1e100,
                   admissible=lambda x: x[0] <= 0.)


def _parity(actual, expected):
    for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
        if i in (1, 2, 6):
            np.testing.assert_array_equal(a, b)
        else:
            # Existing shared-solver fp64 one-step gate, not a new tolerance.
            np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("batch,prefix", [(1, 0), (2, 3), (4, 3), (32, 3), (2, 50)])
def test_per_column_parity_cap_overflow_and_padding(batch, prefix):
    x = jnp.zeros((11, 1))
    p = jnp.array([0., -1., 1., 2., -2., 3., 4., -3., 5., 6., 7.])[:, None]
    old = jax.jit(jax.vmap(_problem()))(x, p)
    new = _problem()
    run = lambda xx, pp: new.batched(xx, pp, batch_size=batch, initial_passes=prefix)
    _parity(run(x, p), old)
    result = jax.jit(run)(x, p)
    _parity(result, old)
    assert np.count_nonzero(np.asarray(result[1]) == 50) == 7
    assert int(result[1][0]) == 0
    assert np.all(np.asarray(result[6])[np.asarray(p[:, 0]) > 0] == 1)
    # Each returned diagnostic has a nonzero planted defect caught by its gate.
    for i in range(7):
        broken = list(result)
        broken[i] = (~result[i] if result[i].dtype == jnp.bool_
                     else result[i] + jnp.ones_like(result[i]))
        with pytest.raises(AssertionError):
            _parity(broken, old)


@pytest.mark.parametrize("prefix", [0, 3])
def test_zero_stragglers_and_empty_batch(prefix):
    solver = _problem()
    for n in (0, 5):
        x = jnp.zeros((n, 1))
        expected = jax.vmap(_problem())(x, x)
        actual = jax.jit(lambda a: solver.batched(
            a, a, batch_size=2, initial_passes=prefix))(x)
        _parity(actual, expected)
        assert np.all(np.asarray(actual[1]) == 0)


def test_complete_carry_freezes_and_rejected_trial_resumes():
    kwargs = dict(x_scale=[1.], f_scale=[1.], max_iters=50, lambda_max=1e100)
    residual = lambda x, p: jnp.sqrt(x) - p
    solver = make_implicit_newton_solver(residual, **kwargs)
    x, p = jnp.array([.1]), jnp.array([0.])
    carry = solver.initialize(x, p)
    rejected = solver.advance(carry, p)
    np.testing.assert_array_equal(rejected.x, carry.x)
    assert float(rejected.damping) > float(carry.damping)
    assert int(rejected.iteration) == 1
    frozen = rejected._replace(done=jnp.array(True))
    after = jax.jit(solver.advance)(frozen, p)
    for a, b in zip(after, frozen, strict=True):
        np.testing.assert_array_equal(a, b)
    final = jax.lax.while_loop(lambda s: ~s.done,
                              lambda s: solver.advance(s, p), rejected)
    _parity(solver.finish(x, p, final)[0], make_implicit_newton_solver(residual, **kwargs)(x, p))
    # Restarting at the accepted x resets damping, counter and seed: forbidden.
    restarted = solver.initialize(rejected.x, p)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(restarted.iteration, rejected.iteration)
    with pytest.raises(AssertionError):
        np.testing.assert_array_equal(restarted.damping, rejected.damping)


@pytest.mark.parametrize("mixed", [False, True])
def test_mixed_dtype_certificate_and_damping_exit(mixed):
    def residual(x, p):
        return x.astype(jnp.float64) - p
    kwargs = dict(x_scale=[1.], f_scale=[1.], max_iters=50,
                  lambda_initial=.01, lambda_max=.02,
                  admissible=lambda x: x[0] < 0)
    x = jnp.zeros((7, 1), dtype=jnp.float32 if mixed else jnp.float64)
    p = jnp.arange(1., 8.)[:, None]
    old = jax.vmap(make_implicit_newton_solver(residual, **kwargs))(x, p)
    new = make_implicit_newton_solver(residual, **kwargs)
    actual = jax.jit(lambda a, b: new.batched(
        a, b, batch_size=2, initial_passes=3))(x, p)
    _parity(actual, old)
    assert np.all(np.asarray(actual[1]) < 50)
    assert not np.any(np.asarray(actual[2]))
    assert not np.any(np.asarray(actual[6]))


def test_implicit_gradient_order_two_and_parity():
    kwargs = dict(x_scale=[1.], f_scale=[1.], max_iters=50,
                  rtol=0., atol=1e-24)
    residual = lambda x, p: x**2 - p
    new = make_implicit_newton_solver(residual, **kwargs)
    old = make_implicit_newton_solver(residual, **kwargs)
    x = jnp.ones((7, 1))
    p = jnp.linspace(.5, 1.5, 7)[:, None]
    f = lambda q: new.batched(x, q, batch_size=2, initial_passes=3)[0]
    reference = lambda q: jax.vmap(old)(x, q)[0]
    # custom_vjp supports reverse mode; same boundary as the existing solver.
    check_grads(f, (p,), order=2, modes=["rev"], atol=2e-8, rtol=2e-5)
    np.testing.assert_allclose(jax.jacrev(f)(p), jax.jacrev(reference)(p),
                               rtol=2e-5, atol=2e-8)
    check_grads(lambda seed: new.batched(seed, p, batch_size=2,
                initial_passes=3)[0], (x,), order=2, modes=["rev"],
                atol=2e-8, rtol=2e-5)
    with pytest.raises(AssertionError):
        np.testing.assert_allclose(jax.jacrev(f)(p) + 1., jax.jacrev(reference)(p),
                                   rtol=2e-5, atol=2e-8)


@pytest.mark.parametrize("adjoint_unconverged", [False, True])
def test_cap_and_converged_gradient_masks_match_old(adjoint_unconverged):
    kwargs = dict(x_scale=[1.], f_scale=[1.], max_iters=50,
                  lambda_max=1e100, admissible=lambda x: x[0] <= 0.,
                  adjoint_unconverged=adjoint_unconverged)
    residual = lambda x, p: x - p
    old = make_implicit_newton_solver(residual, **kwargs)
    new = make_implicit_newton_solver(residual, **kwargs)
    x = jnp.zeros((5, 1))
    p = jnp.array([-2., 1., -1., 2., 3.])[:, None]
    actual = jax.grad(lambda pp: new.batched(
        x, pp, batch_size=2, initial_passes=3)[0].sum())(p)
    expected = jax.grad(lambda pp: jax.vmap(old)(x, pp)[0].sum())(p)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-8)
    np.testing.assert_array_equal(np.asarray(actual)[np.asarray(p) > 0],
                                 float(adjoint_unconverged))


def test_resumed_iteration_sequence_matches_each_old_prefix():
    residual = lambda x, p: x**3 - p
    kwargs = dict(x_scale=[1.], f_scale=[1.], lambda_max=1e100)
    solver = make_implicit_newton_solver(residual, max_iters=50, **kwargs)
    x, p = jnp.full((5, 1), .1), jnp.array([-2., -1., .01, 1., 2.])[:, None]
    state = jax.vmap(solver.initialize)(x, p)
    seed = state.seed_n_sq
    for k in range(1, 7):
        state = jax.jit(jax.vmap(solver.advance))(state, p)
        expected = jax.jit(jax.vmap(make_implicit_newton_solver(residual, max_iters=k, **kwargs)))(x, p)
        actual = jax.vmap(solver.finish)(x, p, state)[0]
        # Only cap differs: the reference deliberately stops at this prefix,
        # whereas the resumed carry still has its original cap of 50.
        for i in range(6):
            if i in (1, 2):
                np.testing.assert_array_equal(actual[i], expected[i])
            else:
                np.testing.assert_allclose(actual[i], expected[i], rtol=1e-10, atol=1e-12)
        np.testing.assert_array_equal(state.seed_n_sq, seed)
        np.testing.assert_allclose(state.residual, residual(state.x, p),
                                   rtol=1e-10, atol=1e-12)
        jacobian = jax.vmap(jax.jacfwd(residual))(state.x, p)
        np.testing.assert_allclose(state.jacobian, jacobian, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("batched", [False, True])
def test_a_checkpoint_that_keeps_the_solutions_does_not_solve_again(batched):
    solver = make_implicit_newton_solver(lambda x, p: x ** 3 + x - p, x_scale=[1.], f_scale=[1.], max_iters=50)
    p = jnp.linspace(0.5, 4.0, 5)[:, None]

    def solve(x, p):
        return (solver.batched(x, p, batch_size=2, initial_passes=1) if batched else jax.vmap(solver)(x, p))[0]

    def compiled(f, *args):
        run = jax.jit(f).lower(*args).compile()
        return run(*args), run.as_text().count(" while(")

    def loss(p, checkpoint):
        # Two levels, like the hours of the days of a year: each solve runs on the way there,
        # when its day is run again, and when its hour is run again.  sin(x) makes both reruns necessary.
        step = checkpoint(lambda x, _: (solve(x, p) * p + jnp.sin(x), None))
        day = checkpoint(lambda x, _: jax.lax.scan(step, x, None, length=3))
        return jnp.sum(jax.lax.scan(day, p, None, length=2)[0])

    keep = functools.partial(jax.checkpoint, policy=jax.checkpoint_policies.save_only_these_names(ROOT))
    again, loops_again = compiled(jax.grad(functools.partial(loss, checkpoint=jax.checkpoint)), p)
    kept, loops_kept = compiled(jax.grad(functools.partial(loss, checkpoint=keep)), p)
    np.testing.assert_allclose(kept, again, rtol=1e-14)
    assert np.all(np.asarray(kept) != 0)
    assert loops_again - loops_kept == 2 * compiled(solve, p, p)[1], "one of the three solves must be left"


def _hump():
    # x^3 - 2 x + p has one root left of -1.4 for p > 1.09, and a smallest |f| > 0 at
    # x = 0.816 that a solver which only goes downhill cannot leave from x0 = 1.
    return make_implicit_newton_solver(lambda x, p: x**3 - 2. * x + p, x_scale=[1.],
                                       f_scale=[1.], max_iters=50, rtol=0., atol=1e-24)


@pytest.mark.parametrize("batch", [1, 2, 8])
def test_second_attempt_takes_over_only_where_it_finds_the_root(batch):
    p = jnp.array([0.5, 2., 0., 3., 2.5, 1.5, 0.8])[:, None]
    x = jnp.ones_like(p)
    stuck = np.asarray(p[:, 0]) > 1.09
    run = lambda pp, restart: _hump().batched(x, pp, batch_size=batch, initial_passes=3,
                                              restart=restart)
    first = jax.jit(run, static_argnums=1)(p, None)
    np.testing.assert_array_equal(np.asarray(first[2]), ~stuck)
    # The start may depend on the column: all but p = 3 are led to their root.
    away = lambda x0, pp: jnp.where(pp < 2.8, x0 - 3., x0)
    second = jax.jit(run, static_argnums=1)(p, away)
    found = np.asarray(p[:, 0]) < 2.8
    np.testing.assert_array_equal(np.asarray(second[2]), found)
    f = np.asarray(second[0]**3 - 2. * second[0] + p)[:, 0]
    np.testing.assert_allclose(f[found], 0., atol=1e-10)
    # Solved by the first attempt, or by neither: the first attempt's answer, bit by bit.
    for a, b in zip(second, first, strict=True):
        np.testing.assert_array_equal(np.asarray(a)[~(stuck & found)], np.asarray(b)[~(stuck & found)])
    # The gradient is the implicit one at the root; zero where there is none.
    g = jax.grad(lambda pp: run(pp, away)[0].sum())(p)
    want = jnp.where(found[:, None], -1. / (3. * second[0]**2 - 2.), 0.)
    np.testing.assert_allclose(g, want, rtol=1e-10, atol=1e-12)
