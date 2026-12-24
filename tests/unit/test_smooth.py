"""Unit tests for smooth approximations."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.smooth import (
    abs_tanh,
    max_c1,
    max_rel,
    min_rel,
    step_rel,
    sign_tanh,
    zero_at_or_below,
    min_c1,
    pnorm_smooth_min, positive_part_c1, sigmoid_switch, smooth_max, smooth_min, smooth_clamp,
    smooth_relu, smooth_abs, smoothstep_cubic, smoothstep_quintic,
)


class TestSmoothApproximations:
    """Tests for differentiable smooth approximations."""

    def test_sigmoid_switch_limits(self):
        """Sigmoid should be ~0 for large negative, ~1 for large positive."""
        assert float(sigmoid_switch(jnp.array(-10.0))) < 0.01
        assert float(sigmoid_switch(jnp.array(10.0))) > 0.99

    def test_sigmoid_switch_midpoint(self):
        """Sigmoid at x=0 should be 0.5."""
        assert jnp.allclose(sigmoid_switch(jnp.array(0.0)), 0.5)

    def test_smooth_max(self):
        """smooth_max should approximate max(a, b)."""
        a = jnp.array([1.0, 5.0, 3.0])
        b = jnp.array([2.0, 3.0, 4.0])
        result = smooth_max(a, b)
        expected = jnp.maximum(a, b)
        assert jnp.allclose(result, expected, atol=0.05)

    def test_smooth_min(self):
        """smooth_min should approximate min(a, b)."""
        a = jnp.array([1.0, 5.0, 3.0])
        b = jnp.array([2.0, 3.0, 4.0])
        result = smooth_min(a, b)
        expected = jnp.minimum(a, b)
        assert jnp.allclose(result, expected, atol=0.05)

    def test_smooth_clamp(self):
        """smooth_clamp should keep values in [lo, hi]."""
        x = jnp.array([-5.0, 0.5, 10.0])
        result = smooth_clamp(x, 0.0, 1.0)
        assert float(result[0]) < 0.05   # Should be close to 0
        assert jnp.allclose(result[1], 0.5, atol=0.05)  # Unchanged
        assert float(result[2]) > 0.95   # Should be close to 1

    def test_smooth_relu(self):
        """smooth_relu should approximate max(x, 0)."""
        x = jnp.array([-2.0, -0.5, 0.0, 0.5, 2.0])
        result = smooth_relu(x)
        assert float(result[0]) < 0.01
        assert float(result[4]) > 1.99

    def test_smooth_abs(self):
        """smooth_abs should approximate |x|."""
        x = jnp.array([-3.0, -1.0, 0.0, 1.0, 3.0])
        result = smooth_abs(x)
        expected = jnp.abs(x)
        assert jnp.allclose(result, expected, atol=1e-3)

    def test_smoothstep_cubic(self):
        """Exactly 0 / 1 outside [0, 1], C1 at both ends, 1/2 at the middle."""
        t = jnp.array([-1.0, 0.0, 0.5, 1.0, 2.0])
        assert jnp.array_equal(smoothstep_cubic(t), jnp.array([0.0, 0.0, 0.5, 1.0, 1.0]))
        d1 = jax.grad(smoothstep_cubic)
        for x in (0.0, 1.0):
            assert abs(float(d1(jnp.array(x)))) < 1e-12
        assert float(d1(jnp.array(0.5))) == pytest.approx(1.5)

    def test_smoothstep_quintic(self):
        """Exactly 0 / 1 outside [0, 1], C2 at both ends, 1/2 at the middle."""
        t = jnp.array([-1.0, 0.0, 0.5, 1.0, 2.0])
        assert jnp.array_equal(smoothstep_quintic(t), jnp.array([0.0, 0.0, 0.5, 1.0, 1.0]))
        d1 = jax.grad(smoothstep_quintic)
        d2 = jax.grad(d1)
        for x in (0.0, 1.0):
            assert abs(float(d1(jnp.array(x)))) < 1e-12 and abs(float(d2(jnp.array(x)))) < 1e-12
        assert float(d1(jnp.array(0.5))) == pytest.approx(1.875)

    def test_all_differentiable(self):
        """All smooth functions should have finite gradients."""
        x = jnp.array(0.0)

        for fn_name, fn in [
            ("sigmoid", lambda x: sigmoid_switch(x)),
            ("smooth_max", lambda x: smooth_max(x, jnp.array(0.5))),
            ("smooth_min", lambda x: smooth_min(x, jnp.array(0.5))),
            ("smooth_clamp", lambda x: smooth_clamp(x, -1.0, 1.0)),
            ("smooth_relu", lambda x: smooth_relu(x)),
            ("smooth_abs", lambda x: smooth_abs(x)),
        ]:
            grad = jax.grad(fn)(x)
            assert jnp.isfinite(grad), f"{fn_name} has non-finite gradient at x=0"


def test_infinite_sharpness_is_the_exact_hard_limit():
    import math
    x = jnp.array([-2.0, -1e-30, 0.0, 1e-30, 3.0])
    y = jnp.array([1.0, 0.0, 0.0, -1.0, 5.0])
    inf = math.inf
    assert jnp.array_equal(sigmoid_switch(x, inf), (x >= 0).astype(x.dtype))
    assert jnp.array_equal(smooth_max(x, y, inf), jnp.maximum(x, y))
    assert jnp.array_equal(smooth_min(x, y, inf), jnp.minimum(x, y))
    assert jnp.array_equal(smooth_relu(x, inf), jnp.maximum(x, 0.0))
    assert jnp.array_equal(positive_part_c1(x, inf), jnp.maximum(x, 0.0))
    assert jnp.array_equal(smooth_clamp(x, -1.0, 1.0, inf), jnp.clip(x, -1.0, 1.0))
    import numpy as np
    assert jnp.array_equal(sigmoid_switch(x, np.float64(inf)), (x >= 0).astype(x.dtype))
    # a traced sharpness still takes the smooth path
    assert float(jax.jit(lambda s: sigmoid_switch(jnp.array(0.0), s))(10.0)) == 0.5


def test_pnorm_smooth_min():
    """Never above min(a, b); 2^(-1/p) of both where equal; zero stays zero."""
    a = jnp.array([1.0, 2.0, 3.0, 0.0, 0.0, 1e-3])
    b = jnp.array([2.0, 2.0, 1.0, 5.0, 0.0, 1e3])
    out = pnorm_smooth_min(a, b, 50.0, 1e-10)
    assert bool(jnp.all(out <= jnp.minimum(a, b)))
    assert jnp.allclose(out[1], 2.0 * 2.0 ** (-1.0 / 50.0))
    assert float(out[3]) == 0.0 and float(out[4]) == 0.0
    g = jax.grad(lambda x: pnorm_smooth_min(x, jnp.array(2.0), 50.0, 1e-10))(jnp.array(2.0))
    assert bool(jnp.isfinite(g)) and 0.0 < float(g) < 1.0


def test_pnorm_smooth_min_tie_curvature_and_zero_inputs():
    """#2241: exact second derivative at a tie (min/max-based AD zeroed it);
    exact min and finite gradients at zero inputs with eps = 0, at the
    default and at the hard limit."""
    if not jax.config.jax_enable_x64:
        pytest.skip("curvature checked in fp64 (JAX_ENABLE_X64=1)")
    from jax.test_util import check_grads
    p = 50.0
    f = lambda a, b: pnorm_smooth_min(a, b, p, 0.0)  # noqa: E731
    two = jnp.array(2.0)
    check_grads(lambda a: f(a, two), (two,), order=2, modes=("fwd", "rev"), eps=1e-4)
    check_grads(f, (two, two), order=2, modes=("fwd", "rev"), eps=1e-4)
    want = -(p + 1.0) * 2.0 ** (-1.0 / p) / (4.0 * 2.0)
    got = jax.grad(jax.grad(lambda a: f(a, two)))(two)
    np.testing.assert_allclose(float(got), want, rtol=1e-10)
    for a, b in ((0.0, 3.0), (3.0, 0.0), (0.0, 0.0)):
        a, b = jnp.array(a), jnp.array(b)
        for pp in (p, 1e12):
            assert float(pnorm_smooth_min(a, b, pp, 0.0)) == 0.0
            ga, gb = jax.grad(lambda x, y: pnorm_smooth_min(x, y, pp, 0.0), (0, 1))(a, b)
            assert bool(jnp.isfinite(ga)) and bool(jnp.isfinite(gb))
    np.testing.assert_allclose(float(pnorm_smooth_min(jnp.array(3.0), jnp.array(5.0), 1e12, 0.0)),
                               3.0, rtol=1e-12)


def test_pnorm_smooth_min_tiny_inputs_have_finite_gradients_in_fp32():
    """#2241 review: with eps = 0 a tiny hi (1e-20) gave a NaN d/dhi in fp32
    (lo/hi differentiated through hi^-2); the analytic JVP keeps it finite."""
    for a, b in ((0.0, 1e-20), (1e-30, 1e-20), (0.0, 1e-30), (1e-25, 1e-20)):
        a, b = jnp.asarray(a, jnp.float32), jnp.asarray(b, jnp.float32)
        ga, gb = jax.grad(lambda x, y: pnorm_smooth_min(x, y, 50.0, 0.0), (0, 1))(a, b)
        assert bool(jnp.isfinite(ga)) and bool(jnp.isfinite(gb)), (a, b, ga, gb)
        f = lambda x, y: pnorm_smooth_min(x, y, 50.0, 0.0)  # noqa: E731
        for x, y in ((a, b), (b, a)):
            hess = jax.hessian(f, (0, 1))(x, y)
            assert all(bool(jnp.isfinite(h)) for row in hess for h in row), (x, y, hess)
            fwd = jax.jacfwd(jax.jacfwd(f, (0, 1)), (0, 1))(x, y)
            assert all(bool(jnp.isfinite(h)) for row in fwd for h in row), (x, y, fwd)
            rr = jax.jacrev(jax.jacrev(f, (0, 1)), (0, 1))(x, y)
            assert all(bool(jnp.isfinite(h)) for row in rr for h in row), (x, y, rr)
        if float(a) == 0.0:          # lo = 0: exactly the min's gradient
            ga, gb = jax.grad(f, (0, 1))(a, b)
            assert (float(ga), float(gb)) == (1.0, 0.0)
            gb2, ga2 = jax.grad(f, (0, 1))(b, a)
            assert (float(gb2), float(ga2)) == (0.0, 1.0)


def test_positive_part_c1_is_zero_below_and_c1():
    """Exactly 0 for x <= 0 (softplus is not), exactly x at and above 1/s,
    never above max(x, 0), and value and slope continuous at both joins."""
    s = 4.0
    x = jnp.array([-1.0, 0.0, 0.1, 0.25, 0.5, 2.0])
    y = positive_part_c1(x, s)
    assert jnp.array_equal(y[:2], jnp.zeros(2))
    assert jnp.array_equal(y[3:], x[3:])
    assert jnp.allclose(y[2], 0.4 ** 2 * 1.6 / s)
    assert jnp.all(y <= jnp.maximum(x, 0.0))
    g = jax.vmap(jax.grad(lambda t: positive_part_c1(t, s)))
    for j in (0.0, 1.0 / s):
        lo, hi = g(jnp.array([j - 1e-7, j + 1e-7]))
        assert abs(float(hi - lo)) < 1e-5


def test_max_c1_min_c1_exact_outside_band_and_c1():
    """Bitwise the hard operand outside the band 0 < a - b < 1/s, C1 across both joins,
    never above max(a, b); min_c1 mirrors it; sharpness inf is jnp.maximum/minimum."""
    s = 4.0
    b = jnp.array(1.0)
    a = jnp.array([0.0, 1.0, 1.1, 1.25, 1.3, 3.0])
    y = max_c1(a, b, s)
    assert jnp.array_equal(y[:2], jnp.ones(2)) and jnp.array_equal(y[3:], a[3:])
    assert jnp.all(y <= jnp.maximum(a, b)) and jnp.all(y >= b)
    assert jnp.array_equal(min_c1(-a, -b, s), -y)
    assert jnp.array_equal(max_c1(a, b, jnp.inf), jnp.maximum(a, b))
    assert jnp.array_equal(min_c1(a, b, jnp.inf), jnp.minimum(a, b))
    g = jax.vmap(jax.grad(lambda t: max_c1(t, b, s)))
    for j in (1.0, 1.0 + 1.0 / s):
        lo, hi = g(jnp.array([j - 1e-7, j + 1e-7]))
        assert abs(float(hi - lo)) < 1e-5
def test_positive_part_c1_traced_inf_is_hard_and_finite():
    """A TRACED sharpness = inf gives max(x, 0) with finite gradients (no inf * 0)."""
    x = jnp.array([-1.0, 0.0, 0.3, 2.0])
    f = jax.jit(lambda x, s: positive_part_c1(x, s))
    assert jnp.array_equal(f(x, jnp.inf), jnp.maximum(x, 0.0))
    g = jax.jit(jax.grad(lambda x, s: jnp.sum(positive_part_c1(x, s))))(x, jnp.inf)
    assert jnp.all(jnp.isfinite(g))
    assert jnp.array_equal(f(x, 4.0), positive_part_c1(x, 4.0))


def test_abs_sign_tanh_and_zero_at_or_below():
    """RULE 5 helpers (#2546): width 0 is the hard switch bitwise; the smooth
    forms stay within their stated bounds and are C2 at the switch."""
    x = jnp.linspace(-0.05, 0.05, 1001)
    assert jnp.array_equal(abs_tanh(x, 0.0), jnp.abs(x))
    assert jnp.array_equal(sign_tanh(x, 0.0), jnp.sign(x))
    w = 0.01
    a = abs_tanh(x, w)
    assert jnp.all(a <= jnp.abs(x)) and jnp.all(jnp.abs(x) - a <= 0.28 * w)
    assert jnp.all(jnp.abs(sign_tanh(x, w)) <= 1.0)
    tau = jnp.linspace(0.0, 3e-10, 301)
    assert jnp.array_equal(zero_at_or_below(tau, 1e-10, 0.0), jnp.where(tau <= 1e-10, 0.0, tau))
    r = zero_at_or_below(tau, 1e-10, 1e-10)
    assert jnp.all(r[tau <= 1e-10] == 0.0) and jnp.array_equal(r[tau >= 2e-10], tau[tau >= 2e-10])
    for f, x0 in ((lambda t: abs_tanh(t, w), 0.0), (lambda t: sign_tanh(t, w) * t * t, 0.0),
                  (lambda t: zero_at_or_below(t, 1.0, 1.0), 1.0)):
        for g in (jax.grad(f), jax.grad(jax.grad(f))):
            assert abs(float(g(x0 - 1e-7)) - float(g(x0 + 1e-7))) < 1e-3


def test_relative_switches_hard_limit_band_and_c1():
    """step_rel / max_rel / min_rel: width 0 is the hard form bitwise, the result is
    exact outside the relative band, and the derivative is continuous across it."""
    x = jnp.linspace(-3.0, 3.0, 61, dtype=jnp.float64)
    b = jnp.asarray(1.0, dtype=jnp.float64)
    assert jnp.array_equal(step_rel(x, 2.0, 0), (x > 0).astype(x.dtype))
    assert jnp.array_equal(max_rel(x, b, 0), jnp.maximum(x, b))
    assert jnp.array_equal(min_rel(x, b, 0), jnp.minimum(x, b))
    w = 0.1
    far = jnp.abs(x - b) >= w * (jnp.abs(x) + 1.0)
    assert jnp.allclose(max_rel(x, b, w)[far], jnp.maximum(x, b)[far], rtol=1e-15, atol=0)
    assert jnp.allclose(min_rel(x, b, w)[far], jnp.minimum(x, b)[far], rtol=1e-15, atol=0)
    s = step_rel(x, 2.0, w)
    assert jnp.all(s[x <= 0.0] == 0.0) and jnp.all(s[x >= 0.2] == 1.0)   # one-sided: ties as the hard form
    for f, x0 in ((lambda t: step_rel(t, 2.0, w), 0.1), (lambda t: max_rel(t, 1.0, w), 1.0)):
        g = jax.grad(f)
        assert abs(float(g(x0 - 1e-7)) - float(g(x0 + 1e-7))) < 1e-4
        assert float(g(x0)) > 0.0          # a derivative through the switch, unlike the hard form
    g = jax.grad(lambda t: step_rel(t, 2.0, w))
    assert float(g(0.0)) == 0.0 and abs(float(g(1e-7))) < 1e-4        # C1 at the one-sided join


def test_min_rel_of_positive_operands_is_not_negative_and_wider_bands_raise():
    """Width 2 is the largest band whose minimum of two positive operands stays >= 0 for every ratio."""
    ratio = jnp.logspace(0, 6, 20001)
    for a, b in ((1.0, ratio), (ratio, 1.0)):
        assert float(jnp.min(min_rel(a, b, 2.0))) >= 0.0
    for width in (2.0 + 1e-6, -1e-6, float("nan"), float("inf")):
        for fn in (max_rel, min_rel):
            with pytest.raises(ValueError, match=r"width must be in \[0, 2\]"):
                fn(1.0, 1e6, width)


def test_max_rel_gradient_is_finite_at_zero_operands():
    for w in (0.01, 0.1):
        g = jax.grad(lambda x: max_rel(x, 0.0, w))(0.0)
        assert np.isfinite(float(g))
        g2 = jax.grad(lambda x: min_rel(x * x, x, w))(0.0)
        assert np.isfinite(float(g2))


def test_relative_helpers_float32_gradient_at_tiny_operands():
    from legoesm.core.smooth import positive_part_rel
    x = jnp.float32(1e-20)
    for f in (lambda t: max_rel(t, jnp.float32(0.0), 0.01), lambda t: min_rel(t, t * t, 0.01),
              lambda t: step_rel(t, jnp.float32(0.0), 0.01), lambda t: positive_part_rel(t, t, 0.01)):
        for x0 in (x, jnp.float32(0.0)):
            assert np.isfinite(float(jax.grad(f)(x0)))


def test_step_rel_tie_at_zero_band_matches_the_hard_form():
    assert float(step_rel(jnp.float64(0.0), 0.0, 0.01)) == 0.0
    assert float(step_rel(jnp.float64(1.0), 0.0, 0.01)) == 1.0


def test_relative_helpers_float32_gradient_inside_a_tiny_band():
    a = jnp.float32(1e-18)
    for f in (lambda t: max_rel(t, a, 0.01), lambda t: step_rel(t - a, a, 0.01)):
        assert np.isfinite(float(jax.grad(f)(a * jnp.float32(1.002))))


def test_smooth_max_large_sharpness_is_finite_in_fp32_batched_jit():
    """2026-11-28: the logsumexp form fed s*a ~ 1e10 to exp, and the batched
    fp32 XLA-CPU kernel returned +inf for smooth_max(0.6826, 1.3652, 1e10)
    (eager and small batches were fine).  This NaN'd the van Leer tracer
    limiter on number concentrations.  The rewritten form must stay finite
    and equal to the logsumexp definition, with its derivatives."""
    a = np.zeros((2, 642, 21), np.float32)
    b = np.zeros((642, 21), np.float32)
    a[0, 579, 19], b[579, 19] = 0.682601, 1.365202
    r = np.asarray(jax.jit(lambda a, b: smooth_max(a, b, 1e10))(a, b))
    assert np.isfinite(r).all()
    assert r[0, 579, 19] == np.float32(1.365202)
    r = np.asarray(jax.jit(lambda a, b: smooth_min(-a, -b, 1e10))(a, b))
    assert np.isfinite(r).all()


@pytest.mark.parametrize("s", [1.0, 100.0, 1.0e4, -1.0, -100.0])  # s < 0: soft min
def test_smooth_max_equals_logsumexp_with_its_derivatives(s):
    from jax.test_util import check_grads
    with jax.enable_x64(True):
        ref = lambda a, b: jax.nn.logsumexp(jnp.stack([a * s, b * s]), axis=0) / s
        rng = np.random.default_rng(0)
        x = jnp.asarray(rng.normal(size=64)) / np.sqrt(abs(s))
        y = jnp.asarray(rng.normal(size=64)) / np.sqrt(abs(s))
        x = x.at[:4].set(y[:4])                    # exact ties
        np.testing.assert_allclose(smooth_max(x, y, s), ref(x, y), rtol=1e-14, atol=1e-15)
        g = jax.grad(lambda a: smooth_max(a, y, s).sum())(x)
        np.testing.assert_allclose(g, jax.grad(lambda a: ref(a, y).sum())(x), rtol=1e-12)
        np.testing.assert_allclose(g[:4], 0.5)
        h = jax.vmap(jax.grad(jax.grad(lambda a, b: smooth_max(a, b, s))))(x, y)
        h_ref = jax.vmap(jax.grad(jax.grad(lambda a, b: ref(a, b))))(x, y)
        np.testing.assert_allclose(h, h_ref, rtol=1e-8, atol=1e-12 * abs(s))
        gs = jax.grad(lambda s_: smooth_max(x, y, s_).sum())(s)
        gs_ref = jax.grad(lambda s_: (jax.nn.logsumexp(jnp.stack([x * s_, y * s_]), axis=0) / s_).sum())(s)
        np.testing.assert_allclose(gs, gs_ref, rtol=1e-9)
        check_grads(lambda a, b: smooth_max(a, b, s), (x[:6], y[:6]), order=2,
                    modes=["fwd", "rev"], eps=1e-4 / abs(s))
    assert float(smooth_max(jnp.inf, jnp.inf, 10.0)) == np.inf
    assert float(smooth_max(-jnp.inf, -jnp.inf, 10.0)) == -np.inf


def test_smooth_max_dtype_sharpness_derivative_and_infinite_operands():
    """codex 2026-11-28: one inexact dtype (fp32 stays fp32 with a Python
    sharpness), a cancellation-free d/ds (fp32 tie at s = 1e10:
    -ln 2 / s**2), and finite derivatives against an infinite operand."""
    assert smooth_max(jnp.ones(3, jnp.float32), 0.0, 1e10).dtype == jnp.float32
    assert jnp.issubdtype(smooth_max(jnp.arange(3), 1, 10.0).dtype, jnp.floating)
    g = jax.grad(lambda s: smooth_max(jnp.float32(1), jnp.float32(1), s))(jnp.float32(1e10))
    np.testing.assert_allclose(float(g), -np.log(2.0) / 1e20, rtol=1e-5)
    _, t = jax.jvp(lambda a: smooth_max(a, -jnp.inf, 10.0), (0.0,), (1.0,))
    assert float(t) == 1.0
    assert float(jax.grad(lambda a: smooth_max(a, -jnp.inf, 10.0))(0.0)) == 1.0
    assert float(jax.grad(lambda b: smooth_max(0.0, b, 10.0))(-jnp.inf)) == 0.0
    mixed = jax.grad(lambda s: jax.grad(lambda a: smooth_max(a, -jnp.inf, s))(0.0))(10.0)
    assert float(mixed) == 0.0
    with jax.enable_x64(True):
        assert smooth_max(jnp.float32(1), jnp.float32(0), jnp.float64(10)).dtype == jnp.float64


def test_smooth_max_tail_symmetry_and_overflowed_gap():
    """codex round 3: mixed partials symmetric in the fp32 tail, an
    overflowed difference of finite operands still weighted, and a finite
    fp16 mixed derivative where s|a - b| overflows."""
    s32 = jnp.float32(1e10)
    ab = jax.grad(lambda b: jax.grad(lambda a: smooth_max(a, b, s32))(jnp.float32(2e-9)))(jnp.float32(0))
    ba = jax.grad(lambda a: jax.grad(lambda b: smooth_max(a, b, s32))(jnp.float32(0)))(jnp.float32(2e-9))
    np.testing.assert_allclose(float(ab), float(ba), rtol=1e-5)
    assert float(ab) < -20.0
    f16 = jnp.float16
    wb = jax.grad(lambda b: smooth_max(f16(40000), b, f16(6.25e-5)))(f16(-40000))
    np.testing.assert_allclose(float(wb), 0.00669, rtol=1e-2)
    m = jax.grad(lambda a: jax.grad(lambda s: smooth_max(a, f16(0), s))(f16(1000)))(f16(100))
    assert np.isfinite(float(m))


def test_smooth_max_negative_sharpness_saturates_to_min():
    """s < 0 is a soft min; a saturated gap gives min and full weight to it."""
    a, b = jnp.float32(3.0e38), jnp.float32(-3.0e38)   # a - b overflows
    assert float(smooth_max(a, b, -1.0)) == float(b)
    ga, gb = jax.grad(lambda x, y: smooth_max(x, y, -1.0), argnums=(0, 1))(a, b)
    assert (float(ga), float(gb)) == (0.0, 1.0)
    assert float(smooth_max(2.0, 1.0, -1e6)) == 1.0


def test_sqrt_positive_part_rel_hard_limit_joins_and_finite_gradient():
    from legoesm.core.smooth import sqrt_positive_part_rel
    x = jnp.linspace(-1.0, 3.0, 401)
    s = jnp.full_like(x, 100.0)                                   # band w = 0.01*100 = 1
    hard = jnp.sqrt(jnp.maximum(x, 0.0))
    np.testing.assert_array_equal(np.asarray(sqrt_positive_part_rel(x, s, 0.0)), np.asarray(hard))
    y = sqrt_positive_part_rel(x, s, 0.01)
    np.testing.assert_array_equal(np.asarray(y[x <= 0.0]), 0.0)
    np.testing.assert_array_equal(np.asarray(y[x >= 1.0]), np.asarray(hard[x >= 1.0]))
    g = jax.vmap(jax.grad(lambda t: sqrt_positive_part_rel(t, 100.0, 0.01)))
    for j in (0.0, 1.0):                                          # slope continuous at both joins
        lo, hi = g(jnp.array([j - 1e-4, j + 1e-4]))
        assert abs(float(lo) - float(hi)) < 2e-3
    for args in ((0.0, 0.0), (1e-30, 0.0), (0.0, 5.0), (0.5, 100.0)):
        gx, gs = jax.grad(lambda a, b: sqrt_positive_part_rel(a, b, 0.01), argnums=(0, 1))(*map(jnp.asarray, args))
        assert np.isfinite(float(gx)) and np.isfinite(float(gs))


def test_sqrt_positive_part_rel_propagates_nan():
    """codex TMX rounds 3-4, vote V28: a NaN argument (or NaN scale) surfaces as NaN, never
    as a silent 0 that switches the mixing off; an infinite scale at x = 0 is 0, not NaN."""
    from legoesm.core.smooth import sqrt_positive_part_rel
    x = jnp.asarray([jnp.nan, 0.5, -1.0])
    for width in (0.0, 0.01):
        y = np.asarray(sqrt_positive_part_rel(x, jnp.asarray([1.0, 100.0, 1.0]), width))
        assert np.isnan(y[0]) and np.isfinite(y[1:]).all(), (width, y)
    y = np.asarray(sqrt_positive_part_rel(jnp.asarray([0.5, 0.0]), jnp.asarray([jnp.nan, jnp.inf]), 0.01))
    assert np.isnan(y[0]) and y[1] == 0.0, y


def test_sqrt_positive_part_rel_float32_tangent_window():
    """V34 (documented float32 limitation): forward mode is correct down to scale 1e-27 with a
    tangent of 100 (finite side of the dx / w overflow window); reverse mode stays finite and
    correct inside the window (scale 1e-35)."""
    from legoesm.core.smooth import sqrt_positive_part_rel
    f = lambda x, s: sqrt_positive_part_rel(x, s, 0.01)  # noqa: E731

    def true(x, s, dx):
        t = x / (0.01 * s)
        return (5.0 * t - 4.5 * t * t) / np.sqrt(0.01 * s) * dx

    _, t = jax.jvp(f, (jnp.float32(5e-30), jnp.float32(1e-27)), (jnp.float32(100.0), jnp.float32(0.0)))
    np.testing.assert_allclose(float(t), true(5e-30, 1e-27, 100.0), rtol=1e-5)
    g = jax.grad(f)(jnp.float32(5e-38), jnp.float32(1e-35))
    np.testing.assert_allclose(float(g), true(5e-38, 1e-35, 1.0), rtol=1e-5)


def test_abs_tanh_float32_forward_mode_saturated():
    """V37 (codex round 14): at a tiny accepted width, dx/width overflows float32 where
    sech**2(x/width) = 0; the forward-mode tangent must stay finite (|x|' = sign(x))."""
    from legoesm.core.smooth import abs_tanh
    f = lambda x: abs_tanh(x, 2e-19)  # noqa: E731
    for x in (jnp.float32(0.4), jnp.float32(-0.4)):
        _, t = jax.jvp(f, (x,), (jnp.float32(1e21),))
        assert t.dtype == jnp.float32 and t == jnp.sign(x) * jnp.float32(1e21)
        assert float(jax.grad(f)(x)) == float(jnp.sign(x))
    assert float(f(jnp.float32(0.4))) == np.float32(0.4)
    np.testing.assert_allclose(np.asarray(abs_tanh(jnp.asarray(0.3, jnp.float32), 0.01)),
                               np.float32(0.3) * np.tanh(np.float32(30.0)), rtol=0, atol=0)


def test_abs_and_sign_tanh_float32_forward_mode_no_nan():
    """V40: float32 forward mode where dx / width overflows: abs_tanh at x = 0 (true slope 0)
    and sign_tanh where tanh rounds to +-1 (|x/w| = 15, true tangent finite).  Old forms gave
    0 * inf = NaN."""
    from legoesm.core.smooth import abs_tanh, sign_tanh
    w, dx = 2e-19, jnp.float32(1e21)
    _, t = jax.jvp(lambda x: abs_tanh(x, w), (jnp.float32(0.0),), (dx,))
    assert t == 0.0
    big = jnp.float32(1e20)                       # x / w itself overflows to inf (GLM review)
    _, t = jax.jvp(lambda x: abs_tanh(x, w), (big,), (jnp.float32(1.0),))
    assert t == 1.0 and jax.grad(lambda x: abs_tanh(x, w))(big) == 1.0
    x = jnp.float32(15.0 * w)
    _, t = jax.jvp(lambda v: sign_tanh(v, w), (x,), (dx,))
    np.testing.assert_allclose(float(t), 1e21 / np.cosh(15.0) ** 2 / 2e-19, rtol=1e-5)
    _, vjp = jax.vjp(lambda v: sign_tanh(v, w), x)        # codex: cotangent / width overflowed
    np.testing.assert_allclose(float(vjp(dx)[0]), 1e21 / np.cosh(15.0) ** 2 / 2e-19, rtol=1e-5)


def test_abs_and_sign_tanh_custom_jvp_check_grads():
    """V40: the custom tangents are the exact derivatives, order 2, fwd and rev (x64)."""
    from jax.test_util import check_grads
    from legoesm.core.smooth import abs_tanh, sign_tanh
    with jax.enable_x64(True):
        x = jnp.asarray([-0.3, -0.004, 0.0, 0.002, 0.05, 0.25])
        # eps 1e-6: the default step is too coarse for the 0.01 width (plain AD of
        # x*tanh(x/0.01) fails the default check the same way)
        check_grads(lambda v: abs_tanh(v, 0.01), (x,), order=2, modes=("fwd", "rev"), eps=1e-6)
        check_grads(lambda v: sign_tanh(v, 0.01), (x,), order=2, modes=("fwd", "rev"), eps=1e-6)


def test_sqrt_rel_is_c1_sqrt_of_max_with_a_relative_band():
    from legoesm.core.smooth import sqrt_rel
    x = jnp.linspace(-1.0, 3.0, 4001)
    s, w = 2.0, 0.5                              # band 0 < x < 1
    y = sqrt_rel(x, s, w)
    assert jnp.all(y[x <= 0.0] == 0.0)
    assert jnp.array_equal(y[x >= 1.0], jnp.sqrt(x[x >= 1.0]))
    assert jnp.array_equal(sqrt_rel(x, s, 0.0), jnp.sqrt(jnp.maximum(x, 0.0)))
    g = jax.grad(lambda t: sqrt_rel(t, s, w))
    for x0 in (0.0, 1.0):                        # slope continuous at both joins
        assert abs(float(g(x0 - 1e-7)) - float(g(x0 + 1e-7))) < 1e-5
    assert float(g(0.0)) == 0.0 and float(g(0.5)) > 0.0
    assert np.isfinite(float(jax.grad(lambda t: sqrt_rel(t, 0.0, w))(0.0)))
