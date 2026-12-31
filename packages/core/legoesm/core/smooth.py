"""Smooth differentiable approximations to discontinuous operations.

In a differentiable model, all operations must have well-defined gradients.
These functions replace common discontinuities (Heaviside steps, max, min,
clamping) with smooth approximations parameterized by a sharpness factor.

Higher sharpness -> closer to the true discontinuous function but with
steeper gradients. Lower sharpness -> smoother gradients but less accurate.
A static ``sharpness = math.inf`` returns the discontinuous function exactly
(``x >= 0``, ``jnp.maximum``, ...): the hard limit of a RULE 5 smooth switch.
"""

import functools
import math
import numbers

import jax
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero


def _hard(sharpness) -> bool:
    return isinstance(sharpness, numbers.Real) and sharpness == math.inf


def sigmoid_switch(x: jax.Array, sharpness: float = 100.0) -> jax.Array:
    """Smooth approximation to the Heaviside step function.

    H(x) ~ sigmoid(sharpness * x)

    Parameters
    ----------
    x : array
        Input values. Output ~ 0 where x < 0, ~ 1 where x > 0.
    sharpness : float
        Controls transition steepness. Default 100.

    Returns
    -------
    array : Values in (0, 1); exactly ``x >= 0`` at ``sharpness = inf``.
    """
    if _hard(sharpness):
        x = jnp.asarray(x)
        return (x >= 0).astype(x.dtype)
    return jax.nn.sigmoid(sharpness * x)


def smoothstep_cubic(t: jax.Array) -> jax.Array:
    """C1 step: 0 for t <= 0, 1 for t >= 1, t^2 (3 - 2t) between.

    Zero first derivative at both ends, so a ramp built on it has no kink.
    """
    t = jnp.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smoothstep_quintic(t: jax.Array) -> jax.Array:
    """C2 step: 0 for t <= 0, 1 for t >= 1, 6t^5 - 15t^4 + 10t^3 between.

    Unlike :func:`sigmoid_switch` it is EXACTLY 0 below the threshold, with
    zero first and second derivatives there.

    The result is bounded to [0, 1].  The expanded polynomial rounds above 1
    just below ``t = 1`` (measured 1 + 8 ulp in fp64), and a consumer that
    forms the complementary share by subtraction (``X - step * X``) then gets
    a negative share.  The bound is redundant for the exact function; in
    floating point it acts where ``1 - step = 10 d^3 - ...`` (``d = 1 - t``)
    is below the evaluation error, i.e. for ``d`` up to about 1e-5 in fp64
    (wider in fp32), where the derivative ``30 t^2 d^2`` it replaces by 0 is
    at most about 1e-9.
    """
    t = jnp.clip(t, 0.0, 1.0)
    return jnp.clip(6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3, 0.0, 1.0)


def smooth_max(a: jax.Array, b: jax.Array, sharpness: float = 100.0) -> jax.Array:
    """Smooth differentiable approximation to max(a, b).

    Uses the LogSumExp trick: max(a, b) ~ log(exp(s*a) + exp(s*b)) / s

    Parameters
    ----------
    a, b : arrays
        Input values (will be broadcast to the same shape).
    sharpness : float
        Controls approximation quality. Default 100.

    Returns
    -------
    array : Smooth approximation to element-wise max(a, b).
    """
    if _hard(sharpness):
        return jnp.maximum(a, b)
    # One inexact dtype for a, b and s (a Python-float sharpness is weak, so
    # fp32 operands stay fp32; integer/bool operands become the default float).
    dtype = jnp.result_type(a, b, sharpness, 1.0)
    a, b = jnp.broadcast_arrays(jnp.asarray(a, dtype), jnp.asarray(b, dtype))
    return _smooth_max_lse(a, b, jnp.asarray(sharpness, dtype))


def _scaled_gap(a, b, s):
    """``(t, fin)``: the signed scaled gap ``t = s (a - b)`` and whether it is
    finite.  The difference is taken BEFORE scaling (prescaling feeds the
    rounding residual of s*a to exp near a tie); only an overflowed
    difference of finite operands is scaled first.  Non-finite entries (an
    infinite operand, equal infinities) are zeroed so no derivative meets inf."""
    d = a - b
    over = ~jnp.isfinite(d) & jnp.isfinite(a) & jnp.isfinite(b)
    d_ok = jnp.isfinite(d)
    d0 = jnp.where(d_ok, d, jnp.zeros_like(d))
    a0 = jnp.where(over, a, jnp.zeros_like(a))
    b0 = jnp.where(over, b, jnp.zeros_like(b))
    t = jnp.where(over, s * a0 - s * b0, s * d0)
    fin = jnp.isfinite(t) & (d_ok | over)
    return jnp.where(fin, t, jnp.zeros_like(t)), fin


@jax.custom_jvp
def _smooth_max_lse(a, b, s):
    """``logsumexp([s*a, s*b]) / s`` written without the large arguments:
    ``max(a, b) + log1p(exp(-|s (a-b)|)) / s`` for ``s > 0`` (``min(a, b)``
    in place of ``max`` for ``s < 0``, where logsumexp is a soft min).  The logsumexp form feeds
    ``s*a`` (~1e10 in the van Leer tracer limiter, s = 1e10, N_r ~ 1 /kg) to
    ``exp``; in fp32 the batched XLA-CPU kernel returned +inf there
    (2026-11-28).  ``|a-b|`` has a kink at a tie that the function itself does
    not, so the derivatives come from the custom JVP below (the logsumexp
    ones, every order).  An infinite gap gives max(a, b) (min for s < 0; logsumexp's answer)."""
    t, fin = _scaled_gap(a, b, s)
    corr = jnp.where(fin, jnp.log1p(jnp.exp(-jnp.abs(t))) / s, jnp.zeros_like(t))
    # max(s a, s b) / s is max(a, b) for s > 0 but min(a, b) for s < 0
    # (logsumexp with negative sharpness is a soft min).
    return jnp.where(s >= 0, jnp.maximum(a, b), jnp.minimum(a, b)) + corr


def _smooth_max_lse_jvp(primals, tangents):
    a, b, s = primals
    ta, tb, ts = tangents
    f = _smooth_max_lse(a, b, s)
    t, fin = _scaled_gap(a, b, s)
    # Weights exp(s a) / (exp(s a) + exp(s b)) = sigmoid(t), each built from
    # the SMALLER probability sigmoid(-|t|) (accurate in its tail, so its
    # derivative is too): wa + wb = 1 exactly and mixed partials stay
    # symmetric.  An infinite gap saturates them to 1/0.
    pos = t >= 0
    wa = jnp.where(pos, 1 - jax.nn.sigmoid(-t), jax.nn.sigmoid(t))
    wb = jnp.where(pos, jax.nn.sigmoid(-t), 1 - jax.nn.sigmoid(t))
    sat = jnp.where(s >= 0, a > b, a < b).astype(t.dtype)
    wa = jnp.where(fin, wa, sat)
    wb = jnp.where(fin, wb, 1 - sat)
    # d f / d s = (a wa + b wb - f) / s = -(x p + log1p(exp(-x))) / s**2 with
    # x = |t|, p = sigmoid(-x) (the binary entropy of the weights), free of
    # the first form's cancellation.
    x = jnp.abs(t)
    ent = x * jax.nn.sigmoid(-x) + jnp.log1p(jnp.exp(-x))
    # Symbolic-zero tangents are skipped, so an unused direction (typically a
    # constant sharpness) never multiplies its coefficient (0 * inf = NaN).
    out = jnp.zeros_like(f)
    for w, dt_ in ((wa, ta), (wb, tb)):
        if not isinstance(dt_, SymbolicZero):
            out = out + w * dt_
    if not isinstance(ts, SymbolicZero):
        out = out + jnp.where(fin, -ent / s / s, jnp.zeros_like(x)) * ts
    return f, out


_smooth_max_lse.defjvp(_smooth_max_lse_jvp, symbolic_zeros=True)


def smooth_min(a: jax.Array, b: jax.Array, sharpness: float = 100.0) -> jax.Array:
    """Smooth differentiable approximation to min(a, b).

    min(a, b) = -max(-a, -b)
    """
    if _hard(sharpness):
        return jnp.minimum(a, b)
    return -smooth_max(-a, -b, sharpness)


def pnorm_smooth_min(a: jax.Array, b: jax.Array, p: float, eps: float) -> jax.Array:
    """p-norm smooth min of two NON-NEGATIVE arrays: ``(a^-p + b^-p)^(-1/p)``.

    Written overflow-free as ``lo*(1 + (lo/hi)^p)^(-1/p)`` (``lo``/``hi`` =
    elementwise min/max); the ratio is 0 where ``hi <= eps`` (where-before-
    divide, AD-safe), so there the result is the exact ``min`` and it jumps
    (from ``eps`` to ``2^(-1/p)*eps`` where ``a = b``) as ``hi`` crosses
    ``eps``: callers with ``eps > 0`` zero inputs ``<= eps`` first (the GWD
    stress caps zero stresses ``<= taumin = eps``).  Above ``eps``: scale-free (unlike the
    additive :func:`smooth_min`), C-infinity, never above ``min(a, b)``,
    equal to ``2^(-1/p)*a`` where ``a = b``; exact ``min`` as ``p -> inf``.
    Used for the GWD stress cap ``min(taudmp, tausat)`` (Lindzen, McFarlane,
    E3SM-CAM), the GWD tendency limiters and the launch Froude cap; callers
    with ``eps = 0`` pass non-negative inputs (``hi = 0`` then means both are
    0 and the exact 0 is returned with finite gradients).  ``lo``/``hi`` are
    picked with one ``where`` (not ``minimum``/``maximum``, whose AD splits
    the tangent at a tie and zeroes the curvature there); the formula is
    symmetric, so either pick is the same smooth function.
    """
    first = a <= b
    return _pnorm_lo_hi(jnp.where(first, a, b), jnp.where(first, b, a), p, eps)


@jax.custom_jvp
def stable_div(x, y):
    """``x / y`` whose derivative is formed as ``(dx - (x/y) dy) / y``, never ``y**-2``."""
    return x / y


@stable_div.defjvp
def _stable_div_jvp(primals, tangents):
    # d(x/y) = (dx - (x/y) dy) / y through stable_div again, so forward-mode AD never
    # forms y^-2 (it underflows to 0 for tiny y in fp32: 0*inf = NaN).  Measured
    # in fp32 at y ~ 1e-20: first and second derivatives (fwd-fwd, fwd-rev,
    # rev-rev) finite; third-order reverse is NaN (transposition divides plainly).
    x, y = primals
    dx, dy = tangents
    out = stable_div(x, y)
    return out, stable_div(dx - out * dy, y)


def decay_mean(y):
    """(1 - exp(-y)) / y, the mean of exp(-y s) over s in [0, 1]; 1 at y = 0."""
    near_zero = jnp.abs(y) < 0.02   # Taylor series there; the quotient's derivatives lose digits
    series = 1.0
    for k in range(7, 1, -1):
        series = 1.0 - y / k * series
    y_safe = jnp.where(near_zero, 1.0, y)
    return jnp.where(near_zero, series, -jnp.expm1(-y_safe) / y_safe)


def _pnorm_ratio(lo, hi, eps):
    ok = hi > eps
    return ok, jnp.where(ok, stable_div(lo, jnp.where(ok, hi, jnp.ones_like(hi))), jnp.zeros_like(lo))


@functools.partial(jax.custom_jvp, nondiff_argnums=(2, 3))
def _pnorm_lo_hi(lo, hi, p, eps):
    _, ratio = _pnorm_ratio(lo, hi, eps)
    return lo * (1.0 + ratio ** p) ** (-1.0 / p)


@_pnorm_lo_hi.defjvp
def _pnorm_lo_hi_jvp(p, eps, primals, tangents):
    # Analytic, bounded partials: d/dlo = (1+r^p)^(-1/p-1), d/dhi =
    # r^(p+1) (1+r^p)^(-1/p-1) with r = lo/hi <= 1.  Differentiating lo/hi
    # instead overflows hi^-2 in fp32 for tiny hi (NaN gradient at lo = 0).
    lo, hi = primals
    dlo, dhi = tangents
    ok, ratio = _pnorm_ratio(lo, hi, eps)
    rp = ratio ** p
    w = (1.0 + rp) ** (-1.0 / p - 1.0)
    out = lo * (1.0 + rp) ** (-1.0 / p)
    return out, w * dlo + jnp.where(ok, ratio ** (p + 1.0) * w, 0.0) * dhi


def smooth_clamp(
    x: jax.Array, lo: float, hi: float, sharpness: float = 100.0
) -> jax.Array:
    """Smooth differentiable clamp to [lo, hi].

    Parameters
    ----------
    x : array
        Input values.
    lo, hi : float
        Lower and upper bounds.
    sharpness : float
        Controls transition steepness.

    Returns
    -------
    array : Values smoothly clamped to approximately [lo, hi].
    """
    return smooth_min(smooth_max(x, jnp.asarray(lo), sharpness), jnp.asarray(hi), sharpness)


def smooth_relu(x: jax.Array, sharpness: float = 100.0) -> jax.Array:
    """Smooth approximation to ReLU: max(x, 0).

    Uses softplus: log(1 + exp(s*x)) / s
    """
    if _hard(sharpness):
        return jnp.maximum(x, 0.0)
    return jax.nn.softplus(x * sharpness) / sharpness


def positive_part_c1(x: jax.Array, sharpness: float) -> jax.Array:
    """C1 positive part, EXACTLY 0 for ``x <= 0`` and exactly ``x`` above ``1/s``.

    ``0`` for ``x <= 0``; ``t**2 (2 - t)/s`` with ``t = s*x`` on
    ``0 < x < 1/s`` (value and slope match at both joins); ``x`` above.
    Monotone and never above ``max(x, 0)`` (the shortfall is at most
    ``4/(27 s)``, at ``x = 1/(3s)``).  Unlike :func:`smooth_relu` (softplus,
    positive everywhere, offset everywhere) it creates nothing from a
    non-positive input and is exact for ``x >= 1/s``; exactly ``max(x, 0)``
    at ``sharpness = inf``, static or traced (a traced ``inf`` selects the hard
    form; the smooth branch then runs at sharpness 1 so it holds no ``inf * 0``).
    """
    if _hard(sharpness):
        return jnp.maximum(x, 0.0)
    hard = jnp.isinf(sharpness)
    s = jnp.where(hard, 1.0, sharpness)
    t = jnp.clip(x * s, 0.0, 1.0)
    smooth = jnp.where(t >= 1.0, x, t * t * (2.0 - t) / s)
    return jnp.where(hard, jnp.maximum(x, 0.0), smooth)


def smooth_min_c1(a: jax.Array, b: jax.Array, width: float | jax.Array) -> jax.Array:
    """C1 min(a, b), EXACT outside ``|a - b| >= width/2``; ``width = 0`` is ``jnp.minimum``.

    Inside the band ``y = a - b + width/2`` in ``(0, width)`` it is
    ``a - y**2 / (2 width)``: monotone in ``a`` (slope ``1 - y/width``), never
    above ``min(a, b)`` and at most ``width/8`` below it (at ``a = b``).
    Unlike ``x - positive_part_c1(x - b)`` it does not overshoot ``b``.
    Array widths may vary by cell. Only cells inside a positive-width band
    divide by that width.
    """
    if isinstance(width, numbers.Real):
        if width == 0:
            return jnp.minimum(a, b)
        y = a - b + 0.5 * width
        inside = a - y * y / (2.0 * width)
        return jnp.where(y <= 0.0, a, jnp.where(y >= width, b + 0.0 * a, inside))

    y = a - b + 0.5 * width
    live = width > 0.0
    in_band = live & (y > 0.0) & (y < width)
    safe_width = jnp.where(in_band, width, 1.0)
    ramp = jnp.where(in_band, y, 0.0)
    inside = a - 0.5 * ramp * stable_div(ramp, safe_width)
    smooth = jnp.where(y <= 0.0, a, jnp.where(y >= width, b, inside))
    return jnp.where(live, smooth, jnp.minimum(a, b))


def validate_smoothing_width(name: str, w) -> None:
    """One legal range for a RULE 5 width that selects a static branch: 0 (the
    reference's hard switch) or in [sqrt(t), 1/sqrt(t)], t = finfo(float32).tiny
    (below it the ramp's slope overflows float32 and the gradient turns NaN).
    Booleans and non-numbers are refused (a YAML ``false`` would read as 0)."""
    lo = math.sqrt(float(jnp.finfo(jnp.float32).tiny))
    if (isinstance(w, bool) or not isinstance(w, (int, float))
            or not (w == 0 or lo <= w <= 1.0 / lo)):
        raise ValueError(
            f"{name} must be 0 (the reference's hard switch) or in "
            f"[{lo:.3e}, {1.0 / lo:.3e}]; got {w!r}.")


_TANH_SATURATION = 20.0     # tanh(20) rounds to 1 in float32 and float64


def _tanh_saturated(y: jax.Array) -> jax.Array:
    """``tanh(y)`` with ``sign(y)`` for ``|y| > 20`` (equal to rounding) behind a double
    where, so an overflowed tangent of ``y`` never meets ``sech**2 = 0`` (inf * 0 = NaN in
    forward mode, vote V37)."""
    sat = jnp.abs(y) > _TANH_SATURATION
    return jnp.where(sat, jnp.sign(y), jnp.tanh(jnp.where(sat, 0.0, y)))


def _sech2_saturated(y: jax.Array) -> jax.Array:
    """``sech(y)**2`` as ``1/cosh(y)**2`` on the masked ``y``, 0 where ``|y| > 20``
    (consistent with :func:`_tanh_saturated`)."""
    sat = jnp.abs(y) > _TANH_SATURATION
    c = jnp.cosh(jnp.where(sat, 0.0, y))
    return jnp.where(sat, 0.0, 1.0 / (c * c))


# The tangents below never form dx / width: in float32 that overflows at small widths and
# met a zero factor (x = 0, or sech**2 rounded to 0) as inf * 0 = NaN (vote V40).
@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _abs_tanh_smooth(x, width):
    return x * _tanh_saturated(x / width)


@_abs_tanh_smooth.defjvp
def _abs_tanh_smooth_jvp(width, primals, tangents):
    (x,), (dx,) = primals, tangents
    y = x / width
    t = _tanh_saturated(y)
    ym = jnp.where(jnp.abs(y) > _TANH_SATURATION, 0.0, y)    # y = +-inf must not meet sech**2 = 0
    return x * t, (t + ym * _sech2_saturated(y)) * dx


@functools.partial(jax.custom_jvp, nondiff_argnums=(1,))
def _sign_tanh_smooth(x, width):
    return _tanh_saturated(x / width)


@_sign_tanh_smooth.defjvp
def _sign_tanh_smooth_jvp(width, primals, tangents):
    (x,), (dx,) = primals, tangents
    y = x / width
    return _tanh_saturated(y), (_sech2_saturated(y) / width) * dx    # slope first: also in the VJP


def abs_tanh(x: jax.Array, width: float) -> jax.Array:
    """``|x|`` as ``x*tanh(x/width)`` (RULE 5): C-infinity, 0 at 0, never above
    ``|x|``, within ``0.28*width`` of it.  ``width = 0`` is ``jnp.abs``."""
    return jnp.abs(x) if width == 0 else _abs_tanh_smooth(x, width)


def sign_tanh(x: jax.Array, width: float) -> jax.Array:
    """``sign(x)`` as ``tanh(x/width)`` (RULE 5).  ``width = 0`` is ``jnp.sign``."""
    return jnp.sign(x) if width == 0 else _sign_tanh_smooth(x, width)


def zero_at_or_below(x: jax.Array, floor: float, width: float) -> jax.Array:
    """``x`` zeroed where ``x <= floor`` (RULE 5): ``x*smoothstep_quintic((x -
    floor)/width)``, exactly 0 at and below ``floor`` and exactly ``x`` from
    ``floor + width``, C2.  ``width = 0`` is the hard ``where(x <= floor, 0, x)``."""
    if width == 0:
        return jnp.where(x <= floor, 0.0, x)
    return x * smoothstep_quintic((x - floor) / width)


def ramp_above_ln(x: jax.Array, floor: float, log_width: float) -> jax.Array:
    """Weight of the test ``x > floor`` for a positive ``floor`` (RULE 5), as a
    C2 ramp in ``ln x``: exactly 0 at and below ``floor``, exactly 1 from
    ``floor * exp(log_width)``.  ``log_width = 0`` is the hard ``x > floor``."""
    if log_width == 0:
        return (jnp.asarray(x) > floor).astype(jnp.result_type(x, float))
    lx = jnp.log(jnp.maximum(x, floor))
    return smoothstep_quintic((lx - math.log(floor)) / log_width)


def floor_ln(x: jax.Array, floor: float, log_width: float) -> jax.Array:
    """``max(floor, x)`` for a positive ``floor`` (RULE 5): C1 smooth max in
    ``ln`` space, exact outside ``|ln(x/floor)| >= log_width/2``.
    ``log_width = 0`` is ``jnp.maximum``; C1 needs ``log_width <= 2 ln 2``
    (the clamp at ``floor/2`` must sit outside the smoothing band)."""
    if log_width == 0:
        return jnp.maximum(floor, x)
    if log_width > 2.0 * math.log(2.0):
        raise ValueError(f"floor_ln needs log_width <= 2 ln 2, got {log_width}")
    return jnp.exp(smooth_max_c1(math.log(floor),
                                 jnp.log(jnp.maximum(x, 0.5 * floor)), log_width))


def cap_ln(x: jax.Array, cap: float, log_width: float) -> jax.Array:
    """``min(x, cap)`` for a positive ``cap`` and ``x >= 0`` (RULE 5): C1 smooth
    min in ``ln`` space, exact outside ``|ln(x/cap)| >= log_width/2``.
    ``log_width = 0`` is ``jnp.minimum``; C1 needs ``log_width <= 2 ln 2``
    (the switch at ``cap/2`` must sit outside the smoothing band)."""
    if log_width == 0:
        return jnp.minimum(x, cap)
    if log_width > 2.0 * math.log(2.0):
        raise ValueError(f"cap_ln needs log_width <= 2 ln 2, got {log_width}")
    lo = 0.5 * cap
    soft = jnp.exp(smooth_min_c1(jnp.log(jnp.maximum(x, lo)), math.log(cap), log_width))
    return jnp.where(x > lo, soft, x)


def smooth_max_c1(a: jax.Array, b: jax.Array, width: float) -> jax.Array:
    """C1 max(a, b): ``-smooth_min_c1(-a, -b, width)``; ``width = 0`` is ``jnp.maximum``."""
    if width == 0:
        return jnp.maximum(a, b)
    return -smooth_min_c1(-a, -b, width)


def max_c1(a: jax.Array, b: jax.Array, sharpness: float) -> jax.Array:
    """C1 ``max(a, b)`` that is EXACTLY ``a`` for ``a - b >= 1/s`` and ``b`` for ``a <= b``.

    ``b + positive_part_c1(a - b, s)`` inside the band ``0 < a - b < 1/s``;
    outside it the hard operand is returned unchanged (bitwise), so a floor
    or cap that is inactive by more than ``1/s`` costs nothing.  Never above
    ``max(a, b)``.  Exactly ``jnp.maximum`` at ``sharpness = inf``.
    """
    if _hard(sharpness):
        return jnp.maximum(a, b)
    d = a - b
    return jnp.where(d * sharpness >= 1.0, a, b + positive_part_c1(d, sharpness))


def min_c1(a: jax.Array, b: jax.Array, sharpness: float) -> jax.Array:
    """C1 ``min(a, b)``, exact outside the band ``0 < b - a < 1/s``: ``-max_c1(-a, -b, s)``."""
    if _hard(sharpness):
        return jnp.minimum(a, b)
    return -max_c1(-a, -b, sharpness)


@jax.custom_jvp
def straight_through(hard: jax.Array, soft: jax.Array) -> jax.Array:
    """Forward value ``hard`` EXACTLY, derivative of ``soft`` (straight-through estimator).

    A ``custom_jvp``: the primal is ``hard`` itself, so ``soft`` is dead code in
    the forward pass and the compiled forward is the hard one bit for bit,
    under jit too.  (The arithmetic form ``hard - (sg(soft) - soft)`` is exact
    eagerly, but under jit on CPU it was measured to differ from ``hard`` at the
    smallest subnormal snow depth and in the sign of zero downstream, and it
    propagates a NaN ``soft`` into the forward value.)  The tangent is that of
    ``soft``; ``hard`` carries none.
    """
    return hard


@straight_through.defjvp
def _straight_through_jvp(primals, tangents):
    return primals[0], tangents[1]


def sqrt_c1(x: jax.Array, width: float) -> jax.Array:
    """C1 ``sqrt(max(x, 0))``: exactly 0 for ``x <= 0``, exactly ``sqrt(x)`` for
    ``x >= width``, and the monotone cubic Hermite bridge
    ``sqrt(width) * (2.5 t**2 - 1.5 t**3)``, ``t = x/width``, between (value and
    slope match at both joins).  ``width = 0`` is the hard ``sqrt(max(x, 0))``
    with a zero gradient at ``x <= 0``.  The square root is evaluated only on
    ``x >= width`` (masked argument), so its gradient stays finite."""
    if width == 0:
        ok = x > 0.0
        return jnp.where(ok, jnp.sqrt(jnp.where(ok, x, 1.0)), 0.0)
    t = jnp.clip(x / width, 0.0, 1.0)
    bridge = math.sqrt(width) * t * t * (2.5 - 1.5 * t)
    above = x >= width
    return jnp.where(above, jnp.sqrt(jnp.where(above, x, width)), bridge)


def _unit_ramp(x: jax.Array, wabs: jax.Array) -> jax.Array:
    """``clip(x / wabs, 0, 1)`` for ``x > 0`` and 0 for ``x <= 0`` (also when
    ``wabs = 0``), with the division taken only inside ``0 < x < wabs`` (double
    where) and through :func:`stable_div`, so no ``1/wabs**2`` reaches the gradient."""
    inside = (x > 0) & (x < wabs)
    t = stable_div(x, jnp.where(inside, wabs, 1.0))      # derivative (dx - t dw)/w: no w**-2 in float32
    return jnp.where(inside, t, jnp.where((x > 0) & (x >= wabs), 1.0, 0.0))


def step_rel(x: jax.Array, scale: jax.Array, width: float) -> jax.Array:
    """C1 step ``x > 0`` (RULE 5), one-sided: exactly 0 for ``x <= 0`` (ties go
    to the hard form's side), a ramp over ``0 < x < width*scale``, exactly 1
    above.  ``scale >= 0`` is the magnitude ``x`` is measured against (traced is
    fine); ``width`` is dimensionless and static, ``width = 0`` is the hard
    ``x > 0``."""
    if width == 0:
        return (x > 0).astype(jnp.result_type(x, float))
    return smoothstep_cubic(_unit_ramp(x, width * scale))


def positive_part_rel(x: jax.Array, scale: jax.Array, width: float) -> jax.Array:
    """C1 ``max(x, 0)`` (RULE 5): exactly 0 for ``x <= 0``, exactly ``x`` from
    ``width*scale`` on, ``x t (2 - t)`` with ``t = x/(width*scale)`` between
    (:func:`positive_part_c1` with its band set relative to ``scale``); never
    above ``max(x, 0)``.  ``width = 0`` is ``jnp.maximum(x, 0)``."""
    if width == 0:
        return jnp.maximum(x, 0.0)
    t = _unit_ramp(x, width * scale)
    return jnp.where(t >= 1.0, x, x * t * (2.0 - t))


def sqrt_positive_part_rel(x: jax.Array, scale: jax.Array, width: float) -> jax.Array:
    """C1 ``sqrt(max(x, 0))`` (RULE 5) with the band relative to ``scale``:
    :func:`sqrt_c1` with its width ``width*scale`` traced.  Exactly 0 for
    ``x <= 0``, exactly ``sqrt(x)`` from ``w = width*scale`` on,
    ``sqrt(w) t**2 (2.5 - 1.5 t)``, ``t = x/w``, between (value and slope match at
    both joins).  Square roots are taken on masked arguments only, so the gradient
    is finite everywhere, including ``x = scale = 0``.  ``width = 0`` is the hard
    form with a zero gradient at ``x <= 0``.  A NaN ``x`` (or, at a non-zero width, a NaN
    ``scale``) returns NaN (vote V28).  float32: the forward-mode tangent forms ``dx / w``
    and is NaN once that overflows (``w < ~3e-39 |dx|``); reverse mode stays finite (V34)."""
    if width == 0:
        return jnp.where(jnp.isnan(x), x, sqrt_c1(x, 0.0))
    wabs = width * scale
    t = _unit_ramp(x, wabs)
    above = t >= 1.0
    mid = (wabs > 0.0) & (t > 0.0) & ~above
    bridge = jnp.sqrt(jnp.where(mid, wabs, 1.0)) * t * t * (2.5 - 1.5 * t)
    out = jnp.where(above, jnp.sqrt(jnp.where(above & (x > 0.0), x, 1.0)), jnp.where(mid, bridge, 0.0))
    bad = jnp.isnan(x) | jnp.isnan(scale)
    return jnp.where(bad, x + scale, out)      # NaN x or scale surfaces as NaN (vote V28)


def sqrt_rel(x: jax.Array, scale: jax.Array, width: float) -> jax.Array:
    """C1 ``sqrt(max(x, 0))`` (RULE 5), :func:`sqrt_c1` with its band set relative to
    ``scale``: exactly 0 for ``x <= 0``, exactly ``sqrt(x)`` from ``b = width*scale``
    on, ``sqrt(b) t**2 (2.5 - 1.5 t)`` with ``t = x/b`` between (value and slope match
    at both joins).  Square roots only of masked positive arguments, so the gradient is
    finite.  ``width = 0`` is ``jnp.sqrt(jnp.maximum(x, 0))``."""
    if width == 0:
        return jnp.sqrt(jnp.maximum(x, 0.0))
    b = width * scale
    t = _unit_ramp(x, b)
    above = t >= 1.0
    root = jnp.sqrt(jnp.where(above, x, 1.0))
    bridge = jnp.sqrt(jnp.where(b > 0.0, b, 1.0)) * t * t * (2.5 - 1.5 * t)
    return jnp.where(above, root, bridge)


def max_rel(a: jax.Array, b: jax.Array, width: float) -> jax.Array:
    """C1 ``max(a, b)`` (RULE 5) with the band ``|a - b| < width*(|a| + |b|)/2``
    relative to the operands (dimensionless static ``width``): exact outside it,
    ``b + u**2 / (2 w)`` inside (``u = a - b + w/2``, ``w = width*(|a| + |b|)``;
    value and slope match at both joins).  No division outside the band, so the
    gradient is finite at zero operands.  ``width = 0`` is ``jnp.maximum``.  Above
    ``width = 2`` the minimum of two positive operands could be negative, so it raises."""
    if not 0 <= width <= 2:
        raise ValueError(f"max_rel / min_rel: width must be in [0, 2], got {width!r}")
    if width == 0:
        return jnp.maximum(a, b)
    a, b = jnp.broadcast_arrays(jnp.asarray(a), jnp.asarray(b))
    d = a - b
    wabs = width * (jnp.abs(a) + jnp.abs(b))
    u = d + 0.5 * wabs
    t = _unit_ramp(u, wabs)
    return jnp.where(t >= 1.0, a, b + 0.5 * u * t)          # exact a above, exact b below the band


def min_rel(a: jax.Array, b: jax.Array, width: float) -> jax.Array:
    """C1 ``min(a, b)``, relative band as :func:`max_rel`; ``width = 0`` is ``jnp.minimum``."""
    if width == 0:
        return jnp.minimum(a, b)
    return -max_rel(-a, -b, width)


def smooth_abs(x: jax.Array, epsilon: float = 1e-7) -> jax.Array:
    """Smooth approximation to |x|.

    Uses sqrt(x^2 + epsilon) which is differentiable everywhere.
    """
    return jnp.sqrt(x * x + epsilon)


def rest_exact_abs(u, width):
    """|u|, or ``hypot(u, width) - width`` (exactly 0 at rest) for ``width > 0``."""
    return u ** 2 / (jnp.hypot(u, width) + width) if width > 0 else jnp.abs(u)


def smooth_round(x: jax.Array, width: float) -> jax.Array:
    """Nearest-integer rounding as a C2 staircase (RULE 5): equal to ``n``
    except where ``frac(x)`` is within ``width/2`` of 1/2, where it rises to
    ``n + 1`` by ``smoothstep_quintic``.  ``width`` in (0, 1].  ``width = 0`` is
    Fortran ``NINT`` (half away from zero), exactly; as ``width -> 0`` the
    staircase tends to ``floor(x + 1/2)``, which differs from ``NINT`` only at
    exact negative half-integers."""
    if width == 0:
        return jnp.sign(x) * jnp.floor(jnp.abs(x) + 0.5)
    n = jnp.floor(x)
    return n + smoothstep_quintic((x - n - 0.5) / width + 0.5)


def smooth_trunc(x: jax.Array, width: float) -> jax.Array:
    """Truncation toward zero as a C2 staircase (RULE 5): ``sign(x)*m`` with
    ``m = floor(|x|)`` except over the last ``width`` of each unit, where it
    rises to ``m + 1`` by ``smoothstep_quintic`` (so exactly 0, with zero
    derivatives, for ``|x| < 1 - width``).  ``width`` in (0, 1].  ``width = 0`` is ``jnp.trunc``, exactly."""
    if width == 0:
        return jnp.trunc(x)
    a = jnp.abs(x)
    m = jnp.floor(a)
    return jnp.sign(x) * (m + smoothstep_quintic((a - m - 1.0) / width + 1.0))


def blend_integer_index(r: jax.Array, take):
    """``take(n)`` at an integer-valued ``r``; between integers the linear
    blend ``(1-t)*take(floor(r)) + t*take(floor(r)+1)``, ``t = r - floor(r)``,
    so a smooth staircase ``r`` (:func:`smooth_round`) gives a smooth lookup.
    ``take`` receives an int32 index array of ``r``'s shape and returns an
    array whose leading dims are ``r``'s."""
    lo = jnp.floor(r)
    t = r - lo
    lo = lo.astype(jnp.int32)
    a, b = take(lo), take(lo + 1)
    t = t.reshape(t.shape + (1,) * (a.ndim - t.ndim))
    return (1.0 - t) * a + t * b
