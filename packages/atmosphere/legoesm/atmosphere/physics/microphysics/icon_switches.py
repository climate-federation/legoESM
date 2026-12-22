"""RULE 5 switch primitives shared by the ICON microphysics ports.

Moved unchanged from ``icon_graupel.py`` (NWP graupel, votes D11-D22 and R2 in
``.physics-validator/icon_oracle/graupel_1mom/port/RULES.md``) so the AES muphys
port reuses them instead of a second copy:

* :func:`fmax` / :func:`fmin` -- gfortran 8 MAX/MIN (operand order, NaN rule);
* hard gates are ``bool`` arrays, smooth gates float weights in [0, 1];
  :func:`if_` (IF), :func:`and_`, :func:`or_`, :func:`not_` combine both kinds;
* :class:`Switches` maps each traced-state switch to one of the five width
  fields (:data:`SWITCH_WIDTH_FIELDS`); width 0 returns the literal hard form.
"""
from __future__ import annotations

import jax.numpy as jnp
from legoesm.core.profile_metrics import safe_sqrt
from legoesm.core.smooth import (
    max_rel,
    min_rel,
    positive_part_rel,
    sqrt_rel,
    step_rel,
    validate_smoothing_width,
)

SWITCH_WIDTH_FIELDS = ("presence_width", "temperature_width_K", "limiter_rel_width",
                       "positive_part_rel_width", "comparison_rel_width")


def switch_widths(config, owner: str) -> dict[str, float]:
    """The five RULE 5 widths of ``config`` (a static kernel argument), validated."""
    out = {k: getattr(config, k) for k in SWITCH_WIDTH_FIELDS}
    for k, v in out.items():
        validate_smoothing_width(f"{owner}.{k}", v)
    return out


def fmax(a, *rest):
    """gfortran 8 MAX(a, b, ...): m = a; for each b: IF (b > m .OR. isnan(m)) m = b."""
    m = a
    for b in rest:
        m = jnp.where((b > m) | jnp.isnan(m), b, m)
    return m


def fmin(a, *rest):
    """gfortran 8 MIN(a, b, ...): m = a; for each b: IF (b < m .OR. isnan(m)) m = b."""
    m = a
    for b in rest:
        m = jnp.where((b < m) | jnp.isnan(m), b, m)
    return m


def fmax_gf10(a, b):
    """gfortran 10.2 -O0 MAX(a, b) = (a > b) ? a : b (compiled probe, aes_tmx
    banked/probe_minmax.npz): differs from :func:`fmax` only for a NaN second operand
    and signed-zero ties (vote V24)."""
    return jnp.where(a > b, a, b)


def fmin_gf10(a, b):
    """gfortran 10.2 -O0 MIN(a, b) = (a < b) ? a : b (see :func:`fmax_gf10`)."""
    return jnp.where(a < b, a, b)


def is_bool(c):
    return jnp.asarray(c).dtype == jnp.bool_


def as_weight(c, dt=None):
    """A hard (bool) gate as a weight of dtype ``dt`` (default: JAX's float)."""
    return jnp.asarray(c, dtype=dt or jnp.result_type(float)) if is_bool(c) else c


def weight_dtype(cs):
    """Float dtype of the weights among ``cs`` that bool gates are combined with
    (float32 state under x64 must not become float64; review round 3, C1, vote V20)."""
    fl = [c for c in cs if not is_bool(c)]
    return jnp.result_type(*fl) if fl else None


def if_(c, a, b):
    """IF: ``where`` on a hard (bool) condition; on a smooth weight the blend
    ``b + c (a - b)``, exactly ``a`` at ``c >= 1`` and ``b`` at ``c <= 0``."""
    if c is True:
        return a
    if is_bool(c):
        return jnp.where(c, a, b)
    return jnp.where(c >= 1.0, a, jnp.where(c <= 0.0, b, b + c * (a - b)))


def and_(*cs):
    if all(is_bool(c) for c in cs):
        out = cs[0]
        for c in cs[1:]:
            out = out & c
        return out
    dt = weight_dtype(cs)
    out = as_weight(cs[0], dt)
    for c in cs[1:]:
        out = out * as_weight(c, dt)
    return out


def or_(a, b):
    if is_bool(a) and is_bool(b):
        return a | b
    dt = weight_dtype((a, b))
    return 1.0 - (1.0 - as_weight(a, dt)) * (1.0 - as_weight(b, dt))


def not_(c):
    return ~c if is_bool(c) else 1.0 - c


def nonzero(c):
    """Where a condition or weight is not exactly 0."""
    return c if is_bool(c) else c > 0.0


class Switches:
    """Per-field widths (static): width 0 returns the literal hard expression."""

    def __init__(self, widths):
        self.w = dict(widths)
        self.diff = any(v != 0 for v in self.w.values())

    def gt(self, field, hard, x, scale):
        """Weight of ``hard`` = the test ``x > 0``: one-sided C1 step, exactly 0
        for ``x <= 0`` and 1 above ``width*scale``."""
        w = self.w[field]
        return hard if w == 0 else step_rel(x, scale, w)

    def le(self, field, hard, x, scale):
        """Weight of ``hard`` = the test ``x <= 0`` (exactly 1 there)."""
        w = self.w[field]
        return hard if w == 0 else 1.0 - step_rel(x, scale, w)

    def pres(self, hard, q, floor):
        """Presence ``q > floor``: C1 ramp over ``floor < q < floor + presence_width`` (an
        absolute band in q's units, user decision 2026-12-15, vote V28)."""
        return self.gt("presence_width", hard, q - floor, 1.0)

    def tgt(self, hard, x):
        """Temperature test ``x > 0`` (x in K)."""
        return self.gt("temperature_width_K", hard, x, 1.0)

    def tle(self, hard, x):
        return self.le("temperature_width_K", hard, x, 1.0)

    def cgt(self, hard, a, b):
        """Comparison ``a > b`` (scale |a| + |b|)."""
        return self.gt("comparison_rel_width", hard, a - b, jnp.abs(a) + jnp.abs(b))

    def min(self, a, b):
        w = self.w["limiter_rel_width"]
        return fmin(a, b) if w == 0 else min_rel(a, b, w)

    def max(self, a, b):
        w = self.w["limiter_rel_width"]
        return fmax(a, b) if w == 0 else max_rel(a, b, w)

    def pos(self, hard, x, scale):
        """``max(x, 0)`` whose hard form is ``hard`` (operand order kept)."""
        w = self.w["positive_part_rel_width"]
        return hard if w == 0 else positive_part_rel(x, scale, w)

    def sqrt_pos(self, hard, x, scale):
        """``sqrt(max(x, 0))`` whose hard form is ``hard``: one C1 function under the
        positive-part width (a smooth positive part under a sqrt keeps a kink)."""
        w = self.w["positive_part_rel_width"]
        return hard if w == 0 else sqrt_rel(x, scale, w)

    def sqrt(self, x):
        """SQRT of an argument that can be exactly 0: zero derivative there in
        differentiable mode (any width > 0); all-hard mode the literal ``jnp.sqrt``."""
        return safe_sqrt(x) if self.diff else jnp.sqrt(x)

    def safe(self, x, ok):
        """Differentiable mode only (any width > 0): ``x`` where ``ok``, else 1
        (the result there is multiplied by an exactly-0 weight; keeps log/
        division gradients finite).  All-hard mode: ``x`` unchanged."""
        return jnp.where(nonzero(ok), x, 1.0) if self.diff else x


def tetens_vapor_pressure(exp, c1es, c3, c4, tmelt, t):
    """ICON Tetens saturation pressure, in Fortran operation order."""
    return c1es * exp(c3 * (t - tmelt) / (t - c4))


def qsat_rho(exp, c1es, c3, c4, tmelt, rv, t, rho):
    """ICON's saturation specific humidity at density ``rho`` (NWP gscp_graupel
    inline, AES mo_aes_thermo qsat_rho / qsat_ice_rho):
    ``c1es*EXP(c3*(T-tmelt)/(T-c4)) / (rho*rv*T)`` in Fortran operation order;
    ``exp`` is the caller's hook (the oracle tests swap in glibc's).  Shared by
    both ICON graupel ports (vote V10, 2026-12-15)."""
    return tetens_vapor_pressure(exp, c1es, c3, c4, tmelt, t) / (rho * rv * t)


def min_tie_first(sw, a, b):
    """Sedimentation limiter ``MIN(zpk, zza)``.  With limiter smoothing the
    relative band is empty at ``a == b == 0`` (a species absent with no
    inflow) and the smooth MIN returned ``b`` with its derivative, so
    ``zza - MIN`` had derivative 0; there the first operand is kept, gfortran's
    tie rule (forward identical; vote V19)."""
    m = sw.min(a, b)
    if sw.w["limiter_rel_width"] == 0:
        return m
    return jnp.where(jnp.abs(a) + jnp.abs(b) == 0.0, a, m)


def clip_q(sw, hard, x, scale):
    """``MAX(0, x)`` of an updated mixing ratio.  Differentiable mode: where the
    band is empty (``scale == 0``, so ``x == 0`` exactly) ``x`` itself, value 0
    with derivative 1 (vote V14); elsewhere :meth:`Switches.pos`.  Active with
    positive-part smoothing (vote V18)."""
    p = sw.pos(hard, x, scale)
    return jnp.where(scale == 0.0, x, p) if sw.w["positive_part_rel_width"] > 0 else p
