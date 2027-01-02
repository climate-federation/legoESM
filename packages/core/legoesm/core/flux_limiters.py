"""Slope / flux limiters for TVD advection schemes.

This module is the single source of truth for the differentiable flux
limiters used across the atmosphere and ocean components. Until iter-179
the Van Leer limiter was duplicated at:

* ``src/legoesm/ocean/vertical.py:_van_leer_limiter_vert``
* ``src/legoesm/ocean/dynamics/ocean_pe_latlon_cgrid.py:_van_leer_limiter``

iter-179 added a third atmospheric caller for the plane CRM's TVD
horizontal advection; that would have been a third copy. Promote here.

All limiters are pure JAX functions of a single ratio scalar (or
elementwise-broadcastable array). All are symmetric on ``r=0`` (reduce
to first-order upwind at extrema) and bounded by 2 (TVD).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.smooth import (
    min_rel,
    positive_part_rel,
    smoothstep_cubic,
    stable_div,
    step_rel,
    unit_ramp,
)


def ratio_grad_floor(dtype) -> float:
    """Denominator floor below which a guarded ratio's GRADIENT is cut.

    ``cbrt(finfo(dtype).tiny)``: for any denominator above this, the
    ``1/den**2`` factor in the division derivative stays finite in
    ``dtype`` with O(1e13) headroom for the numerator (float32: floor
    2.3e-13, 1/den**2 <= 1.9e25 vs max 3.4e38; float64: floor 2.8e-103).

    Host-side numpy on purpose: callers evaluate this inside traced
    functions and need a static Python float (omnistaging would turn a
    ``jnp`` expression into a tracer).
    """
    return float(np.cbrt(np.finfo(np.dtype(dtype)).tiny))


def grad_safe_ratio(num: jnp.ndarray, den: jnp.ndarray,
                    ok: jnp.ndarray) -> jnp.ndarray:
    """``num / den`` with the derivative cut to zero where ``ok`` is False.

    PRIMAL-BIT-IDENTICAL to ``num / den`` (each ``where`` selects the same
    value either way); only the tangent/cotangent paths through BOTH
    operands are blocked at gated cells, and the blocking is a ``select``
    (never a multiply), so an inf/NaN produced by the division's
    derivative at a gated cell cannot leak.

    Why this exists: limiter slope ratios and thickness divisions guard
    their denominators with absolute floors (``where(|delta| > eps,
    delta, eps)``, ``maximum(h, eps)``, eps ~ 1e-30..1e-20). That keeps
    the PRIMAL finite, but the derivative of the division forms
    ``1/den**2`` — in float32 compute (the finite-volume default)
    ``den**2`` underflows to zero once ``den`` < ~1.1e-19 and the
    backward/forward pass produces ``inf * 0 = NaN``. Trigger in
    practice: near-uniform tracer fields (uniform initial salinity,
    mixed layers) and zero-thickness land/sub-seafloor cells — i.e.
    ordinary ocean states. See the 2026-06-11 ocean differentiability
    audit (FCT/Zalesak all-NaN reverse gradients; tvd/superbee/dst3 NaN
    forward-mode tangents) and
    ``tests/ocean/unit/test_advection_grad_underflow.py``.

    Cutting the gradient at gated cells is EXACT, not an approximation:
    with ``ok = den_raw > ratio_grad_floor(dtype)`` the gated cells sit
    in the floored/saturated regime of the guard, where the clamped
    primal's true one-sided derivative w.r.t. the raw inputs is zero.

    Implementation note: the DIFFERENTIATED division must never see a
    sub-floor denominator at all — not even with zero tangents. The
    div JVP/VJP is mathematically ``(t_num - r*t_den)/den`` (finite, and
    exactly what eager mode computes), but XLA fusion may legally
    re-associate it into forms containing ``den**2``, which underflows
    and turns the zero-tangent cells into ``0/0 = NaN`` under jit (f32;
    observed on the 4-step tvd rollout). Hence: gated cells divide by 1
    in the differentiated branch, and the exact primal ``num/den`` is
    restored through a stop_gradient ``where`` branch (a select, so the
    swap is primal-bit-identical and NaN cannot leak between branches).
    """
    sg = jax.lax.stop_gradient
    one = jnp.ones((), dtype=jnp.result_type(den))
    diff_branch = jnp.where(ok, num, sg(num)) / jnp.where(ok, den, one)
    return jnp.where(ok, diff_branch, sg(num / den))


def van_leer_limiter(r: jnp.ndarray) -> jnp.ndarray:
    """Van Leer flux limiter ``phi(r) = (r + |r|) / (1 + |r|)``.

    Properties:
    * ``r <= 0`` (extremum) → ``phi = 0`` (first-order upwind).
    * ``r = 1`` (smooth) → ``phi = 1`` (Lax-Wendroff / 2nd-order).
    * ``r → ∞`` (sharp) → ``phi → 2`` (TVD bound).
    * Differentiable everywhere (analytic, no kinks for r != 0).
    """
    return (r + jnp.abs(r)) / (1.0 + jnp.abs(r))


def sweby_limiter(r: jnp.ndarray) -> jnp.ndarray:
    """Sweby (superbee) flux limiter ``psi(r) = max(0, min(1, 2r), min(2, r))``.

    Traces the upper boundary of the Sweby TVD region: maximum
    anti-diffusion subject to monotonicity. Standard choice in Veros
    (``enable_superbee_advection=True``) and MOM6 (``superbee``). More
    aggressive than Van Leer. Differentiable a.e. (kinks at the
    min/max switch points flow cleanly through ``jax.grad``).
    """
    return jnp.maximum(
        0.0,
        jnp.maximum(jnp.minimum(1.0, 2.0 * r), jnp.minimum(2.0, r)),
    )


def van_leer_face_values(f_im1, f_i, f_ip1, f_ip2, eps: float = 1e-30):
    """Van-Leer slope-limited reconstruction of the ``i+1/2`` face value from
    the 4-cell stencil ``[f_im1, f_i, f_ip1, f_ip2]``.

    Returns ``(phi_pos, phi_neg)`` — the upwind face values for POSITIVE face
    velocity (extrapolated from the left cell ``i``) and NEGATIVE face velocity
    (from the right cell ``i+1``). The caller selects by ``sign(u_face)`` and
    forms the flux ``u_face · phi``.

    Single source of truth for the plane CRM van-Leer reconstruction — serial +
    halo horizontal (x/y) AND the D5 vertical all route through here, so the
    smoothness-ratio sign lives in ONE place. Both ratios are
    ``(upwind slope)/(local slope)``: POSITIVE on smooth monotone data ⇒
    ``phi→1`` (2nd-order); they flip sign at an extremum ⇒ ``phi=0`` (1st-order
    upwind — the TVD fallback).

    HD-1 (codex iter-44/45): the ``r_neg`` numerator is ``f_ip1 - f_ip2`` (NOT
    ``f_ip2 - f_ip1``). The flipped sign silently forced ``phi_neg → 0``
    (1st-order, over-diffusive) for u<0; the flux divergence masks it under
    UNIFORM velocity, so the iter-179 uniform-velocity linear-field tests never
    caught it. Verified: this sign is 2nd-order on a smooth field with u<0 (≈6×
    smaller error than the flipped sign) and still TVD.

    Differentiable: the ``where``-guarded denominators + the van-Leer kink at
    ``r=0`` flow cleanly through ``jax.grad`` — with the ratio derivative
    gated via :func:`grad_safe_ratio` (in float32 the ungated division
    derivative NaNs on near-uniform fields; see that docstring).
    """
    t_grad = ratio_grad_floor(jnp.result_type(f_i))
    delta_pos = f_ip1 - f_i
    r_pos = grad_safe_ratio(
        f_i - f_im1,
        jnp.where(jnp.abs(delta_pos) > eps, delta_pos, eps),
        jnp.abs(delta_pos) > t_grad,
    )
    phi_pos = f_i + 0.5 * van_leer_limiter(r_pos) * delta_pos
    delta_neg = f_i - f_ip1
    r_neg = grad_safe_ratio(
        f_ip1 - f_ip2,
        jnp.where(jnp.abs(delta_neg) > eps, delta_neg, eps),
        jnp.abs(delta_neg) > t_grad,
    )
    phi_neg = f_ip1 + 0.5 * van_leer_limiter(r_neg) * delta_neg
    return phi_pos, phi_neg


# --- Zalesak flux-corrected transport: the grid-free pieces -------------------

# Largest fct_smoothing_width keeping every limiter factor >= 0: the relative
# min of (1, R) stays >= 0 for every R >= 0 iff width <= sqrt(5) - 1 (GLM
# derivation; codex reproduced reversed antidiffusive fluxes at width 8).
FCT_MAX_SMOOTHING_WIDTH = 5.0 ** 0.5 - 1.0


def fct_in_out_sums(out, width):
    """FCT antidiffusive in/out sums over a cell's edges (axis 0; ``out > 0``
    leaves the cell) as a C1 positive part from ABOVE: ``(x + W)^2 / 4W`` on
    ``|x| < W``, exact ``max(x, 0)`` outside, ``W = width`` times the L2 norm of
    the cell's ``out`` (smooth away from all-zero, where an L1 sum ``|out|``
    kinks as one flux reverses).  ``width = 0`` is the hard sum.  Computed on
    the cell's fluxes over a power of two near their largest: exact, and no
    square underflows at trace amounts (fp32: below 1e-19 / width)."""
    top = jax.lax.stop_gradient(jnp.max(jnp.abs(out), axis=0))
    some = top > 0.0
    unit = jnp.where(some, jnp.ldexp(jnp.ones_like(top), jnp.frexp(top)[1] - 1), 1.0)
    out = out / unit
    band = width * jnp.sqrt(jnp.where(some, jnp.sum(out * out, axis=0), 1.0))

    def part_up(x):
        inside = some & (jnp.abs(x) < band)
        wb = jnp.where(inside, band, 1.0)
        return jnp.where(inside, (x + wb) ** 2 / (4.0 * wb), jnp.maximum(x, 0.0))

    return unit * jnp.sum(part_up(-out), axis=0), unit * jnp.sum(part_up(out), axis=0)


def fct_cell_factors(room_in, p_in, room_out, p_out, width, mpas_eps=None):
    """Zalesak cell factors ``(R+, R-)``: ``R+ = min(1, room_in / p_in)``,
    ``R- = min(1, room_out / p_out)`` (1 where no antidiffusive inflow /
    outflow).  With ``mpas_eps`` the factor is MPAS
    ``atm_advance_scalars_mono``'s ``min(1, max(0, room / (p + eps)))``
    instead (no switch on ``p``; the max as a C1 positive part).  Smooth
    forms (RULE 5, ``width``) as documented on the MPAS consumer
    ``tracer_transport_mpas.tracer_horizontal_flux_fct``; ``width = 0`` is
    the hard limiter."""
    def ratio(room, p):
        if mpas_eps is not None:
            # stable_div: no (p + eps)**-2 in the derivative (fp32 NaN at p = 0)
            r = positive_part_rel(stable_div(room, p + mpas_eps), 1.0, width)
            return min_rel(1.0, r, width)
        # grad_safe_ratio: same value, no room * p**-2 in the derivative
        # (fp32 NaN where a nearly uniform tracer has p ~ 1e-20)
        r = grad_safe_ratio(room, jnp.where(p > 0, p, 1.0),
                            p > ratio_grad_floor(jnp.result_type(p)))
        return jnp.where(p > 0, min_rel(1.0, r, width), 1.0)

    return ratio(room_in, p_in), ratio(room_out, p_out)


def fct_pair_factor(anti, a, q1, q2, r_plus_1, r_minus_1, r_plus_2, r_minus_2, width):
    """Limiting factor of an antidiffusive flux ``anti`` between a cell pair
    (positive 1 -> 2): ``min(R-_1, R+_2)`` for ``anti > 0`` and ``min(R+_1,
    R-_2)`` for ``anti < 0``; ``a`` the flux's smooth magnitude scale and
    ``q1, q2`` the pair's values (the RULE 5 direction blend)."""
    # donor/acceptor pair by the flux direction: 1 -> 2 for anti > 0.  Each
    # direction's factor only ramps in on its own side of anti = 0 above the
    # common lower bound, so the factor never exceeds the bound of the side
    # the flux actually takes.
    fwd = min_rel(r_minus_1, r_plus_2, width)
    bwd = min_rel(r_plus_1, r_minus_2, width)
    if width == 0:
        return jnp.where(anti >= 0, fwd, bwd)
    se = 0.5 * a * (jnp.abs(q1) + jnp.abs(q2))
    both = min_rel(fwd, bwd, width)
    # ``anti > 0`` and ``-anti > 0`` are mutually exclusive, so at most one of
    # ``step_rel(anti, se, width)`` and ``step_rel(-anti, se, width)`` is
    # nonzero; share a single ``_unit_ramp`` + ``smoothstep_cubic`` pass.
    pos = anti >= 0
    ramp = smoothstep_cubic(unit_ramp(jnp.where(pos, anti, -anti), width * se))
    return both + ramp * jnp.where(pos, fwd - both, bwd - both)


def fct_bound_toward(s, n, sign, width):
    """Running FCT bound folded toward ``n`` (``sign`` +1: max, -1: min),
    from INSIDE the hard interval.  ``width = 0`` is the hard max/min (a kink
    at every tie); for ``width > 0`` it is C1 except where ``|s| + |n| = 0`` (both
    operands exactly zero: the band collapses and the hard max/min is taken,
    e.g. ``max(s, 0)`` at an empty-cell tie) and, for widths > 1, where an
    operand crosses zero inside the ramp (the ``|.|`` of the scale): ``s + sign pp(sign (n - s))`` with
    ``pp`` the C1 positive part from below (:func:`positive_part_rel`, band
    relative to ``|s| + |n|``), so the result lies between ``s`` and the
    hard ``max/min(s, n)``; outside the band (and at ``width = 0``) the
    winning endpoint is selected directly, never rebuilt as ``s + (n - s)``
    (round-off could leave the interval).  Outside-smoothed bounds
    (``max_rel``/``min_rel``) let a 0/1 plateau creep up step after step
    (measured on DCMIP 1-3 q3, 12 d: max 1.0188 vs 1.0 hard)."""
    if width == 0:
        return jnp.maximum(s, n) if sign > 0 else jnp.minimum(s, n)
    x, scale = sign * (n - s), jnp.abs(s) + jnp.abs(n)
    return jnp.where(x >= width * scale, n, s + sign * positive_part_rel(x, scale, width))
