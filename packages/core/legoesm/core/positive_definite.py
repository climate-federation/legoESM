"""Positive-definite flux limiter (Zalesak 1979 outflow scaling), grid-agnostic.

ICON ``vflx_limiter_pd`` (``mo_advection_vlimit.f90``, ``itype_vlimit = 3``)
and icon4py ``compute/apply_positive_definite_horizontal_multiplicative_flux_factor``
(``itype_hlimit = 4``): every OUTGOING flux of a cell is multiplied by

    r = min(1, q m / (dt * sum(outgoing fluxes) + dbl_eps))

so a cell can never export more tracer than it holds.  Only fluxes are
rescaled (flux form): what one cell loses its neighbour gains, so tracer mass
is conserved exactly; nothing is clipped and no fixer is applied.  Where no
cell overdraws, ``r == 1`` exactly and the fluxes are returned bitwise (in the
working dtype).

Opt-in for every dycore (``positive_definite_limiter`` in the dycore's tracer
config, default off); see ``docs/positive_definite_limiter.md`` for the API.

Differentiability (RULE 5, user decision 2026-12-13): the factor is ICON's
EXACT ``min(1, .)`` -- no smoothing band (a smoothed min shrank r below 1 in
non-overdrawing cells and left tracer in drained layers: q = 3.4e7, codex
r13).  KNOWN DIFFERENCE from the smooth-default rule: the gradient is
piecewise, with a kink where r reaches 1 (one-sided derivatives differ; tested
in ``tests/core/unit/test_positive_definite.py``).  Further kinks, harmless
because the flux is continuous through them: ``max(0, F)`` in the outflow and
the donor selection by the flux's sign (both at F = 0).

Precision: the result is returned in the WORKING dtype (``dtype`` or the
inputs' promoted dtype); do the flux divergence and the tracer update there
and cast q to storage once (casting the limited flux back to float32 can
overdraw the donor again, codex r13).  Working dtypes in which ``dbl_eps``
underflows (float16) are refused.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

__physics_contract__ = {
    "units": "tracer mass [kg m-2 (x q)], fluxes [kg m-2 s-1 (x q)], dt [s]",
    "signs": "column: upward-positive half-level fluxes, index 0 = model top; "
             "faces: positive from donor_pos to donor_neg",
    "conserves": "tracer mass exactly (flux rescaling only)",
    "differentiable": "piecewise: ICON's exact min(1, .), kink where r = 1",
    "reference": "ICON mo_advection_vlimit.f90 vflx_limiter_pd; icon4py "
                 "compute_positive_definite_horizontal_multiplicative_flux_factor; "
                 "Zalesak (1979)",
    "idealized_test": "tests/core/unit/test_positive_definite.py",
}

#: icon4py / ICON ``dbl_eps`` (``mo_kind``): float64 machine epsilon
DBL_EPS = float(np.finfo(np.float64).eps)


def _check_working_dtype(wd):
    """Refuse a working dtype in which ``dbl_eps`` underflows (float16: the
    ratio becomes 0/0 = NaN in a drained cell) or that is not real floating
    (the limiter is defined for real tracer masses / fluxes only)."""
    if not jnp.issubdtype(wd, jnp.floating) or float(jnp.finfo(wd).tiny) > DBL_EPS:
        raise ValueError(f"positive-definite limiter: working dtype {wd} cannot "
                         "represent dbl_eps (float64 eps); use float32 or float64")


def flux_factor(tracer_mass, outflow):
    """``r = min(1, tracer_mass / (outflow + dbl_eps))`` per cell (ICON
    ``r_m``); ``outflow`` is the tracer mass leaving the cell in the step.
    Same working-dtype guard as the limiters, on the dtype the arithmetic
    actually runs in: the denominator ``outflow + dbl_eps`` (a float16 outflow
    would round dbl_eps to 0 even next to a float32 mass) and the ratio.
    Integer inputs promote to floating there and are accepted, as before."""
    den = outflow + DBL_EPS
    _check_working_dtype(jnp.result_type(den))
    # the arithmetic runs in the caller's library (JAX or NumPy, host
    # precision kept); check the dtype the division ACTUALLY produced
    # (a weak Python denominator next to a float16 mass rounds dbl_eps away)
    ratio = tracer_mass / den
    _check_working_dtype(jnp.result_type(ratio))
    return jnp.minimum(1.0, ratio)


def _promote(dtype, *xs):
    xs = tuple(jnp.asarray(x) for x in xs)
    # working dtype: the tracer mass's and flux's (a Python-float dt does not promote)
    if dtype is None:
        wd = jnp.result_type(xs[0], xs[1])
    else:
        wd = jnp.dtype(dtype)
        if wd == jnp.dtype("float64") and not jax.config.read("jax_enable_x64"):
            # astype(float64) would silently give float32: the caller asked
            # for the wider precision explicitly, so refuse rather than drop it
            # (stricter than JAX's jax_explicit_x64_dtypes policies, on purpose:
            # the limiter's float64 working precision needs x64 enabled)
            raise ValueError(f"positive-definite limiter: dtype={wd} requested but "
                             "jax_enable_x64 is off (it would silently run in float32)")
    _check_working_dtype(wd)
    return tuple(x.astype(wd) for x in xs)


def limit_column_fluxes(tracer_mass, flux_up, dt, *, dtype=None):
    """Column form (ICON ``vflx_limiter_pd``).

    ``tracer_mass`` ``(..., nlev)`` = q m per layer, level 0 at the top;
    ``flux_up`` ``(..., nlev+1)`` upward-positive tracer mass flux at half
    levels (index k = top of layer k), so layer k gains
    ``dt (flux_up[k+1] - flux_up[k])``.  ``dtype`` (e.g. float64) is the
    working precision, and the result is returned in it.

    ICON limits interior half levels only (its top / bottom fluxes are zero);
    here the boundary faces are limited too (donor = the boundary layer), which
    is identical for zero boundary fluxes and keeps q >= 0 otherwise.
    """
    tm, F, dt = _promote(dtype, tracer_mass, flux_up, dt)
    outflow = dt * (jnp.maximum(0.0, F[..., :-1]) - jnp.minimum(0.0, F[..., 1:]))
    r = flux_factor(tm, outflow)
    # face k: upward flux leaves layer k (below), downward flux leaves k-1
    pad = jnp.ones_like(r[..., :1])
    r_below = jnp.concatenate([r, pad], axis=-1)
    r_above = jnp.concatenate([pad, r], axis=-1)
    return jnp.where(F >= 0.0, F * r_below, F * r_above)


def limit_face_fluxes(tracer_mass, flux, donor_pos, donor_neg, dt, *,
                      weight_pos=None, weight_neg=None, dtype=None):
    """General face form, any grid (structured flattened or unstructured).

    ``tracer_mass`` ``(nCells, ...)``; ``flux`` ``(nFaces, ...)`` signed, positive
    from cell ``donor_pos[f]`` to cell ``donor_neg[f]`` (a boundary face may
    point at a ghost index ``>= nCells``, which is dropped).  ``weight_pos`` /
    ``weight_neg`` ``(nFaces,)`` convert a face flux into the donor's
    tracer-mass units (e.g. edge length / cell area); default 1.  Each cell's
    factor is applied to every face it donates through; a ghost donor's flux
    (inflow from outside) is not limited.  Returned in the working dtype.
    """
    tm, F, dt = _promote(dtype, tracer_mass, flux, dt)
    n = tm.shape[0]
    shape = (-1,) + (1,) * (F.ndim - 1)
    wp = 1.0 if weight_pos is None else jnp.reshape(jnp.asarray(weight_pos, F.dtype), shape)
    wn = 1.0 if weight_neg is None else jnp.reshape(jnp.asarray(weight_neg, F.dtype), shape)
    seg = lambda v, ids: jax.ops.segment_sum(v, ids, num_segments=n)  # noqa: E731
    outflow = dt * (seg(jnp.maximum(0.0, F) * wp, donor_pos)
                    + seg(jnp.maximum(0.0, -F) * wn, donor_neg))
    r = flux_factor(tm, outflow)
    r = jnp.concatenate([r, jnp.ones_like(r[:1])], axis=0)    # ghost index -> 1
    ip = jnp.minimum(donor_pos, n)
    ineg = jnp.minimum(donor_neg, n)
    return jnp.where(F >= 0.0, F * r[ip], F * r[ineg])
