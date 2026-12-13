"""Positive-definite flux limiter (Zalesak 1979 outflow scaling), grid-agnostic.

ICON ``vflx_limiter_pd`` (``mo_advection_vlimit.f90``, ``itype_vlimit = 3``)
and icon4py ``compute/apply_positive_definite_horizontal_multiplicative_flux_factor``
(``itype_hlimit = 4``): every OUTGOING flux of a cell is multiplied by

    r = min(1, q m / (dt * sum(outgoing fluxes) + dbl_eps))

so a cell can never export more tracer than it holds.  Only fluxes are
rescaled (flux form): what one cell loses its neighbour gains, so tracer mass
is conserved exactly; nothing is clipped and no fixer is applied.  Where no
cell overdraws, ``r == 1`` exactly (at ``width = 0``, and outside the smoothing
band otherwise) and the fluxes are returned bitwise.

Opt-in for every dycore (``positive_definite_limiter`` in the dycore's tracer
config, default off); see ``docs/positive_definite_limiter.md`` for the API.

Differentiability (RULE 5): ``min(1, .)`` is the traced switch, smoothed with
``smooth_min_c1(ratio, 1, width)`` (never above the hard min, so positivity
holds at every width; ``width = 0`` is ICON).  Known kinks, kept exact because
the flux is continuous through them: ``max(0, F)`` / ``min(0, F)`` in the
outflow sum and the donor selection by the flux's sign (both act where the
flux is zero).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.smooth import smooth_min_c1

__physics_contract__ = {
    "units": "tracer mass [kg m-2 (x q)], fluxes [kg m-2 s-1 (x q)], dt [s]",
    "signs": "column: upward-positive half-level fluxes, index 0 = model top; "
             "faces: positive from donor_pos to donor_neg",
    "conserves": "tracer mass exactly (flux rescaling only)",
    "differentiable": "yes; min(1, .) smoothed by width (0 = reference)",
    "reference": "ICON mo_advection_vlimit.f90 vflx_limiter_pd; icon4py "
                 "compute_positive_definite_horizontal_multiplicative_flux_factor; "
                 "Zalesak (1979)",
    "idealized_test": "tests/core/unit/test_positive_definite.py",
}

#: icon4py / ICON ``dbl_eps`` (``mo_kind``): float64 machine epsilon
DBL_EPS = float(np.finfo(np.float64).eps)


def flux_factor(tracer_mass, outflow, width=0.0, eps=DBL_EPS):
    """``r = min(1, tracer_mass / (outflow + eps))`` per cell (smoothed by
    ``width``); ``outflow`` is the tracer mass leaving the cell in the step."""
    return smooth_min_c1(tracer_mass / (outflow + eps), 1.0, width)


def _promote(dtype, *xs):
    return xs if dtype is None else tuple(jnp.asarray(x).astype(dtype) for x in xs)


def limit_column_fluxes(tracer_mass, flux_up, dt, *, width=0.0, eps=DBL_EPS,
                        dtype=None):
    """Column form (ICON ``vflx_limiter_pd``).

    ``tracer_mass`` ``(..., nlev)`` = q m per layer, level 0 at the top;
    ``flux_up`` ``(..., nlev+1)`` upward-positive tracer mass flux at half
    levels (index k = top of layer k), so layer k gains
    ``dt (flux_up[k+1] - flux_up[k])``.  ``dtype`` (e.g. float64) is the
    working precision; the result is returned in ``flux_up``'s dtype.

    ICON limits interior half levels only (its top / bottom fluxes are zero);
    here the boundary faces are limited too (donor = the boundary layer), which
    is identical for zero boundary fluxes and keeps q >= 0 otherwise.
    """
    out_dtype = flux_up.dtype
    tm, F, dt = _promote(dtype, tracer_mass, flux_up, dt)
    outflow = dt * (jnp.maximum(0.0, F[..., :-1]) - jnp.minimum(0.0, F[..., 1:]))
    r = flux_factor(tm, outflow, width, eps)
    # face k: upward flux leaves layer k (below), downward flux leaves k-1
    pad = jnp.ones_like(r[..., :1])
    r_below = jnp.concatenate([r, pad], axis=-1)
    r_above = jnp.concatenate([pad, r], axis=-1)
    return jnp.where(F >= 0.0, F * r_below, F * r_above).astype(out_dtype)


def limit_face_fluxes(tracer_mass, flux, donor_pos, donor_neg, dt, *,
                      weight_pos=None, weight_neg=None, width=0.0, eps=DBL_EPS,
                      dtype=None):
    """General face form, any grid (structured flattened or unstructured).

    ``tracer_mass`` ``(nCells, ...)``; ``flux`` ``(nFaces, ...)`` signed, positive
    from cell ``donor_pos[f]`` to cell ``donor_neg[f]`` (a boundary face may
    point at a ghost index ``>= nCells``, which is dropped).  ``weight_pos`` /
    ``weight_neg`` ``(nFaces,)`` convert a face flux into the donor's
    tracer-mass units (e.g. edge length / cell area); default 1.  Each cell's
    factor is applied to every face it donates through.
    """
    out_dtype = flux.dtype
    tm, F, dt = _promote(dtype, tracer_mass, flux, dt)
    n = tm.shape[0]
    shape = (-1,) + (1,) * (F.ndim - 1)
    wp = 1.0 if weight_pos is None else jnp.reshape(jnp.asarray(weight_pos, F.dtype), shape)
    wn = 1.0 if weight_neg is None else jnp.reshape(jnp.asarray(weight_neg, F.dtype), shape)
    seg = lambda v, ids: jax.ops.segment_sum(v, ids, num_segments=n)  # noqa: E731
    outflow = dt * (seg(jnp.maximum(0.0, F) * wp, donor_pos)
                    + seg(jnp.maximum(0.0, -F) * wn, donor_neg))
    r = flux_factor(tm, outflow, width, eps)
    r = jnp.concatenate([r, jnp.ones_like(r[:1])], axis=0)    # ghost index -> 1
    ip = jnp.minimum(donor_pos, n)
    ineg = jnp.minimum(donor_neg, n)
    return jnp.where(F >= 0.0, F * r[ip], F * r[ineg]).astype(out_dtype)
