"""What a single-precision temperature or salinity cannot hold.

One step of slow mixing warms a thick deep layer by less than half the last digit
of its fp32 temperature.  ``T + dT`` drops that warming but keeps the larger
cooling of the thin layer above: 0.25 W/m2 of heat lost with ``K_v`` = 1e-4 m2/s
at 600 s, in every ocean core, and deep mixing that never acts.  ``T_lo`` and
``S_lo`` keep, cell by cell, what each rounding dropped.  The tracer is
``T + T_lo``: kernels read ``T``, updates go through :func:`add`, and
:func:`settle` moves into ``T`` at the end of a step what it can hold by then.

The slots exist only where the tracers are stored in single precision
(:func:`seeded`); in double precision they are ``None`` and nothing changes.
Single precision is enough for all of it.  Gradients: ``add`` and ``settle`` have
the derivative of the unrounded sum, the remainder has none.
"""
from __future__ import annotations

import warnings

import jax.numpy as jnp

from legoesm.core.precision import round_to

__all__ = ["TRACERS", "add", "remainders", "seeded", "settle", "step", "stretch", "whole"]

TRACERS = ("T", "S")
_SINGLE = (jnp.float32, jnp.complex64)


def seeded(state, tracers=TRACERS):
    """``state`` with zero remainders if its tracers are stored in fp32 and it has
    none.  Every builder of an ocean state ends with it: a step cannot add a slot
    (the carry of a scan keeps its structure)."""
    return state._replace(**{
        f"{x}_lo": getattr(state, x).replace(
            data=jnp.zeros_like(getattr(state, x).data), name=f"{x}_lo")
        for x in tracers if getattr(state, x).data.dtype in _SINGLE
        and getattr(state, f"{x}_lo") is None})


def remainders(state):
    """``(T_lo, S_lo)`` as arrays, or ``(None, None)``: a step takes both or none."""
    if (state.T_lo is None) != (state.S_lo is None):
        raise ValueError(f"the ocean steps T and S in one precision, got T {state.T.data.dtype} "
                         f"and S {state.S.data.dtype} with one of T_lo, S_lo")
    return tuple(None if f is None else f.data for f in (state.T_lo, state.S_lo))


def add(q, change, lo, dtype=None):
    """``q + change`` in ``dtype`` (that of ``q``), and ``lo`` with what that dropped
    (Knuth's two-sum: exact whichever of the two is larger, in the wider dtype)."""
    new = round_to(q + change, dtype or q.dtype)
    if lo is None:
        return new, None
    taken = new.astype(jnp.result_type(q, change)) - q
    return new, lo + ((q - (new - taken)) + (change - taken)).astype(lo.dtype)


def stretch(lo, h_old, h_new):
    """``lo`` in layers that went from ``h_old`` to ``h_new`` with their content."""
    return None if lo is None else (lo * h_old / jnp.maximum(h_new, 1e-10)).astype(lo.dtype)


def step(state, dT, dS, mask=1.0, h=(1.0, 1.0)):
    """``state`` after ``T + dT`` and ``S + dS``, times ``mask``, in layers that went
    from ``h[0]`` to ``h[1]``."""
    out = {}
    for x, change, lo in zip(TRACERS, (dT, dS), remainders(state)):
        new, lo = add(getattr(state, x).data, change, stretch(lo, *h))
        out[x] = getattr(state, x).replace(data=new * mask)
        if lo is not None:
            out[f"{x}_lo"] = getattr(state, f"{x}_lo").replace(data=lo * mask)
    return state._replace(**out)


def whole(state, tracers=TRACERS):
    """``state`` with ``T + T_lo`` and ``S + S_lo`` in double precision and empty
    remainders, for global sums.  Without 64 bits: ``state`` itself."""
    f64, out = jnp.result_type(float), {}
    for x in tracers:
        q, lo = getattr(state, x), getattr(state, f"{x}_lo")
        if lo is None or f64 != jnp.float64:
            continue
        out[x] = q.replace(data=q.data.astype(jnp.promote_types(q.data.dtype, f64)) + lo.data)
        out[f"{x}_lo"] = lo.replace(data=jnp.zeros_like(lo.data))
    return state._replace(**out) if out else state


def settle(state, dtype, tracers=TRACERS):
    """The end of a step: ``T`` and ``S`` in ``dtype``, the one they are stored in,
    with as much of the remainders as that holds."""
    out = {}
    for x in tracers:
        q, lo = getattr(state, x), getattr(state, f"{x}_lo")
        if lo is None:
            if dtype in _SINGLE:
                warnings.warn(
                    f"single-precision {x} without its {x}_lo slot: the ocean loses the "
                    "heat and salt that rounding drops (0.25 W/m2); build the state with "
                    "legoesm.ocean.tracer_remainder.seeded", stacklevel=3)
            continue
        new, rest = add(q.data, lo.data, jnp.zeros_like(lo.data), dtype)
        out[x], out[f"{x}_lo"] = q.replace(data=new), lo.replace(data=rest)
    return state._replace(**out)
