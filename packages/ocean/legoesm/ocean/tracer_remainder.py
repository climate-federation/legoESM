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

__all__ = ["TRACERS", "add", "empty", "remainders", "seeded", "settle", "step", "whole"]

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
    """``(T_lo, S_lo)`` as arrays, ``None`` where there is no slot."""
    return tuple(None if (f := getattr(state, f"{x}_lo")) is None else f.data
                 for x in TRACERS)


def add(q, change, lo):
    """``q + change`` in the dtype of ``q``, and ``lo`` with what that dropped."""
    new = (q + change).astype(q.dtype)
    if lo is None:
        return new, None
    return new, lo + (change - (new - q)).astype(lo.dtype)


def step(state, dT, dS, mask=1.0):
    """``state`` after ``T + dT`` and ``S + dS``, times ``mask``."""
    out = {}
    for x, change, lo in zip(TRACERS, (dT, dS), remainders(state)):
        new, lo = add(getattr(state, x).data, change, lo)
        out[x] = getattr(state, x).replace(data=new * mask)
        if lo is not None:
            out[f"{x}_lo"] = getattr(state, f"{x}_lo").replace(data=lo * mask)
    return state._replace(**out)


def empty(state, like, tracers=TRACERS):
    """``state`` with zeros in the slots that ``like`` has."""
    return state._replace(**{
        f"{x}_lo": None if (lo := getattr(like, f"{x}_lo")) is None
        else lo.replace(data=jnp.zeros_like(lo.data)) for x in tracers})


def whole(state, tracers=TRACERS):
    """``state`` with ``T + T_lo`` and ``S + S_lo`` in double precision and empty
    remainders, for global sums.  Without 64 bits: ``state`` itself."""
    f64, out = jnp.result_type(float), {}
    for x in tracers:
        q, lo = getattr(state, x), getattr(state, f"{x}_lo")
        if lo is None or f64 != jnp.float64:
            return state
        out[x] = q.replace(data=q.data.astype(jnp.promote_types(q.data.dtype, f64)) + lo.data)
    return empty(state._replace(**out), state, tracers)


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
            return state
        new = (q.data + lo.data).astype(dtype)
        out[x] = q.replace(data=new)
        out[f"{x}_lo"] = lo.replace(data=(lo.data - (new - q.data)).astype(lo.data.dtype))
    return state._replace(**out)
