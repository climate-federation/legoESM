"""Offline tracer transport in JAX, on the grid and masks of the NumPy model.

A line-by-line port of the transport operators in

    /work/bb1596/b384036/b384036/CESM_1dcolumn/marbl3d.py      (_limited_flux, thomas_columns)
    /work/bb1596/b384036/b384036/CESM_1dcolumn/marbl_global.py (transport, vertical mixing, kz_global)

Same discretisation, same array layout (tracer, z, y, x), same units
(m, days, mmol m-3), so the two codes can be compared cell by cell
(see /work/bb1596/b384036/b384036/jax_marbl/jax_offline/test_transport.py).

Everything here is a pure function of jnp arrays: it can be jitted, run on a
GPU and differentiated in reverse mode.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


class Geometry(NamedTuple):
    """Static grid and mask arrays (built once from the NumPy Grid3D + masks)."""
    Ah: jnp.ndarray       # (ny, nx)        horizontal cell area [m2]
    V: jnp.ndarray        # (nz, ny, nx)    cell volume [m3]
    Ax: jnp.ndarray       # (nz, ny, nx+1)  area of east/west faces [m2]
    Ay: jnp.ndarray       # (nz, ny+1, nx)  area of north/south faces [m2]
    dx_u: jnp.ndarray     # (ny, nx+1)
    dy_v: jnp.ndarray     # (ny+1, nx)
    dz: jnp.ndarray       # (nz,)
    dzw: jnp.ndarray      # (nz-1,)   distance between cell centres
    zc: jnp.ndarray       # (nz,)
    zw: jnp.ndarray       # (nz+1,)
    wet3: jnp.ndarray     # (nz, ny, nx)  1 = ocean
    u_open: jnp.ndarray   # (nz, ny, nx+1)
    v_open: jnp.ndarray   # (nz, ny+1, nx)
    w_open: jnp.ndarray   # (nz+1, ny, nx)
    col: jnp.ndarray      # (ny, nx)  1 = wet column
    lat: jnp.ndarray      # (ny,)
    lon: jnp.ndarray      # (nx,)


def geometry_from_numpy(g, masks, dtype=jnp.float64) -> Geometry:
    """Geometry from marbl_global.global_grid(...) and marbl_global.build_masks(...)."""
    f = lambda a: jnp.asarray(np.asarray(a, dtype=np.float64), dtype)  # noqa: E731
    return Geometry(
        Ah=f(g.Ah), V=f(g.V), Ax=f(g.Ax), Ay=f(g.Ay), dx_u=f(g.dx_u), dy_v=f(g.dy_v),
        dz=f(g.dz), dzw=f(g.dzw), zc=f(g.zc), zw=f(g.zw),
        wet3=f(masks["wet3"]), u_open=f(masks["u_open"]), v_open=f(masks["v_open"]),
        w_open=f(masks["w_open"]), col=f(masks["col"]), lat=f(g.lat_c), lon=f(g.lon_c),
    )


# --------------------------------------------------------------------------
# advection: flux-limited (van Leer), as marbl3d._limited_flux
# --------------------------------------------------------------------------
def _take(Cp, axis, lo, hi):
    idx = [slice(None)] * Cp.ndim
    idx[axis] = slice(lo, hi)
    return Cp[tuple(idx)]


def limited_flux(Cp, vel, courant, area, axis, n):
    """Flux through the n+1 faces along `axis`; Cp carries two ghost cells per side."""
    cL, cR = _take(Cp, axis, 1, n + 2), _take(Cp, axis, 2, n + 3)
    cLL, cRR = _take(Cp, axis, 0, n + 1), _take(Cp, axis, 3, n + 4)
    pos = vel > 0
    up = jnp.where(pos, cL, cR)
    dn = jnp.where(pos, cR, cL)
    uu = jnp.where(pos, cLL, cRR)
    num = up - uu
    den = dn - up
    small = jnp.abs(den) < 1e-30
    r = jnp.where(small, 0.0, num / jnp.where(small, 1.0, den))
    ar = jnp.abs(r)
    phi = (r + ar) / (1.0 + ar)
    face = up + 0.5 * (1.0 - jnp.minimum(jnp.abs(courant), 1.0)) * phi * den
    return vel * area * face


def _pad_x_periodic(C):
    return jnp.concatenate([C[..., -2:], C, C[..., :2]], axis=-1)


def _pad_edge(C, axis):
    lo = _take(C, axis, 0, 1)
    hi = _take(C, axis, C.shape[axis] - 1, C.shape[axis])
    return jnp.concatenate([lo, lo, C, hi, hi], axis=axis)


def transport(C, U, V, W, geo: Geometry, dt, Kh=0.0):
    """Advective (+ horizontal diffusive) tendency [conc/day] of C (ntr, nz, ny, nx).

    U (nz, ny, nx+1), V (nz, ny+1, nx) [m/d]; W (nz+1, ny, nx) [m/d], positive up,
    at interfaces zw (W[0] = surface); Kh [m2/d].
    """
    nz, ny, nx = C.shape[1:]
    Ue, Ve = U * geo.u_open, V * geo.v_open
    Fx = limited_flux(_pad_x_periodic(C), Ue[None], (Ue * dt / geo.dx_u[None])[None],
                      geo.Ax[None], 3, nx)
    Fy = limited_flux(_pad_edge(C, 2), Ve[None], (Ve * dt / geo.dy_v[None])[None],
                      geo.Ay[None], 2, ny)
    wd = -W * geo.w_open                                 # downward velocity at interfaces
    dzf = jnp.concatenate([geo.dz[:1], geo.dzw, geo.dz[-1:]])[:, None, None]
    Fz = limited_flux(_pad_edge(C, 1), wd[None], (wd * dt / dzf)[None],
                      geo.Ah[None, None], 1, nz)
    div = ((Fx[..., 1:] - Fx[..., :-1]) + (Fy[:, :, 1:] - Fy[:, :, :-1])
           + (Fz[:, 1:] - Fz[:, :-1]))
    tend = -div / geo.V[None]
    Cp = _pad_x_periodic(C)[..., 1:-1]
    Dx = -Kh * geo.Ax[None] * geo.u_open[None] * (Cp[..., 1:] - Cp[..., :-1]) / geo.dx_u[None, None]
    Cp = jnp.concatenate([C[:, :, :1], C, C[:, :, -1:]], axis=2)
    Dy = -Kh * geo.Ay[None] * geo.v_open[None] * (Cp[:, :, 1:] - Cp[:, :, :-1]) / geo.dy_v[None, None]
    tend = tend - ((Dx[..., 1:] - Dx[..., :-1]) + (Dy[:, :, 1:] - Dy[:, :, :-1])) / geo.V[None]
    return tend * geo.wet3[None]


def continuity_w(U, V, geo: Geometry):
    """Vertical velocity at interfaces [m/d, positive up], W = 0 at the surface.

    Same as marbl_global.continuity_w: the masked horizontal divergence is
    summed downward from the surface.
    """
    Au = geo.Ax * geo.u_open
    Av = geo.Ay * geo.v_open
    Qh = ((U[:, :, 1:] * Au[:, :, 1:] - U[:, :, :-1] * Au[:, :, :-1])
          + (V[:, 1:, :] * Av[:, 1:, :] - V[:, :-1, :] * Av[:, :-1, :]))
    W = jnp.concatenate([jnp.zeros_like(Qh[:1]), jnp.cumsum(Qh / geo.Ah[None], axis=0)], axis=0)
    return W * geo.w_open


# --------------------------------------------------------------------------
# vertical mixing: backward Euler, Thomas algorithm
# --------------------------------------------------------------------------
def kz_global(geo: Geometry, mld, kz_ml, kz_bg, kz_dh=10.0):
    """Kz at the nz-1 interior interfaces [m2/d]: mixed-layer value above the MLD."""
    zi = geo.zw[1:-1][:, None, None]
    w = 0.5 * (1.0 - jnp.tanh((zi - mld[None]) / kz_dh))
    return (kz_bg + (kz_ml - kz_bg) * w) * geo.w_open[1:-1]


def thomas(a, b, c, d):
    """Tridiagonal solve along axis 0 of a, b, c (nz, ...) for d (ntr, nz, ...)."""
    d = jnp.moveaxis(d, 1, 0)                          # (nz, ntr, ...)

    def fwd(carry, x):
        cp, dp = carry
        ak, bk, ck, dk = x
        m = bk - ak * cp
        cpn = ck / m
        dpn = (dk - ak[None] * dp) / m[None]
        return (cpn, dpn), (cpn, dpn)

    init = (jnp.zeros_like(b[0]), jnp.zeros_like(d[0]))
    _, (cp, dp) = jax.lax.scan(fwd, init, (a, b, c, d))

    def bwd(x_next, y):
        cpk, dpk = y
        xk = dpk - cpk[None] * x_next
        return xk, xk

    _, x = jax.lax.scan(bwd, jnp.zeros_like(d[0]), (cp, dp), reverse=True)
    return jnp.moveaxis(x, 0, 1)


def vertical_mixing(C, Kz, geo: Geometry, dt):
    """Implicit vertical diffusion of C (ntr, nz, ny, nx) with Kz (nz-1, ny, nx) [m2/d]."""
    gi = Kz / geo.dzw[:, None, None]
    zero = jnp.zeros_like(gi[:1])
    gi = jnp.concatenate([zero, gi, zero], axis=0)     # (nz+1, ny, nx)
    dz = geo.dz[:, None, None]
    a = -dt * gi[:-1] / dz
    c = -dt * gi[1:] / dz
    b = 1.0 - a - c
    return thomas(a, b, c, C)


def max_courant(U, V, W, geo: Geometry, dt):
    """Largest sum of outgoing Courant numbers in any cell (as marbl3d.max_courant)."""
    cu = jnp.abs(U) * dt / geo.dx_u[None]
    cv = jnp.abs(V) * dt / geo.dy_v[None]
    dzf = jnp.concatenate([geo.dz[:1], geo.dzw, geo.dz[-1:]])[:, None, None]
    cw = jnp.abs(W) * dt / dzf
    tot = (jnp.maximum(cu[..., 1:], cu[..., :-1]) + jnp.maximum(cv[:, 1:], cv[:, :-1])
           + jnp.maximum(cw[1:], cw[:-1]))
    return jnp.max(tot)


def advect(C, U, V, W, geo: Geometry, dt, nsub: int, Kh=0.0):
    """nsub forward-Euler sub-steps of transport, clipped at zero (as the NumPy model)."""
    h = dt / nsub
    for _ in range(nsub):
        C = jnp.maximum(C + h * transport(C, U, V, W, geo, h, Kh), 0.0)
    return C
