"""Consistent, conservative, positive tracer transport on a Gaussian grid's cells.

Finite-volume flux-form transport of tracer MASS ``W_k = p_s dsigma_k q_k``
[Pa] on the cells of a Gaussian transform grid, DRIVEN BY A DYCORE'S OWN
DISCRETE AIR-MASS CHANGE (the SPEEDY dycore, ``speedy_pe.py``).  Built so
that a uniform tracer stays uniform to round-off (free-stream consistency)
while tracer mass changes only through the column boundary that also moves
the air, and q stays non-negative:

Cells
    Row j spans ``mu_{j-1/2} .. mu_{j+1/2}`` with ``mu_{j+1/2} - mu_{j-1/2} =
    w_j`` (the Gaussian weights), so the cell areas ``a^2 dlon w_j`` sum the
    Gaussian quadrature exactly (FV global sums == spectral integrals).

Air-mass fluxes of one step (``consistent_air_fluxes``)
    The dycore hands the layer air change ``A_k = dsigma_k (p_s1 - p_s0)/dt``
    (every part of its time scheme included).  Horizontal fluxes ``H_k`` =
    face ``p_s`` x face wind x ``dsigma_k`` x face length, plus a correction
    ``(dsigma_k / sum(dsigma)) grad(chi)`` with ``L chi = r - mean(r)``
    (``L`` = this module's FV div o grad, solved EXACTLY: zonal DFT x per-wavenumber dense inverse
    in latitude), ``r`` the column residual of ``A + div H - S`` (``S`` the
    physics column source).  The interface fluxes ``G`` follow from the layer
    continuity; the surface one is the area-mean residual (the dycore's own
    global air-mass non-conservation per unit area).  Hence
    ``-div H_k - (G_{k+1/2} - G_{k-1/2}) + S_k = A_k`` to round-off.

Tracer step (``transport_step``)
    ``n_sub`` forward sub-steps; tracer flux = air flux x face q (van Leer
    upwind-biased faces in longitude, latitude and sigma, all non-negative
    for q >= 0); Skamarock (2006) positive-definite limiter: every cell's
    total OUTGOING tracer flux is scaled by ``smooth_min_c1(1, W / (out dt),
    width)`` (C1, exact outside the band; ``width = 0`` = the hard limit), so
    ``W`` cannot go negative.  A uniform tracer has face q = 1 and limiter
    factor exactly 1 whenever a cell exports less than ``1/(1 + width/2)`` of
    its air per sub-step, and then evolves exactly as the air.

Merged cells near the poles (``gaussian_fv_metrics(grid, narrowest)``, off by default)
    The cells next to a pole are 5 km wide at T63 and 207 km long, so the wind
    crosses 17 of them in 900 s and the whole globe pays for it in sub-steps.
    With ``narrowest`` > 0 the tracers see ``r`` neighbouring cells of a row as
    ONE cell, ``r`` = the smallest 1, 2, 4, ... that makes it at least
    ``narrowest`` meridional spacings wide.  A merged cell has one mixing
    ratio; its budget is the sum over its members (zonal fluxes only through
    its two ends, face values from the neighbouring merged cells, one limiter
    factor), so tracer mass is conserved, a uniform tracer stays uniform and
    nothing goes negative, as before.  The air is not touched.  What is given
    up is zonal structure finer than a merged cell, which is about the width
    of a cell at 60 degrees: finer than the transform grid resolves there.

Pure JAX, differentiable (the limiter's smooth form is the default, RULE 5).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.flux_limiters import (
    grad_safe_ratio,
    ratio_grad_floor,
    van_leer_face_values,
)
from legoesm.core.smooth import smooth_min_c1


class GaussianFVMetrics(NamedTuple):
    """FV metrics of the Gaussian cells (fp64)."""
    area: jax.Array       # (n_lat,) cell area [m^2] (same for every lon)
    len_u: jax.Array      # (n_lat,) u-face (meridian arc) length [m]
    len_v: jax.Array      # (n_lat+1,) v-face (latitude arc) length [m], 0 at poles
    dx_u: jax.Array       # (n_lat,) centre-to-centre zonal distance [m]
    dy_v: jax.Array       # (n_lat-1,) centre-to-centre meridional distance [m]
    poisson_inv: jax.Array  # (n_lon//2+1, n_lat, n_lat) inverse of L per zonal wavenumber
    n_lon: int
    merged: object = None   # MergedCells: tracer cells merged near the poles


class MergedCells(NamedTuple):
    """``r`` neighbouring cells of a row as one tracer cell (module docstring)."""
    size: jax.Array    # (n_lat,) r
    edge: jax.Array    # (n_lat, n_lon, 1) 1 where the west face ends a merged cell, else 0
    west2: jax.Array   # (n_lat, n_lon, 1) longitude index two merged cells to the west
    west: jax.Array    # (n_lat, n_lon, 1) one to the west
    east: jax.Array    # (n_lat, n_lon, 1) one to the east
    mean: jax.Array    # (n_lat, b, b) means over the merged cells of a block of b longitudes


def merged_cells(grid, narrowest: float) -> MergedCells | None:
    """The smallest groups of 1, 2, 4, ... cells that are at least ``narrowest``
    meridional spacings wide (module docstring); None for ``narrowest`` = 0."""
    if not (isinstance(narrowest, (int, float)) and 0.0 <= narrowest <= 1.0):
        raise ValueError(f"narrowest tracer cell must lie in 0..1 spacings, got {narrowest!r}")
    if narrowest == 0.0:
        return None
    n_lat, n_lon = int(grid.n_lat), int(grid.n_lon)
    width = np.cos(np.asarray(grid.lat, np.float64)) * 2.0 * np.pi / n_lon
    size = np.ones(n_lat, int)
    while (wide := (size * width < narrowest * np.pi / n_lat)
           & (n_lon % (4 * size) == 0)).any():     # 4: a half turn (the polar fold) stays aligned
        size[wide] *= 2
    if (size * width < narrowest * np.pi / n_lat).any():
        raise ValueError(f"{n_lon} longitudes cannot be merged to {narrowest} spacings")
    i, b = np.arange(n_lon), int(size.max())
    r = size[:, None]
    group = np.arange(b)[None, :, None] // size[:, None, None]
    at = lambda k: jnp.asarray((i + k * r) % n_lon)[..., None]  # noqa: E731
    return MergedCells(
        jnp.asarray(size), jnp.asarray(i % r == 0, jnp.float64)[..., None],
        at(-2), at(-1), at(1),
        jnp.asarray((group == np.swapaxes(group, 1, 2)) / size[:, None, None], jnp.float64))


def _cell_mean(x, m: GaussianFVMetrics):
    """Means of ``x`` (n_lat, n_lon, nlev) over the merged cells, on every member
    (cells of a row have equal areas); ``x`` itself without merged cells."""
    if m.merged is None:
        return x
    b = m.merged.mean.shape[-1]
    y = x.reshape(x.shape[0], -1, b, x.shape[-1])
    return jnp.einsum("jab,jgbk->jgak", m.merged.mean.astype(x.dtype), y).reshape(x.shape)


def gaussian_fv_metrics(grid, narrowest: float = 0.0) -> GaussianFVMetrics:
    """Cell metrics and the exact separable Poisson inverse of ``grid``;
    ``narrowest`` > 0 merges tracer cells near the poles."""
    a = float(grid.radius)
    n_lat, n_lon = int(grid.n_lat), int(grid.n_lon)
    w_rt = np.asarray(grid.weights)
    w = w_rt.astype(np.float64)
    # tolerance scales with the runtime dtype the shared builder stores the
    # weights in (vote 2026-12-03: author, GLM, codex all b)
    tol = 64 * n_lat * np.finfo(w_rt.dtype).eps
    if not abs(w.sum() - 2.0) <= tol:      # also refuses NaN
        raise ValueError(f"Gaussian weights must sum to 2 (tolerance {tol:.1e}), "
                         f"got {w.sum()!r}")
    mu_e = np.concatenate([[-1.0], -1.0 + np.cumsum(w)])
    mu_e[-1] = 1.0
    phi_e = np.arcsin(np.clip(mu_e, -1.0, 1.0))
    dlon = 2.0 * np.pi / n_lon
    area = a * a * dlon * w
    len_u = a * np.diff(phi_e)
    len_v = a * np.cos(phi_e) * dlon
    len_v[0] = len_v[-1] = 0.0
    lat = np.asarray(grid.lat, np.float64)
    dx_u = a * np.cos(lat) * dlon
    dy_v = a * np.diff(lat)
    # L chi = [sum_faces len * grad] / area, separable: zonal DFT of the
    # periodic 3-point zonal operator gives -(2 - 2 cos(2 pi m / n_lon)) * len_u
    # / dx_u / area; the meridional part is a tridiagonal in j.
    tu = len_u / dx_u / area                       # (n_lat,)
    tv = len_v[1:-1] / dy_v                        # (n_lat-1,) interior faces
    Mlat = np.zeros((n_lat, n_lat))
    for j in range(n_lat - 1):
        Mlat[j, j] -= tv[j] / area[j]
        Mlat[j, j + 1] += tv[j] / area[j]
        Mlat[j + 1, j + 1] -= tv[j] / area[j + 1]
        Mlat[j + 1, j] += tv[j] / area[j + 1]
    inv = []
    for m in range(n_lon // 2 + 1):
        Mm = Mlat - np.diag(tu * (2.0 - 2.0 * np.cos(2.0 * np.pi * m / n_lon)))
        if m == 0:
            # constant null space: the area-weighted mean-zero solution of a
            # mean-zero right-hand side (bordered system)
            B = np.zeros((n_lat + 1, n_lat + 1))
            B[:n_lat, :n_lat] = Mm
            B[:n_lat, n_lat] = 1.0
            B[n_lat, :n_lat] = area
            inv.append(np.linalg.inv(B)[:n_lat, :n_lat])
        else:
            inv.append(np.linalg.inv(Mm))
    f64 = lambda x: jnp.asarray(x, jnp.float64)  # noqa: E731
    return GaussianFVMetrics(f64(area), f64(len_u), f64(len_v), f64(dx_u),
                             f64(dy_v), f64(np.stack(inv)), n_lon,
                             merged_cells(grid, narrowest))


def _div(fu, fv, m: GaussianFVMetrics):
    """Per-area divergence [../s] of face TRANSPORTS (already x face length):
    ``fu`` (n_lat, n_lon, ...) on the WEST faces, ``fv`` (n_lat+1, n_lon, ...)."""
    east = jnp.roll(fu, -1, axis=1)
    out = (east - fu) + (fv[1:] - fv[:-1])
    return out / m.area.reshape((-1,) + (1,) * (out.ndim - 1))


def _grad_transport(chi, m: GaussianFVMetrics):
    """Face transports ``len * grad(chi)`` (west u-faces, v-faces with zero
    polar faces) of cell values ``chi`` (n_lat, n_lon)."""
    gu = (chi - jnp.roll(chi, 1, axis=1)) / m.dx_u[:, None] * m.len_u[:, None]
    gv_in = (chi[1:] - chi[:-1]) / m.dy_v[:, None] * m.len_v[1:-1, None]
    z = jnp.zeros_like(chi[:1])
    return gu, jnp.concatenate([z, gv_in, z], axis=0)


def poisson_solve(rhs, m: GaussianFVMetrics):
    """``chi`` with ``div(len grad chi)/area = rhs`` (rhs area-mean zero),
    area-weighted mean zero; exact (dense inverses per zonal wavenumber)."""
    rh = jnp.fft.rfft(rhs, axis=1)                    # (n_lat, n_m)
    ch = jnp.einsum("mij,jm->im", m.poisson_inv.astype(rh.dtype), rh,
                    precision="highest")      # no TF32 on GPUs
    return jnp.fft.irfft(ch, n=m.n_lon, axis=1)


def face_winds(u, v):
    """Two-cell means of cell-centre winds (n_lat, n_lon, nlev): west u-faces
    (n_lat, n_lon, nlev) and v-faces (n_lat+1, n_lon, nlev), polar faces 0."""
    uf = 0.5 * (u + jnp.roll(u, 1, axis=1))
    z = jnp.zeros_like(v[:1])
    vf = jnp.concatenate([z, 0.5 * (v[1:] + v[:-1]), z], axis=0)
    return uf, vf


class AirFluxes(NamedTuple):
    hu: jax.Array    # (n_lat, n_lon, nlev) west-face air transport [Pa m^2/s]
    hv: jax.Array    # (n_lat+1, n_lon, nlev) v-face air transport [Pa m^2/s]
    g: jax.Array     # (n_lat, n_lon, nlev+1) interface air flux [Pa/s], + down
    rbar: jax.Array  # () surface outflow per area = mean residual [Pa/s]


def consistent_air_fluxes(m: GaussianFVMetrics, uf, vf, ps_f_u, ps_f_v, dsigma,
                          A, S=None) -> AirFluxes:
    """Air fluxes whose discrete layer continuity reproduces ``A`` (n_lat,
    n_lon, nlev) [Pa/s] exactly (module docstring).  ``uf``/``vf`` face winds,
    ``ps_f_u``/``ps_f_v`` face surface pressures, ``S`` (n_lat, n_lon, nlev)
    physics air source [Pa/s] or None."""
    ds = jnp.asarray(dsigma)
    hu = ps_f_u[..., None] * uf * ds * m.len_u[:, None, None]
    hv = ps_f_v[..., None] * vf * ds * m.len_v[:, None, None]
    src = jnp.zeros_like(A) if S is None else S
    r = -jnp.sum(A + _div(hu, hv, m) - src, axis=-1)      # column residual
    w2 = m.area[:, None] * jnp.ones_like(r)
    rbar = jnp.sum(w2 * r) / jnp.sum(w2)
    chi = poisson_solve(r - rbar, m)
    cu, cv = _grad_transport(chi, m)
    # weights ds / sum(ds): the column correction removes all of r - rbar
    # also when sum(ds) < 1 (SPEEDY L7 tops out at sigma = 0.02)
    wk = ds / jnp.sum(ds)
    hu = hu + cu[..., None] * wk
    hv = hv + cv[..., None] * wk
    # layer continuity: G_{k+1/2} = G_{k-1/2} - A_k - div H_k + S_k
    inc = -(A + _div(hu, hv, m) - src)
    g = jnp.concatenate([jnp.zeros_like(inc[..., :1]), jnp.cumsum(inc, axis=-1)],
                        axis=-1)
    return AirFluxes(hu, hv, g, rbar)


def _lat_stencil(q):
    """Rows j-1, j, j+1, j+2 around each interior v-face j+1/2 (j = 0..n_lat-2)
    with the polar fold (the row beyond a pole = the boundary row shifted by
    half the longitudes)."""
    n_lon = q.shape[1]
    s = jnp.roll(q[:1], n_lon // 2, axis=1)
    n = jnp.roll(q[-1:], n_lon // 2, axis=1)
    qp = jnp.concatenate([s, q, n], axis=0)       # index shift +1
    return qp[:-3], qp[1:-2], qp[2:-1], qp[3:]


def _tracer_face_fluxes(q, air: AirFluxes, sigma_coord, m: GaussianFVMetrics):
    """Tracer transports at every face (van Leer upwind faces of ``q``)."""
    from legoesm.atmosphere.dynamics.gcm.consistent_mass_flux import (
        van_leer_vertical_flux)
    # longitude: west face of cell i (between i-1 and i)
    c = m.merged
    if c is None:
        west2, west, east = (jnp.roll(q, k, axis=1) for k in (2, 1, -1))
    else:
        west2, west, east = (jnp.take_along_axis(q, i, axis=1, mode="clip")
                             for i in (c.west2, c.west, c.east))
    qp, qn = van_leer_face_values(west2, west, q, east)
    fu = jnp.where(air.hu >= 0, air.hu * qp, air.hu * qn)
    if c is not None:
        fu = fu * c.edge
    # latitude: interior faces
    a, b, c, d = _lat_stencil(q)
    vp, vn = van_leer_face_values(a, b, c, d)
    hv_in = air.hv[1:-1]
    fv_in = jnp.where(hv_in >= 0, hv_in * vp, hv_in * vn)
    z = jnp.zeros_like(fv_in[:1])
    fv = jnp.concatenate([z, fv_in, z], axis=0)
    # sigma (positive down), the shared monotone vertical van Leer flux
    fw = van_leer_vertical_flux(q[..., None], air.g, sigma_coord)[..., 0]
    return fu, fv, fw


def _outflow(fu, fv, fw, m: GaussianFVMetrics):
    """Total outgoing transport per cell per unit area [Pa/s]."""
    a = m.area[:, None, None]
    east = jnp.roll(fu, -1, axis=1)
    out_h = (jnp.maximum(east, 0.0) + jnp.maximum(-fu, 0.0)
             + jnp.maximum(fv[1:], 0.0) + jnp.maximum(-fv[:-1], 0.0)) / a
    out_v = jnp.maximum(fw[..., 1:], 0.0) + jnp.maximum(-fw[..., :-1], 0.0)
    return out_h + out_v


def _limited_tendency(W, q, air: AirFluxes, m, sigma_coord, dt_sub, width):
    """``(dW/dt, surface flux)`` [Pa/s]: every cell's outgoing fluxes scaled
    by its positive-definite factor (one shared flux per face, scaled by its
    donor); the second is the limited tracer flux through the surface
    interface (+ down: out of the atmosphere)."""
    # reconstruct from q >= 0: a mass left negative by an infeasible physics
    # sink must not reverse a face flux against the air (W keeps its sign).
    # KNOWN DIFFERENCE from the smooth-default rule: this max and the one on
    # ``avail`` below stay hard (vote: author keep, GLM keep, codex smooth);
    # they bind only at q = 0 or on infeasible input, and the shared van Leer
    # faces they feed are a hard limiter anyway.
    fu, fv, fw = _tracer_face_fluxes(jnp.maximum(q, 0.0), air, sigma_coord, m)
    out = _cell_mean(_outflow(fu, fv, fw, m), m) * dt_sub
    avail = jnp.maximum(_cell_mean(W, m), 0.0)      # a negative mass exports nothing
    # active only where the budget can bind (grad-safe: inactive cells never
    # divide); factor 1 exactly above the C1 band
    active = avail < (1.0 + width) * out
    # 1/out**2 in the division derivative underflows to NaN for a vanishing
    # export (~1e-200 Pa of cloud tracer): the value is unchanged, and the
    # gradient is cut there (negligible, not exact)
    ratio = jnp.where(active, grad_safe_ratio(
        avail, jnp.where(active, out, 1.0),
        out > ratio_grad_floor(out.dtype)), 2.0 + width)
    s = smooth_min_c1(jnp.ones_like(ratio), ratio, width)       # <= min(1, ratio)
    s = jnp.where(active, s, 1.0)
    # donor scaling: u-faces (west face of i: donor i-1 if >0 else i)
    fu = jnp.where(fu >= 0, fu * jnp.roll(s, 1, axis=1), fu * s)
    sv_s = jnp.concatenate([s[:1], s], axis=0)    # row below face j (j-1/2 -> j-1)
    sv_n = jnp.concatenate([s, s[-1:]], axis=0)   # row above face (j)
    fv = jnp.where(fv >= 0, fv * sv_s, fv * sv_n)
    one = jnp.ones_like(s[..., :1])
    st = jnp.concatenate([one, s], axis=-1)   # donor above (downward flux)
    sb = jnp.concatenate([s, one], axis=-1)   # donor below (upward); surface
    #                                           inflow is not a cell's outflow
    fw = jnp.where(fw >= 0, fw * st, fw * sb)
    return -_div(fu, fv, m) - (fw[..., 1:] - fw[..., :-1]), fw[..., -1]


def transport_rate(q, Pi, air: AirFluxes, m: GaussianFVMetrics, sigma_coord):
    """Unlimited tracer-mass rate ``-div(q H) - delta(q G)`` [Pa/s]; a merged
    cell changes its one ``q``, so its members share the rest of the rate after
    ``q`` times their own air change like their air ``Pi``."""
    fu, fv, fw = _tracer_face_fluxes(q, air, sigma_coord, m)
    rate = -_div(fu, fv, m) - (fw[..., 1:] - fw[..., :-1])
    if m.merged is None:
        return rate
    own = q * (-_div(air.hu, air.hv, m) - (air.g[..., 1:] - air.g[..., :-1]))
    return own + _cell_mean(rate - own, m) * Pi / _cell_mean(Pi, m)


def transport_step(W: dict, Pi0, air: AirFluxes, m: GaussianFVMetrics,
                   sigma_coord, dt: float, n_sub: int,
                   width: float) -> tuple[dict, dict]:
    """Advance tracer masses ``W`` [Pa] (name -> (n_lat, n_lon, nlev)) over
    ``dt`` in ``n_sub`` forward sub-steps on the air fluxes ``air``; the air
    of sub-step s is ``Pi0`` advanced by the same fluxes (so q = W / Pi).

    Returns ``(W1, R)``: ``R`` [Pa] (name -> (n_lat, n_lon)) is the tracer
    mass that left through the surface interface over ``dt`` (+ = out of the
    atmosphere), i.e. the surface reservoir's gain: ``sum(W1 - W) = -sum(R)``
    per unit area over the globe, to round-off."""
    if int(n_sub) != n_sub or n_sub < 1:
        raise ValueError(f"n_sub must be an int >= 1, got {n_sub!r}")
    # ``width`` is STATIC (a Python number): the limiter branches on it
    # (smooth_min_c1's width == 0 hard-min case), so it cannot be traced
    if not (math.isfinite(float(width)) and float(width) >= 0.0):
        # a negative width makes ``avail < (1 + width) out`` false for every
        # cell: the donor scaling (positivity) would be switched off
        raise ValueError(f"limiter width must be finite and >= 0, got {width!r}")
    dts = dt / n_sub
    air_rate = -_div(air.hu, air.hv, m) - (air.g[..., 1:] - air.g[..., :-1])
    names = sorted(W)

    def mixed(Ws, Pi):
        """One mixing ratio per merged cell, same mass."""
        if m.merged is None:
            return tuple(Ws)
        share = Pi / _cell_mean(Pi, m)
        return tuple(_cell_mean(Wk, m) * share for Wk in Ws)

    def body(_, carry):
        Pi, Ws, Rs = carry
        new, newr = [], []
        for Wk, Rk in zip(Ws, Rs):
            dW, f_sfc = _limited_tendency(Wk, Wk / Pi, air, m, sigma_coord, dts,
                                          width)
            new.append(Wk + dts * dW)
            newr.append(Rk + dts * f_sfc)
        Pi = Pi + dts * air_rate
        return Pi, mixed(new, Pi), tuple(newr)

    R0 = tuple(jnp.zeros_like(W[k][..., 0]) for k in names)
    _, Ws, Rs = jax.lax.fori_loop(
        0, n_sub, body, (Pi0, mixed((W[k] for k in names), Pi0), R0))
    return dict(zip(names, Ws)), dict(zip(names, Rs))


def _air_export(air: AirFluxes, m: GaussianFVMetrics):
    """Outgoing air of every tracer cell per unit area [Pa/s]."""
    hu = air.hu if m.merged is None else air.hu * m.merged.edge
    return _cell_mean(_outflow(hu, air.hv, air.g, m), m)


def required_substeps(Pi0, Pi1, air: AirFluxes, m: GaussianFVMetrics, dt: float,
                      width: float):
    """Smallest sub-step count keeping every cell's air export per sub-step
    below its smallest air over the step divided by ``1 + width/2`` (the bound
    under which a uniform tracer never meets the limiter)."""
    out = _air_export(air, m) * (1.0 + 0.5 * width)
    return jnp.ceil(jnp.max(out * dt / _cell_mean(jnp.minimum(Pi0, Pi1), m)))


def max_air_outflow_fraction(Pi0, air: AirFluxes, m: GaussianFVMetrics,
                             dt: float, n_sub: int):
    """Largest fraction of a cell's air exported in one sub-step (diagnostic
    of the positivity margin: the uniform tracer stays exact below
    ``1/(1 + width/2)``)."""
    return jnp.max(_air_export(air, m) * (dt / n_sub) / _cell_mean(Pi0, m))
