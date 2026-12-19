"""Consistent, conservative, positive tracer transport on a Gaussian grid's cells.

Finite-volume flux-form transport of tracer MASS ``W_k = p_s dsigma_k q_k``
[Pa] on the cells of a Gaussian transform grid, DRIVEN BY A DYCORE'S OWN
DISCRETE AIR-MASS CHANGE (the SPEEDY dycore, ``speedy_pe.py``).  Built so
that a uniform tracer stays uniform to round-off (free-stream consistency)
while tracer mass changes only through the column boundary that also moves
the air (and through explicit physics sources), and q stays non-negative:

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


def gaussian_fv_metrics(grid) -> GaussianFVMetrics:
    """Cell metrics and the exact separable Poisson inverse of ``grid``."""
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
                             f64(dy_v), f64(np.stack(inv)), n_lon)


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
    ch = jnp.einsum("mij,jm->im", m.poisson_inv.astype(rh.dtype), rh)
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


def _tracer_face_fluxes(q, air: AirFluxes, sigma_coord):
    """Tracer transports at every face (van Leer upwind faces of ``q``)."""
    from legoesm.atmosphere.dynamics.gcm.consistent_mass_flux import (
        van_leer_vertical_flux)
    # longitude: west face of cell i (between i-1 and i)
    qp, qn = van_leer_face_values(jnp.roll(q, 2, axis=1), jnp.roll(q, 1, axis=1),
                                  q, jnp.roll(q, -1, axis=1))
    fu = jnp.where(air.hu >= 0, air.hu * qp, air.hu * qn)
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


def _limited_tendency(W, q, air: AirFluxes, m, sigma_coord, dt_sub, width,
                      sink=None):
    """``(dW/dt, surface flux)`` [Pa/s]: every cell's outgoing fluxes scaled
    by its positive-definite factor (one shared flux per face, scaled by its
    donor); the second is the limited tracer flux through the surface
    interface (+ down: out of the atmosphere).
    ``sink`` (>= 0, Pa/s): a physics loss of the cell this sub-step, reserved
    from the donor budget first (so W stays >= 0 whenever the physics' own
    sink fits in W)."""
    # reconstruct from q >= 0: a deficit left by an infeasible sink must not
    # reverse a face flux against the air (W keeps its signed deficit).
    # KNOWN DIFFERENCE from the smooth-default rule: this max and the one on
    # ``avail`` below stay hard (vote: author keep, GLM keep, codex smooth);
    # they bind only at q = 0 or on infeasible input, and the shared van Leer
    # faces they feed are a hard limiter anyway.
    fu, fv, fw = _tracer_face_fluxes(jnp.maximum(q, 0.0), air, sigma_coord)
    out = _outflow(fu, fv, fw, m) * dt_sub
    avail = W if sink is None else W - sink.astype(jnp.result_type(W, sink)) * dt_sub
    # a physics sink larger than the mass left is infeasible input: the cell
    # then exports nothing (factor 0) instead of a sign-reversed flux; the
    # deficit stays visible as negative W (the physics' own budget error)
    avail = jnp.maximum(avail, 0.0)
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


def transport_rate(q, air: AirFluxes, m: GaussianFVMetrics, sigma_coord):
    """Unlimited tracer-mass rate ``-div(q H) - delta(q G)`` [Pa/s]."""
    fu, fv, fw = _tracer_face_fluxes(q, air, sigma_coord)
    return -_div(fu, fv, m) - (fw[..., 1:] - fw[..., :-1])


def transport_step(W: dict, Pi0, air: AirFluxes, m: GaussianFVMetrics,
                   sigma_coord, dt: float, n_sub: int, width: float,
                   source: dict | None = None, air_source=None,
                   composition_source=None) -> tuple[dict, dict, jax.Array]:
    """Advance tracer masses ``W`` [Pa] (name -> (n_lat, n_lon, nlev)) over
    ``dt`` in ``n_sub`` forward sub-steps on the air fluxes ``air``; the air
    of sub-step s is ``Pi0`` advanced by the same fluxes (so q = W / Pi).
    ``source``: per-tracer mass source [Pa/s] (physics), added each sub-step
    (its negative part reserved from the limiter's donor budget);
    ``air_source`` the air's [Pa/s] (all of it); ``composition_source``
    [Pa/s] the part of it that carries every tracer at its CURRENT mixing
    ratio (an explicit air source of local composition), applied as
    ``q * composition_source`` each sub-step.

    Returns ``(W1, R)``: ``R`` [Pa] (name -> (n_lat, n_lon)) is the tracer
    mass that left through the surface interface over ``dt`` (+ = out of the
    atmosphere), i.e. the surface reservoir's gain: with ``source`` the only
    other exchange, ``sum(W1 - W) = sum(source) dt - sum(R)`` per unit area
    over the globe, to round-off.

    ``deficit`` (third return) [Pa]: the largest amount by which a cell's
    physics sink over a sub-step exceeded the (non-negative part of the)
    tracer mass it held at that sub-step; 0 when every sink fits, NaN if any
    input was.  A positive deficit means the update is INFEASIBLE (the sink,
    e.g. computed by lagged physics, removes more than the inventory being
    advanced) and W1 went negative there: the caller must refuse the update
    (no clipping: the deficit is the physics' budget error)."""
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
    if air_source is not None:
        air_rate = air_rate + air_source
    names = sorted(W)
    W0 = W

    def body(_, carry):
        Pi, Ws, Rs, deficit = carry
        new, newr = [], []
        for k, Wk, Rk in zip(names, Ws, Rs):
            q = Wk / Pi
            src = None if source is None else source.get(k)
            if composition_source is not None:
                c = q * composition_source
                src = c if src is None else src + c
            sink = None if src is None else jnp.maximum(-src, 0.0)
            if sink is not None:
                # feasibility of the sink against the inventory advanced NOW
                # (NaN-propagating: a NaN is never "feasible").  A round-off-
                # negative W left by the limiter (~1e-14 relative) in a cell
                # without a sink is not a sink deficit, nor is a sink that
                # drains the cell exactly up to the round-off accumulated
                # over the sub-steps (n_sub updates of an inventory of at
                # most |W0| + n_sub sink dts: 8 n_sub ulp of that).
                # in the inventory update's precision (not the source's):
                # the update adds the promoted source times dts
                wdt = jnp.result_type(Wk, sink)
                take = sink.astype(wdt) * dts
                eps = jnp.finfo(wdt).eps
                tol = 8.0 * n_sub * eps * (jnp.abs(W0[k]) + n_sub * take)
                deficit = jnp.maximum(deficit, jnp.max(
                    take - jnp.maximum(Wk, 0.0) - tol))
            dW, f_sfc = _limited_tendency(Wk, q, air, m, sigma_coord, dts, width,
                                          sink)
            if src is not None:
                dW = dW + src
            new.append(Wk + dts * dW)
            newr.append(Rk + dts * f_sfc)
        return Pi + dts * air_rate, tuple(new), tuple(newr), deficit

    R0 = tuple(jnp.zeros_like(W[k][..., 0]) for k in names)
    _, Ws, Rs, deficit = jax.lax.fori_loop(
        0, n_sub, body,
        (Pi0, tuple(W[k] for k in names), R0, jnp.zeros((), Pi0.dtype)))
    # a non-finite inventory (any tracer, source or not) is never feasible:
    # the deficit is NaN so step() refuses it
    for Wk in Ws:
        deficit = jnp.where(jnp.all(jnp.isfinite(Wk)), deficit, jnp.nan)
    return dict(zip(names, Ws)), dict(zip(names, Rs)), deficit


def required_substeps(Pi0, Pi1, air: AirFluxes, m: GaussianFVMetrics, dt: float,
                      width: float, composition_source=None):
    """Smallest sub-step count keeping every cell's air export per sub-step,
    plus a local-composition air sink (which a uniform tracer pays), below its
    smallest air
    over the step divided by ``1 + width/2`` (the bound under which a uniform
    tracer never meets the limiter)."""
    out = _outflow(air.hu, air.hv, air.g, m) * (1.0 + 0.5 * width)
    if composition_source is not None:
        out = out + jnp.maximum(-composition_source, 0.0)
    return jnp.ceil(jnp.max(out * dt / jnp.minimum(Pi0, Pi1)))


def max_air_outflow_fraction(Pi0, air: AirFluxes, m: GaussianFVMetrics,
                             dt: float, n_sub: int):
    """Largest fraction of a cell's air exported in one sub-step (diagnostic
    of the positivity margin: the uniform tracer stays exact below
    ``1/(1 + width/2)``)."""
    out = _outflow(air.hu, air.hv, air.g, m)
    return jnp.max(out * (dt / n_sub) / Pi0)
