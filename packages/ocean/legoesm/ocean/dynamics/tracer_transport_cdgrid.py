"""Conserving tracer transport of the cubed-sphere ocean.

The step moves heat and salt AFTER the free-surface solve, with the volumes
that solve really moved (the lat-lon ocean's scheme, on the cube's faces)::

    h_new T_new = h_old T_mid - div(V T_face) - d_k(W T_face)

* ``V`` [m^3 per step, + along the grid's i / j]: each layer's face thickness
  times the new velocity, shifted uniformly in depth so that its column sum
  is the barotropic solver's own transport.  Closed faces carry nothing.
* ``W`` [m per step, + upward]: what layer continuity needs to end on the new
  z* thickness; zero at the surface and at the bottom because the solver's
  transport IS the change of the free surface.

Global heat ``sum(area h T)`` and salt are conserved to round-off, a uniform
tracer stays uniform, and no new extrema appear (face-limited horizontal
fluxes, van Leer limited vertical ones -- the vertical default of the
lat-lon ocean; first-order upwind there mixed a 3 K wave's stratification and
created 16 % of the exchanged energy at 8 levels).  ``T_mid`` carries every
other tendency (forcing, mixing, physics) on the old thickness.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.core.operators_cdgrid import (
    center_to_dgrid_vector, cgrid_centred_transport_gain, cgrid_tracer_transport_step,
    cgrid_wet_face_masks, dgrid_to_cgrid,
)
from legoesm.grids.halo import pad_halo_4d, synchronize_cgrid_fluxes
from legoesm.ocean.dynamics.barotropic import fill_land_cells
from legoesm.ocean.vertical import (
    OceanPartialCellCoordinate, compute_layer_thickness,
    extrapolate_below_seafloor, flux_form_vertical_tracer_advection_centered,
    flux_form_vertical_tracer_advection_tvd,
)


def layer_volumes(u, v, h, wet, vol_bt, dt, cdgrid):
    """Volumes [m^3] through each layer's faces over ``dt``: velocity shear
    of ``(u, v)`` (cell centres), column sum ``vol_bt = (vol_x, vol_y)``.
    Returns ``(vx, vy, open_x, open_y)``."""
    open_x, open_y = cgrid_wet_face_masks(wet, cdgrid, exact_halo=True)
    u_c, v_c = dgrid_to_cgrid(
        *center_to_dgrid_vector(u * wet, v * wet, cdgrid), cdgrid)
    hp = pad_halo_4d(h)       # nearest-index halo: equal on both panels
    hx = jnp.minimum(hp[:, :-1, 1:-1], hp[:, 1:, 1:-1]) * open_x
    hy = jnp.minimum(hp[:, 1:-1, :-1], hp[:, 1:-1, 1:]) * open_y
    vx, vy = synchronize_cgrid_fluxes(
        dt * u_c * hx * cdgrid.dy_edge_x[..., None],
        dt * v_c * hy * cdgrid.dx_edge_y[..., None], cdgrid.n)

    def match(vol, hf, total):
        col = jnp.sum(hf, axis=-1, keepdims=True)
        share = hf / jnp.where(col > 0.0, col, 1.0)
        return vol + share * (total[..., None] - jnp.sum(vol, axis=-1, keepdims=True))
    return match(vx, hx, vol_bt[0]), match(vy, hy, vol_bt[1]), open_x, open_y


def energy_released_by_volumes(volumes, rho_prime, p_prime, depth, g, cdgrid):
    """Potential energy [J] the ``volumes`` [m^3] of :func:`layer_volumes` release,
    by column: volume times the drop of ``p'`` at constant height between the two
    cells, half to each.  ``p_prime`` from
    :func:`~legoesm.ocean.dynamics.ocean_tendency_common.column_pressure_excess`."""
    r, p, d = (pad_halo_4d(q) for q in (g * rho_prime, p_prime, depth))

    def drop(a, b):
        return p[a] - p[b] + 0.5 * (r[a] + r[b]) * (d[b] - d[a])
    inner = slice(1, -1)
    x = volumes[0] * drop((slice(None), slice(None, -1), inner), (slice(None), slice(1, None), inner))
    y = volumes[1] * drop((slice(None), inner, slice(None, -1)), (slice(None), inner, slice(1, None)))
    return 0.5 * jnp.sum(x[:, :-1] + x[:, 1:] + y[:, :, :-1] + y[:, :, 1:], axis=-1)


def transport_tracers_cdgrid(tracers, u, v, eta_old, eta_new, H, mask, vol_bt,
                             dt, grid, z_coord, cdgrid, min_water_column_m,
                             rk3=False, return_change=False):
    """Transport ``tracers`` ``(6, n, n, nlev, ntr)`` over one ocean step.

    ``rk3``: three SSP-RK3 stages (Shu & Osher 1988) with the step's own
    volumes instead of one forward-Euler step.  Every stage's thickness is
    the same combination as its content, so both invariants hold per stage.
    The stages buy stability, not order: each one moves horizontally, then
    vertically (a first-order split), with volumes fixed over the step.

    ``return_change``: ``(change, mixing, volumes)`` in place of the new tracers:
    what the step adds to them, the layer contents [tracer m] the limiters moved
    beyond the centred fluxes, which add up to zero over the ocean, and the
    volumes [m^3] through the faces.
    """
    partial_cell = isinstance(z_coord, OceanPartialCellCoordinate)
    active = z_coord.is_active.astype(u.dtype) if partial_cell else None
    wet = jnp.broadcast_to(mask[..., None], u.shape)
    wet = wet * active if partial_cell else wet
    # double precision like the free-surface solve: H + eta in fp32 rounds a
    # 1 km layer by 6e-5 m, which would enter below as a source of water
    h_old, h_new = (compute_layer_thickness(
        jnp.asarray(e, jnp.float64), jnp.asarray(H, jnp.float64), z_coord,
        min_water_column_m=min_water_column_m) * wet for e in (eta_old, eta_new))
    dh = h_new - h_old
    vx, vy, open_x, open_y = layer_volumes(u, v, h_old, wet, vol_bt, dt, cdgrid)
    nlev, ntr = tracers.shape[-2:]
    dt_safe = jnp.where(jnp.asarray(dt) != 0.0, dt, 1.0)

    def per_tracer(a):        # level axis -> interleaved (level, tracer)
        return jnp.repeat(a, ntr, axis=-1)

    def stencil(q):           # dry cells take their wet neighbours' values
        if partial_cell:
            q = jax.vmap(lambda c: extrapolate_below_seafloor(c, z_coord),
                         in_axes=-1, out_axes=-1)(q)
        return fill_land_cells(q.reshape(*q.shape[:3], -1), mask, grid)

    def euler(q, h):
        q1, h1, gain = cgrid_tracer_transport_step(
            q.reshape(*q.shape[:3], -1), per_tracer(h), per_tracer(vx),
            per_tracer(vy), per_tracer(open_x), per_tracer(open_y), cdgrid,
            q_stencil=stencil(q))
        q1, gain, h1 = q1.reshape(q.shape), gain.reshape(q.shape), h1[..., ::ntr]
        h2 = h + dh
        # upward volume through the top of each layer, summed from the bottom
        top = -jnp.cumsum((h2 - h1)[..., ::-1], axis=-1)[..., ::-1]
        w = jnp.concatenate([top, jnp.zeros_like(top[..., :1])], axis=-1) / dt_safe
        out = jax.vmap(lambda c: flux_form_vertical_tracer_advection_tvd(
            c, w, h1, dt_safe, active), in_axes=-1, out_axes=-1)(q1)
        extra = dt * (jax.vmap(lambda c: flux_form_vertical_tracer_advection_centered(
            c, w), in_axes=-1, out_axes=-1)(q1) - out) + (
                gain - cgrid_centred_transport_gain(
                    q.reshape(*q.shape[:3], -1), per_tracer(vx), per_tracer(vy), cdgrid,
                ).reshape(q.shape)) if return_change else 0.0
        # h2 q2 = (h1 q + gain) - dt out, as the change of q
        return over(gain + q * (h1 - h2)[..., None] - dt * out, h2), h2, extra

    def over(a, h):           # a / h on wet cells, 0 elsewhere
        ok = (h != 0.0)[..., None]
        return jnp.where(ok, a / jnp.where(ok, h[..., None], 1.0), 0.0)

    change, h, mixing = euler(tracers, h_old)
    if rk3:
        # each stage: content (1 - b) h_old q_old + b h q on the same blend of h
        for b in (0.25, 2.0 / 3.0):
            more, h, extra = euler(tracers + change, h)
            mixing = b * (mixing + extra)
            blend = h_old + b * (h - h_old)
            change = over(b * h[..., None] * (change + more), blend)
            h = blend
    return (change, mixing, (vx, vy)) if return_change else tracers + change
