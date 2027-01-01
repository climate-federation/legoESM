"""Native 3D FV transport operators on the lat-lon grid.

Pads halos once for all levels simultaneously, replacing the per-level
vmap approach that produced O(nlev) separate halo exchanges under
multi-GPU sharding.  PPM reconstruction is still 1D along grid lines,
but the stencil operations are applied to all levels in one pass.

All functions operate on raw jax.Array data with shape
(n_lat, n_lon, nlev), where the level axis is last.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.core.operators_fv import (ppm_edge_values,
                                       ppm_edge_values_axis0,
                                       ppm_limit)
from legoesm.grids.halo import get_halo_backend
from legoesm.grids.halo_latlon import (
    pad_halo_latlon_3d,
    pad_halo_vector_latlon_3d,
)
from legoesm.grids.latlon import LatLonGrid


# ==============================================================================
# PPM reconstruction — native 3D
# ==============================================================================

def _ppm_reconstruct_lon_3d(q_pad_h3, limiter=True):
    """PPM reconstruction in longitude for all levels at once.

    Parameters
    ----------
    q_pad_h3 : jax.Array, shape (n_lat+6, n_lon+6, nlev)
    limiter : bool

    Returns
    -------
    q_left, q_right : each shape (n_lat, n_lon+1, nlev)
    """
    # Strip latitude halo, keep longitude halo
    q = q_pad_h3[3:-3, :, :]  # (n_lat, n_lon+6, nlev)

    # axis -2 is longitude — ppm_edge_values operates here.
    # halo=3: the outermost edges are 2nd-order and are dropped, so every face
    # state (incl. the limiter on the outermost used cells) is 4th-order and
    # identical on both sides of the periodic seam and of any parallel cut.
    q_hat = ppm_edge_values(q)[:, 1:-1, :]  # (n_lat, n_lon+3, nlev)

    a_L = q_hat[:, :-1, :]   # (n_lat, n_lon+2, nlev)
    a_R = q_hat[:, 1:, :]
    q_c = q[:, 2:-2, :]      # (n_lat, n_lon+2, nlev)

    if limiter:
        a_L, a_R = ppm_limit(q_c, a_L, a_R)

    q_left = a_R[:, :-1, :]   # (n_lat, n_lon+1, nlev)
    q_right = a_L[:, 1:, :]

    return q_left, q_right


def _ppm_reconstruct_lat_3d(q_pad_h3, limiter=True):
    """PPM reconstruction in latitude for all levels at once.

    Parameters
    ----------
    q_pad_h3 : jax.Array, shape (n_lat+6, n_lon+6, nlev)
    limiter : bool

    Returns
    -------
    q_left, q_right : each shape (n_lat+1, n_lon, nlev)
    """
    # Strip longitude halo, keep latitude halo
    q = q_pad_h3[:, 3:-3, :]  # (n_lat+6, n_lon, nlev)

    # Native axis-0 sweep — the moveaxis round-trip here was the
    # LL2048@64 trace's largest compute-kernel family
    # (input_transpose_fusion, 370 us/step; codex consult 2026-08-11).
    # halo=3: the outermost edges are 2nd-order and are dropped, so every face
    # state (incl. the limiter on the outermost used cells) is 4th-order and
    # identical on both sides of the periodic seam and of any parallel cut.
    q_hat = ppm_edge_values_axis0(q)[1:-1]  # (n_lat+3, n_lon, nlev)

    a_L = q_hat[:-1, :, :]   # (n_lat+2, n_lon, nlev)
    a_R = q_hat[1:, :, :]
    q_c = q[2:-2, :, :]      # (n_lat+2, n_lon, nlev)

    if limiter:
        a_L, a_R = ppm_limit(q_c, a_L, a_R)

    q_left = a_R[:-1, :, :]   # (n_lat+1, n_lon, nlev)
    q_right = a_L[1:, :, :]

    return q_left, q_right


# ==============================================================================
# Unsplit 2D flux-form transport — native 3D
# ==============================================================================

def fv_flux_divergence_latlon_3d(
    q_3d: jax.Array, u_3d: jax.Array, v_3d: jax.Array,
    grid: LatLonGrid, limiter: bool = True,
) -> jax.Array:
    """Conservative FV flux-divergence TENDENCY at all levels.

    **Sign convention** (load-bearing, audit cycle iter-35):
    Returns the tracer tendency form ``dq/dt = -div(q · v)``,
    matching the cubed-sphere counterpart in ``operators_3d``.
    Callers that want moisture convergence use this output
    directly; callers that want the divergence quantity itself
    must explicitly negate the output.

    Parameters
    ----------
    q_3d : jax.Array, shape (n_lat, n_lon, nlev)
    u_3d, v_3d : jax.Array, shape (n_lat, n_lon, nlev)
    grid : LatLonGrid
    limiter : bool

    Returns
    -------
    jax.Array : shape (n_lat, n_lon, nlev)
        ``dq/dt = -div(q · v)`` — the tracer-advection tendency.
    """
    R = grid.radius
    dlon = grid.dlon

    if q_3d.shape[0] < 3:
        raise ValueError(f"lat-lon PPM needs n_lat >= 3 (halo=3); got {q_3d.shape[0]}.")
    # Scalar halo=3 for PPM (see _ppm_reconstruct_lon_3d); velocities need 2.
    q_pad = pad_halo_latlon_3d(q_3d, halo=3)
    u_pad, v_pad = pad_halo_vector_latlon_3d(u_3d, v_3d, halo=2)

    # --- Longitude flux ---
    q_L_lon, q_R_lon = _ppm_reconstruct_lon_3d(q_pad, limiter)  # (n_lat, n_lon+1, nlev)

    u_strip = u_pad[2:-2, :, :]  # (n_lat, n_lon+4, nlev)
    u_iface = 0.5 * (u_strip[:, 1:-2, :] + u_strip[:, 2:-1, :])  # (n_lat, n_lon+1, nlev)

    q_face_lon = jnp.where(u_iface >= 0, q_L_lon, q_R_lon)

    # Cell-row height (1D over latitude → Mercator-safe).
    hy = (grid.dy * 0.5)[:, None, None]                      # (n_lat,1,1)
    Phi_lon = u_iface * hy * q_face_lon  # (n_lat, n_lon+1, nlev)

    # --- Latitude flux ---
    q_L_lat, q_R_lat = _ppm_reconstruct_lat_3d(q_pad, limiter)  # (n_lat+1, n_lon, nlev)

    v_strip = v_pad[:, 2:-2, :]  # (n_lat+4, n_lon, nlev)
    v_iface = 0.5 * (v_strip[1:-2, :, :] + v_strip[2:-1, :, :])  # (n_lat+1, n_lon, nlev)

    q_face_lat = jnp.where(v_iface >= 0, q_L_lat, q_R_lat)

    # Band-correct v-face metric: ``grid.cos_lat_v`` is pre-sliced under
    # MPI/SPMD band decomposition (clamped to 1e-10 only at the true global
    # poles); hard-coded ±π/2 endpoints would collapse interior cut faces.
    hx_iface = R * dlon * grid.cos_lat_v[:, None, None]

    Phi_lat = v_iface * hx_iface * q_face_lat  # (n_lat+1, n_lon, nlev)

    # --- Net flux divergence ---
    net_lon = Phi_lon[:, 1:, :] - Phi_lon[:, :-1, :]   # (n_lat, n_lon, nlev)
    net_lat = Phi_lat[1:, :, :] - Phi_lat[:-1, :, :]   # (n_lat, n_lon, nlev)

    return -(net_lon + net_lat) / grid.area[:, :, None]


def fv_scalar_advection_latlon_3d(
    q_3d: jax.Array, u_3d: jax.Array, v_3d: jax.Array,
    grid: LatLonGrid, limiter: bool = True,
) -> jax.Array:
    """PPM advection of scalar at all levels (single halo pad).

    Parameters
    ----------
    q_3d : jax.Array, shape (n_lat, n_lon, nlev)
    u_3d, v_3d : jax.Array, shape (n_lat, n_lon, nlev)
    grid : LatLonGrid
    limiter : bool

    Returns
    -------
    jax.Array : shape (n_lat, n_lon, nlev)
    """
    flux_form = fv_flux_divergence_latlon_3d(q_3d, u_3d, v_3d, grid, limiter)
    div_v = -fv_flux_divergence_latlon_3d(
        jnp.ones_like(q_3d), u_3d, v_3d, grid, limiter=False)
    return flux_form + q_3d * div_v


# ==============================================================================
# C-grid PPM transport — native 3D (face-centered velocities)
# ==============================================================================

def cgrid_fv_flux_divergence_latlon_3d(
    q_3d: jax.Array,
    u_face_3d: jax.Array,
    v_face_3d: jax.Array,
    grid: LatLonGrid,
    limiter: bool = True,
    q_pad: jax.Array | None = None,
) -> jax.Array:
    """Conservative PPM flux divergence using C-grid face velocities (3D).

    Takes velocities already at faces (Arakawa C-grid staggering), skipping
    the velocity interpolation step of the cell-centered variant.
    Shared by atmosphere and ocean lat-lon C-grid dycores.

    Parameters
    ----------
    q_3d : jax.Array, shape (n_lat, n_lon, nlev)
        Scalar field at cell centers.
    u_face_3d : jax.Array, shape (n_lat, n_lon+1, nlev)
        Zonal velocity at longitude interfaces (C-grid u-points).
    v_face_3d : jax.Array, shape (n_lat+1, n_lon, nlev)
        Meridional velocity at latitude interfaces (C-grid v-points).
    grid : LatLonGrid
    limiter : bool

    Returns
    -------
    jax.Array, shape (n_lat, n_lon, nlev)
        Flux divergence tendency: dq/dt = -div(q * v).
    """
    R = grid.radius
    dlon = grid.dlon

    if q_3d.shape[0] < 3:
        raise ValueError(f"lat-lon PPM needs n_lat >= 3 (halo=3); got {q_3d.shape[0]}.")
    # Pad scalar with halo=3 for PPM reconstruction (all levels at once).
    # ``q_pad`` lets the caller supply a pre-padded field so several
    # PPM-advected scalars ride ONE grouped halo exchange (the lat-lon
    # packing work, 2026-08-04): shape must be the halo=3 fold-family
    # pad of ``q_3d`` — i.e. exactly ``pad_halo_latlon_3d(q_3d, halo=3)``.
    if q_pad is None:
        q_pad = pad_halo_latlon_3d(q_3d, halo=3)

    # --- Longitude flux ---
    q_L_lon, q_R_lon = _ppm_reconstruct_lon_3d(q_pad, limiter)  # (n_lat, n_lon+1, nlev)
    q_face_lon = jnp.where(u_face_3d >= 0, q_L_lon, q_R_lon)

    # Cell-row height (1D over latitude → Mercator-safe).
    hy = (grid.dy * 0.5)[:, None, None]                      # (n_lat,1,1)
    Phi_lon = u_face_3d * hy * q_face_lon  # (n_lat, n_lon+1, nlev)

    # --- Latitude flux ---
    q_L_lat, q_R_lat = _ppm_reconstruct_lat_3d(q_pad, limiter)  # (n_lat+1, n_lon, nlev)
    q_face_lat = jnp.where(v_face_3d >= 0, q_L_lat, q_R_lat)

    # Band-correct v-face metric (see fv_flux_divergence_latlon_3d).
    hx_iface = R * dlon * grid.cos_lat_v[:, None, None]
    Phi_lat = v_face_3d * hx_iface * q_face_lat  # (n_lat+1, n_lon, nlev)

    # --- Net flux divergence ---
    net_lon = Phi_lon[:, 1:, :] - Phi_lon[:, :-1, :]
    net_lat = Phi_lat[1:, :, :] - Phi_lat[:-1, :, :]

    return -(net_lon + net_lat) / grid.area[:, :, None]


def cgrid_fv_flux_divergence_latlon_multi_3d(
    q_list: tuple[jax.Array, ...] | list[jax.Array],
    u_face_3d: jax.Array,
    v_face_3d: jax.Array,
    grid: LatLonGrid,
    limiter: bool = True,
) -> tuple[jax.Array, ...]:
    """Conservative PPM flux divergence for multiple 3D scalars sharing ``(u, v)``.

    Precomputes face wind signs and metric-weighted fluxes once across all
    scalars (eliminating ``jnp.repeat`` copies of ``u_face_3d`` / ``v_face_3d``).
    On the local halo backend, processes each scalar separately to keep 3D
    stencil intermediates inside CPU cache; on distributed halo backends (MPI /
    SPMD), batches all scalars through a single ``pad_halo_latlon_3d`` exchange
    while still broadcasting the shared face fluxes without ``jnp.repeat``.
    """
    q_list = tuple(q_list)
    n_tr = len(q_list)
    if n_tr == 0:
        return ()
    if q_list[0].shape[0] < 3:
        raise ValueError(
            f"lat-lon PPM needs n_lat >= 3 (halo=3); got {q_list[0].shape[0]}."
        )
    common_q_dtype = jnp.result_type(*q_list)
    q_list = tuple(q.astype(common_q_dtype) for q in q_list)

    u_pos = u_face_3d >= 0
    v_pos = v_face_3d >= 0
    u_hy = u_face_3d * (grid.dy * 0.5)[:, None, None]
    v_hx = v_face_3d * (grid.radius * grid.dlon * grid.cos_lat_v[:, None, None])
    area = grid.area[:, :, None]

    if n_tr == 1 or get_halo_backend() == "local":
        out = []
        for q_3d in q_list:
            q_pad = pad_halo_latlon_3d(q_3d, halo=3)
            q_L_lon, q_R_lon = _ppm_reconstruct_lon_3d(q_pad, limiter)
            Phi_lon = u_hy * jnp.where(u_pos, q_L_lon, q_R_lon)
            q_L_lat, q_R_lat = _ppm_reconstruct_lat_3d(q_pad, limiter)
            Phi_lat = v_hx * jnp.where(v_pos, q_L_lat, q_R_lat)
            net_lon = Phi_lon[:, 1:, :] - Phi_lon[:, :-1, :]
            net_lat = Phi_lat[1:, :, :] - Phi_lat[:-1, :, :]
            out.append(-(net_lon + net_lat) / area)
        return tuple(out)

    # Distributed halo backend: ONE grouped halo exchange across all scalars
    # (preserving exact 1-message MPI/SPMD count), 4D broadcast for shared u/v.
    q_stack = jnp.stack(q_list, axis=-1)  # (n_lat, n_lon, nlev, n_tr)
    n_lat, n_lon, nlev, _ = q_stack.shape
    q_pad = pad_halo_latlon_3d(q_stack.reshape(n_lat, n_lon, nlev * n_tr), halo=3)

    q_L_lon, q_R_lon = _ppm_reconstruct_lon_3d(q_pad, limiter)
    q_L_lon = q_L_lon.reshape(n_lat, n_lon + 1, nlev, n_tr)
    q_R_lon = q_R_lon.reshape(n_lat, n_lon + 1, nlev, n_tr)
    Phi_lon = u_hy[..., None] * jnp.where(u_pos[..., None], q_L_lon, q_R_lon)

    q_L_lat, q_R_lat = _ppm_reconstruct_lat_3d(q_pad, limiter)
    q_L_lat = q_L_lat.reshape(n_lat + 1, n_lon, nlev, n_tr)
    q_R_lat = q_R_lat.reshape(n_lat + 1, n_lon, nlev, n_tr)
    Phi_lat = v_hx[..., None] * jnp.where(v_pos[..., None], q_L_lat, q_R_lat)

    net_lon = Phi_lon[:, 1:, :, :] - Phi_lon[:, :-1, :, :]
    net_lat = Phi_lat[1:, :, :, :] - Phi_lat[:-1, :, :, :]
    flux_stack = -(net_lon + net_lat) / area[..., None]
    return tuple(flux_stack[..., i] for i in range(n_tr))


def cgrid_velocity_divergence_3d(
    u_face_3d: jax.Array,
    v_face_3d: jax.Array,
    grid: LatLonGrid,
) -> jax.Array:
    """Velocity divergence from C-grid face velocities (no PPM needed).

    For q=1 the upwind face value is always 1.0, so the flux divergence
    reduces to a simple velocity divergence.  This avoids the halo pad +
    PPM reconstruction cost of calling cgrid_fv_flux_divergence_latlon_3d
    with ones.

    Returns
    -------
    jax.Array, shape (n_lat, n_lon, nlev)
    """
    R = grid.radius
    dlon = grid.dlon
    hy = (grid.dy * 0.5)[:, None, None]                      # (n_lat,1,1)
    # Band-correct v-face metric (see fv_flux_divergence_latlon_3d).
    hx_iface = R * dlon * grid.cos_lat_v[:, None, None]

    net_lon = hy * (u_face_3d[:, 1:, :] - u_face_3d[:, :-1, :])
    net_lat = hx_iface[1:, :, :] * v_face_3d[1:, :, :] - hx_iface[:-1, :, :] * v_face_3d[:-1, :, :]

    return (net_lon + net_lat) / grid.area[:, :, None]


def cgrid_fv_scalar_advection_latlon_3d(
    q_3d: jax.Array,
    u_face_3d: jax.Array,
    v_face_3d: jax.Array,
    grid: LatLonGrid,
    limiter: bool = True,
    q_pad: jax.Array | None = None,
) -> jax.Array:
    """PPM advection of scalar by C-grid face velocities (3D, advective form).

    Optimized: the div(v) term (q=1 everywhere) skips PPM reconstruction
    and halo padding, halving the transport cost vs two full PPM evaluations.

    Parameters
    ----------
    q_3d : jax.Array, shape (n_lat, n_lon, nlev)
    u_face_3d : jax.Array, shape (n_lat, n_lon+1, nlev)
    v_face_3d : jax.Array, shape (n_lat+1, n_lon, nlev)
    grid : LatLonGrid
    limiter : bool

    Returns
    -------
    jax.Array, shape (n_lat, n_lon, nlev)
    """
    flux_form = cgrid_fv_flux_divergence_latlon_3d(
        q_3d, u_face_3d, v_face_3d, grid, limiter, q_pad=q_pad,
    )
    div_v = cgrid_velocity_divergence_3d(u_face_3d, v_face_3d, grid)
    return flux_form + q_3d * div_v
