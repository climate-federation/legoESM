"""Apply OMIP-2 SSS restoring to the ocean state at every timestep.

Bridges the standalone restoring kernel
(``legoesm.ocean.forcing.sss_restoring.compute_sss_restoring_flux``)
with the per-step ocean update.  Convention follows the virtual-
salt formulation:

    dS_top/dt = − (S_top − S_target) / τ_eff

with ``τ_eff`` carrying the region masks + ice gating.  The
helper applies the discrete step

    S_top_new = S_top_old + dt · dS_top/dt

clipped to the land mask so dry cells are untouched.

One variant per state layout: the lat-lon C-grid
(``apply_sss_restoring_step``), the MPAS Voronoi mesh (``..._mpas``)
and the FESOM node mesh (``..._fesom``).  They differ only in how the
surface layer and the per-cell coordinates are addressed, and in how
the updated layer is written back.  Any other grid may use the
standalone ``compute_sss_restoring_flux`` directly and assemble the
dS itself.
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

from legoesm.ocean.forcing.sss_restoring import (
    SSSRestoringConfig,
    compute_sss_restoring_flux,
)


def apply_sss_restoring_step(
    state,
    *,
    S_target: np.ndarray | jnp.ndarray,
    ice_concentration: np.ndarray | jnp.ndarray | None,
    config: SSSRestoringConfig,
    grid,
    z_coord,
    dt: float,
    lat2d_deg: np.ndarray | None = None,
    lon2d_deg: np.ndarray | None = None,
    river_runoff: np.ndarray | jnp.ndarray | None = None,
) -> object:
    """Apply one timestep of OMIP-2 SSS restoring to ``state``.

    Updates the surface-layer salinity via

        S_top_new = S_top_old + dt · dS/dt|_restore

    where ``dS/dt|_restore`` comes from
    :func:`compute_sss_restoring_flux`.  Land cells (``land_mask=0``)
    are left untouched.

    Parameters
    ----------
    state : LatLonCGridOceanState
        Current ocean state (lat-lon C-grid).  ``state.S`` is a
        ``Field`` with shape ``(n_lat, n_lon, nlev)``.
    S_target : array ``(n_lat, n_lon)``
        Climatological target SSS interpolated to the grid [PSU].
    ice_concentration : array ``(n_lat, n_lon)`` or None
        Cell ice fraction in [0, 1].  When ``None``, restoring is
        applied everywhere without ice gating — appropriate for
        ocean-only experiments without a sea-ice tile.
    config : SSSRestoringConfig
        Restoring configuration (region masks, τ, ice gate,
        flux cap).
    grid : LatLonGrid-like
        Provides ``grid.lat`` and ``grid.lon`` (radians) for the
        region-mask builder.
    z_coord : OceanZStarCoordinate / OceanPartialCellCoordinate
        Used to read ``dz_ref[0]`` for the surface-layer thickness.
    dt : float
        Time step [s].

    Returns
    -------
    new_state : LatLonCGridOceanState
        Same state with the top-layer salinity updated.
    """
    if not config.enabled:
        return state

    # Pure-JAX surface-only slice + device-side update (zero host transfers,
    # preserves _DeviceLeafGuard slice-before-convert contract and jax.grad).
    S_top = jnp.asarray(state.S.data[..., 0])
    work_dtype = S_top.dtype
    wet = jnp.asarray(state.land_mask.data) > 0.0

    # Curvilinear grids (tripole) supply true 2-D lat/lon degrees so regional
    # tau masks (Nordic/Labrador/Arctic) stay accurate in the folded north.
    if lat2d_deg is not None and lon2d_deg is not None:
        _la = jnp.asarray(lat2d_deg)
        _lo = jnp.asarray(lon2d_deg)
        if _la.ndim == 1:
            _la = _la[:, None]
        if _lo.ndim == 1:
            _lo = _lo[None, :]
        lat2d = jnp.broadcast_to(_la, S_top.shape)
        lon2d = jnp.broadcast_to(_lo, S_top.shape)
    else:
        lat_deg = jnp.degrees(jnp.asarray(grid.lat))
        lon_deg = jnp.degrees(jnp.asarray(grid.lon))
        lat2d = jnp.broadcast_to(lat_deg[:, None], S_top.shape)
        lon2d = jnp.broadcast_to(lon_deg[None, :], S_top.shape)

    ice = (jnp.zeros_like(S_top) if ice_concentration is None
           else jnp.where(wet, jnp.asarray(ice_concentration, dtype=work_dtype), 0.0))
    S_top_safe = jnp.where(wet, S_top, 35.0)
    S_tgt_safe = jnp.where(wet, jnp.asarray(S_target, dtype=work_dtype), S_top_safe)
    runoff_safe = (None if river_runoff is None
                   else jnp.where(wet, jnp.asarray(river_runoff, dtype=work_dtype), 0.0))

    out = compute_sss_restoring_flux(
        S_model_top=S_top_safe,
        S_target=S_tgt_safe,
        lat_deg=lat2d,
        lon_deg=lon2d,
        ice_concentration=ice,
        config=config,
        river_runoff=runoff_safe,
    )

    dS_dt = out["dS_dt_top"].astype(work_dtype)
    # Select result rather than multiplying by mask (avoids 0 * NaN on dry cells).
    S_top_new = jnp.where(wet, S_top + dt * dS_dt, S_top)

    S_dev = state.S.data
    if not hasattr(S_dev, "at"):
        S_dev = jnp.asarray(S_dev)
    return state._replace(
        S=state.S.replace(data=S_dev.at[..., 0].set(S_top_new.astype(S_dev.dtype))),
    )


def apply_sss_restoring_step_fesom(
    state,
    *,
    S_target: np.ndarray | jnp.ndarray,
    ice_concentration: np.ndarray | jnp.ndarray | None,
    config: SSSRestoringConfig,
    grid,
    dt: float,
    river_runoff: np.ndarray | jnp.ndarray | None = None,
) -> object:
    """Apply one timestep of OMIP-2 SSS restoring on a FESOM node mesh.

    Counterpart of :func:`apply_sss_restoring_step_mpas` for the FESOM
    facade, where the "cells" are mesh NODES:
        * ``state.S.data`` has shape ``(nod2D, nlev)``;
        * ``grid.latCell`` / ``grid.lonCell`` are 1-D ``(nod2D,)``
          arrays (radians, geographic frame).

    The write-back goes through
    :func:`legoesm.ocean.dynamics.ocean_model_fesom.with_surface_salinity`
    rather than ``with_fields``.  The latter is an analytic-IC setter that
    writes ``S_old = S``, collapsing the two tracer time levels — right for
    an initial condition, silently wrong applied every step, and it would
    not raise.

    Parameters
    ----------
    state : FesomOceanState
        ``state.S`` (``(nod2D, nlev)``) and ``state.land_mask``
        (``(nod2D,)``) are read.
    S_target : array ``(nod2D,)``
        Climatological target SSS interpolated to the mesh [PSU].
    ice_concentration : array ``(nod2D,)`` or None
        Node ice fraction in [0, 1].  None ⇒ no ice gating.
    config : SSSRestoringConfig
    grid : FesomOceanGrid
        Supplies ``latCell``/``lonCell`` and the native ``mesh``.
    dt : float

    Returns
    -------
    new_state : FesomOceanState
        With the surface salinity updated and ``S_old`` untouched.
    """
    if not config.enabled:
        return state

    # Deferred: this module is grid-generic, so a module-scope import of the
    # FESOM dynamics module would put the whole coupler import path behind a
    # backend that need not be installed.
    from legoesm.ocean.dynamics.ocean_model_fesom import with_surface_salinity

    # Pure-JAX surface-only slice + update (zero host transfers, AD-safe).
    # Gate on SURFACE-wet (node_layer_mask[:, 0]), not any-wet, so ice-shelf
    # cavity nodes with dry top layers are not restored; sanitize dry inputs
    # before the flux kernel so NaN fills cannot poison forward or jax.grad.
    S_top = jnp.asarray(state.S.data[..., 0])
    work_dtype = S_top.dtype
    wet = jnp.asarray(grid.mesh.node_layer_mask[:, 0]) > 0.0
    lat_deg = jnp.degrees(jnp.asarray(grid.latCell))
    lon_deg = jnp.degrees(jnp.asarray(grid.lonCell))
    ice = (jnp.zeros_like(S_top) if ice_concentration is None
           else jnp.where(wet, jnp.asarray(ice_concentration, dtype=work_dtype), 0.0))
    S_top_safe = jnp.where(wet, S_top, 35.0)
    S_tgt_safe = jnp.where(wet, jnp.asarray(S_target, dtype=work_dtype), S_top_safe)
    runoff_safe = (None if river_runoff is None
                   else jnp.where(wet, jnp.asarray(river_runoff, dtype=work_dtype), 0.0))

    out = compute_sss_restoring_flux(
        S_model_top=S_top_safe,
        S_target=S_tgt_safe,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        ice_concentration=ice,
        config=config,
        river_runoff=runoff_safe,
    )
    dS_dt = out["dS_dt_top"].astype(work_dtype)
    S_top_new = jnp.where(wet, S_top + dt * dS_dt, S_top)
    return with_surface_salinity(state, grid.mesh, S_top_new)


def apply_sss_restoring_step_mpas(
    state,
    *,
    S_target: np.ndarray | jnp.ndarray,
    ice_concentration: np.ndarray | jnp.ndarray | None,
    config: SSSRestoringConfig,
    mesh,
    dt: float,
    river_runoff: np.ndarray | jnp.ndarray | None = None,
) -> object:
    """Apply one timestep of OMIP-2 SSS restoring on a Voronoi mesh.

    Counterpart of :func:`apply_sss_restoring_step` for MPAS-style
    ocean states where:
        * ``state.S.data`` has shape ``(nCells, nlev)``;
        * ``mesh.latCell`` / ``mesh.lonCell`` are 1-D ``(nCells,)``
          arrays (radians).

    Parameters
    ----------
    state : MPAS-style ocean state
        ``state.S`` (``(nCells, nlev)``) and ``state.land_mask``
        (``(nCells,)``) are read; ``S`` is updated in-place via the
        NamedTuple ``_replace`` API.
    S_target : array ``(nCells,)``
        Climatological target SSS interpolated to the mesh [PSU].
    ice_concentration : array ``(nCells,)`` or None
        Cell ice fraction in [0, 1].  None ⇒ no ice gating.
    config : SSSRestoringConfig
    mesh : VoronoiMesh
    dt : float

    Returns
    -------
    new_state : same type as input
        With the surface salinity layer updated.
    """
    if not config.enabled:
        return state

    # Pure-JAX surface-only slice + update (zero host transfers, AD-safe).
    S_top = jnp.asarray(state.S.data[..., 0])
    work_dtype = S_top.dtype
    wet = jnp.asarray(state.land_mask.data) > 0.0
    lat_deg = jnp.degrees(jnp.asarray(mesh.latCell))
    lon_deg = jnp.degrees(jnp.asarray(mesh.lonCell))
    ice = (jnp.zeros_like(S_top) if ice_concentration is None
           else jnp.where(wet, jnp.asarray(ice_concentration, dtype=work_dtype), 0.0))
    S_top_safe = jnp.where(wet, S_top, 35.0)
    S_tgt_safe = jnp.where(wet, jnp.asarray(S_target, dtype=work_dtype), S_top_safe)
    runoff_safe = (None if river_runoff is None
                   else jnp.where(wet, jnp.asarray(river_runoff, dtype=work_dtype), 0.0))

    out = compute_sss_restoring_flux(
        S_model_top=S_top_safe,
        S_target=S_tgt_safe,
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        ice_concentration=ice,
        config=config,
        river_runoff=runoff_safe,
    )
    dS_dt = out["dS_dt_top"].astype(work_dtype)
    S_top_new = jnp.where(wet, S_top + dt * dS_dt, S_top)

    S_dev = state.S.data
    if not hasattr(S_dev, "at"):
        S_dev = jnp.asarray(S_dev)
    return state._replace(
        S=state.S.replace(data=S_dev.at[..., 0].set(S_top_new.astype(S_dev.dtype))),
    )
