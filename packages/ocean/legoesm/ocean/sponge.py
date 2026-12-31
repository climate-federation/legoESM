"""Sponge layer relaxation for ocean models.

Provides a ``SpongeForcing`` container and utilities for computing
spatially varying relaxation coefficients.  Sponge layers nudge the
model state toward a reference profile near domain boundaries, damping
wave reflections and preventing wall instabilities in channel
experiments (standard practice in MITgcm RBCS, MOM6 ALE_sponge).

The relaxation is applied as a tendency::

    dT/dt += gamma(x,y) * (T_ref(x,y,z) - T)

where gamma [1/s] ramps from zero in the interior to 1/tau at the
boundary.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np


class SpongeForcing(NamedTuple):
    """Sponge layer relaxation fields.

    Parameters
    ----------
    gamma : array
        Relaxation rate [1/s].  Either HORIZONTAL — shape
        ``(n_lat, n_lon)`` for lat-lon or ``(nCells,)`` for MPAS,
        broadcast over the vertical — or FULL-RANK per-cell — shape
        ``(n_lat, n_lon, nlev)`` / ``(nCells, nlev)`` for z-varying /
        partial-column restoring zones (e.g. the Veros north_atlantic
        ``rest_tscl(x, y, z)`` field).  Zero in the interior, ramping
        to ``1/tau`` near boundaries.  A full-rank gamma supports
        TRACER relaxation only (``u_ref``/``v_ref`` must be None: the
        momentum sponge interpolates gamma to velocity faces, which is
        defined for the horizontal form only).
    T_ref : array
        Reference temperature, same shape as the model T field.
    S_ref : array
        Reference salinity, same shape as the model S field.
    u_ref : array or None
        Reference u velocity (optional).
    v_ref : array or None
        Reference v velocity (optional, not used for MPAS edge velocity).
    nemo_kt : int or None
        NEMO step whose time-interpolated target is stored in ``T_ref`` and
        ``S_ref``.  ``None`` for ordinary, time-independent sponge forcing.
        The ORCA2 L6 card stamps this field and refuses a missing or stale
        target before entering the compiled model step.
    """
    gamma: jnp.ndarray
    T_ref: jnp.ndarray
    S_ref: jnp.ndarray
    u_ref: jnp.ndarray | None = None
    v_ref: jnp.ndarray | None = None
    nemo_kt: int | None = None
    # Open lateral boundaries of a regional lat-lon run (OpenBoundaryData of
    # dynamics/open_boundary_latlon.py); None keeps every side a wall.
    open_boundary: object | None = None
    # Laplacian sponge viscosity [m2/s] at cell centres, (n_lat, n_lon), added to
    # the OM4p25 lateral friction next to open sides (CROCO SPONGE_VIS2,
    # set_nudgcof.F); None adds nothing.
    visc2: jnp.ndarray | None = None


def compute_sponge_gamma(
    lat_deg: np.ndarray,
    lat_south: float,
    lat_north: float,
    width_deg: float = 2.0,
    timescale_days: float = 1.0,
) -> np.ndarray:
    """Quadratic sponge ramp as a function of latitude — the shared kernel.

    Ramp from 0 in the interior to ``1/tau`` at the south/north walls and
    ``1/tau`` beyond them (a global mesh has sea there), with south taking
    precedence in the (degenerate) overlap. Works on any-shaped
    ``lat_deg`` array; the grid-specific wrappers below supply the latitudes.

    Parameters
    ----------
    lat_deg : ndarray
        Latitudes [degrees], any shape.
    lat_south, lat_north : float
        Domain boundaries [degrees].
    width_deg : float
        Sponge zone width [degrees].
    timescale_days : float
        Relaxation e-folding timescale [days].

    Returns
    -------
    gamma : ndarray, same shape as ``lat_deg``
        Relaxation coefficient [1/s].
    """
    lat_deg = np.asarray(lat_deg, dtype=np.float64)
    tau = timescale_days * 86400.0
    # 0 beyond the wall: the ramp would grow on, to 49/tau at the pole for a
    # wall at 60 degrees and a width of 5 (#3556).
    dist_south = np.maximum(lat_deg - lat_south, 0.0)
    dist_north = np.maximum(lat_north - lat_deg, 0.0)
    # Nested where reproduces the original ``if south elif north`` precedence.
    return np.where(
        dist_south < width_deg,
        (1.0 - dist_south / width_deg) ** 2 / tau,
        np.where(
            dist_north < width_deg,
            (1.0 - dist_north / width_deg) ** 2 / tau,
            0.0,
        ),
    )


def compute_sponge_gamma_latlon(
    grid,
    lat_south: float,
    lat_north: float,
    width_deg: float = 2.0,
    timescale_days: float = 1.0,
) -> np.ndarray:
    """Sponge relaxation coefficient on a lat-lon or tripole grid, shape
    ``(n_lat, n_lon)``. Thin wrapper over :func:`compute_sponge_gamma`: a tripole
    grid's ``lat`` is a zonal mean, so there each cell's own ``lat_T`` counts."""
    lat = np.asarray(getattr(grid, "lat_T", grid.lat))
    if lat.ndim == 1:
        lat = lat[:, None]
    return np.broadcast_to(
        compute_sponge_gamma(
            np.degrees(lat), lat_south, lat_north, width_deg, timescale_days),
        (grid.n_lat, grid.n_lon),
    ).copy()


def compute_sponge_gamma_mpas(
    mesh,
    lat_south: float,
    lat_north: float,
    width_deg: float = 2.0,
    timescale_days: float = 1.0,
) -> np.ndarray:
    """Sponge relaxation coefficient on an MPAS Voronoi mesh, shape
    ``(nCells,)``. Thin wrapper over :func:`compute_sponge_gamma`."""
    lat_deg = np.degrees(np.asarray(mesh.latCell))
    return compute_sponge_gamma(
        lat_deg, lat_south, lat_north, width_deg, timescale_days,
    )
