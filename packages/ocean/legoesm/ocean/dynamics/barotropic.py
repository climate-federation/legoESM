"""Coastal Neumann fill shared by cubed-sphere ocean dynamics and mixing.

The callerless A-grid barotropic solver was retired in issue #3031.
The production cube ocean uses the FV3 duo barotropic solver.
"""

from __future__ import annotations

import jax.numpy as jnp

from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.halo import pad_halo, pad_halo_4d


def fill_land_cells(
    field: jnp.ndarray,
    mask: jnp.ndarray,
    grid: CubedSphereGrid,
    n_passes: int = 3,
) -> jnp.ndarray:
    """Replace land values with ocean-neighbor average (zero-gradient BC).

    For each land cell (mask < 0.5) that has at least one ocean neighbor,
    set its value to the area-unweighted mean of ocean neighbors.  This
    removes the sharp jump between physical ocean values and masked zeros
    that would otherwise produce spurious pressure gradients and diffusive
    fluxes at the coastline.

    Multiple passes propagate through consecutive land cells (e.g. narrow
    land strips 2-3 cells wide between ocean basins), matching the
    lat-lon solver's 3-pass approach.

    Accepts both 2D-spatial ``(6, n, n)`` and 3D-with-levels
    ``(6, n, n, nlev)`` ``field`` inputs.  For 4D the field halo uses
    ``pad_halo_4d`` so all levels share one MPI exchange — replacing the
    prior ``vmap``-over-levels at the call site that issued ``nlev``
    separate halo MPI exchanges per pass.  ``mask`` is 2D in both cases.

    Parameters
    ----------
    field : array, shape (6, n, n) or (6, n, n, nlev)
    mask  : array, shape (6, n, n), 1 = ocean, 0 = land
    grid  : CubedSphereGrid
    n_passes : int
        Number of fill passes (default 3).

    Returns
    -------
    field_filled : array, same shape as ``field``; ocean cells unchanged,
        coastal land cells filled with ocean-neighbour average.
    """
    is_4d = field.ndim == 4
    pad_field = pad_halo_4d if is_4d else pad_halo

    def _bcast(m):
        # 2D mask quantity → broadcast trailing axis for 4D field path.
        return m[..., None] if is_4d else m

    filled = field
    effective_mask = mask
    for _ in range(n_passes):
        f_pad = pad_field(filled, interp_offsets=grid.halo_interp_offsets)
        # Binary {0,1} mask must NOT be interpolated — Lagrange
        # interpolation produces fractional values (0.3-0.7) at face
        # boundaries, corrupting the neighbor-count logic.
        m_pad = pad_halo(effective_mask, interp_offsets=None)

        # 4-connected neighbour stencil — slicing patterns drop axes 1, 2
        # and keep any trailing nlev axis implicit.
        f_w = f_pad[:, 2:, 1:-1]
        f_e = f_pad[:, :-2, 1:-1]
        f_n = f_pad[:, 1:-1, 2:]
        f_s = f_pad[:, 1:-1, :-2]
        m_w = m_pad[:, 2:, 1:-1]
        m_e = m_pad[:, :-2, 1:-1]
        m_n = m_pad[:, 1:-1, 2:]
        m_s = m_pad[:, 1:-1, :-2]

        nbr_sum = (
            f_w * _bcast(m_w)
            + f_e * _bcast(m_e)
            + f_n * _bcast(m_n)
            + f_s * _bcast(m_s)
        )
        nbr_count = m_w + m_e + m_n + m_s        # (6, n, n)
        nbr_avg = nbr_sum / jnp.maximum(_bcast(nbr_count), 1.0)

        is_land = mask < 0.5                     # (6, n, n)
        has_ocean_nbr = nbr_count > 0.0          # (6, n, n)
        cond_2d = is_land & has_ocean_nbr        # (6, n, n)
        filled = jnp.where(_bcast(cond_2d), nbr_avg, filled)
        # Expand effective mask so next pass can propagate further
        effective_mask = jnp.where(cond_2d, 1.0, effective_mask)

    return jnp.where(_bcast(mask > 0.5), field, filled)
