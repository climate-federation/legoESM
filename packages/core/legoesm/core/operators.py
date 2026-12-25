"""Discrete differential operators on the cubed-sphere grid.

All operators are pure functions (no side effects) operating on JAX arrays.
They are compatible with jit, grad, vmap, and scan.

Use ``operators_cdgrid`` for cubed-sphere gradients and flux divergences.
The retired collocated gradient/divergence assumed perpendicular grid axes.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.halo import pad_halo, pad_halo_vector, get_halo_backend


def _pad_vector(u, v, grid):
    """Pad vector field with duogrid-aware halo exchange."""
    dg = getattr(grid, 'duogrid', None)
    offsets = None if dg is not None else grid.halo_interp_offsets
    return pad_halo_vector(
        u, v,
        grid.cos_angle, grid.sin_angle,
        grid.cos_angle_padded, grid.sin_angle_padded,
        interp_offsets=offsets, duogrid=dg,
    )


# ==============================================================================
# Vorticity and compact scalar diffusion
# ==============================================================================


def curl_z(u_field: Field, v_field: Field, grid: CubedSphereGrid) -> Field:
    """Compute the vertical component of curl (vorticity).

    vorticity = dv/dx - du/dy (in grid-aligned coordinates)

    Uses vector halo exchange for proper boundary treatment.

    Parameters
    ----------
    u_field, v_field : Field
        Vector components at cell centers, shape (6, n, n).
    grid : CubedSphereGrid
        The grid.

    Returns
    -------
    Field : Relative vorticity, shape (6, n, n).
    """
    u = u_field.data
    v = v_field.data

    # Pad vector components with proper rotation (using precomputed trig)
    u_pad, v_pad = _pad_vector(u, v, grid)

    # Orthogonal-curvilinear finite-volume form:
    # zeta = (1/area) * [d(v*h_y)/di - d(u*h_x)/dj] / 2
    # with h_x = dx/2, h_y = dy/2 on the local (padded) stencil.
    vort_x = v_pad * grid.hy_ext
    vort_y = u_pad * grid.hx_ext

    d_vort_x = vort_x[:, 2:, 1:-1] - vort_x[:, :-2, 1:-1]
    d_vort_y = vort_y[:, 1:-1, 2:] - vort_y[:, 1:-1, :-2]

    vort_data = (d_vort_x - d_vort_y) / (2.0 * grid.area)

    return Field(data=vort_data, name="vorticity", dims=u_field.dims,
                 units="1/s", staggering="cell")


def laplacian_compact(data: jax.Array, grid: CubedSphereGrid) -> jax.Array:
    """Compact-stencil Laplacian that resolves the 2Δx checkerboard mode.

    Uses ``(f[i+1] - 2f[i] + f[i-1]) / (dx/2)²`` — the standard
    second-difference that sees all modes, including the odd-even
    checkerboard missed by a centered first-difference composition.

    Parameters
    ----------
    data : jax.Array, shape (6, n, n)
        Scalar field on the cubed-sphere.
    grid : CubedSphereGrid
        The grid with metric terms.

    Returns
    -------
    jax.Array : ∇²f, shape (6, n, n)
    """
    dg = getattr(grid, 'duogrid', None)
    offsets = None if dg is not None else grid.halo_interp_offsets
    padded = pad_halo(data, interp_offsets=offsets, duogrid=dg)

    # Compact second differences using ADJACENT cells:
    # d²f/dx² ≈ (f[i+1] - 2*f[i] + f[i-1]) / (dx/2)²
    # In the padded array: i+1 → [:,2:,1:-1], i → [:,1:-1,1:-1], i-1 → [:,:-2,1:-1]
    interior = padded[:, 1:-1, 1:-1]  # = data (the original field)
    hx_sq = (grid.dx / 2.0) ** 2  # single-cell width squared
    hy_sq = (grid.dy / 2.0) ** 2

    d2f_dx2 = (padded[:, 2:, 1:-1] - 2.0 * interior + padded[:, :-2, 1:-1]) / hx_sq
    d2f_dy2 = (padded[:, 1:-1, 2:] - 2.0 * interior + padded[:, 1:-1, :-2]) / hy_sq

    return d2f_dx2 + d2f_dy2


# ==============================================================================
# Global integrals (for conservation)
# ==============================================================================

def global_integral(field: Field, grid: CubedSphereGrid) -> jax.Array:
    """Compute the area-weighted global integral of a field.

    integral = sum(field * area) over all cells.

    Supports three execution modes:

    - **Single device**: plain ``jnp.sum``.
    - **Multi-device (JAX SPMD)**: ``jax.lax.psum`` across the device
      mesh for correct cross-device reduction.
    - **MPI distributed**: ``allreduce(SUM)`` via ``mpi4jax``.

    Parameters
    ----------
    field : Field
        Scalar field at cell centers, shape (6, n, n).
    grid : CubedSphereGrid
        The grid with cell areas.

    Returns
    -------
    scalar : The global integral.
    """
    from legoesm.core.conservation import (
        conservation_accumulator, shard_invariant_cube_face_sum,
        cube_faces_are_whole_on_shards,
    )
    acc = conservation_accumulator()
    prod = field.data.astype(acc) * grid.area.astype(acc)

    if is_distributed():
        # iter-169: deferred import (avoids eager top-level
        # cross-package import per CLAUDE.md "Audit lessons —
        # 2026-05-03 cycle" — and fixes the F821 lint failure
        # that the previous code path would hit at runtime as
        # NameError).
        from legoesm.parallel.reductions import global_sum_mpi
        return global_sum_mpi(jnp.sum(prod))

    # Shard-count-invariant reduction for the cube face axis (issue #852): a
    # face-sharded jnp.sum reduces per-shard then all-reduces, and float32 is
    # non-associative, so the bare sum depends on the device count and diverges
    # from single-device — which the mass fixer amplifies.  The shared helper
    # reduces each whole face then combines the 6 partials in a fixed order, so
    # the integral is bit-identical across single-device and every whole-face
    # sharding.  Gated on the cube face axis (leading dim 6) AND a whole-face
    # decomposition (a (6,kt,kt) tiled mesh splits faces → not invariant); a
    # non-cube grid keeps the plain sum.
    if (prod.shape[0] == 6 and prod.ndim >= 3
            and cube_faces_are_whole_on_shards()):
        return shard_invariant_cube_face_sum(prod)
    return jnp.sum(prod)


def is_distributed() -> bool:
    """Check if the MPI halo backend is active."""
    return get_halo_backend() == "mpi"


def global_mean(field: Field, grid: CubedSphereGrid) -> jax.Array:
    """Compute the area-weighted global mean of a field."""
    return global_integral(field, grid) / grid.total_area
