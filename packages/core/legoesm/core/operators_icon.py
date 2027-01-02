# Derived from ICON4Py (https://github.com/C2SM/icon4py)
# Copyright (c) 2022-2024, ETH Zurich and MeteoSwiss. All rights reserved.
# Used under the BSD-3-Clause license; the full notice, conditions and
# disclaimer are in ICON4PY_LICENSE in this directory.
"""ICON triangular C-grid operators (pure JAX gathers over :class:`ICONGrid`).

Each operator applies one ICON stencil-coefficient array exactly as the
reference stencil does (icon4py ``common/math/differential_operators.py`` and
``common/interpolation/stencils``); fields carry the horizontal index first and
any trailing (vertical) axes after it, e.g. ``(nCells, nlev)``.

Unstructured padding (``-1`` slots at the 12 pentagon vertices) is masked in
the gather: those slots contribute exactly 0 (never ``0 * f[0]``, so a
non-finite value at index 0 cannot leak in).
"""

from __future__ import annotations

import jax.numpy as jnp


def nsum(coef, f, idx):
    """sum_k coef[n, k] * f[idx[n, k], ...] (ICON ``neighbor_sum``)."""
    ex = (1,) * (f.ndim - 1)
    g = jnp.where((idx >= 0).reshape(idx.shape + ex), f[jnp.maximum(idx, 0)], 0.0)
    return jnp.sum(coef.reshape(coef.shape + ex).astype(f.dtype) * g, axis=1)


def nsum_pair(c1, c2, f, idx):
    """Shared-gather pair ``(nsum(c1, f, idx), nsum(c2, f, idx))``."""
    ex = (1,) * (f.ndim - 1)
    g = jnp.where((idx >= 0).reshape(idx.shape + ex), f[jnp.maximum(idx, 0)], 0.0)
    w1 = c1.reshape(c1.shape + ex).astype(f.dtype)
    w2 = c2.reshape(c2.shape + ex).astype(f.dtype)
    return jnp.sum(w1 * g, axis=1), jnp.sum(w2 * g, axis=1)


def divergence(vn, grid):
    """Cell divergence ``sum geofac_div * vn(C2E)`` (icon4py ``divergence``)."""
    return nsum(grid.geofac_div, vn, grid.c2e)


def normal_gradient(psi_c, grid):
    """Edge-normal gradient ``(psi(c1) - psi(c0)) / dual_length``."""
    inv = grid.inv_dual_edge_length.reshape((-1,) + (1,) * (psi_c.ndim - 1)).astype(psi_c.dtype)
    return inv * (psi_c[grid.e2c[:, 1]] - psi_c[grid.e2c[:, 0]])


def tangential_gradient_vertex(psi_v, grid):
    """Edge-tangential gradient of a vertex field
    ``tangent_orientation * (psi(v1) - psi(v0)) / primal_length``."""
    s = (grid.tangent_orientation * grid.inv_primal_edge_length).reshape(
        (-1,) + (1,) * (psi_v.ndim - 1)).astype(psi_v.dtype)
    return s * (psi_v[grid.e2v[:, 1]] - psi_v[grid.e2v[:, 0]])


def curl(vn, grid):
    """Vertex relative vorticity ``sum geofac_rot * vn(V2E)`` (icon4py ``compute_curl``)."""
    return nsum(grid.geofac_rot, vn, grid.v2e)


def tangential_wind(vn, grid):
    """RBF reconstruction of ``vt`` from the 4 diamond edges (``rbf_vec_coeff_e``)."""
    return nsum(grid.rbf_vec_coeff_e, vn, grid.e2c2e)


def rotation_wind(grid):
    """Edge-normal wind of a unit solid-body rotation, averaged along each
    edge (``-t . z`` of the edge vector): no divergence in any cell."""
    z = grid.vert_xyz[:, 2]
    return -grid.radius * grid.inv_primal_edge_length * grid.tangent_orientation * (
        z[grid.e2v[:, 1]] - z[grid.e2v[:, 0]])


def cell_to_edge(psi_c, grid):
    """Linear cell -> edge interpolation ``sum c_lin_e * psi(E2C)``."""
    return nsum(grid.c_lin_e, psi_c, grid.e2c)


def edge_to_cell(f_e, grid):
    """Bilinear edge -> cell interpolation ``sum e_bln_c_s * f(C2E)``."""
    return nsum(grid.e_bln_c_s, f_e, grid.c2e)


def cell_to_vertex(psi_c, grid):
    """Area-weighted cell -> vertex interpolation ``sum c_intp * psi(V2C)``."""
    return nsum(grid.c_intp, psi_c, grid.v2c)


def nabla2_cell(psi_c, grid):
    """Scalar Laplacian ``sum geofac_n2s * psi(C2E2CO)``."""
    return nsum(grid.geofac_n2s, psi_c, grid.c2e2co)


def grad_green_gauss(psi_c, grid):
    """Cell gradient (east, north) by Green-Gauss (``geofac_grg``)."""
    return nsum_pair(grid.geofac_grg_x, grid.geofac_grg_y, psi_c, grid.c2e2co)


def graddiv(vn, grid):
    """Gradient of divergence ``sum geofac_grdiv * vn(E2C2EO)``."""
    return nsum(grid.geofac_grdiv, vn, grid.e2c2eo)


def flux_average(f_e, grid):
    """Mass-conserving spatial average of an edge flux/velocity (``e_flx_avg``)."""
    return nsum(grid.e_flx_avg, f_e, grid.e2c2eo)


def rbf_vertex(vn, grid):
    """Vertex (u, v) from the 6 surrounding edges (``rbf_vec_coeff_v``)."""
    return nsum_pair(grid.rbf_vec_coeff_v1, grid.rbf_vec_coeff_v2, vn, grid.v2e)


def rbf_cell(vn, grid):
    """Cell (u, v) from the 9 edges of the neighbour cells (``rbf_vec_interpol_cell``)."""
    return nsum_pair(grid.rbf_vec_coeff_c1, grid.rbf_vec_coeff_c2, vn, grid.c2e2c2e)


def laplacian_on_edge(vn, u_vert, v_vert, grid):
    """icon4py ``laplacian_on_edge``: diamond-vertex vector Laplacian of ``vn``."""
    ex = (1,) * (vn.ndim - 1)
    px = grid.primal_normal_vert_x.reshape(grid.primal_normal_vert_x.shape + ex)
    py = grid.primal_normal_vert_y.reshape(grid.primal_normal_vert_y.shape + ex)
    vnv = u_vert[grid.e2c2v] * px + v_vert[grid.e2c2v] * py
    ilp = grid.inv_primal_edge_length.reshape((-1,) + ex)
    ivv = grid.inv_vert_vert_length.reshape((-1,) + ex)
    lap = ((vnv[:, 0] + vnv[:, 1] - 2.0 * vn) * ilp * ilp
           + (vnv[:, 2] + vnv[:, 3] - 2.0 * vn) * ivv * ivv)
    return 4.0 * lap
