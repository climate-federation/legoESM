"""TRiSK discrete operators on Voronoi (MPAS-style) meshes.

All operators from Ringler et al. (2010) for arbitrarily-structured
C-grids. Uses JAX scatter-gather operations (no Python loops) for
full JIT and autodiff compatibility.

References
----------
- Ringler, T. D., Thuburn, J., Klemp, J. B., & Skamarock, W. C. (2010).
  A unified approach to energy conservation and potential vorticity dynamics
  for arbitrarily-structured C-grids. J. Comput. Phys., 229(9), 3065-3090.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np


# ============================================================================
# Unrolled gather-reduce helpers (zero intermediate stencil buffers)
# ============================================================================

def _gather_weighted_sum(arr, idx, weights):
    """Unrolled ``sum_k weights[k] * arr[idx[k]]`` along static axis 0 of ``idx``.

    Unrolling the small fixed stencil dimension (3, 6, or 10–12) lets XLA fuse
    the indirect gathers directly into a single register-accumulating kernel
    instead of materializing a ``(maxEdges, nTarget, nlev, ...)`` intermediate
    buffer in memory.
    """
    extra = (None,) * (arr.ndim - 1)
    acc = weights[0][(slice(None),) + extra] * arr[idx[0]]
    for k in range(1, idx.shape[0]):
        acc = acc + weights[k][(slice(None),) + extra] * arr[idx[k]]
    return acc


def _gather_weighted_sum_pair(arr1, arr2, idx, weights):
    """Simultaneous unrolled weighted sums of two arrays sharing ``(idx, weights)``."""
    extra = (None,) * (arr1.ndim - 1)
    w0 = weights[0][(slice(None),) + extra]
    i0 = idx[0]
    acc1 = w0 * arr1[i0]
    acc2 = w0 * arr2[i0]
    for k in range(1, idx.shape[0]):
        wk = weights[k][(slice(None),) + extra]
        ik = idx[k]
        acc1 = acc1 + wk * arr1[ik]
        acc2 = acc2 + wk * arr2[ik]
    return acc1, acc2


# ============================================================================
# Primary operators
# ============================================================================

def divergence_cell(u_edge, mesh):
    """Divergence at cell centers (Ringler 2010, Eq. 21).

    div(c) = (1/A_c) * Σ_e n_{e,c} * u_e * l_e

    where n_{e,c} = edgeSignOnCell, l_e = dvEdge.

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
        Normal velocity at edges.
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nCells,)
    """

    # edgesOnCell: (maxEdges, nCells)
    eoc = mesh.edgesOnCell  # (maxEdges, nCells)
    sign = mesh.edgeSignOnCell  # (maxEdges, nCells)

    # Mask invalid entries
    mask = (eoc >= 0).astype(u_edge.dtype)  # (maxEdges, nCells)

    # Gather edge values and dvEdge
    eoc_safe = jnp.maximum(eoc, 0)  # clamp for safe indexing
    weights = sign * mesh.dvEdge[eoc_safe] * mask  # (maxEdges, nCells)

    # Sum contributions
    div = _gather_weighted_sum(u_edge, eoc_safe, weights) / mesh.areaCell  # (nCells,)
    return div


def gradient_edge(phi_cell, mesh):
    """Gradient at edges (Ringler 2010, Eq. 22).

    grad(e) = (phi[cell2] - phi[cell1]) / dcEdge

    Parameters
    ----------
    phi_cell : jax.Array, shape (nCells,)
        Scalar field at cell centers.
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    c1 = mesh.cellsOnEdge[0]  # (nEdges,)
    c2 = mesh.cellsOnEdge[1]  # (nEdges,)
    return (phi_cell[c2] - phi_cell[c1]) / mesh.dcEdge


def curl_vertex(u_edge, mesh):
    """Curl (relative vorticity) at vertices (Ringler 2010, Eq. 23).

    curl(v) = (1/A_v) * Σ_e t_{e,v} * u_e * d_e

    where t_{e,v} = edgeSignOnVertex, d_e = dcEdge.

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
        Normal velocity at edges.
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices,)
    """

    eov = mesh.edgesOnVertex  # (vertexDegree, nVertices)
    sign = mesh.edgeSignOnVertex  # (vertexDegree, nVertices)

    mask = (eov >= 0).astype(u_edge.dtype)
    eov_safe = jnp.maximum(eov, 0)
    weights = sign * mesh.dcEdge[eov_safe] * mask

    curl = _gather_weighted_sum(u_edge, eov_safe, weights) / mesh.areaTriangle
    return curl


def tangential_velocity(u_edge, mesh):
    """Tangential velocity reconstruction (Ringler 2010, Eq. 24).

    v_t(e) = Σ_{e'} w(e,e') * u(e')

    Uses Thuburn et al. (2009) weights for energy conservation.

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    eoe = mesh.edgesOnEdge  # (maxEdges2, nEdges)
    woe = mesh.weightsOnEdge  # (maxEdges2, nEdges)

    mask = (eoe >= 0).astype(u_edge.dtype)
    eoe_safe = jnp.maximum(eoe, 0)

    weights = woe * mask
    vt = _gather_weighted_sum(u_edge, eoe_safe, weights)
    return vt


# ============================================================================
# Cell-to-edge interpolation
# ============================================================================

def cell_to_edge_avg(phi_cell, mesh):
    """Interpolate a cell-centered scalar to edges by simple averaging.

    phi_edge = (phi[cell1] + phi[cell2]) / 2

    Parameters
    ----------
    phi_cell : jax.Array, shape (nCells, ...) or (nCells,)
        Scalar field at cell centers.
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, ...) or (nEdges,)
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    return 0.5 * (phi_cell[c1] + phi_cell[c2])


def edge_thickness(h_cell, mesh):
    """Thickness at edges by simple averaging (Ringler 2010, Eq. 52).

    h_edge = (h[cell1] + h[cell2]) / 2

    Parameters
    ----------
    h_cell : jax.Array, shape (nCells,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    return cell_to_edge_avg(h_cell, mesh)


def vertex_thickness(h_cell, mesh):
    """Thickness at vertices via kite-area-weighted average.

    h_vertex(v) = Σ_k kiteArea(k,v) * h[cellsOnVertex(k,v)] / areaTriangle(v)

    Parameters
    ----------
    h_cell : jax.Array, shape (nCells,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices,)
    """
    cov = mesh.cellsOnVertex  # (vertexDegree, nVertices)
    ka = mesh.kiteAreasOnVertex  # (vertexDegree, nVertices)

    mask = (cov >= 0).astype(h_cell.dtype)
    cov_safe = jnp.maximum(cov, 0)

    weights = ka * mask
    h_v = _gather_weighted_sum(h_cell, cov_safe, weights) / mesh.areaTriangle
    return h_v


# ============================================================================
# Kinetic energy and potential vorticity
# ============================================================================

def kinetic_energy_cell(u_edge, mesh):
    """Kinetic energy at cell centers (Ringler 2010, Eq. 63).

    KE(c) = (1/(2*A_c)) * Σ_e (A_e/2) * u_e²

    where A_e = dcEdge * dvEdge is the edge "area".

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nCells,)
    """
    eoc = mesh.edgesOnCell  # (maxEdges, nCells)
    mask = (eoc >= 0).astype(u_edge.dtype)
    eoc_safe = jnp.maximum(eoc, 0)

    u_sq = u_edge ** 2  # (nEdges,) — square once before gather
    weights = 0.25 * (mesh.dcEdge[eoc_safe] * mesh.dvEdge[eoc_safe]) * mask

    ke = _gather_weighted_sum(u_sq, eoc_safe, weights) / mesh.areaCell
    return ke


def potential_vorticity_vertex(u_edge, h_cell, f_vertex, mesh):
    """Potential vorticity at vertices (Ringler 2010, Eq. 34).

    q(v) = (curl(u)(v) + f(v)) / h_vertex(v)

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    h_cell : jax.Array, shape (nCells,)
    f_vertex : jax.Array, shape (nVertices,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices,)
    """
    zeta = curl_vertex(u_edge, mesh)
    h_v = vertex_thickness(h_cell, mesh)
    # Guard against division by zero
    h_v_safe = jnp.maximum(h_v, 1e-10)
    return (zeta + f_vertex) / h_v_safe


def pv_edge(q_vertex, mesh):
    """PV at edges: simple average of the two adjacent vertices.

    Parameters
    ----------
    q_vertex : jax.Array, shape (nVertices,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    v0 = mesh.verticesOnEdge[0]  # (nEdges,)
    v1 = mesh.verticesOnEdge[1]
    return 0.5 * (q_vertex[v0] + q_vertex[v1])


# ============================================================================
# PV flux terms
# ============================================================================

def pv_flux_energy_conserving(u_edge, h_cell, q_vertex, mesh):
    """Energy-conserving PV flux (Ringler 2010, Eq. 49).

    F_q(e) = Σ_{e'} w(e,e') * ½(q_e(e) + q_e(e')) * h_edge(e') * u(e')

    The PV must be the symmetric pair average (MPAS ``workpv``); a
    one-sided ``q_e(e')`` breaks the skew-symmetry that cancels the
    Coriolis work.

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    h_cell : jax.Array, shape (nCells,)
    q_vertex : jax.Array, shape (nVertices,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    h_e = edge_thickness(h_cell, mesh)
    q_e = pv_edge(q_vertex, mesh)

    eoe = mesh.edgesOnEdge  # (maxEdges2, nEdges)
    woe = mesh.weightsOnEdge  # (maxEdges2, nEdges)
    mask = (eoe >= 0).astype(u_edge.dtype)
    eoe_safe = jnp.maximum(eoe, 0)

    # Exact algebraic split:
    #   sum_e' w(e,e') * 0.5*(q_e(e) + q_e(e')) * (h_e(e') * u(e'))
    # = 0.5 * (q_e(e) * sum_e' w * F(e') + sum_e' w * (q_e(e') * F(e')))
    # Promote operands to their common computation dtype before forming F and
    # qF so mixed-precision (e.g. fp32 velocity/thickness with fp64 PV/weights)
    # preserves full precision without premature fp32 rounding.
    dt = jnp.result_type(u_edge, h_e, q_e, woe)
    weights = woe.astype(dt) * (eoe >= 0).astype(dt)
    q_e_d = q_e.astype(dt)
    F = h_e.astype(dt) * u_edge.astype(dt)
    qF = q_e_d * F
    sF, sqF = _gather_weighted_sum_pair(F, qF, eoe_safe, weights)
    return 0.5 * (q_e_d * sF + sqF)


def pv_flux_enstrophy_conserving(u_edge, h_cell, q_vertex, mesh):
    """Enstrophy-conserving PV flux (Ringler 2010, Eq. 71-72).

    F_q(e) = q_e * Σ_{e'} w(e,e') * h_e(e') * u(e')

    The tangential *thickness flux* is reconstructed via TRiSK weights,
    i.e., Σ w(e,e') * F(e') where F = h_edge * u_normal.  This is
    distinct from h_e(e) * v_t(e) because the weights must act on
    the full flux, not just the velocity.

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    h_cell : jax.Array, shape (nCells,)
    q_vertex : jax.Array, shape (nVertices,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    h_e = edge_thickness(h_cell, mesh)
    q_e = pv_edge(q_vertex, mesh)

    # Tangential thickness flux: Σ w(e,e') * h_e(e') * u(e')
    F_normal = h_e * u_edge  # thickness flux at each edge
    F_tangential = tangential_velocity(F_normal, mesh)  # reuse TRiSK reconstruction

    return q_e * F_tangential


# ============================================================================
# Diffusion operators
# ============================================================================

def vector_laplacian_del2(u_edge, mesh):
    """Vector Laplacian del2: grad(div) - k×grad(curl).

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    div_c = divergence_cell(u_edge, mesh)   # (nCells,)
    curl_v = curl_vertex(u_edge, mesh)      # (nVertices,)

    # grad(div) at edges
    grad_div = gradient_edge(div_c, mesh)   # (nEdges,)

    # k×grad(curl) at edges: this is the tangential gradient of curl
    # For C-grid: tangent of curl gradient = (curl[v1] - curl[v0]) / dvEdge
    v0 = mesh.verticesOnEdge[0]
    v1 = mesh.verticesOnEdge[1]
    # Padding edges carry dvEdge = 0 (and v0 == v1): 0/0 there is NaN, and
    # its derivative poisons reverse mode even where the value is discarded.
    grad_curl_tangent = (curl_v[v1] - curl_v[v0]) / jnp.where(
        mesh.dvEdge > 0, mesh.dvEdge, 1.0)

    return grad_div - grad_curl_tangent


def vector_laplacian_del4(u_edge, mesh):
    """Biharmonic vector Laplacian: -del2(del2(u)).

    Parameters
    ----------
    u_edge : jax.Array, shape (nEdges,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges,)
    """
    del2_u = vector_laplacian_del2(u_edge, mesh)
    return -vector_laplacian_del2(del2_u, mesh)


# ============================================================================
# Thickness flux (higher-order)
# ============================================================================

def thickness_flux(h_cell, u_edge, mesh, order=2):
    """Thickness flux at edges for mass equation.

    Parameters
    ----------
    h_cell : jax.Array, shape (nCells,)
    u_edge : jax.Array, shape (nEdges,)
    mesh : VoronoiMesh
    order : int
        Order of reconstruction: 2 (centered) or 3 (upwind-biased).

    Returns
    -------
    jax.Array, shape (nEdges,)
        h_edge * u_edge
    """
    if order == 2:
        h_e = edge_thickness(h_cell, mesh)
    elif order >= 3:
        # 3rd order: upwind-biased
        h_e_centered = edge_thickness(h_cell, mesh)
        c1 = mesh.cellsOnEdge[0]
        c2 = mesh.cellsOnEdge[1]
        # Upwind correction
        h_upwind = jnp.where(u_edge > 0, h_cell[c1], h_cell[c2])
        # Blend: 3/4 centered + 1/4 upwind for 3rd order
        h_e = 0.75 * h_e_centered + 0.25 * h_upwind
    else:
        h_e = edge_thickness(h_cell, mesh)

    return h_e * u_edge


# ============================================================================
# APVM (Anticipated Potential Vorticity Method)
# ============================================================================

def apvm_correction(q_vertex, u_edge, mesh, dt):
    """Anticipated PV Method upwinding correction.

    Modifies PV at vertices by an upstream correction:
    q_apvm(v) = q(v) - dt/2 * (u·∇q)(v)

    Parameters
    ----------
    q_vertex : jax.Array, shape (nVertices,)
    u_edge : jax.Array, shape (nEdges,)
    mesh : VoronoiMesh
    dt : float

    Returns
    -------
    jax.Array, shape (nVertices,)
        Corrected PV at vertices.
    """
    # Approximate gradient of q at vertices using adjacent vertex values
    eov = mesh.edgesOnVertex  # (vertexDegree, nVertices)
    voe = mesh.verticesOnEdge  # (2, nEdges)

    mask = (eov >= 0).astype(q_vertex.dtype)
    eov_safe = jnp.maximum(eov, 0)

    # For each vertex, compute advective derivative from connected edges
    # u_edge * dq/ds along each edge (where s is along the edge tangent)
    u_edge[eov_safe]  # (vertexDegree, nVertices)

    # q difference along each edge
    v0_of_edge = voe[0][eov_safe]  # vertex 0 of each adjacent edge
    v1_of_edge = voe[1][eov_safe]  # vertex 1 of each adjacent edge
    dq = q_vertex[v1_of_edge] - q_vertex[v0_of_edge]
    dv = mesh.dvEdge[eov_safe]
    dv_safe = jnp.maximum(dv, 1e-10)
    dq_ds = dq / dv_safe

    # Tangential velocity contribution to q advection
    vt = tangential_velocity(u_edge, mesh)
    vt_at_edges = vt[eov_safe]

    # Advective derivative at vertex: average of edge contributions —
    # both reductions sum along the ``maxEdges`` axis with weight ``mask``.
    _pair = jnp.sum(
        jnp.stack([vt_at_edges * dq_ds, jnp.ones_like(mask)], axis=-1) * mask[..., None],
        axis=0,
    )
    advection = _pair[..., 0]
    count = jnp.maximum(_pair[..., 1], 1.0)
    u_dot_grad_q = advection / count

    return q_vertex - 0.5 * dt * u_dot_grad_q


# ============================================================================
# Batched 3D operators — one gather for all levels
# ============================================================================
# These replace jax.lax.scan over levels: adjacency is gathered once
# across the full (nEdges/nCells/nVertices, nlev) arrays, eliminating
# nlev repeated indirect indexing calls.


def divergence_cell_3d(u_edge_3d, mesh):
    """Divergence at cell centers for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nCells, nlev)
    """
    eoc = mesh.edgesOnCell  # (maxEdges, nCells)
    sign = mesh.edgeSignOnCell  # (maxEdges, nCells)
    mask = (eoc >= 0).astype(u_edge_3d.dtype)
    eoc_safe = jnp.maximum(eoc, 0)

    weights = sign * mesh.dvEdge[eoc_safe] * mask  # (maxEdges, nCells)
    return _gather_weighted_sum(u_edge_3d, eoc_safe, weights) / mesh.areaCell[:, None]


def divergence_cell_pair_3d(u1_edge_3d, u2_edge_3d, mesh):
    """Simultaneous cell-center divergence of two ``(nEdges, nlev)`` edge fields.

    Shares one ``edgesOnCell`` stencil walk and weight table without
    concatenating the two fields along the level axis.
    """
    eoc = mesh.edgesOnCell
    sign = mesh.edgeSignOnCell
    dtype = jnp.result_type(u1_edge_3d, u2_edge_3d)
    mask = (eoc >= 0).astype(dtype)
    eoc_safe = jnp.maximum(eoc, 0)

    weights = sign * mesh.dvEdge[eoc_safe] * mask
    s1, s2 = _gather_weighted_sum_pair(
        u1_edge_3d.astype(dtype), u2_edge_3d.astype(dtype), eoc_safe, weights,
    )
    inv_area = mesh.areaCell[:, None]
    return s1 / inv_area, s2 / inv_area


def gradient_edge_3d(phi_cell_3d, mesh):
    """Gradient at edges for all levels.

    Parameters
    ----------
    phi_cell_3d : jax.Array, shape (nCells, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    return (phi_cell_3d[c2] - phi_cell_3d[c1]) / mesh.dcEdge[:, None]


def curl_vertex_3d(u_edge_3d, mesh):
    """Curl (relative vorticity) at vertices for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices, nlev)
    """
    eov = mesh.edgesOnVertex          # (vertexDegree, nVertices)
    sign = mesh.edgeSignOnVertex
    mask = (eov >= 0).astype(u_edge_3d.dtype)
    eov_safe = jnp.maximum(eov, 0)

    weights = sign * mesh.dcEdge[eov_safe] * mask  # (vertexDegree, nVertices)
    return _gather_weighted_sum(u_edge_3d, eov_safe, weights) / mesh.areaTriangle[:, None]


def tangential_velocity_3d(u_edge_3d, mesh):
    """Tangential velocity reconstruction for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    eoe = mesh.edgesOnEdge        # (maxEdges2, nEdges)
    woe = mesh.weightsOnEdge
    mask = (eoe >= 0).astype(u_edge_3d.dtype)
    eoe_safe = jnp.maximum(eoe, 0)

    weights = woe * mask
    return _gather_weighted_sum(u_edge_3d, eoe_safe, weights)


def coriolis_pair_weights(h_edge_3d, mesh, *, min_rule, depth_sum=False):
    """Weights ``c(e, e')`` of an energy-conserving Coriolis force on normal
    velocity: ``du_e/dt = sum_e' c(e, e') u_e'`` (:func:`apply_edge_weights`).

    ``c = w(e, e') (f_e + f_e')/2 S(h_e, h_e')/h_e`` with the TRiSK weights
    ``w``, whose ``dc_e dv_e w(e, e')`` is antisymmetric (Thuburn et al. 2009),
    and a pair thickness ``S`` symmetric in the two edges: each pair exchanges
    energy ``h dc dv u^2/2`` with equal and opposite sign, for any velocity.
    ``f_e v_t(e)``, with f at the edge itself, does net work: a density front
    across the equator gained twelve times the potential energy it released.

    ``S``: the thinner edge where ``min_rule`` (partial cells, so a dry edge
    couples to nothing and a thin one never feels more than f), else the
    harmonic mean, second order on sloping layers.

    ``h_edge_3d``: ``(nEdges, nlev)``.  Returns ``(maxEdges2, nEdges, nlev)``,
    or with ``depth_sum`` ``(maxEdges2, nEdges)``, the operator of the
    depth-uniform flow (S and h summed over the levels).
    """
    eoe = mesh.edgesOnEdge
    eoe_safe = jnp.maximum(eoe, 0)
    f_e = mesh.fEdge
    wf = jnp.where(eoe >= 0, mesh.weightsOnEdge * 0.5 * (f_e + f_e[eoe_safe]),
                   0.0).astype(h_edge_3d.dtype)
    h, h_nb = h_edge_3d, h_edge_3d[eoe_safe]
    if min_rule:
        pair = jnp.minimum(h, h_nb)
    else:
        total = h + h_nb
        pair = jnp.where(total > 0, 2.0 * h * h_nb / jnp.where(total > 0, total, 1.0), 0.0)
    if depth_sum:
        pair, h = jnp.sum(pair, axis=-1), jnp.sum(h, axis=-1)
    else:
        wf = wf[..., None]
    return wf * jnp.where(h > 0, pair / jnp.where(h > 0, h, 1.0), 0.0)


def coriolis_pair_weights_2d(H_edge, mesh):
    """2-D depth-sum Coriolis pair weights ``(maxEdges2, nEdges)`` for pure-$z^*$ grids.

    When every layer thickness scales uniformly with column depth
    (``h_e[k] = H_e * dz_ref[k] / H_max``), the harmonic-mean pair thickness
    ``S(h_e[k], h_nb[k])`` factors out ``dz_ref[k] / H_max``, so summing over
    levels reproduces :func:`coriolis_pair_weights` with ``min_rule=False,
    depth_sum=True`` identically without materialising any 3-D
    ``(maxEdges2, nEdges, nlev)`` temporary.
    """
    eoe = mesh.edgesOnEdge
    eoe_safe = jnp.maximum(eoe, 0)
    f_e = mesh.fEdge
    wf = jnp.where(eoe >= 0, mesh.weightsOnEdge * 0.5 * (f_e + f_e[eoe_safe]),
                   0.0).astype(H_edge.dtype)
    h, h_nb = H_edge, H_edge[eoe_safe]
    total = h + h_nb
    pair = jnp.where(total > 0, 2.0 * h * h_nb / jnp.where(total > 0, total, 1.0), 0.0)
    return wf * jnp.where(h > 0, pair / jnp.where(h > 0, h, 1.0), 0.0)


def coriolis_predictor_corrector(u, force, dt, coriolis, f_edge, mask):
    """One step of ``du/dt = force + coriolis(u)``: predict with the old
    rotation, turn the flow a fraction ``1/2 + (f dt)^2/8`` of the way there.

    Heun's fraction 1/2 multiplies the energy of a rotating flow by
    ``1 + (f dt)^4/4`` every step; the added part cancels that to
    ``O((f dt)^6)`` where the flow turns at f and damps slower turning (short
    waves on the edges) by less than ``(f dt)^4/4``.  Same cost and stencil."""
    u_star = (u + dt * (force + coriolis(u))) * mask
    theta = 0.5 + 0.125 * (f_edge * dt) ** 2
    return (u + dt * (force + coriolis(u + theta * (u_star - u)))) * mask


def apply_edge_weights(weights, u_edge, mesh):
    """``sum_e' weights(e, e') u_e'`` over ``edgesOnEdge``, for ``(nEdges,)`` or
    ``(nEdges, nlev)``; unused slots must carry weight zero."""
    eoe_safe = jnp.maximum(mesh.edgesOnEdge, 0)
    if jax.default_backend() != "cpu":
        return jnp.sum(weights * u_edge[eoe_safe], axis=0)
    acc = weights[0] * u_edge[eoe_safe[0]]
    for k in range(1, eoe_safe.shape[0]):
        acc = acc + weights[k] * u_edge[eoe_safe[k]]
    return acc


def centred_coriolis(u_star, u_old, dt, force, edge_mask, refresh_edges=None):
    """Solve ``x = u_star + dt force((u_old + x)/2)`` for the velocity ``x`` after
    a Coriolis force centred on the step, by fixed-point iteration (it converges
    for |f| dt < 2).

    ``u_star - u_old`` is dt times every other tendency.  With a linear ``force``
    that does no work (:func:`coriolis_pair_weights`) the kinetic energy changes
    by exactly the work of the other tendencies on ``(u_old + x)/2``.

    Each pass cuts the error by about |f| dt / 2.  After n passes a pure rotation
    changes its energy by 4 (f dt/2)^(n+2) per step, a loss where n is a multiple
    of 4.  At |f| dt = 0.26 (the pole, dt = 1800 s) that is 6e-9 for the 8 passes
    of single precision and 2e-12 for the 12 of double.  Two passes are what a
    two-ring halo feeds: ``refresh_edges`` is the halo refresh of edge fields
    between them; ``u_star`` and ``u_old`` arrive with two valid rings.
    """
    def two_passes(x):
        for _ in range(2):
            x = (u_star + dt * force(0.5 * (u_old + x))) * edge_mask
        return x

    pairs = 6 if u_star.dtype == jnp.float64 else 4
    # unrolled: XLA's CPU runtime (jax 0.10) may run an exchange inside a loop at
    # the same time as one beside it; both use one channel and mix their messages.
    # Without exchanges too: a loop rounds differently, serial and sharded must not
    x = two_passes(u_star)
    for _ in range(1, pairs):
        x = two_passes(x if refresh_edges is None else refresh_edges(x)[0])
    return x


def centred_coriolis_linear(
    u_star, u_old, dt, weights, edge_mask, mesh, refresh_edges=None,
):
    """Algebraically folded :func:`centred_coriolis` for linear ``apply_edge_weights``.

    Pre-folds ``0.5 * dt`` and ``edge_mask`` into ``weights`` and hoists the
    constant ``u_old`` contribution ``u_base = u_star * edge_mask + C_half(u_old)``
    outside the 8/12 fixed-point passes.  Preserves the exact 2-pass halo-refresh
    cadence (``u_base`` retains 1 valid ring from 2-ring ``u_old``/``u_star``).
    Requires a level-independent ``edge_mask`` of shape ``(nEdges,)`` or
    ``(nEdges, 1)`` (use :func:`centred_coriolis` for per-level partial-cell masks).
    """
    if edge_mask.ndim == 2 and edge_mask.shape[1] != 1:
        raise ValueError(
            "centred_coriolis_linear requires a level-independent edge_mask "
            f"with shape (nEdges,) or (nEdges, 1); got {edge_mask.shape}"
        )
    dtype = u_star.dtype
    half_dt = jnp.asarray(0.5, dtype=dtype) * jnp.asarray(dt, dtype=dtype)
    em = edge_mask[:, 0] if edge_mask.ndim == 2 else edge_mask
    em_u = em[:, jnp.newaxis] if u_star.ndim == 2 else em
    em_w = em[jnp.newaxis, :, jnp.newaxis] if weights.ndim == 3 else em[jnp.newaxis, :]
    w_half = (half_dt * weights * em_w).astype(dtype)
    if u_star.ndim == 2 and w_half.ndim == 2:
        w_half = w_half[..., jnp.newaxis]
    # w_half already includes edge_mask, so u_old's contribution is masked once.
    u_base = u_star * em_u + apply_edge_weights(w_half, u_old, mesh)

    def two_passes(x):
        for _ in range(2):
            x = u_base + apply_edge_weights(w_half, x, mesh)
        return x

    pairs = 6 if dtype == jnp.float64 else 4
    x = two_passes(u_star)
    for _ in range(1, pairs):
        x = two_passes(x if refresh_edges is None else refresh_edges(x)[0])
    return x


def centred_coriolis_delta(
    s_star, s_old, dt, weights, edge_mask, mesh, *, proj=None, refresh_edges=None,
):
    """Fixed-point Coriolis increment ``delta`` for linear ``apply_edge_weights``.

    Solves for ``delta = x - u_star * edge_mask`` when the Coriolis force acts
    only on projected shear ``(s_star, s_old)``.  Iterating directly on the
    increment preserves small nonzero fp32 Coriolis updates on weak layers
    (avoiding ``x_p - u_star_p`` cancellation) and matches :func:`centred_coriolis`
    in both primal and mask VJP for binary and fractional masks.
    """
    if edge_mask.ndim == 2 and edge_mask.shape[1] != 1:
        raise ValueError(
            "centred_coriolis_delta requires a level-independent edge_mask "
            f"with shape (nEdges,) or (nEdges, 1); got {edge_mask.shape}"
        )
    dtype = s_star.dtype
    half_dt = jnp.asarray(0.5, dtype=dtype) * jnp.asarray(dt, dtype=dtype)
    em = edge_mask[:, 0] if edge_mask.ndim == 2 else edge_mask
    em_u = em[:, jnp.newaxis] if s_star.ndim == 2 else em
    em_w = em[jnp.newaxis, :, jnp.newaxis] if weights.ndim == 3 else em[jnp.newaxis, :]
    w_half = (half_dt * weights * em_w).astype(dtype)
    if s_star.ndim == 2 and w_half.ndim == 2:
        w_half = w_half[..., jnp.newaxis]
    delta_base = apply_edge_weights(w_half, s_old + s_star * em_u, mesh)

    def _step(d):
        return delta_base + apply_edge_weights(
            w_half, d if proj is None else proj(d), mesh
        )

    pairs = 6 if dtype == jnp.float64 else 4
    # Pass 1 uses s_old + s_star (matching centred_coriolis's x_0 = u_star_m);
    # Pass 2 completes the first 2-pass pair before the first halo refresh.
    d = apply_edge_weights(w_half, s_old + s_star, mesh)
    d = _step(d)
    for _ in range(1, pairs):
        d = d if refresh_edges is None else refresh_edges(d)[0]
        d = _step(d)
        d = _step(d)
    return d


def cell_to_edge_avg_3d(phi_cell_3d, mesh):
    """Interpolate cell-centered 3D field to edges by averaging.

    Parameters
    ----------
    phi_cell_3d : jax.Array, shape (nCells, nlev) or (nCells, ...)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, nlev) or (nEdges, ...)
    """
    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    return 0.5 * (phi_cell_3d[c1] + phi_cell_3d[c2])


def edge_thickness_3d(h_cell_3d, mesh):
    """Thickness at edges for all levels."""
    return cell_to_edge_avg_3d(h_cell_3d, mesh)


def vertex_thickness_3d(h_cell_3d, mesh):
    """Kite-area-weighted thickness at vertices for all levels.

    Parameters
    ----------
    h_cell_3d : jax.Array, shape (nCells, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices, nlev)
    """
    cov = mesh.cellsOnVertex       # (vertexDegree, nVertices)
    ka = mesh.kiteAreasOnVertex
    mask = (cov >= 0).astype(h_cell_3d.dtype)
    cov_safe = jnp.maximum(cov, 0)

    weights = ka * mask
    return _gather_weighted_sum(h_cell_3d, cov_safe, weights) / mesh.areaTriangle[:, None]


def kinetic_energy_cell_3d(u_edge_3d, mesh):
    """Kinetic energy at cell centers for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nCells, nlev)
    """
    eoc = mesh.edgesOnCell
    mask = (eoc >= 0).astype(u_edge_3d.dtype)
    eoc_safe = jnp.maximum(eoc, 0)

    u_sq = u_edge_3d ** 2   # (nEdges, nlev) — square once before gather
    weights = 0.25 * (mesh.dcEdge[eoc_safe] * mesh.dvEdge[eoc_safe]) * mask

    return _gather_weighted_sum(u_sq, eoc_safe, weights) / mesh.areaCell[:, None]


def kinetic_energy_rate_cell_3d(u_edge_3d, du_edge_3d, mesh):
    """Exact directional derivative of :func:`kinetic_energy_cell_3d` along ``du_edge_3d``.

    Returns ``d/dt [KE(c)] = (1 / A_c) * sum_e (0.5 * dcEdge * dvEdge * mask) * (u_e * du_e)``.
    Matches ``jax.jvp(lambda u: kinetic_energy_cell_3d(u, mesh), (u,), (du,))[1]``
    to round-off without tracing a JVP.
    """
    eoc = mesh.edgesOnCell
    dtype = jnp.result_type(u_edge_3d, du_edge_3d)
    mask = (eoc >= 0).astype(dtype)
    eoc_safe = jnp.maximum(eoc, 0)

    u_du = u_edge_3d.astype(dtype) * du_edge_3d.astype(dtype)
    weights = 0.5 * (mesh.dcEdge[eoc_safe] * mesh.dvEdge[eoc_safe]) * mask
    return _gather_weighted_sum(u_du, eoc_safe, weights) / mesh.areaCell[:, None]


def potential_vorticity_vertex_3d(u_edge_3d, h_cell_3d, f_vertex, mesh):
    """Potential vorticity at vertices for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    h_cell_3d : jax.Array, shape (nCells, nlev)
    f_vertex : jax.Array, shape (nVertices,)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices, nlev)
    """
    zeta = curl_vertex_3d(u_edge_3d, mesh)
    h_v = vertex_thickness_3d(h_cell_3d, mesh)
    h_v_safe = jnp.maximum(h_v, 1e-10)
    return (zeta + f_vertex[:, None]) / h_v_safe


def pv_edge_3d(q_vertex_3d, mesh):
    """PV at edges for all levels."""
    v0 = mesh.verticesOnEdge[0]
    v1 = mesh.verticesOnEdge[1]
    return 0.5 * (q_vertex_3d[v0] + q_vertex_3d[v1])


def pv_flux_energy_conserving_3d(
    u_edge_3d, h_cell_3d, q_vertex_3d, mesh,
    h_edge_3d=None,
):
    """Energy-conserving PV flux for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    h_cell_3d : jax.Array, shape (nCells, nlev)
    q_vertex_3d : jax.Array, shape (nVertices, nlev)
    mesh : VoronoiMesh
    h_edge_3d : jax.Array, shape (nEdges, nlev), optional
        Pre-computed edge thickness ``cell_to_edge_avg_3d(h_cell_3d)``.
        When provided the internal ``edge_thickness_3d`` call is
        skipped — share the gather across pv_flux and any other op
        that already needed ``h`` at edges.

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    h_e = h_edge_3d if h_edge_3d is not None else edge_thickness_3d(h_cell_3d, mesh)
    q_e = pv_edge_3d(q_vertex_3d, mesh)

    eoe = mesh.edgesOnEdge
    woe = mesh.weightsOnEdge
    mask = (eoe >= 0).astype(u_edge_3d.dtype)
    eoe_safe = jnp.maximum(eoe, 0)

    # Exact algebraic split (see 2D pv_flux_energy_conserving): 2 shared
    # unrolled gathers instead of 3 separate (maxEdges2, nEdges, nlev) buffers,
    # promoted to the common operand dtype so mixed precision never rounds early.
    dt = jnp.result_type(u_edge_3d, h_e, q_e, woe)
    weights = woe.astype(dt) * (eoe >= 0).astype(dt)
    q_e_d = q_e.astype(dt)
    F = h_e.astype(dt) * u_edge_3d.astype(dt)
    qF = q_e_d * F
    sF, sqF = _gather_weighted_sum_pair(F, qF, eoe_safe, weights)
    return 0.5 * (q_e_d * sF + sqF)


def pv_flux_enstrophy_conserving_3d(
    u_edge_3d, h_cell_3d, q_vertex_3d, mesh,
    h_edge_3d=None,
):
    """Enstrophy-conserving PV flux for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    h_cell_3d : jax.Array, shape (nCells, nlev)
    q_vertex_3d : jax.Array, shape (nVertices, nlev)
    mesh : VoronoiMesh
    h_edge_3d : jax.Array, shape (nEdges, nlev), optional
        Pre-computed edge thickness — see :func:`pv_flux_energy_conserving_3d`
        for usage.

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    h_e = h_edge_3d if h_edge_3d is not None else edge_thickness_3d(h_cell_3d, mesh)
    q_e = pv_edge_3d(q_vertex_3d, mesh)

    F_normal = h_e * u_edge_3d
    F_tangential = tangential_velocity_3d(F_normal, mesh)
    return q_e * F_tangential


def vector_laplacian_del2_with_grad_div_3d(u_edge_3d, mesh):
    """Return ``(del2_u, grad_div)`` for all levels.

    Callers that apply both vector-Laplacian viscosity and divergence-selective
    ``div_damp_del4_3d`` can reuse ``grad_div = grad(div(u))`` to skip a
    redundant ``divergence_cell_3d(u)`` + ``gradient_edge_3d(div_c)`` pair.
    """
    div_c = divergence_cell_3d(u_edge_3d, mesh)
    curl_v = curl_vertex_3d(u_edge_3d, mesh)

    grad_div = gradient_edge_3d(div_c, mesh)

    v0 = mesh.verticesOnEdge[0]
    v1 = mesh.verticesOnEdge[1]
    # Padding edges carry dvEdge = 0 (and v0 == v1): 0/0 there is NaN, and
    # its derivative poisons reverse mode even where the value is discarded.
    grad_curl_tangent = (curl_v[v1] - curl_v[v0]) / jnp.where(
        mesh.dvEdge > 0, mesh.dvEdge, 1.0)[:, None]

    return grad_div - grad_curl_tangent, grad_div


def vector_laplacian_del2_3d(u_edge_3d, mesh):
    """Vector Laplacian del2 for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    del2_u, _ = vector_laplacian_del2_with_grad_div_3d(u_edge_3d, mesh)
    return del2_u


def nemo_vertex_shlat_factor_3d(is_active_3d, mesh, rn_shlat: float):
    """NEMO ``fmask`` (dommsk.F90:207-210) carried to Voronoi vertices.

    Interior vertex (all surrounding cells wet at the level): 1.  A coastal
    vertex touched by at least one wet edge takes
    ``(rn_shlat / 2) * areaTriangle / (wet kite area)``, so the vorticity
    ``circulation / areaTriangle * factor`` becomes the wet-edge circulation
    over the WET part of the dual cell (times rn_shlat/2).  On NEMO's quad the
    wet kite is half the F cell, so this is exactly NEMO's ``fmask = rn_shlat``;
    on an MPAS triangle with one dry cell it is 1.5 for rn_shlat=2.  Vertices
    with no wet edge: 0.  Returns ``(nVertices, nlev)``.
    """
    a = is_active_3d.astype(mesh.areaTriangle.dtype)
    cov = mesh.cellsOnVertex
    valid = (cov >= 0).astype(a.dtype)[:, :, None]
    ac = a[jnp.maximum(cov, 0)] * valid                        # (deg, nV, nk)
    interior = jnp.prod(ac, axis=0) * jnp.min(valid, axis=0)
    eov = mesh.edgesOnVertex
    ev = (eov >= 0).astype(a.dtype)[:, :, None]
    e_safe = jnp.maximum(eov, 0)
    wet_edge = a[mesh.cellsOnEdge[0]][e_safe] * a[mesh.cellsOnEdge[1]][e_safe] * ev
    wet_kite = jnp.sum(mesh.kiteAreasOnVertex[:, :, None] * ac, axis=0)
    coast = (0.5 * rn_shlat * mesh.areaTriangle[:, None]
             / jnp.maximum(wet_kite, 1e-30) * jnp.max(wet_edge, axis=0))
    return jnp.where(interior > 0.0, 1.0, coast)


def nemo_vertex_thickness_3d(h_cell, is_active, dz_ref, mesh):
    """NEMO e3f at Voronoi vertices: min of the surrounding cells' thickness
    with LAND cells at their reference thickness (domain_cfg e3f_0 == min of
    the four filled e3t_0 at every coastal F point).  A plain wet-only min
    would be 0 at the coast and silently switch no-slip off."""
    h_fill = jnp.where(is_active, h_cell, jnp.asarray(dz_ref, h_cell.dtype)[None, :])
    cov = mesh.cellsOnVertex
    return jnp.min(jnp.where((cov >= 0)[:, :, None], h_fill[jnp.maximum(cov, 0)],
                             jnp.inf), axis=0)


def nemo_ldf_lap_e3_voronoi_3d(u_edge_3d, mesh, ahmt_cell, ahmf_vertex,
                               h_cell, h_edge, h_vertex, edge_mask):
    """NEMO ``dynldf_lev_rot_scheme.h90`` (lap) on the Voronoi C-grid.

    ``zdiv = ahmt / e3t * div(e3u u)``, ``zcur = ahmf * e3f * curl(u)``,
    tendency ``grad(zdiv) - k x grad(zcur) / e3u`` -- the same form (and the
    same sign convention as :func:`vector_laplacian_del2_3d`) as the tripole's
    ``nemo_ldf_lap_viscosity_e3_cgrid``.  ``ahmf_vertex`` already carries the
    fmask / :func:`nemo_vertex_shlat_factor_3d`; ``h_vertex`` must be non-zero
    at coastal vertices (NEMO e3f = min of the surrounding e3t with land
    cells filled), else no-slip silently vanishes.
    """
    u = u_edge_3d * edge_mask
    div_e3 = divergence_cell_3d(h_edge * u, mesh)
    zdiv = ahmt_cell * div_e3 / jnp.where(h_cell > 0.0, h_cell, 1.0)
    zcur = ahmf_vertex * h_vertex * curl_vertex_3d(u, mesh)
    grad_div = gradient_edge_3d(zdiv, mesh)
    v0 = mesh.verticesOnEdge[0]
    v1 = mesh.verticesOnEdge[1]
    grad_curl = ((zcur[v1] - zcur[v0]) / mesh.dvEdge[:, None]
                 / jnp.where(h_edge > 0.0, h_edge, 1.0))
    return (grad_div - grad_curl) * edge_mask


def vector_laplacian_del4_3d(u_edge_3d, mesh, *, mid_refresh=None):
    """Biharmonic vector Laplacian for all levels.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh
    mid_refresh : Callable(*edge_fields) -> tuple, optional
        Distributed-only halo refresh applied to the INTERMEDIATE
        Laplacian: the two-pass stencil consumes 4 hops, twice a
        ``halo_depth=2`` partition budget, so without a mid-operator
        refresh the outer pass reads a corrupted ``del2`` ring and owned
        edges at partition boundaries silently diverge from serial
        (MPAS stage-correctness audit).  ``None`` (serial) is the
        byte-identical default.

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    del2_u = vector_laplacian_del2_3d(u_edge_3d, mesh)
    if mid_refresh is not None:
        (del2_u,) = mid_refresh(del2_u)
    return -vector_laplacian_del2_3d(del2_u, mesh)


def div_damp_del4_3d(u_edge_3d, mesh):
    """Divergence-SELECTIVE biharmonic operator ``grad(del2(div(u)))``.

    The vector Laplacians above damp the rotational and divergent parts of
    the wind together.  This one damps only the divergent part: it is the
    curl-free half of ``vector_laplacian_del4_3d``, since ``grad`` of a
    scalar has no curl, so balanced (rotational) flow is untouched.

    Used as ``du/dt -= nu_div4 * div_damp_del4_3d(u, mesh)``, the same sign
    convention as the biharmonic term ``-nu_del4 * del2(del2(u))``.

    This is CAM-FV's ``ldiv4`` written for an unstructured C-grid
    (``cd_core.F90`` lines 620-684, selected by ``fv_div24del2flag=4``,
    which is the CAM6 physics default at every horizontal grid).  A
    pure-pressure (B=0) layer cannot absorb divergence into its own mass,
    so continuity turns whatever divergence survives into vertical mass
    flux; damping the divergent mode selectively is what keeps the
    isobaric top of a hybrid table quiet without also damping the jets.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
    """
    div_c = divergence_cell_3d(u_edge_3d, mesh)
    return gradient_edge_3d(laplacian_cell_3d(div_c, mesh), mesh)


def laplacian_cell_3d(f_cell_3d, mesh, *, mask=None):
    """Scalar Laplacian ``∇²f = div(grad(f))`` at cell centres, all levels.

    Uses the native MPAS TRiSK C-grid stencil:
    ``gradient_edge_3d`` then ``divergence_cell_3d``.  When a cell mask is
    supplied, the edge mask is derived as ``mask[c1] * mask[c2]`` so that
    gradients vanish at coastlines, and the final Laplacian is zeroed on
    land cells — mirroring the latlon ``laplacian_cgrid`` convention.

    Parameters
    ----------
    f_cell_3d : jax.Array, shape (nCells, nlev)
    mesh : VoronoiMesh
    mask : jax.Array, optional, shape (nCells,)
        Cell mask (1 on ocean, 0 on land). When supplied, the edge mask
        is derived internally to zero gradients across land-ocean
        boundaries, and the returned Laplacian is multiplied by ``mask``.

    Returns
    -------
    jax.Array, shape (nCells, nlev)
    """
    grad_f = gradient_edge_3d(f_cell_3d, mesh)  # (nEdges, nlev)
    if mask is not None:
        c1 = mesh.cellsOnEdge[0]
        c2 = mesh.cellsOnEdge[1]
        edge_mask = mask[c1] * mask[c2]         # (nEdges,)
        grad_f = grad_f * edge_mask[:, None]

    lap = divergence_cell_3d(grad_f, mesh)      # (nCells, nlev)

    if mask is not None:
        lap = lap * mask[:, None]
    return lap


def bilaplacian_cell_3d(f_cell_3d, mesh, *, mask=None):
    """Scalar bilaplacian ``∇⁴f = ∇²(∇²f)`` at cell centres, all levels.

    Applies :func:`laplacian_cell_3d` twice.  Used as the kernel of
    biharmonic tracer diffusion: ``dtr/dt -= K_bih * bilaplacian_cell_3d(tr)``.
    Same sign convention as the latlon ``bilaplacian_cgrid``: the operator
    returns ``∇²(∇²f)`` (positive-definite eigenvalues), so the physical
    dissipation sign is applied at the call site.

    Parameters
    ----------
    f_cell_3d : jax.Array, shape (nCells, nlev)
    mesh : VoronoiMesh
    mask : jax.Array, optional, shape (nCells,)
        Cell mask applied inside each Laplacian pass (boundary gradient
        zeroing + land-cell zeroing of the intermediate Laplacian).

    Returns
    -------
    jax.Array, shape (nCells, nlev)
    """
    lap_f = laplacian_cell_3d(f_cell_3d, mesh, mask=mask)
    return laplacian_cell_3d(lap_f, mesh, mask=mask)


def smagorinsky_biharmonic_3d(u_edge_3d, mesh, C_smag, *, mid_refresh=None):
    """Smagorinsky biharmonic viscosity: ``-del2(B_smag * del2(u))``,
    ``B_smag = C_smag^2 * Delta^4 * |D|`` [m^4/s].

    Flow-dependent biharmonic viscosity using the Smagorinsky (1963)
    formulation.  The strain rate is decomposed into divergence (tension)
    at cell centres and curl (shearing) at vertices, then averaged to
    edges where the velocity lives.

    The two-pass structure places the spatially varying coefficient
    *between* the two Laplacian applications, following the standard
    MPAS-Ocean / ICON-O approach::

        del2(u)  ->  multiply by B_smag  ->  del2 again  ->  negate

    This is NOT equivalent to ``B_smag * del4(u)`` when B_smag varies
    in space.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
        Normal velocity at edges.
    mesh : VoronoiMesh
        Mesh connectivity and geometry.
    C_smag : float
        Dimensionless Smagorinsky coefficient (typical 0.01-0.15).

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
        Viscous tendency (to be ADDED to du/dt).
    """
    # --- Strain rate at native TRiSK locations ---
    div_c = divergence_cell_3d(u_edge_3d, mesh)   # (nCells, nlev) — tension
    curl_v = curl_vertex_3d(u_edge_3d, mesh)       # (nVertices, nlev) — shearing

    # --- Average to edges ---
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    D_T_edge = 0.5 * (div_c[c1] + div_c[c2])      # (nEdges, nlev)

    v0, v1 = mesh.verticesOnEdge[0], mesh.verticesOnEdge[1]
    D_S_edge = 0.5 * (curl_v[v0] + curl_v[v1])    # (nEdges, nlev)

    # Small epsilon prevents NaN gradient of sqrt at zero (boundary edges).
    deformation = jnp.sqrt(D_T_edge**2 + D_S_edge**2 + 1e-30)

    # --- Smagorinsky coefficient [m²/s] at edges ---
    # Geometric mean of primal/dual edge lengths as grid scale.
    delta_edge = jnp.sqrt(mesh.dcEdge * mesh.dvEdge)  # (nEdges,)
    # Biharmonic coefficient [m^4/s]: B = (C Delta)^2 Delta^2 |D| = C^2 Delta^4 |D|,
    # the convention of the lat-lon stress-tensor form
    # (latlon_cgrid_operators.smagorinsky_biharmonic_tendency_cgrid) and MOM6.
    # vector_laplacian_del2_3d is dimensional (1/m^2), so a Laplacian-units
    # (C Delta)^2 |D| coefficient here was short by Delta^2.
    B_smag = ((C_smag * delta_edge[:, None]) ** 2
              * delta_edge[:, None] ** 2 * deformation)  # (nEdges, nlev)

    # --- Two-pass biharmonic: -del2(B_smag * del2(u)) ---
    del2_u = vector_laplacian_del2_3d(u_edge_3d, mesh)  # (nEdges, nlev)
    intermediate = B_smag * del2_u                        # (nEdges, nlev)
    if mid_refresh is not None:
        # Distributed mid-operator refresh — see vector_laplacian_del4_3d.
        (intermediate,) = mid_refresh(intermediate)
    return -vector_laplacian_del2_3d(intermediate, mesh)  # (nEdges, nlev)


def smagorinsky_laplacian_3d(u_edge_3d, mesh, C_smag_lap):
    """Smagorinsky Laplacian viscosity: ``A_smag * del2(u)``.

    Flow-dependent Laplacian viscosity using the Smagorinsky (1963)
    formulation.  Unlike the biharmonic variant, this applies the
    spatially varying coefficient directly to a single Laplacian —
    stronger dissipation at all scales where strain is large.

    The effective viscosity at each edge is::

        A_smag = (C_smag_lap · Δ)² · |D|

    where Δ is the geometric-mean grid scale and |D| is the total
    deformation (strain rate magnitude = sqrt(tension² + shearing²)).

    This is the MPAS Voronoi equivalent of the lat-lon ``C_smag_lap``
    scheme in ``ocean_pe_latlon_cgrid.py``.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
        Normal velocity at edges.
    mesh : VoronoiMesh
    C_smag_lap : float
        Dimensionless Smagorinsky coefficient (typical 0.1-0.3 for
        Laplacian; higher than biharmonic because it's less scale-
        selective).

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
        Viscous tendency (to be ADDED to du/dt).
    """
    # --- Strain rate at native TRiSK locations ---
    div_c = divergence_cell_3d(u_edge_3d, mesh)   # (nCells, nlev) — tension
    curl_v = curl_vertex_3d(u_edge_3d, mesh)       # (nVertices, nlev) — shearing

    # --- Average to edges ---
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    D_T_edge = 0.5 * (div_c[c1] + div_c[c2])      # (nEdges, nlev)

    v0, v1 = mesh.verticesOnEdge[0], mesh.verticesOnEdge[1]
    D_S_edge = 0.5 * (curl_v[v0] + curl_v[v1])    # (nEdges, nlev)

    # Small epsilon prevents NaN gradient of sqrt at zero.
    deformation = jnp.sqrt(D_T_edge**2 + D_S_edge**2 + 1e-30)

    # --- Smagorinsky coefficient [m²/s] at edges ---
    delta_edge = jnp.sqrt(mesh.dcEdge * mesh.dvEdge)  # (nEdges,)
    A_smag = (C_smag_lap * delta_edge[:, None]) ** 2 * deformation  # (nEdges, nlev)

    # --- Single-pass Laplacian: A_smag * del2(u) ---
    del2_u = vector_laplacian_del2_3d(u_edge_3d, mesh)  # (nEdges, nlev)
    return A_smag * del2_u  # (nEdges, nlev)


# ---------------------------------------------------------------------------
# Leith viscosity for MPAS TRiSK C-grid (Leith 1996;
# Fox-Kemper & Menemenlis 2008).
# ---------------------------------------------------------------------------
# On the TRiSK staggering ζ lives at vertices (dual cells) and δ lives at
# cell centres, so the natural place to evaluate the gradients that make up
# A_L is at the edges where u is stored:
#
#   ∂ζ/∂t   ≈  (ζ[v1] − ζ[v0]) / dvEdge         (tangential along dual edge)
#   ∂δ/∂n   ≈  (δ[c2] − δ[c1]) / dcEdge          (normal along primal edge)
#
# A fully-rigorous TRiSK reconstruction of both components of ∇ζ and ∇δ at
# an edge is non-trivial because the orthogonal components of each live on
# different grid elements.  We keep the practically-used approximation
# (common in MPAS-Ocean Leith implementations): use the tangential ζ
# gradient as the dominant contribution, multiplied by √2 to account for
# an isotropic-mesh assumption that |∂ζ/∂n| ≈ |∂ζ/∂t|.  For the modified
# form the normal δ gradient (which *is* native at edges) is added in
# quadrature.  The C_L coefficient should be tuned with this convention
# in mind; the default C_L ≈ 1–2 matches MPAS-Ocean.

def leith_viscosity_edge_3d(u_edge_3d, mesh, C_leith, *, modified=False):
    """Leith viscosity coefficient at edges.

    ``A_L = (C_L * Δ_e)³ * |∇ζ|``  (classical) or
    ``A_L = (C_L * Δ_e)³ * sqrt(|∇ζ|² + |∇δ|²)``  (modified),

    with the edge length scale ``Δ_e = sqrt(dcEdge * dvEdge)`` and
    ``|∇ζ|_edge ≈ √2 · |ζ[v1] − ζ[v0]| / dvEdge`` (isotropic approximation).

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh
    C_leith : float
        Dimensionless Leith coefficient (typical 1.0–2.0).
    modified : bool, default False
        Include the divergence-gradient term (Fox-Kemper & Menemenlis 2008).

    Returns
    -------
    jax.Array, shape (nEdges, nlev) — ``A_L`` in m²/s.
    """
    v0 = mesh.verticesOnEdge[0]
    v1 = mesh.verticesOnEdge[1]

    zeta_v = curl_vertex_3d(u_edge_3d, mesh)                 # (nVertices, nlev)
    dv = jnp.maximum(mesh.dvEdge, 1e-10)
    grad_zeta_tan = (zeta_v[v1] - zeta_v[v0]) / dv[:, None]  # (nEdges, nlev)

    # Isotropic-mesh factor of 2: |∇ζ|² ≈ 2 · |∂ζ/∂t|².
    grad_mag_sq = 2.0 * grad_zeta_tan ** 2

    if modified:
        div_c = divergence_cell_3d(u_edge_3d, mesh)          # (nCells, nlev)
        grad_div_norm = gradient_edge_3d(div_c, mesh)         # (nEdges, nlev)
        # The normal component is native at edges; symmetrise with the same
        # isotropy factor as the vorticity gradient for consistency.
        grad_mag_sq = grad_mag_sq + 2.0 * grad_div_norm ** 2

    norm = jnp.sqrt(grad_mag_sq + 1e-30)

    delta_edge = jnp.sqrt(mesh.dcEdge * mesh.dvEdge)          # (nEdges,)
    return (C_leith * delta_edge[:, None]) ** 3 * norm        # (nEdges, nlev)


def leith_biharmonic_3d(u_edge_3d, mesh, C_leith, *, modified=False,
                        mid_refresh=None):
    """Leith-biharmonic viscosity: ``-del2(A_L * del2(u))``.

    Two-pass structure mirroring ``smagorinsky_biharmonic_3d``: the
    spatially varying Leith coefficient is inserted between the two
    vector-Laplacians.

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh
    C_leith : float
    modified : bool
        Include the divergence-gradient term.
    mid_refresh : Callable(*edge_fields) -> tuple, optional
        Distributed mid-operator halo refresh of the intermediate
        (see ``vector_laplacian_del4_3d``); ``None`` = serial identity.

    Returns
    -------
    jax.Array, shape (nEdges, nlev) — viscous tendency to ADD to du/dt.
    """
    A_L = leith_viscosity_edge_3d(u_edge_3d, mesh, C_leith, modified=modified)
    del2_u = vector_laplacian_del2_3d(u_edge_3d, mesh)
    intermediate = A_L * del2_u
    if mid_refresh is not None:
        # Distributed mid-operator refresh — see vector_laplacian_del4_3d
        # (two-pass = 4 hops > halo_depth; refresh the coefficient-scaled
        # intermediate so the outer pass reads a fresh ring).
        (intermediate,) = mid_refresh(intermediate)
    return -vector_laplacian_del2_3d(intermediate, mesh)


def apvm_correction_3d(q_vertex_3d, u_edge_3d, mesh, dt):
    """Anticipated PV Method correction for all levels.

    Parameters
    ----------
    q_vertex_3d : jax.Array, shape (nVertices, nlev)
    u_edge_3d : jax.Array, shape (nEdges, nlev)
    mesh : VoronoiMesh
    dt : float

    Returns
    -------
    jax.Array, shape (nVertices, nlev)
    """
    eov = mesh.edgesOnVertex
    voe = mesh.verticesOnEdge

    mask = (eov >= 0).astype(q_vertex_3d.dtype)
    eov_safe = jnp.maximum(eov, 0)

    v0_of_edge = voe[0][eov_safe]
    v1_of_edge = voe[1][eov_safe]
    dq = q_vertex_3d[v1_of_edge] - q_vertex_3d[v0_of_edge]
    dv = mesh.dvEdge[eov_safe]
    dv_safe = jnp.maximum(dv, 1e-10)
    dq_ds = dq / dv_safe[:, :, None]

    vt = tangential_velocity_3d(u_edge_3d, mesh)
    vt_at_edges = vt[eov_safe]

    advection = jnp.sum((vt_at_edges * dq_ds) * mask[:, :, None], axis=0)
    count = jnp.maximum(jnp.sum(mask, axis=0), 1.0)
    u_dot_grad_q = advection / count[:, None]

    return q_vertex_3d - 0.5 * dt * u_dot_grad_q


# ============================================================================
# Biharmonic dissipation on relative vorticity (∇⁴ζ on the dual grid)
# ============================================================================

def vertex_laplacian_3d(phi_vertex_3d, mesh):
    """Laplacian of a vertex-centered scalar on the triangular dual grid.

    Finite-volume discretisation on the dual (vertex-centred) control
    volume::

        (∇²φ)_v = (1/A_v) · Σ_{e∈E(v)} (φ_{v_other(e)} − φ_v) / dvEdge_e · dcEdge_e

    where E(v) is the set of edges incident on vertex v, v_other(e) is the
    other endpoint of edge e, A_v is the triangle area, dvEdge is the
    vertex-to-vertex length along the edge, and dcEdge is the primal
    (cell-to-cell) length perpendicular to it.  This is the dual of the
    standard cell Laplacian ``divergence_cell(gradient_edge(·))`` and is
    exact on hexagonal MPAS meshes to second order.

    Parameters
    ----------
    phi_vertex_3d : jax.Array, shape (nVertices, nlev)
        Vertex-centred scalar.
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nVertices, nlev)
        ``∇²φ`` at vertices.
    """
    eov = mesh.edgesOnVertex            # (vertexDegree, nVertices)
    voe = mesh.verticesOnEdge           # (2, nEdges)
    dvEdge = mesh.dvEdge                # (nEdges,)
    dcEdge = mesh.dcEdge                # (nEdges,)
    area_tri = mesh.areaTriangle        # (nVertices,)

    mask = (eov >= 0).astype(phi_vertex_3d.dtype)[:, :, None]  # (vD, nV, 1)
    eov_safe = jnp.maximum(eov, 0)

    v0_of_edge = voe[0][eov_safe]       # (vD, nV)
    v1_of_edge = voe[1][eov_safe]       # (vD, nV)

    # For each (v, local edge i), gather the other vertex.
    v_index = jnp.arange(mesh.nVertices)[None, :]   # (1, nV)
    is_v_at_v0 = (v0_of_edge == v_index)            # (vD, nV)

    phi_v0_gathered = phi_vertex_3d[v0_of_edge]     # (vD, nV, nlev)
    phi_v1_gathered = phi_vertex_3d[v1_of_edge]
    phi_other = jnp.where(is_v_at_v0[..., None],
                          phi_v1_gathered, phi_v0_gathered)
    phi_self = jnp.where(is_v_at_v0[..., None],
                          phi_v0_gathered, phi_v1_gathered)

    dv_gathered = dvEdge[eov_safe][:, :, None]      # (vD, nV, 1)
    dc_gathered = dcEdge[eov_safe][:, :, None]
    # Guard against zero-length halo edges.
    dv_safe = jnp.maximum(dv_gathered, 1e-30)

    contrib = (phi_other - phi_self) / dv_safe * dc_gathered * mask
    lap = jnp.sum(contrib, axis=0) / area_tri[:, None]
    return lap


def biharmonic_vorticity_del4_3d(u_edge_3d, mesh, *, mid_refresh=None):
    """Edge-normal force from biharmonic damping on relative vorticity ζ.

    Returns the edge-normal force that, when added to ``du/dt`` in the
    momentum equation, produces ``−∇⁴ζ`` in the corresponding vorticity
    equation::

        F_e = −∂_τ̂ (∇²ζ_v) = −(∇²ζ_{v1} − ∇²ζ_{v0}) / dvEdge_e

    Taking the curl of this force (i.e. reading back the vorticity
    tendency) yields::

        (curl F)_v = −∇²(∇²ζ_v) = −∇⁴ζ_v

    which is a biharmonic damping of ζ on the dual grid.  Unlike
    ``vector_laplacian_del4_3d`` (which applies biharmonic to the velocity
    u and would also damp ζ through the vector identity *in the continuum*),
    this operator acts on the ζ field *directly* at vertices.  It therefore
    captures the ζ-checkerboard null mode of the energy-conserving PV flux,
    which lives in the kernel of the discrete velocity-to-vorticity map and
    is invisible to the velocity-based biharmonic.

    Note on sign/scaling: the returned array is normalised so that the
    physical tendency is ``du/dt += K_ζ · biharmonic_vorticity_del4_3d(u)``.
    The caller supplies ``K_ζ`` with units ``[m⁴/s]`` (same as ``B_h``).

    Parameters
    ----------
    u_edge_3d : jax.Array, shape (nEdges, nlev)
        Edge-normal velocity.
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nEdges, nlev)
        Edge force per unit ``K_ζ``.
    """
    zeta_v = curl_vertex_3d(u_edge_3d, mesh)        # (nVertices, nlev)
    lap_zeta_v = vertex_laplacian_3d(zeta_v, mesh)  # (nVertices, nlev)
    if mid_refresh is not None:
        # Distributed mid-operator refresh (VERTEX channel): the
        # curl -> vertex-Laplacian -> tangential-gradient chain is 3
        # stencil hops from u — one beyond a halo_depth=2 budget — so
        # the vertex Laplacian's ring is re-armed before the final
        # gradient (see vector_laplacian_del4_3d).
        (lap_zeta_v,) = mid_refresh(lap_zeta_v)

    v0 = mesh.verticesOnEdge[0]
    v1 = mesh.verticesOnEdge[1]
    dv_safe = jnp.maximum(mesh.dvEdge, 1e-30)[:, None]
    # Tangential gradient of ∇²ζ along the edge (from v0 to v1).
    grad_tangent = (lap_zeta_v[v1] - lap_zeta_v[v0]) / dv_safe  # (nEdges, nlev)

    # Sign: the discrete operator satisfies
    # ``curl_vertex(grad_tangent(φ)) = −∇²φ`` on this mesh (verified in
    # ``tests/ocean/unit/test_biharmonic_vorticity.py``; correlation +1
    # between ``curl(F)`` and ``−∇⁴ζ`` when F = +grad_tangent(∇²ζ)).
    # Hence returning ``+grad_tangent(∇²ζ)`` gives ``curl(K_ζ·F) = −K_ζ·∇⁴ζ``
    # in the vorticity equation — damping for K_ζ > 0.
    #
    # Note: the caller is responsible for applying ``edge_mask`` to the
    # returned force (same convention as ``vector_laplacian_del4_3d``,
    # ``smagorinsky_biharmonic_3d`` etc.). See ocean-expert audit
    # 2026-04-24 for a discussion of land-contaminated ζ bleeding across
    # partial-land triangles — this is a codebase-wide concern for all
    # curl-based operators, not specific to this one.
    return grad_tangent


def scalar_del2_cell_3d(q_cell_3d, mesh):
    """Unweighted conservative Laplacian of a cell scalar, all levels (SCVT).

    Two-point flux form on the orthogonal Voronoi dual
    (Ringler et al. 2010, eq. 22 applied to a cell scalar):

        lap(q)_c = (1 / A_c) * sum_e sign_ce * dvEdge_e
                                * (q_c2 - q_c1) / dcEdge_e

    the composition of :func:`gradient_edge_3d` and
    :func:`divergence_cell_3d`, so the flux through every edge enters its
    two cells with opposite sign and ``sum_c A_c * q_c`` is conserved
    exactly in exact arithmetic (per level — the operator is purely
    horizontal); in fp32 to floating-point roundoff (~1e-7 relative).

    Monotone (discrete max principle, hence positivity-preserving for
    q >= 0) when used explicitly as ``q + nu*dt*lap`` under the CFL bound
    ``nu * dt * g_max <= 1`` with
    ``g_max = max_c (1/A_c) sum_e dvEdge_e/dcEdge_e`` — every updated value
    is then a convex combination of the old stencil values (all edge weights
    positive on the orthogonal dual).  The caller enforces the bound;
    :func:`scalar_del2_cell_cfl_factor` returns ``g_max`` (see the MPAS q_v
    smoother's setup guard in ``_run_column``).

    NOTE: this is UNWEIGHTED (mixing-ratio, not mass-weighted).  A
    mass-weighted ``div(dp*grad q)/dp`` would conserve ``sum_c A_c dp_c q_c``
    but REQUIRES dp > 0 everywhere; the default hybrid sigma-pressure
    coordinate yields ``dp_k = dA_k*p_ref + dB_k*p_s`` with ``dA_k < 0`` near
    the surface, so surface dp goes <= 0 for p_s below ~2/3 p_ref (~660 hPa,
    reached over high terrain) and the division is non-finite.  That form is
    therefore intentionally NOT offered here; if you need it, use a separate
    weighted-flux implementation ``div(dp_edge*grad q)/dp`` AFTER asserting
    dp > 0 on your coordinate — it cannot be obtained by pre-weighting ``q``.

    Parameters
    ----------
    q_cell_3d : jax.Array, shape (nCells, nlev)
    mesh : VoronoiMesh

    Returns
    -------
    jax.Array, shape (nCells, nlev) — lap(q), units [q]/m^2.
    """
    grad = gradient_edge_3d(q_cell_3d, mesh)  # (nEdges, nlev)
    return divergence_cell_3d(grad, mesh)


def scalar_del4_cell_3d(q_cell_3d, mesh, *, mid_refresh=None):
    """Biharmonic (``-del2(del2)``) of a cell scalar, all levels.

    Sign convention matches :func:`vector_laplacian_del4_3d`: the returned
    tendency DAMPS when added as ``q + dt * nu4 * scalar_del4_cell_3d(q)``,
    because ``del2(del2)`` of a wave carries ``+k^4``.

    Why a scalar biharmonic exists alongside the Laplacian: a coefficient
    strong enough to hold grid-scale noise down with a Laplacian also flattens
    the resolved gradients, because the Laplacian's damping falls off slowly
    with scale.  The biharmonic's selectivity follows exactly, with no
    continuum approximation: since it is ``-del2(del2)``, its eigenvalue on
    every mesh eigenmode is exactly MINUS THE SQUARE of the Laplacian's, so the
    ratio of damping between any two scales is SQUARED.  Measured on the
    40962-cell SCVT at subdivision 6 (Rayleigh quotients on degree-166 and
    degree-83 zonal harmonics, i.e. 240 km and 479 km wavelengths): the
    Laplacian damps the shorter scale 2.47x faster than the longer one, the
    biharmonic 6.08x.  The textbook continuum figures for those two scales are
    4 and 16 — do NOT quote them for this operator; the discrete values are
    smaller and are what the filter actually delivers.

    Each pass conserves ``sum_c A_c q_c`` per level exactly (in exact
    arithmetic), so the composition does too.  Note this is the MIXING-RATIO
    integral, not water: with varying layer mass it does not conserve column
    water vapour, exactly as for the Laplacian.

    NOT monotone: unlike the Laplacian this has no discrete maximum principle,
    so an explicit update can overshoot and undershoot near sharp gradients and
    the caller's positivity floor is load-bearing rather than a no-op.  The
    explicit stability bound is ``nu4 * dt * g_max^2 <= 1/2`` with ``g_max``
    from :func:`scalar_del2_cell_cfl_factor`.  Gershgorin on the Laplacian
    gives ``|lambda| <= 2*g_max`` (diagonal ``-g_c``, off-diagonal row sum
    ``g_c``) — NOT ``g_max``; the biharmonic's spectral radius is therefore at
    most ``4*g_max^2``, and forward-Euler stability ``nu4*|lambda|*dt <= 2``
    reduces to the bound above.  Measured on the 40962-cell SCVT at
    subdivision 6 the Laplacian's spectral radius is ``1.364 * g_max``, inside
    the factor-two bound, so the guard is conservative by about a factor two.

    Parameters
    ----------
    q_cell_3d : jax.Array, shape (nCells, nlev)
    mesh : VoronoiMesh
    mid_refresh : Callable(array) -> array, optional
        Distributed-only halo refresh applied to the INTERMEDIATE Laplacian,
        for a partition whose halo is only one cell deep — the two-pass stencil
        reaches two.  MEASURED: at this partitioner's default halo depth the
        local mesh already carries the second ring, so owned cells match serial
        to 1e-13 WITHOUT this argument (test_biharmonic_owned_cells_match_
        serial).  It is therefore redundant in the default configuration and is
        kept for a shallower one.  ``None`` is the byte-identical default.

    Returns
    -------
    jax.Array, shape (nCells, nlev) — ``-del2(del2(q))``, units [q]/m^4.
    """
    lap = scalar_del2_cell_3d(q_cell_3d, mesh)
    if mid_refresh is not None:
        lap = mid_refresh(lap)
    return -scalar_del2_cell_3d(lap, mesh)


def scalar_del2_cell_cfl_factor(mesh):
    """Geometry factor ``g_max`` for the explicit plain-del2 stability bound.

    The explicit update ``q + nu*dt*scalar_del2_cell_3d(q, mesh)`` is a
    convex combination of the cell's stencil values — hence discrete-max-
    principle / positivity preserving — iff

        nu * dt * g_max <= 1 ,   g_c = (1/A_c) * sum_e dvEdge_e/dcEdge_e ,
        g_max = max_c g_c .

    (All edge weights are positive on the orthogonal SCVT dual, so the
    diagonal coefficient ``1 - nu*dt*g_c`` stays non-negative under the
    bound.)  Geometry-only — independent of ``q`` and ``dt`` — so a caller
    enforces the bound once at setup.  Shared by the MPAS q_v smoother's
    setup guard and its unit test so the two cannot drift.  numpy: the mesh
    is static, this never runs inside a traced/jit region.

    Parameters
    ----------
    mesh : VoronoiMesh

    Returns
    -------
    float — ``g_max`` [1/m^2].
    """
    import numpy as np

    eoc = np.asarray(mesh.edgesOnCell)          # (maxEdges, nCells)
    mask = eoc >= 0
    safe = np.maximum(eoc, 0)
    dv = np.asarray(mesh.dvEdge)[safe]
    dc = np.asarray(mesh.dcEdge)[safe]
    g_cell = np.sum(
        np.where(mask, dv / np.maximum(dc, 1e-30), 0.0),
        axis=0) / np.asarray(mesh.areaCell)
    return float(np.max(g_cell))


def vector_laplacian_row_sum(mesh):
    """Per-edge Gershgorin row sum ``G_e`` [1/m^2] of :func:`vector_laplacian_del2_3d`.

    The operator is ``grad(div u) - grad_t(curl u)``.  Its row at edge e takes
    the divergence of the edge's two cells (``(1/A_c) sum dvEdge``) over
    ``dcEdge_e`` and the curl of its two vertices (``(1/A_v) sum dcEdge``) over
    ``dvEdge_e``, so the sum of the absolute coefficients is

        G_e = (S_c0 + S_c1) / dcEdge_e + (T_v0 + T_v1) / dvEdge_e ,
        S_c = (1/areaCell_c) sum_{e' of c} dvEdge_e' ,
        T_v = (1/areaTriangle_v) sum_{e' of v} dcEdge_e' .

    It bounds the operator's eigenvalues touching that edge from the actual
    local geometry (32 / dc**2 on a regular hexagon), unlike a spacing taken
    from meshDensity.  Edges with a missing cell or vertex (the outer ring of a
    partition's local mesh, padding) get 0.  jax.numpy, so it can run inside a
    traced step on a rank-local mesh.
    """
    eoc = jnp.asarray(mesh.edgesOnCell)
    eov = jnp.asarray(mesh.edgesOnVertex)
    dv = jnp.asarray(mesh.dvEdge)
    dc = jnp.asarray(mesh.dcEdge)
    s_cell = jnp.sum(jnp.where(eoc >= 0, dv[jnp.maximum(eoc, 0)], 0.0), axis=0) / jnp.asarray(mesh.areaCell)
    t_vert = jnp.sum(jnp.where(eov >= 0, dc[jnp.maximum(eov, 0)], 0.0), axis=0) / jnp.where(
        jnp.asarray(mesh.areaTriangle) > 0, jnp.asarray(mesh.areaTriangle), 1.0)
    c0, c1 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    v0, v1 = mesh.verticesOnEdge[0], mesh.verticesOnEdge[1]
    complete = (c0 >= 0) & (c1 >= 0) & (v0 >= 0) & (v1 >= 0) & (dc > 0) & (dv > 0)
    g = ((s_cell[jnp.maximum(c0, 0)] + s_cell[jnp.maximum(c1, 0)]) / jnp.where(dc > 0, dc, 1.0)
         + (t_vert[jnp.maximum(v0, 0)] + t_vert[jnp.maximum(v1, 0)]) / jnp.where(dv > 0, dv, 1.0))
    return jnp.where(complete, g, 0.0)


# ============================================================================
# MPAS-Atmosphere 3rd/4th-order scalar edge reconstruction
# (Skamarock & Gassmann 2011, doi:10.1175/MWR-D-10-05056.1)
# ============================================================================

class MPASAdvectionCoefs(NamedTuple):
    """Per-edge stencil of the MPAS-A scalar edge reconstruction.

    ``adv_cells`` (nAdvMax, nEdges) int32 cell indices (padding -> 0 with zero
    weight); ``adv_coefs`` / ``adv_coefs_3rd`` (nAdvMax, nEdges) the MPAS
    ``adv_coefs`` / ``adv_coefs_3rd`` WITHOUT the ``dvEdge`` factor (the
    TRiSK divergence here applies it) and WITHOUT ``config_coef_3rd_order``
    (applied by the caller, as ``atm_couple_coef_3rd_order`` does).  The edge
    value for an edge-normal flow ``u`` (positive c1 -> c2) is
    ``sum_j (adv_coefs + sign(u) * coef_3rd * adv_coefs_3rd)_j q[adv_cells_j]``.
    """
    adv_cells: jnp.ndarray
    adv_coefs: jnp.ndarray
    adv_coefs_3rd: jnp.ndarray


def _arc_length(a, b):
    """MPAS ``arc_length`` (unit sphere): ``r * 2 asin(|b - a| / 2r)``."""
    r = np.sqrt(np.sum(a * a))
    c = np.sqrt(np.sum((b - a) ** 2))
    return r * 2.0 * np.arcsin(c / (2.0 * r))


def _sphere_angle(a, b, c):
    """MPAS ``sphere_angle``: signed angle at A of the spherical triangle ABC
    (half-angle formula, eq. 28), positive when ``(AB x AC) . A >= 0``."""
    sa, sb, sc = _arc_length(b, c), _arc_length(a, c), _arc_length(a, b)
    d = np.cross(b - a, c - a)
    s = 0.5 * (sa + sb + sc)
    sin_angle = np.sqrt(min(1.0, max(0.0, (np.sin(s - sb) * np.sin(s - sc))
                                     / (np.sin(sb) * np.sin(sc)))))
    ang = 2.0 * np.arcsin(max(min(sin_angle, 1.0), -1.0))
    return ang if np.dot(d, a) >= 0.0 else -ang


def _arc_bisect(a, b):
    """MPAS ``arc_bisect``: great-circle midpoint of A and B."""
    r = np.sqrt(np.sum(a * a))
    c = 0.5 * (a + b)
    return r * c / np.sqrt(np.sum(c * c))


def mpas_deriv_two(mesh):
    """Port of MPAS-A ``atm_initialize_advection_rk`` (init_atmosphere
    ``mpas_atm_advection.F``), spherical branch, ``polynomial_order = 2``,
    ``least_squares`` with unit weights: per cell, a least-squares quadratic
    ``1, x, y, x^2, xy, y^2`` through the cell and its ``nEdgesOnCell``
    neighbours on the local tangent plane (``x`` along the local meridian
    direction ``theta_abs``), then for each of the cell's edges the second
    derivative along the cell-centre -> edge-midpoint direction
    ``2 cos^2 b4 + 2 cos sin b5 + 2 sin^2 b6`` as weights on the stencil.

    Returns ``deriv_two`` (maxEdges + 1, 2, nEdges) float64: index 0 the cell
    itself, ``1 + i`` its neighbour ``cellsOnCell[i]``; slot 0/1 of axis 1 for
    ``cellsOnEdge[0]`` / ``[1]``.  A cell with a missing neighbour keeps zero
    weights (MPAS skips cells whose stencil leaves the halo).  Host-side numpy:
    mesh geometry is static.  Raises on a zonally periodic (seam-shifted) mesh,
    whose 3-D cell positions do not give the stencil's geometry.
    """
    xc_all = np.stack([np.asarray(mesh.xCell, np.float64), np.asarray(mesh.yCell, np.float64),
                       np.asarray(mesh.zCell, np.float64)], axis=1)
    xv_all = np.stack([np.asarray(mesh.xVertex, np.float64), np.asarray(mesh.yVertex, np.float64),
                       np.asarray(mesh.zVertex, np.float64)], axis=1)
    xc_all /= np.linalg.norm(xc_all, axis=1, keepdims=True)
    xv_all /= np.linalg.norm(xv_all, axis=1, keepdims=True)
    radius = float(mesh.radius)
    neoc = np.asarray(mesh.nEdgesOnCell)
    eoc = np.asarray(mesh.edgesOnCell)
    coc = np.asarray(mesh.cellsOnCell)
    coe = np.asarray(mesh.cellsOnEdge)
    voe = np.asarray(mesh.verticesOnEdge)
    dc = np.asarray(mesh.dcEdge, np.float64)
    max_edges = eoc.shape[0]
    deriv_two = np.zeros((max_edges + 1, 2, coe.shape[1]))
    north = np.array([0.0, 0.0, 1.0])
    for ic in range(xc_all.shape[0]):
        ne = int(neoc[ic])
        nbrs = coc[:ne, ic]
        if np.any(nbrs < 0):
            continue                                   # stencil leaves the mesh
        pts = np.concatenate([[ic], nbrs])
        xc = xc_all[pts]
        n = ne + 1
        # periodic-seam guard: the arc between neighbours must be dcEdge
        arcs = np.array([radius * _arc_length(xc[0], xc[i + 1]) for i in range(ne)])
        if np.any(np.abs(arcs - dc[eoc[:ne, ic]]) > 1.0e-3 * dc[eoc[:ne, ic]]):
            raise ValueError("mpas_deriv_two: cell-centre arcs disagree with dcEdge "
                             f"at cell {ic} (zonally periodic seam mesh?); unsupported")
        if xc[0, 2] == 1.0:
            theta_abs = 0.5 * np.pi
        else:
            theta_abs = 0.5 * np.pi - _sphere_angle(xc[0], xc[1], north)
        thetav = np.empty(n - 1)
        for i in range(n - 1):
            ip2 = i + 2 if i + 2 < n else 1
            thetav[i] = _sphere_angle(xc[0], xc[i + 1], xc[ip2])
        thetat = np.empty(n - 1)
        thetat[0] = theta_abs
        for i in range(1, n - 1):
            thetat[i] = thetat[i - 1] + thetav[i - 1]
        xp = np.cos(thetat) * arcs
        yp = np.sin(thetat) * arcs
        amat = np.zeros((n, 6))
        amat[0, 0] = 1.0
        amat[1:, 0] = 1.0
        amat[1:, 1] = xp
        amat[1:, 2] = yp
        amat[1:, 3] = xp ** 2
        amat[1:, 4] = xp * yp
        amat[1:, 5] = yp ** 2
        # poly_fit_2 with unit weights: b = (A^T A)^{-1} A^T
        bmat = np.linalg.solve(amat.T @ amat, amat.T)          # (6, n)
        for i in range(ne):
            ie = eoc[i, ic]
            xe = _arc_bisect(xv_all[voe[0, ie]], xv_all[voe[1, ie]])
            thetae = _sphere_angle(xc[0], xc[i + 1], xe) + thetat[i]
            ct, st = np.cos(thetae), np.sin(thetae)
            slot = 0 if ic == coe[0, ie] else 1
            deriv_two[:n, slot, ie] = (2.0 * ct * ct * bmat[3] + 2.0 * ct * st * bmat[4]
                                       + 2.0 * st * st * bmat[5])
    return deriv_two


def mpas_advection_coefficients(mesh, *, partial: bool = False) -> MPASAdvectionCoefs:
    """Port of MPAS-A ``atm_adv_coef_compression`` (``mpas_atm_core.F``) on
    top of :func:`mpas_deriv_two`: edge stencil = cell1, cell2, cell1's other
    neighbours, then cell2's neighbours not yet listed;

        adv_coefs     = -dcEdge^2/12 (d2_cell1 + d2_cell2) + 1/2 (cell1 + cell2)
        adv_coefs_3rd = -dcEdge^2/12 (d2_cell1 - d2_cell2)

    (Skamarock & Gassmann 2011 eqs. 10-11).  Unlike MPAS the ``dvEdge`` factor
    and ``config_coef_3rd_order`` are left to the caller.  Host-side numpy.

    An edge whose stencil leaves the mesh is an error; ``partial=True`` (a rank's
    partition, whose outermost edges reach no owned cell) drops the missing cells,
    whose neighbours :func:`mpas_deriv_two` has left without weights."""
    d2 = mpas_deriv_two(mesh)
    neoc = np.asarray(mesh.nEdgesOnCell)
    coc = np.asarray(mesh.cellsOnCell)
    coe = np.asarray(mesh.cellsOnEdge)
    dc = np.asarray(mesh.dcEdge, np.float64)
    n_edges = coe.shape[1]
    n_max = 2 + 2 * (coc.shape[0] - 1)
    cells = np.zeros((n_max, n_edges), np.int32)
    c4 = np.zeros((n_max, n_edges))
    c3 = np.zeros((n_max, n_edges))
    for ie in range(n_edges):
        c1, c2 = int(coe[0, ie]), int(coe[1, ie])
        lst = [c1, c2]
        for cell in (c1, c2):
            if cell >= 0:
                lst += [int(c) for c in coc[:neoc[cell], cell] if c not in lst]
        if any(c < 0 for c in lst):
            if not partial:
                raise ValueError(f"mpas_advection_coefficients: edge {ie} stencil leaves the mesh")
            lst = [c for c in lst if c >= 0]
        idx = {c: j for j, c in enumerate(lst)}
        for slot, cell, sgn in ((0, c1, 1.0), (1, c2, -1.0)):
            if cell < 0:
                continue
            stencil = [cell] + [int(c) for c in coc[:neoc[cell], cell]]
            for k, c in enumerate(stencil):
                if c < 0:
                    continue
                c4[idx[c], ie] += d2[k, slot, ie]
                c3[idx[c], ie] += sgn * d2[k, slot, ie]
        c4[:len(lst), ie] *= -dc[ie] ** 2 / 12.0
        c3[:len(lst), ie] *= -dc[ie] ** 2 / 12.0
        ends = [c for c in (c1, c2) if c >= 0]
        for c in ends:
            c4[idx[c], ie] += 1.0 / len(ends)
        cells[:len(lst), ie] = lst
    return MPASAdvectionCoefs(jnp.asarray(cells), jnp.asarray(c4), jnp.asarray(c3))


def mpas_edge_reconstruction(q_cell, coefs: MPASAdvectionCoefs):
    """Edge values of a cell field from the MPAS stencil: returns
    ``(sum adv_coefs q, sum adv_coefs_3rd q)``, each (nEdges, ...) for
    ``q_cell`` (nCells, ...).  The 3rd-order edge value for a flow of sign
    ``s`` is ``first + s * coef_3rd_order * second``."""
    ac = coefs.adv_cells                                         # (nAdv, nEdges)
    extra = (None,) * (q_cell.ndim - 1)
    w4 = coefs.adv_coefs.astype(q_cell.dtype)
    w3 = coefs.adv_coefs_3rd.astype(q_cell.dtype)
    g0 = q_cell[ac[0]]
    acc4 = w4[0][(slice(None),) + extra] * g0
    acc3 = w3[0][(slice(None),) + extra] * g0
    for k in range(1, ac.shape[0]):
        gk = q_cell[ac[k]]
        acc4 = acc4 + w4[k][(slice(None),) + extra] * gk
        acc3 = acc3 + w3[k][(slice(None),) + extra] * gk
    return acc4, acc3


def edge_normal_velocity_from_streamfunction(psi_vertex, mesh):
    """Edge-normal velocity ``u . n = -(psi[v1] - psi[v0]) / dvEdge`` of the
    rotational wind ``u = k x grad(psi)`` (so ``u_east = -dpsi/(a dphi)``),
    with ``n`` the c1 -> c2 normal and ``v0 -> v1`` along ``k x n``.  Its TRiSK
    divergence is zero to round-off (each vertex value enters a cell's edge
    sum twice with opposite signs).  ``psi_vertex`` (nVertices, ...)."""
    v0, v1 = mesh.verticesOnEdge[0], mesh.verticesOnEdge[1]
    dv = mesh.dvEdge.astype(psi_vertex.dtype).reshape((-1,) + (1,) * (psi_vertex.ndim - 1))
    return -(psi_vertex[v1] - psi_vertex[v0]) / dv
