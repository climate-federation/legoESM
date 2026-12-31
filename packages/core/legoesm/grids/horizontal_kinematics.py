"""Cell-centred horizontal kinematics on spherical grids.

Lat-lon uses centred differences, a polar vector halo and explicit
``tan(latitude) / radius`` terms. On the other grids the diagnostic
differentiates Earth-fixed Cartesian wind components and projects the
derivatives onto the local tangent plane. This projection includes the
spherical connection terms without a division by cos(latitude).

* Cubed sphere uses its centred differences and scalar face halos. The
  tangent-plane Jacobian accounts for the oblique grid-line directions.
* FV3 duo uses the same Jacobian on its native A-grid centers and scalar halos.
* Voronoi/MPAS uses its edge-normal Green-Gauss weights, with the centre
  value subtracted to annihilate constants.
* ICON triangles use the existing Green-Gauss east/north gradients.
* Gaussian grids use spherical-harmonic analysis and the spectral gradient.

The separate ``strain_rates`` entry point serves the sea ice. On the cubed sphere
and on Voronoi meshes it is one half of an ``ice_stencil``, whose other half is the
force of the ice stress (``stress_divergence`` of the sea ice).
"""

from __future__ import annotations

from math import isqrt

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.operators_3d import gradient_x_3d_core, gradient_y_3d_core
from legoesm.core.operators_icon import grad_green_gauss
from legoesm.grids.cubed_sphere import CubedSphereGrid, FV3DuoGridBundle, rotate_winds_grid_to_geo
from legoesm.grids.fv3_duo_halos import ext_scalar_sixface_allk
from legoesm.grids.gaussian import GaussianGrid, sh_analysis_3d, spectral_gradient_3d
from legoesm.grids.halo import get_halo_backend, get_mpi_topology, pad_halo_4d
from legoesm.grids.halo_latlon import pad_halo_latlon, pad_halo_vector_latlon
from legoesm.grids.icon_grid import ICONGrid
from legoesm.grids.latlon import LatLonGrid
from legoesm.grids.voronoi import VoronoiMesh


def _is_latlon_grid(grid) -> bool:
    return isinstance(grid, LatLonGrid)


def _is_voronoi_mesh(grid) -> bool:
    return isinstance(grid, VoronoiMesh)


def cell_gradient_voronoi(
    f_cell: jnp.ndarray,
    mesh: VoronoiMesh,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Cell-centered Green-Gauss gradient on a Voronoi mesh.

    ∂f/∂x|_C = (1/A_C) Σ_e f_e · n_e_x · L_e · s_{e,C}
    ∂f/∂y|_C = (1/A_C) Σ_e f_e · n_e_y · L_e · s_{e,C}

    where ``f_e = 0.5 · (f_{c1} + f_{c2})`` is the edge-averaged
    value, ``n_e = (cos(angleEdge), sin(angleEdge))`` is the
    edge-normal direction (oriented c1→c2 in ``cellsOnEdge``),
    ``L_e = dvEdge`` is the edge length, ``s_{e,C} =
    edgeSignOnCell`` is +1 if the edge-normal points out of C,
    −1 otherwise, and ``A_C = areaCell``.

    Boundary edges (single-cell) use ``f_e = f_{c1}`` (one-sided).

    Returns
    -------
    df_dx, df_dy : array ``(nCells,)``
    """
    eoc = mesh.edgesOnCell  # (maxEdges, nCells)
    sign = mesh.edgeSignOnCell  # (maxEdges, nCells)
    mask = (eoc >= 0).astype(f_cell.dtype)
    eoc_safe = jnp.maximum(eoc, 0)

    c1 = mesh.cellsOnEdge[0]
    c2 = mesh.cellsOnEdge[1]
    c1_safe = jnp.maximum(c1, 0)
    c2_safe = jnp.maximum(c2, 0)
    interior = c2 >= 0
    f_edge = jnp.where(
        interior,
        0.5 * (f_cell[c1_safe] + f_cell[c2_safe]),
        f_cell[c1_safe],
    )

    cos_a = jnp.cos(mesh.angleEdge)
    sin_a = jnp.sin(mesh.angleEdge)
    dv = mesh.dvEdge

    f_e_x = f_edge * cos_a * dv
    f_e_y = f_edge * sin_a * dv

    f_e_x_gathered = f_e_x[eoc_safe]  # (maxEdges, nCells)
    f_e_y_gathered = f_e_y[eoc_safe]

    flux_x = sign * f_e_x_gathered * mask
    flux_y = sign * f_e_y_gathered * mask

    df_dx = jnp.sum(flux_x, axis=0) / mesh.areaCell
    df_dy = jnp.sum(flux_y, axis=0) / mesh.areaCell
    return df_dx, df_dy


# --- cube sea-ice stencil (see ``cubed_sphere_ice_stencil``) ---
# The four cells around a corner, counter-clockwise: offsets and signs in x and y.
_RING_AT = ((0, 0), (1, 0), (1, 1), (0, 1))
_RING_X = np.array([-1.0, 1.0, 1.0, -1.0])
_RING_Y = np.array([-1.0, -1.0, 1.0, 1.0])
# Weight of the stress differences between the cells around a corner. 1 gives the
# centred five-point difference. A cell at a cube corner (a 120 degree rhombus) has
# one such corner inside its face against two on panel edges; they cancel for a
# linear stress, as they must, if the panel edges carry 4/7 of the inside weight.
_PANEL_EDGE_DIFFERENCE_WEIGHT = 4.0 / 7.0


def _corner_ring(field):
    """The four cells around every cell corner on axis 3 (order of ``_RING_AT``)."""
    n = field.shape[1] - 1
    return jnp.stack([field[:, i:i + n, j:j + n] for i, j in _RING_AT], axis=3)


def _dot(a, b):
    return jnp.sum(a * b, axis=-1, keepdims=True)


def _unit(vector):
    return vector / jnp.sqrt(_dot(vector, vector))


def _corner_pull(cell, basis, up, grad):
    """``pull[..., k, j, s, b]``: wind b of cell j around a corner to the strain rate
    s = 11, 22, 12 of cell k, both in the cells' own bases.

    ``up`` is the corner, ``cell`` the centres around it (unit vectors) and ``basis``
    their tangent bases; ``grad[..., k, j, :]`` is the gradient at the corner per
    unit of wind at j, as the strain of k sees it. Winds are projected from the
    centre of the sphere, where solid rotation is a linear field; stresses, and so
    the strain rates, are carried along the great circle.
    """
    high = _dot(cell, up)
    lean = _dot(basis, up[..., None, :])
    turned = basis - lean / (1.0 + high[..., None]) * (cell + up)[..., None, :]
    wind = jnp.einsum("...kai,...jbi->...kjab", turned, basis / high[..., None])
    wind_1, wind_2 = wind[..., 0, :], wind[..., 1, :]
    slope = jnp.einsum("...kai,...kji->...kja", turned, grad)
    slope_1, slope_2 = slope[..., 0:1], slope[..., 1:2]
    return jnp.stack((wind_1 * slope_1, wind_2 * slope_2,
                      0.5 * (wind_1 * slope_2 + wind_2 * slope_1)), axis=-2)


def cubed_sphere_ice_stencil(grid):
    """Nine-point sea-ice stencil on the cube that closes torque and work.

    Returns ``(strain, force, loss_area, mean)``. ``strain[p, q, s, b]`` takes wind
    component b of the neighbour ``(p - 1, q - 1)`` to the strain rate s = 11, 22, 12;
    ``force[p, q, b, s]`` takes its stress to the force per area; ``mean[p, q, 0, 0]``
    is its weight in ``mean_over_corners``. Strain and force are built from one matrix
    ``pull`` per cell corner, so the force is the exact adjoint:

        sum(area * u.F) = -sum(loss_area * S:eps)        (work = loss)
        sum(area * r x F) = 0                            (no net torque)

    to round-off for any wind and stress. The second holds because solid rotation
    has no strain: velocities are projected from the centre of the sphere onto
    the plane at the corner, where solid rotation is a linear field, and linear
    fields are differentiated exactly.

    Accuracy: second order inside a face, first order in the cells beside a panel
    edge and at the eight cube corners. The grid lines kink there. The areas of the
    adjoint pair must still add up to the sphere, and the 3/8 of a cell that is
    missing where only three cells meet is spread along the edges, about 1/(4 n)
    per cell. ``loss_area`` carries it: 3/4 of the cell at a cube corner, and inside
    a face the cell area only up to O(1/n^2). The loss closes with it, not with
    ``grid.area``.
    The force of a stress made from these strain rates (viscous ice) stays about 1 %
    (rms) off beside the edges at any n, but the wind that solves the balance of
    forces converges at second order.

    Land and open water take part with zero wind and stress; the force computed
    there is the reaction of the coast and the ice edge. The walls of a one-face
    panel carry no stress. The panel edges must be mirror planes, as on the
    equiangular and the ed cube (``create_cubed_sphere(stretch_fac=...)`` moves the
    cells but keeps the areas and angles of the plain cube: no operator closes there).
    """
    mpi = get_halo_backend() == "mpi"
    if mpi and get_mpi_topology().tiling != (1, 1):
        raise NotImplementedError("the cube ice stencil needs whole faces on a rank, "
                                  f"got tiling={get_mpi_topology().tiling}")
    n = grid.lat.shape[1]
    if n < 2:
        raise ValueError(f"the cube ice stencil needs at least 2x2 cells per face, got n={n}")
    walled = grid.lat.shape[0] == 1 and not mpi        # one-face panel: no neighbours
    x, y = _cubed_sphere_basis(grid)
    deep = pad_halo_4d(jnp.stack((grid.x_cart, grid.y_cart, grid.z_cart), axis=-1), halo=2)
    # Plain copies: a halo cell keeps its own place and its own basis.
    cell = _corner_ring(deep[:, 1:-1, 1:-1])
    basis = _corner_ring(pad_halo_4d(jnp.concatenate((x, y), axis=-1)))
    basis = basis.reshape(*basis.shape[:-1], 2, 3)
    ring_x, ring_y = (jnp.asarray(q[:, None], cell.dtype) for q in (_RING_X, _RING_Y))

    end = np.isin(np.arange(n + 1), (0, n))
    on_x, on_y = end[:, None, None, None], end[None, :, None, None]
    cube, edge = (on_x & on_y) & (not walled), (on_x ^ on_y) & (not walled)
    lost = np.zeros((n + 1, n + 1, 4, 1), bool)        # the fourth cell of a cube corner
    if not walled:
        lost[[0, n, n, 0], [0, 0, n, n], np.arange(4)] = True
    cell = jnp.where(lost, 0.5 * (jnp.roll(cell, 1, axis=3) + jnp.roll(cell, -1, axis=3)), cell)
    if walled:       # the halo repeats the wall cells: any real ring will do, it is masked below
        cell = jnp.where(on_x | on_y, cell[:, 1:2, 1:2], cell)

    # Centres of the faces on the panel edges, extrapolated from both sides.
    faces = []
    for side, out in () if walled else ((0, 1), (-1, -1)):
        r0, r1, r2, r3 = (side + out * q for q in range(4))
        for d in (deep, jnp.swapaxes(deep, 1, 2)):
            d = d[:, :, 2:-2]
            faces.append(_unit(3.0 * (d[:, r1] + d[:, r2]) - d[:, r0] - d[:, r3]))
    every = slice(None)
    up = _unit(jnp.sum(jnp.where(lost, 0.0, cell), axis=3, keepdims=True))
    for q, f in enumerate(faces):
        side = (0, -1)[q // 2]
        at = (every, side, slice(1, -1)) if q % 2 == 0 else (every, slice(1, -1), side)
        up = up.at[at].set(_unit(f[:, 1:] + f[:, :-1])[..., None, :])

    # The control volume of a cell crosses the line to the next cell half way,
    # but on a panel edge at the centre of the common face.
    high = _dot(cell, up)
    flat = cell / high - up
    cross = 0.5 * (flat + jnp.roll(flat, -1, axis=3))
    for q, f in enumerate(faces):
        side, low, top = (0, -1)[q // 2], slice(None, -1), slice(1, None)
        for at in (((side, top, 0), (side, low, 2)) if q % 2 == 0
                   else ((low, side, 1), (top, side, 3))):
            u = up[(every, *at[:2], 0)]
            cross = cross.at[(every, *at)].set(f / _dot(f, u) - u)
    # Cube corner: the third face, 120 degrees from the two of this panel.
    third = jnp.where(lost, -jnp.roll(cross, -1, axis=3) - jnp.roll(cross, -2, axis=3), 0.0)
    cross = jnp.where(lost | np.roll(lost, -1, axis=2), third + jnp.roll(third, -1, axis=3), cross)
    grad = jnp.cross(up, jnp.roll(cross, 1, axis=3) - cross)

    # Balance of moments about the corner: the shear on the faces along the edge
    # must turn it as much as the shear on the faces across. Changes panel edges only.
    side_y = on_y & ~on_x
    across = _unit(jnp.where(side_y, flat[..., 3:4, :], flat[..., 1:2, :]) - flat[..., 0:1, :])
    along = jnp.cross(up, across)
    area = jnp.sum(_dot(flat, across) * _dot(grad, across), axis=3, keepdims=True)
    stretch = area / jnp.sum(_dot(flat, along) * _dot(grad, along), axis=3, keepdims=True)
    grad = grad + (stretch - 1.0) * _dot(grad, along) * along

    # Stress at the corner: interpolated along the edge, the mean of three at a cube corner.
    pair, place = jnp.where(side_y, ring_x, ring_y), _dot(flat, along)
    share = 0.25 * (1.0 - pair * jnp.sum(place, axis=3, keepdims=True)
                    / jnp.sum(pair * place, axis=3, keepdims=True))
    share = jnp.where(cube, jnp.where(lost, 0.0, 1.0 / 3.0), share)

    # The part ``bend`` of the wind that is not linear over the four cells works
    # on the stress differences between them.
    twist = ring_x * ring_y
    bend = 0.25 * (twist - _dot(grad, jnp.sum(twist * flat, axis=3, keepdims=True)) / area)
    half_x, half_y = (0.25 * jnp.sum(q * flat, axis=3, keepdims=True) for q in (ring_x, ring_y))
    inner = jnp.where(
        cube, 0.0, jnp.where(edge, _PANEL_EDGE_DIFFERENCE_WEIGHT, 1.0)).astype(cell.dtype)
    slope = inner * jnp.cross(ring_y * half_y - ring_x * half_x, up)
    grad = share[..., None] * grad[..., None, :, :] + slope[..., None, :] * bend[..., None, :, :]

    pull = _corner_pull(cell, basis, up, grad)
    weight = (share * area)[..., 0]
    if walled:                                         # no stress on the walls
        pull = jnp.where((on_x | on_y)[..., None, None], 0.0, pull)
        weight = jnp.where((on_x | on_y)[..., 0], 0.0, weight)

    # Collect the four corners of each cell.
    shape = (3, 3, *grid.lat.shape, 3, 2)
    strain, force = jnp.zeros(shape, pull.dtype), jnp.zeros(shape, pull.dtype)
    loss_area, mean = 0.0, jnp.zeros(shape[:-2], pull.dtype)
    for k, (ki, kj) in enumerate(_RING_AT):            # the corner where this cell is entry k
        here = (every, slice(1 - ki, 1 - ki + n), slice(1 - kj, 1 - kj + n))
        loss_area = loss_area + weight[here][..., k]
        for j, (ji, jj) in enumerate(_RING_AT):
            at = (1 - ki + ji, 1 - kj + jj)
            strain = strain.at[at].add(pull[here][..., k, j, :, :])
            force = force.at[at].add(-pull[here][..., j, k, :, :])
            mean = mean.at[at].add(weight[here][..., k] * share[here][..., j, 0])
    strain = strain / (loss_area * grid.radius)[..., None, None]
    count = jnp.asarray([[1.0], [1.0], [2.0]], force.dtype)      # S:eps holds the shear twice
    force = force * count * (grid.radius / grid.area)[..., None, None]
    return (jnp.moveaxis(strain, (-2, -1), (2, 3)), jnp.moveaxis(force, (-1, -2), (2, 3)),
            loss_area * grid.radius**2, (mean / loss_area)[:, :, None, None])


def _apply_nine_point(stencil, *fields):
    """Sum of coefficient times neighbour value over the 3x3 cells around each cell."""
    fields = pad_halo_4d(jnp.stack(fields, axis=-1))
    n = stencil.shape[-1]
    return tuple(sum(stencil[p, q, out, k] * fields[:, p:p + n, q:q + n, k]
                     for p in range(3) for q in range(3) for k in range(stencil.shape[3]))
                 for out in range(stencil.shape[2]))


def _strain_rates_cubed_sphere(
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    grid: CubedSphereGrid,
    stencil=None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Strain rate tensor in the local orthonormal grid basis."""
    return _apply_nine_point((stencil or cubed_sphere_ice_stencil(grid))[0], u_ice, v_ice)


def cubed_sphere_tensor_divergence(
    s11: jnp.ndarray,
    s22: jnp.ndarray,
    s12: jnp.ndarray,
    grid: CubedSphereGrid,
    stencil=None,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Force per area of a symmetric tangent stress, both in the grid basis."""
    return _apply_nine_point((stencil or cubed_sphere_ice_stencil(grid))[1], s11, s22, s12)


def voronoi_ice_stencil(mesh):
    """Sea-ice stencil on a Voronoi mesh that closes torque and work.

    Returns ``(strain, force, loss_area, mean)`` like ``cubed_sphere_ice_stencil``, with
    the same two budgets to round-off. A row ``strain[c, s]`` holds the weights of both
    wind components in the cell itself and in its neighbours ``cellsOnCell[:, c]``,
    a row ``force[c, b]`` those of the three stress components, ``mean[c, 0]`` those of
    ``mean_over_corners``.

    The wind is linear over the triangle of the three cells around a mesh vertex; the
    stress of the triangle is the one interpolated to that vertex. The strain of a cell
    is then the mean over its triangles, each weighted with its area times the share
    the cell has in the interpolation. On regular hexagons (share 1/3) both are the
    centred Green-Gauss differences.

    Accuracy: second order. Only in the cells beside the twelve pentagons the force of
    a smooth stress stays up to 1 % off at any resolution. At the pentagons it converges
    because the stress is taken at the vertex; with equal shares it stays 13 % off.
    ``loss_area``: 0.62 of the cell area at a pentagon, elsewhere the cell area to
    0.5 %. The triangles are flat: their sum exceeds the sphere by 2e-4 at level 5.

    Land and open water take part with zero wind and stress; the force computed
    there is the reaction of the coast and the ice edge. A vertex without three
    cells (the open rim of a regional mesh) carries no stress. The seam of a zonally
    periodic part of the sphere is not supported: NaN in the cells on both sides.
    """
    trio = mesh.cellsOnVertex.T
    whole = jnp.all(trio >= 0, axis=1)
    trio = jnp.where(whole[:, None], trio, 0)                           # three times one cell: 0
    basis = jnp.stack(_tangent_basis(mesh.latCell, mesh.lonCell), axis=-2)[trio]
    cell = jnp.cross(basis[..., 0, :], basis[..., 1, :])
    up = _unit(jnp.sum(cell, axis=1, keepdims=True))
    flat = cell / _dot(cell, up) - up
    side = jnp.roll(flat, 1, axis=1) - jnp.roll(flat, -1, axis=1)       # opposite the cell
    twice = _dot(up, jnp.cross(side[:, 1:2], side[:, 2:3]))             # +- twice the area
    # Linear interpolation to the vertex (circumcentre), not beyond the longest side.
    share = _dot(side, side)
    share = jnp.maximum(share * (jnp.sum(share, axis=1, keepdims=True) - 2.0 * share), 0.0)
    total = jnp.sum(share, axis=1, keepdims=True)
    share = share / jnp.where(total > 0.0, total, 1.0)
    # Cells that touch but do not lie side by side (seam): larger than their triangle.
    apart = jnp.abs(twice) * mesh.radius**2 > 3.0 * mesh.areaTriangle[:, None, None]
    share = jnp.where(apart, jnp.nan, share)
    # Gradient of a cell's linear hat function times the area of the triangle.
    grad = 0.5 * jnp.sign(twice) * jnp.cross(up, side)
    pull = _corner_pull(cell, basis, up, share[..., None] * grad[:, None])
    weight = 0.5 * (share * jnp.abs(twice))[..., 0]

    # Collect the triangles around each cell c, sorted by neighbour p. Entry -1 of the
    # list is no triangle: it finds the zeros appended here.
    pull, weight, share = (jnp.concatenate((q, jnp.zeros_like(q[:1])))
                           for q in (pull, weight, share[..., 0]))
    at, near = mesh.verticesOnCell.T, _cell_and_neighbours(mesh)
    around = trio[at]                                                   # (c, triangle, 3)
    me = around == near[:, :1, None]
    me = jnp.where(me[..., 1], 1, 2 * me[..., 2])                       # c is entry ``me``
    slot = (near[:, :, None, None] == around[:, None]).astype(pull.dtype)
    strain = jnp.einsum("cpmj,cmjsb->cspb", slot, pull[at, me])
    force = -jnp.einsum("cpmk,cmksb->cbps", slot, pull[at, :, me])
    loss_area = jnp.sum(weight[at, me], axis=1)
    mean = jnp.einsum("cpmj,cmj,cm->cp", slot, share[at], weight[at, me])
    divisor = jnp.where(loss_area > 0.0, loss_area, 1.0)
    strain, mean = strain / (divisor * mesh.radius)[:, None, None, None], mean / divisor[:, None]
    # Cells without any triangle (0 / 1): regional meshes have some with area 0.
    area = jnp.where(jnp.any((at >= 0) & whole[at], axis=1), mesh.areaCell, 1.0)
    count = jnp.asarray([1.0, 1.0, 2.0], force.dtype)             # S:eps holds the shear twice
    force = force * count * (mesh.radius / area)[:, None, None, None]
    return (strain.reshape(*strain.shape[:2], -1), force.reshape(*force.shape[:2], -1),
            loss_area * mesh.radius**2, mean[:, None])


def _cell_and_neighbours(mesh):
    """Index of every cell and of the cells around it, -1 where there is none."""
    own = jnp.arange(mesh.latCell.shape[0])[:, None]
    return jnp.concatenate((own, mesh.cellsOnCell.T), axis=1)


def _apply_around(stencil, mesh, *fields):
    """Sum of weight times value over each cell and the cells around it."""
    near = _cell_and_neighbours(mesh)
    near = jnp.where(near >= 0, near, near[:, :1])                      # weight 0 there
    fields = jnp.stack(fields, axis=-1)[near]
    out = jnp.sum(stencil * fields.reshape(fields.shape[0], 1, -1), axis=-1)
    return tuple(jnp.moveaxis(out, -1, 0))


def _strain_rates_voronoi(u_ice, v_ice, mesh, stencil=None):
    """Strain rate tensor in the local east-north basis."""
    return _apply_around((stencil or voronoi_ice_stencil(mesh))[0], mesh, u_ice, v_ice)


def voronoi_tensor_divergence(s11, s22, s12, mesh, stencil=None):
    """Force per area of a symmetric tangent stress, both in the east-north basis."""
    return _apply_around((stencil or voronoi_ice_stencil(mesh))[1], mesh, s11, s22, s12)


def ice_stencil(grid):
    """Fixed geometry of the sea-ice operators; ``None`` on a lat-lon grid. Build it
    once and pass it to ``strain_rates`` and ``stress_divergence`` for many calls."""
    if _is_voronoi_mesh(grid):
        return voronoi_ice_stencil(grid)
    return cubed_sphere_ice_stencil(grid) if isinstance(grid, CubedSphereGrid) else None


def mean_over_corners(field, grid, stencil=None):
    """Cell field averaged to the corners of the cells and back, with the weights the ice
    stress has there: [1 2 1] x [1 2 1] / 16 on lat-lon grids and, nearly, inside a
    cube face; 1/3 for the cell and 1/9 for each neighbour on regular hexagons.
    ``stencil``: result of ``ice_stencil(grid)``."""
    if _is_latlon_grid(grid):
        field = pad_halo_latlon(field, halo=1)
        for _ in range(2):
            field = 0.25 * (field[1:, 1:] + field[1:, :-1] + field[:-1, 1:] + field[:-1, :-1])
        return field
    stencil = stencil or ice_stencil(grid)
    if stencil is None:
        raise TypeError(f"unsupported grid {type(grid).__name__} for mean_over_corners")
    if _is_voronoi_mesh(grid):
        return _apply_around(stencil[3], grid, field)[0]
    return _apply_nine_point(stencil[3], field)[0]


def _strain_rates_latlon(
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    grid: LatLonGrid,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Strain rate tensor on a lat-lon A-grid with spherical metric (F10).

    Centered finite differences in (x = r·cosθ·dλ, y = r·dθ)
    coordinates.  ``grid.dx`` is the 2-cell zonal distance
    ``2 · r · cosθ · dλ`` and ``grid.dy`` is the 2-cell meridional
    distance ``2 · r · dθ``, so the centered differences give the
    ``(1/h)∂/∂`` velocity-gradient terms

        du_dx = (u[i, j+1] - u[i, j-1]) / dx(i)  = (1/(r cosθ)) ∂u/∂λ
        dv_dy = (v[i+1, j] - v[i-1, j]) / dy(i)  = (1/r) ∂v/∂θ        ...

    The rate-of-strain tensor on a sphere (orthogonal curvilinear coords
    h1 = r cosθ, h2 = r) additionally carries spherical-METRIC terms from the
    Christoffel symbols (``∂h1/∂θ = -r sinθ``):

        eps_11 = du_dx - (v · tanθ) / r
        eps_22 = dv_dy                       (no metric term; ∂h2/∂λ = 0)
        eps_12 = 0.5 (du_dy + dv_dx) + (u · tanθ) / (2 r)

    These were previously omitted (valid only at low latitude); including them
    makes divergence / shear correct away from the equator (F10).

    The metric coefficient uses the EXACT ``tanθ`` (MITgcm SEAICE
    ``k2 = -tanφ/a`` convention) on every cell-center row — it is NOT clipped,
    so 1° and finer grids (centers at ±89.5° and beyond) get the correct
    polar value rather than a capped one.  ``create_latlon_grid`` places cell
    centers strictly inside the poles, so ``tanθ`` is finite; ``step_sea_ice``
    rejects (with a clear error) any lat-lon grid whose rows reach the exact
    pole (``cosθ → 0``) under EVP/mEVP.  NOTE: this metric correction does not
    resolve the missing tripolar fold; very-high-latitude lat-lon EVP should
    still be cross-checked against the cubed-sphere / MPAS backends (visual
    ice-drift verification recommended; see CLAUDE.md spatial-artifact guidance).

    Polar rows: the halo padder folds across the pole; centered differences
    then see physical neighbours.

    Parameters
    ----------
    u_ice, v_ice : array ``(n_lat, n_lon)``
        Ice velocity components [m/s].
    grid : LatLonGrid

    Returns
    -------
    eps_11, eps_22, eps_12 : arrays ``(n_lat, n_lon)``
        Strain rate tensor components [1/s].
    """
    u_pad, v_pad = pad_halo_vector_latlon(u_ice, v_ice, halo=1)
    dx = grid.dx  # (n_lat, n_lon)
    dy = grid.dy[:, None]  # broadcast to (n_lat, 1)

    du_dx = (u_pad[1:-1, 2:] - u_pad[1:-1, :-2]) / dx
    du_dy = (u_pad[2:, 1:-1] - u_pad[:-2, 1:-1]) / dy
    dv_dx = (v_pad[1:-1, 2:] - v_pad[1:-1, :-2]) / dx
    dv_dy = (v_pad[2:, 1:-1] - v_pad[:-2, 1:-1]) / dy

    # Spherical-metric coefficient tanθ / r = sinθ / (r cosθ).  Computed via
    # sin/cos with |cosθ| floored at 1e-12 ONLY at the exact pole: real
    # cell-centered grids have cosθ >= ~0.009 even at 89.5°, so the floor never
    # binds and the coefficient is the EXACT tanθ; it only prevents inf/NaN if a
    # degenerate grid places a row exactly at ±90° (a NaN-safety floor, not a
    # tunable, and NOT the rejected hard clip — it does not cap real-grid rows).
    cos_lat = jnp.cos(grid.lat)
    cos_safe = jnp.where(jnp.abs(cos_lat) < 1e-12, 1e-12, cos_lat)
    metric = (jnp.sin(grid.lat) / cos_safe / grid.radius)[:, None]  # (n_lat, 1)

    eps_11 = du_dx - v_ice * metric
    eps_22 = dv_dy
    eps_12 = 0.5 * (du_dy + dv_dx) + 0.5 * u_ice * metric
    return eps_11, eps_22, eps_12


def strain_rates(
    u_ice: jnp.ndarray,
    v_ice: jnp.ndarray,
    grid,
    stencil=None,
) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute the symmetric strain rate tensor with the sea-ice stencils.

    Grid-agnostic dispatcher:
        * ``CubedSphereGrid`` → ``cubed_sphere_ice_stencil``.
        * ``VoronoiMesh`` → ``voronoi_ice_stencil``.
        * ``LatLonGrid`` → A-grid centered FD with spherical connection terms.

    ``stencil``: result of ``ice_stencil(grid)``, to build it once for many calls.
    """
    if _is_voronoi_mesh(grid):
        return _strain_rates_voronoi(u_ice, v_ice, grid, stencil)
    if _is_latlon_grid(grid):
        return _strain_rates_latlon(u_ice, v_ice, grid)
    if not isinstance(grid, CubedSphereGrid):
        raise TypeError(f"unsupported grid {type(grid).__name__} for strain_rates")
    return _strain_rates_cubed_sphere(u_ice, v_ice, grid, stencil)


def _tangent_basis(lat, lon):
    sin_lat, cos_lat = jnp.sin(lat), jnp.cos(lat)
    sin_lon, cos_lon = jnp.sin(lon), jnp.cos(lon)
    east = jnp.stack((-sin_lon, cos_lon, jnp.zeros_like(lon)), axis=-1)
    north = jnp.stack((-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat), axis=-1)
    return east, north


def _cubed_sphere_basis(grid):
    """Orthonormal grid basis: x along ``i`` grid lines, y 90 degrees left of it."""
    east, north = _tangent_basis(grid.lat, grid.lon)
    cos_a, sin_a = grid.cos_angle[..., None], grid.sin_angle[..., None]
    return cos_a * east + sin_a * north, -sin_a * east + cos_a * north


def _cubed_sphere_cartesian_gradient(wind, east, north, grid):
    nlev = wind.shape[-2]
    if wind.shape[1] < 2 or wind.shape[2] < 2:
        raise ValueError("cube horizontal derivatives need at least 2x2 cells "
                         f"per face, got {wind.shape[1:3]}")
    if isinstance(grid, FV3DuoGridBundle):
        position = jnp.cross(east, north) * grid.ctx_np["radius"]
    else:
        position = jnp.stack((grid.x_cart, grid.y_cart, grid.z_cart), axis=-1) * grid.radius
    fields = jnp.concatenate((wind.reshape(*wind.shape[:-2], 3 * nlev), position), axis=-1)
    if isinstance(grid, FV3DuoGridBundle):
        ng, n = grid.ng, grid.n
        ci = slice(ng, ng + n)
        ring = slice(ng - 1, ng + n + 1)
        stack = jnp.pad(fields, ((0, 0), (ng, ng), (ng, ng), (0, 0)))
        padded = ext_scalar_sixface_allk(stack, grid.ctx_jax.tab, "A")[:, ring, ring]
        dx, dy = (jnp.stack([gs[key][ci, ci] for gs in grid.ctx_np["gs6"]])
                  for key in ("dxa", "dya"))
    else:
        offsets = grid.halo_interp_offsets if grid.duogrid is None else None
        padded = pad_halo_4d(fields, interp_offsets=offsets, duogrid=grid.duogrid)
        dx, dy = grid.dx, grid.dy
    dx = gradient_x_3d_core(padded, dx)
    dy = gradient_y_3d_core(padded, dy)

    # P1: use the same halo and differences for the position Jacobian.
    x_e = jnp.sum(dx[..., -3:] * east, axis=-1)[..., None, None]
    x_n = jnp.sum(dx[..., -3:] * north, axis=-1)[..., None, None]
    y_e = jnp.sum(dy[..., -3:] * east, axis=-1)[..., None, None]
    y_n = jnp.sum(dy[..., -3:] * north, axis=-1)[..., None, None]
    det = x_e * y_n - x_n * y_e
    wind_x = dx[..., :-3].reshape(wind.shape)
    wind_y = dy[..., :-3].reshape(wind.shape)
    return (y_n * wind_x - x_n * wind_y) / det, (x_e * wind_y - y_e * wind_x) / det


def duo_scalar_gradient(
    field: jax.Array, grid: FV3DuoGridBundle,
) -> tuple[jax.Array, jax.Array]:
    """``(d/deast, d/dnorth)`` [field/m] of ``(6, n, n, nlev)`` on the FV3 duo cube,
    with the six-face exchange and the differences of the deformation operator."""
    ci = slice(grid.ng, grid.ng + grid.n)
    lat, lon = (jnp.stack([gs[key][ci, ci] for gs in grid.ctx_np["gs6"]])
                for key in ("agrid_lat", "agrid_lon"))
    east, north = _tangent_basis(lat, lon)
    zero = jnp.zeros_like(field)
    d_e, d_n = _cubed_sphere_cartesian_gradient(
        jnp.stack((field, zero, zero), axis=-1), east, north, grid)
    return d_e[..., 0], d_n[..., 0]


def _voronoi_cartesian_gradient(wind, mesh):
    fields = wind.reshape(wind.shape[0], 3 * wind.shape[1])
    # P2: subtract the centre value times the Green-Gauss row sum.
    fields_with_one = jnp.concatenate((fields, jnp.ones_like(fields[:, :1])), axis=-1)
    d_e, d_n = jax.vmap(cell_gradient_voronoi, in_axes=(-1, None), out_axes=-1)(
        fields_with_one, mesh,
    )
    return (
        (d_e[:, :-1] - fields * d_e[:, -1:]).reshape(wind.shape),
        (d_n[:, :-1] - fields * d_n[:, -1:]).reshape(wind.shape),
    )


def horizontal_deformation_divergence(
    u: jax.Array,
    v: jax.Array,
    grid: CubedSphereGrid | FV3DuoGridBundle | LatLonGrid | VoronoiMesh | ICONGrid | GaussianGrid,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(hdef2, hdiv)`` at full-level cell centres.

    ``u`` and ``v`` are horizontal velocities [m/s] with levels last.
    Cubed sphere uses ``(nface, nx, ny, nlev)`` in the local orthonormal
    grid wind basis. FV3 duo uses that shape with geographic east/north
    winds. Lat-lon and Gaussian use ``(nlat, nlon, nlev)`` and
    Voronoi/MPAS and ICON use ``(ncell, nlev)``, all in geographic east/north.

    The outputs share the input shape. For the symmetric covariant strain
    tensor ``eps``, ``hdef2 = (eps11 - eps22)**2 + (2 * eps12)**2`` [s^-2]
    and ``hdiv = eps11 + eps22`` [s^-1]. Each level is independent.

    Raises ValueError for an unsupported grid type.
    """
    if isinstance(grid, LatLonGrid):
        eps11, eps22, eps12 = jax.vmap(strain_rates, in_axes=(-1, -1, None), out_axes=-1)(
            u, v, grid,
        )
        return (eps11 - eps22) ** 2 + (2 * eps12) ** 2, eps11 + eps22

    if isinstance(grid, CubedSphereGrid):
        lat, lon = grid.lat, grid.lon
        u, v = rotate_winds_grid_to_geo(u, v, grid.angle[..., None])
    elif isinstance(grid, FV3DuoGridBundle):
        ci = slice(grid.ng, grid.ng + grid.n)
        lat, lon = (jnp.stack([gs[key][ci, ci] for gs in grid.ctx_np["gs6"]])
                    for key in ("agrid_lat", "agrid_lon"))
    elif isinstance(grid, VoronoiMesh):
        lat, lon = grid.latCell, grid.lonCell
    elif isinstance(grid, ICONGrid):
        lat, lon = grid.cell_lat, grid.cell_lon
    elif isinstance(grid, GaussianGrid):
        lat, lon = grid.lat2d, grid.lon2d
    else:
        raise ValueError(f"unsupported grid_type {type(grid).__name__} for horizontal kinematics")

    east, north = _tangent_basis(lat, lon)
    wind = u[..., None] * east[..., None, :] + v[..., None] * north[..., None, :]
    if isinstance(grid, (CubedSphereGrid, FV3DuoGridBundle)):
        d_e, d_n = _cubed_sphere_cartesian_gradient(wind, east, north, grid)
    elif isinstance(grid, VoronoiMesh):
        d_e, d_n = _voronoi_cartesian_gradient(wind, grid)
    elif isinstance(grid, ICONGrid):
        d_e, d_n = grad_green_gauss(wind, grid)
    else:  # GaussianGrid, checked above
        fields = wind.reshape(*u.shape[:-1], 3 * u.shape[-1])
        # The transforms need static sizes. Recover the same grid dimensions
        # from array shapes when GaussianGrid is passed as an argument to jit.
        # Triangular SH packing has n_sh = (n_max + 1) * (n_max + 2) / 2.
        n_sh = grid.ms.size
        n_max = (isqrt(8 * n_sh + 1) - 3) // 2
        if n_sh != (n_max + 1) * (n_max + 2) // 2 or n_sh == 0:
            raise ValueError(f"Gaussian harmonic count {n_sh} is not triangular")
        grid = grid._replace(n_lat=grid.lat.size, n_lon=grid.lon.size, n_max=n_max)
        d_e, d_n = spectral_gradient_3d(grid, sh_analysis_3d(grid, fields))
        d_e, d_n = d_e.reshape(wind.shape), d_n.reshape(wind.shape)

    east = east[..., None, :]
    north = north[..., None, :]
    du_dx = jnp.sum(d_e * east, axis=-1)
    dv_dy = jnp.sum(d_n * north, axis=-1)
    shear = jnp.sum(d_e * north + d_n * east, axis=-1)
    return (du_dx - dv_dy) ** 2 + shear**2, du_dx + dv_dy
