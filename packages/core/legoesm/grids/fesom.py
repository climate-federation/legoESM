"""FESOM mesh facade and construction helpers shared by grid consumers."""
from __future__ import annotations

import dataclasses
import functools
from typing import Any, TYPE_CHECKING

import jax.numpy as jnp
import numpy as np

if TYPE_CHECKING:
    from fesom_jax.mesh import Mesh

def require_fesom_jax() -> None:
    """Raise a helpful ImportError if fesom_jax is not installed."""
    try:
        import fesom_jax  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "fesom_jax is required to use the FESOM ocean adapter. "
            "Install it with:\n"
            "    pip install fesom_jax\n"
            "or:\n"
            "    pip install git+https://github.com/koldunovn/fesom_jax.git"
        ) from exc



@dataclasses.dataclass(frozen=True)
class FesomOceanGrid:
    """legoESM grid facade over a FESOM :class:`fesom_jax.mesh.Mesh`.

    legoESM's generic ocean diagnostics ask a grid for ``.area``, ``.lon``,
    ``.lat``.  By presenting those here, every ``grid_type ==`` dispatch
    site in legoESM falls through to its generic ``else`` branch — no
    per-site FESOM branch is needed.

    WARNING — ``.area`` must be 1-D AND must be the volume-area
    ----------------------------------------------------------------
    ``mesh.area`` is ``(nod2D, nl)`` — per-level **upper-face** surface
    areas.  ``mesh.areasvol`` is ``(nod2D, nl)`` — per-level **volume**
    areas (the horizontal cross-section that multiplies ``dz`` to give a
    volume element).  RPE is a volume integral of ``z * rho``; its per-layer
    volume element is ``areasvol * dz``, NOT ``area * dz``.  Returning the
    wrong one would make ``compute_rpe`` return a plausible but **wrong**
    number — silently, because both arrays are 2-D and would broadcast.
    """

    mesh: Any  # fesom_jax.mesh.Mesh

    @property
    def grid_type(self) -> str:
        return "fesom"

    @property
    def area(self):
        return jnp.asarray(self.mesh.areasvol[:, 0], dtype=jnp.float64)

    @property
    def area_upper(self):
        return jnp.asarray(self.mesh.area[:, 0], dtype=jnp.float64)

    @property
    def lon(self):
        return jnp.asarray(self.mesh.geo_coord_nod2D[:, 0], dtype=jnp.float64)

    @property
    def lat(self):
        return jnp.asarray(self.mesh.geo_coord_nod2D[:, 1], dtype=jnp.float64)

    # MPAS-style PAIRED-CELL aliases (radians, GEOGRAPHIC frame).  Consumers
    # that support any 1-D unstructured mesh key on ``latCell``/``lonCell``
    # (e.g. ``dm2dc_sw_factor``'s per-cell diurnal SW branch); on FESOM the
    # "cells" are the mesh NODES (where tracers/scalar forcing live).
    @property
    def latCell(self):
        return jnp.asarray(self.mesh.geo_coord_nod2D[:, 1], dtype=jnp.float64)

    @property
    def lonCell(self):
        return jnp.asarray(self.mesh.geo_coord_nod2D[:, 0], dtype=jnp.float64)

    # MPAS-style NEIGHBOUR-TABLE aliases (same pattern as latCell/lonCell
    # above): consumers written for a generic 1-D unstructured mesh key on
    # ``cellsOnCell (maxEdges, nCells)`` + ``nEdgesOnCell (nCells,)``
    # (e.g. ``bathymetry.laplacian_smooth_voronoi``, the runoff coastal
    # spread).  On FESOM the "cells" are the NODES; the table is built once
    # from ``mesh.edges`` and cached (functools.cached_property writes to
    # the instance __dict__, which a frozen dataclass permits).
    @functools.cached_property
    def _node_neighbors(self):
        return build_node_neighbor_table(
            np.asarray(self.mesh.edges), int(self.mesh.nod2D))

    @property
    def cellsOnCell(self):
        return self._node_neighbors[0]

    @property
    def nEdgesOnCell(self):
        return self._node_neighbors[1]



def build_flat_bottom_mesh(
    mesh: "Mesh",
    H_max: float,
    nlev: int,
    *,
    land_lat_threshold: float = 90.0,
    zbar=None,
) -> "Mesh":
    """Return a flat-bottom copy of *mesh* with a uniform vertical grid.

    All horizontal geometry is preserved unchanged.  Only the vertical
    structure is replaced.  See the in-source docstring history for full
    detail; this revision changes ONLY the ``nlevels_nod2D_min``
    computation (see "nlevels_nod2D_min correction" below).
    """
    if H_max <= 0:
        raise ValueError(
            f"H_max must be a POSITIVE depth in metres; got H_max={H_max}."
        )
    if nlev < 1:
        raise ValueError(
            f"nlev must be >= 1; got nlev={nlev}."
        )
    if land_lat_threshold < 0.0 or land_lat_threshold > 90.0:
        raise ValueError(
            f"land_lat_threshold must be in [0, 90] degrees; "
            f"got {land_lat_threshold}."
        )

    require_fesom_jax()
    from fesom_jax.mesh import level_masks

    nl = int(nlev) + 1
    nod2D = int(mesh.nod2D)
    elem2D = int(mesh.elem2D)

    # ``zbar=None`` keeps the uniform linspace (legacy behaviour). Passing the
    # host model's interface depths lets FESOM sit on the SAME vertical grid as
    # the other dycores -- without that, a comparison weights FESOM's column
    # with another arm's dz. Both conventions are NEGATIVE downward, so this is
    # a direct copy with NO sign flip; negating it would invert the column.
    if zbar is None:
        zbar = jnp.linspace(0.0, -float(H_max), nl, dtype=jnp.float64)
    else:
        zbar = jnp.asarray(zbar, dtype=jnp.float64)
        if zbar.shape != (nl,):
            raise ValueError(
                f"zbar has shape {tuple(zbar.shape)}; expected ({nl},) = "
                f"(nlev+1,) for nlev={nlev}."
            )
        if not bool(jnp.isclose(zbar[0], 0.0)):
            raise ValueError(
                f"zbar[0] = {float(zbar[0])} must be 0.0 (surface interface)."
            )
        if not bool(jnp.all(jnp.diff(zbar) < 0.0)):
            raise ValueError(
                "zbar must be strictly decreasing (FESOM depths are NEGATIVE "
                "downward)."
            )
        if not bool(jnp.isclose(zbar[-1], -float(H_max))):
            raise ValueError(
                f"zbar[-1] = {float(zbar[-1])} must equal -H_max = "
                f"{-float(H_max)}."
            )
    Z = 0.5 * (zbar[:-1] + zbar[1:])
    depth = jnp.full((nod2D,), -float(H_max), dtype=jnp.float64)
    zbar_3d_n = jnp.broadcast_to(zbar, (nod2D, nl))

    ulevels_nod2D = jnp.ones((nod2D,), dtype=jnp.int32)
    ulevels_nod2D_max = jnp.ones((nod2D,), dtype=jnp.int32)
    ulevels = jnp.ones((elem2D,), dtype=jnp.int32)

    nlevels_nod2D = jnp.full((nod2D,), nl, dtype=jnp.int32)
    nlevels = jnp.full((elem2D,), nl, dtype=jnp.int32)

    area = jnp.broadcast_to(mesh.area[:, 0:1], (nod2D, nl))
    areasvol = jnp.broadcast_to(mesh.areasvol[:, 0:1], (nod2D, nl))

    # -- DRY-COLUMN MECHANISM ---------------------------------------------
    geo_lat_rad = np.asarray(mesh.geo_coord_nod2D[:, 1])
    dry = np.abs(np.degrees(geo_lat_rad)) > float(land_lat_threshold)

    elem_nodes_np = np.asarray(mesh.elem_nodes)
    elem_dry = dry[elem_nodes_np].any(axis=1)

    # COLLAPSED node / element level bounds (numpy host-side).
    nlev_n_np = np.where(
        dry,
        np.asarray(ulevels_nod2D),
        np.asarray(nlevels_nod2D),
    ).astype(np.int32)
    nlev_e_np = np.where(
        elem_dry,
        np.asarray(ulevels),
        np.asarray(nlevels),
    ).astype(np.int32)

    # -- nlevels_nod2D_min CORRECTION (F1) --------------------------------
    # FESOM defines nlevels_nod2D_min as the MIN over all INCIDENT
    # ELEMENTS' nlevels, then min'd with the node's own nlevels_nod2D.
    # Verbatim from fesom_jax/scripts/prepare_mesh.py:
    #     pair_node = elem_nodes.reshape(-1)
    #     pair_elem = np.repeat(np.arange(E), 3)
    #     np.minimum.at(buf, pair_node, nlevels[pair_elem])
    #     nlevels_nod2D_min = np.minimum(buf, nlevels_nod2D)
    # The PREVIOUS code here set it to ``nlev_n_np`` (the node's own
    # bound), which left a WET node adjacent to a collapsed dry element
    # at 21 instead of 1.  We use the collapsed element bound
    # ``nlev_e_np`` so dry elements correctly pull their incident wet
    # nodes down to 1.
    pair_node = elem_nodes_np.reshape(-1)
    pair_elem = np.repeat(np.arange(elem2D, dtype=np.int64), 3)
    nl_min_buf = np.full(nod2D, np.iinfo(np.int32).max, dtype=np.int32)
    np.minimum.at(nl_min_buf, pair_node, nlev_e_np[pair_elem])
    nlev_n_min_np = np.minimum(nl_min_buf, nlev_n_np)
    # ---------------------------------------------------------------------

    node_layer_mask, node_iface_mask = level_masks(
        ulevels_nod2D, jnp.asarray(nlev_n_np, dtype=jnp.int32), nl
    )
    elem_layer_mask, elem_iface_mask = level_masks(
        ulevels, jnp.asarray(nlev_e_np, dtype=jnp.int32), nl
    )

    depth = jnp.where(jnp.asarray(dry), 0.0, depth)

    return dataclasses.replace(
        mesh,
        nl=nl,
        zbar=zbar,
        Z=Z,
        depth=depth,
        zbar_3d_n=zbar_3d_n,
        ulevels_nod2D=ulevels_nod2D,
        ulevels_nod2D_max=ulevels_nod2D_max,
        ulevels=ulevels,
        nlevels_nod2D=jnp.asarray(nlev_n_np, dtype=jnp.int32),
        # Correct FESOM formula: min over incident elements, then with
        # the node's own value.  See F1 correction block above.
        nlevels_nod2D_min=jnp.asarray(nlev_n_min_np, dtype=jnp.int32),
        nlevels=jnp.asarray(nlev_e_np, dtype=jnp.int32),
        area=area,
        areasvol=areasvol,
        node_layer_mask=node_layer_mask,
        node_iface_mask=node_iface_mask,
        elem_layer_mask=elem_layer_mask,
        elem_iface_mask=elem_iface_mask,
    )



def build_node_neighbor_table(edges: np.ndarray, n_nodes: int
                              ) -> tuple[np.ndarray, np.ndarray]:
    """MPAS-style node-adjacency table from a FESOM edge list.

    ``edges`` is the mesh's ``(edge2D, 2)`` array of 0-based node-id
    pairs; each edge contributes BOTH directions.  Returns
    ``(cells_on_cell, n_edges_on_cell)`` in the exact convention
    ``bathymetry.laplacian_smooth_voronoi`` consumes: ``cells_on_cell``
    is ``(max_degree, n_nodes)`` int32, column ``c`` holding node ``c``'s
    neighbour ids in slots ``0..deg[c]-1`` and ``-1`` padding after;
    ``n_edges_on_cell`` is the ``(n_nodes,)`` degree.  Pure NumPy —
    importable and testable without fesom_jax.
    """
    edges = np.asarray(edges, dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1] != 2:
        raise ValueError(
            f"build_node_neighbor_table: edges must be (n_edges, 2) node-id "
            f"pairs; got shape {edges.shape}.")
    if edges.size and (edges.min() < 0 or edges.max() >= int(n_nodes)):
        raise ValueError(
            f"build_node_neighbor_table: edge node ids outside "
            f"[0, {n_nodes}): min={edges.min()}, max={edges.max()}.")
    # A directed/duplicated edge list would silently DOUBLE-count every
    # neighbour in the smoother's mean, and a self-loop would put a node in
    # its own neighbour list — both are export defects, refuse loudly (GLM
    # review 2026-09-01).
    lo = np.minimum(edges[:, 0], edges[:, 1])
    hi = np.maximum(edges[:, 0], edges[:, 1])
    if np.any(lo == hi):
        raise ValueError(
            "build_node_neighbor_table: self-loop edge(s) found "
            f"(first at row {int(np.argmax(lo == hi))}).")
    key = lo * np.int64(n_nodes) + hi
    if np.unique(key).size != key.size:
        raise ValueError(
            "build_node_neighbor_table: duplicate undirected edge(s) found "
            "— the edge list must contain each node pair exactly once.")
    # Both directions: node -> neighbour.
    nodes = np.concatenate([edges[:, 0], edges[:, 1]])
    nbrs = np.concatenate([edges[:, 1], edges[:, 0]])
    deg = np.bincount(nodes, minlength=int(n_nodes)).astype(np.int64)
    max_deg = int(deg.max()) if deg.size else 0
    tbl = np.full((max(max_deg, 1), int(n_nodes)), -1, dtype=np.int32)
    # Group-fill: stable sort by node, slot index = position within group.
    order = np.argsort(nodes, kind="stable")
    nodes_s = nodes[order]
    nbrs_s = nbrs[order]
    group_start = np.cumsum(deg) - deg           # first slot of each node
    slot = np.arange(nodes_s.size, dtype=np.int64) - group_start[nodes_s]
    tbl[slot, nodes_s] = nbrs_s.astype(np.int32)
    return tbl, deg.astype(np.int32)

