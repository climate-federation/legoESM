"""Partition an :class:`~legoesm.grids.icon_grid.ICONGrid` across devices.

Each device owns a Hilbert-curve run of triangles (the MPAS ``sfc``
partitioner on the triangle circumcentres); an edge belongs to the owner of
its lower-numbered cell, as MPAS assigns edges.  The halo is ``depth``
vertex-neighbour rings of triangles (ICON's halo-line convention: cells
sharing a vertex with the owned set), and the local edges / vertices are
every edge / vertex of a local triangle.

Local row layout per entity, identical on every device::

    [owned | padding to *_per | halo | padding | dummy]      (max_l* rows)

Owned rows lead, so the MPAS ppermute halo fill
(:func:`~legoesm.parallel.sharded_dynamics.ppermute_halo_fill`) refreshes
the halo unchanged.  A neighbour outside the local set becomes ``-1``:
masked gathers (``operators_icon.nsum``) skip it and a raw gather wraps to
the LAST row, the dummy, which -- like every padding row -- replicates local
row 0 (a real owned triangle/edge/vertex: its geometry, its connectivity,
and after every halo fill its state), so nothing reads unphysical values or
divides by zero.  Rows near the outer halo ring compute garbage that is never
sent; the halo depth is what keeps every OWNED row exact, and it is measured
by the sharded-vs-global parity test, not derived.
"""

from __future__ import annotations

from collections import defaultdict
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

# Connectivity fields of ICONGrid and the entity their VALUES index.
_CONN_TARGET = {"c2e": "e", "c2v": "v", "c2e2c": "c", "c2e2co": "c",
                "e2c": "c", "e2v": "v", "e2c2v": "v", "e2c2e": "e",
                "e2c2eo": "e", "v2e": "e", "v2c": "c"}
_COUNT_FIELD = {"n_cells": "c", "n_edges": "e", "n_vertices": "v"}


class ICONShardLayout(NamedTuple):
    n_dev: int
    depth: int
    per: dict          # entity -> owned slots per device (padded)
    max_l: dict        # entity -> local rows per device (incl. the dummy)
    src: dict          # entity -> (n_dev, max_l) global entity feeding each row
    fix: dict          # entity -> (n_dev, max_l) local row each row copies after a fill
    real: dict         # entity -> (n_dev, max_l) bool, row is a real local entity
    schedule: dict     # ppermute_schedule_from_maps output (cells + edges)
    ring: dict         # "c"/"e" -> (n_dev, max_l) halo ring (0 owned, -1 unused)


def partition_icon_grid(grid, n_dev: int, depth: int) -> ICONShardLayout:
    from legoesm.parallel.sharded_dynamics import ppermute_schedule_from_maps
    from legoesm.parallel.voronoi_partition import partition_cells_sfc

    c2v, v2c = np.asarray(grid.c2v), np.asarray(grid.v2c)
    c2e, e2c = np.asarray(grid.c2e), np.asarray(grid.e2c)
    nC, nE, nV = grid.n_cells, grid.n_edges, grid.n_vertices
    owner = {"c": partition_cells_sfc(SimpleNamespace(
        nCells=nC, lonCell=np.asarray(grid.cell_lon), latCell=np.asarray(grid.cell_lat)), n_dev)}
    owner["e"] = owner["c"][e2c.min(axis=1)]
    if np.bincount(owner["c"], minlength=n_dev).min() == 0:
        raise ValueError(f"{n_dev} devices leave a device without triangles ({nC} cells)")

    rows = {k: [] for k in "cev"}        # per device: (owned list, halo list)
    rings = {"c": [], "e": []}           # per device: ring of each halo row
    for d in range(n_dev):
        own_c = np.flatnonzero(owner["c"] == d)
        in_set = np.zeros(nC, bool)
        in_set[own_c] = True
        halo_c, front = [], own_c
        for _ in range(depth):
            nb = v2c[c2v[front]].ravel()
            nb = np.unique(nb[nb >= 0])
            front = nb[~in_set[nb]]
            in_set[front] = True
            halo_c.append(front)
        ring_c = np.full(nC, depth + 1, np.int64)
        ring_c[own_c] = 0
        for i, f in enumerate(halo_c):
            ring_c[f] = i + 1
        halo_c = np.concatenate(halo_c) if halo_c else np.zeros(0, np.int64)
        loc_c = np.concatenate([own_c, halo_c])
        e_all = np.unique(c2e[loc_c])
        own_e = e_all[owner["e"][e_all] == d]
        if not np.array_equal(own_e, np.flatnonzero(owner["e"] == d)):
            raise AssertionError("an owned edge is not an edge of an owned triangle")
        rows["c"].append((own_c, halo_c))
        rows["e"].append((own_e, e_all[owner["e"][e_all] != d]))
        # A halo edge sits in the ring of its innermost local triangle (>= 1).
        rings["c"].append(ring_c[halo_c])
        rings["e"].append(np.maximum(1, ring_c[e2c[rows["e"][-1][1]]].min(axis=1)))
        if rings["e"][-1].size and rings["e"][-1].max() > depth:
            raise AssertionError("a halo edge has no local triangle")
        rows["v"].append((np.unique(c2v[loc_c]), np.zeros(0, np.int64)))

    per, max_l, src, fix, real, pos, ring = {}, {}, {}, {}, {}, {}, {}
    for k in "cev":
        per[k] = max(len(o) for o, _ in rows[k])
        max_l[k] = per[k] + max(len(h) for _, h in rows[k]) + 1     # + dummy
        src[k] = np.empty((n_dev, max_l[k]), np.int64)
        fix[k] = np.zeros((n_dev, max_l[k]), np.int64)
        real[k] = np.zeros((n_dev, max_l[k]), bool)
        if k in rings:
            ring[k] = np.full((n_dev, max_l[k]), -1, np.int64)
        pos[k] = []
        for d, (o, h) in enumerate(rows[k]):
            p = np.concatenate([np.arange(len(o)), per[k] + np.arange(len(h))])
            # Unused rows copy the first real row (owned, or halo when a
            # device owns no edges: legal when its triangles' edges all
            # belong to lower-numbered neighbours).
            src[k][d] = np.concatenate([o, h])[0]
            src[k][d, p] = np.concatenate([o, h])
            real[k][d, p] = True
            if k in rings:
                ring[k][d, p] = np.concatenate([np.zeros(len(o), np.int64), rings[k][d]])
            fix[k][d] = p[0]
            fix[k][d, p] = p
            pos[k].append(dict(zip(np.concatenate([o, h]).tolist(), p.tolist())))

    maps = {k: (defaultdict(list), defaultdict(list)) for k in "ce"}
    comm_pairs = set()
    for k in "ce":
        own_pos = [dict(zip(o.tolist(), range(len(o)))) for o, _ in rows[k]]
        send, recv = maps[k]
        for d, (_, h) in enumerate(rows[k]):
            # Ring order, so every message lists inner rings first and a
            # field needing fewer rings sends a prefix (halo_ring_counts).
            for g in h[np.argsort(rings[k][d], kind="stable")].tolist():
                o = int(owner[k][g])
                send[(o, d)].append(own_pos[o][g])
                recv[(d, o)].append(pos[k][d][g])
                comm_pairs.add((min(o, d), max(o, d)))
    schedule = ppermute_schedule_from_maps(
        comm_pairs, maps["c"][0], maps["c"][1], maps["e"][0], maps["e"][1],
        n_dev, max_l["c"] - 1, max_l["e"] - 1)   # padded receives land on the dummy row
    return ICONShardLayout(n_dev, depth, per, max_l, src, fix, real, schedule, ring)


def halo_ring_counts(layout: ICONShardLayout, k: str, d: int) -> tuple:
    """Per exchange round, the message prefix (rows) that carries every halo
    row of entity ``k`` in rings <= ``d`` on every device: messages list rows
    in ring order, so a field needing ``d`` rings sends only this prefix."""
    pos = layout.schedule["recv_cell_pos" if k == "c" else "recv_edge_pos"]
    out = []
    for rp in pos:
        rp = np.asarray(rp)
        ring = np.take_along_axis(layout.ring[k], np.minimum(rp, layout.max_l[k] - 1), axis=1)
        inner = (ring >= 1) & (ring <= d)     # padding targets the dummy row (ring -1)
        n = inner.sum(axis=1)
        if not np.array_equal(inner, np.arange(rp.shape[1]) < n[:, None]):
            raise AssertionError(f"{k} halo message is not in ring order")
        out.append(int(n.max()))
    return tuple(out)


def local_tables(tree, layout: ICONShardLayout, sizes: dict, nlev: int):
    """Per-device copies of an ICONGrid / ICONMetrics / lsq array: every
    array whose leading axis is a cell/edge/vertex count is gathered to the
    local rows and stacked to ``(n_dev, max_l, ...)``; connectivity values are
    renumbered to local rows (``-1`` outside the local set); the entity
    counts become the local row counts.  Other leaves pass through."""
    import jax

    by_size = {n: k for k, n in sizes.items()}
    if len(by_size) != 3 or {nlev, nlev + 1} & set(by_size):
        raise ValueError(f"entity counts {sizes} collide with each other or nlev={nlev}")
    g2l = {}
    for k in "cev":
        m = np.full((layout.n_dev, sizes[k]), -1, np.int64)
        for d in range(layout.n_dev):
            r = layout.real[k][d]
            m[d, layout.src[k][d, r]] = np.flatnonzero(r)
        g2l[k] = m

    def one(name, leaf):
        if name in _COUNT_FIELD:
            return layout.max_l[_COUNT_FIELD[name]]
        if not hasattr(leaf, "shape") or leaf.ndim == 0 or leaf.shape[0] not in by_size:
            return leaf
        k = by_size[leaf.shape[0]]
        a = np.asarray(leaf)[layout.src[k]]                     # (n_dev, max_l, ...)
        if name in _CONN_TARGET:
            t = _CONN_TARGET[name]
            a = np.stack([np.where(a[d] >= 0, g2l[t][d][np.maximum(a[d], 0)], -1)
                          for d in range(layout.n_dev)]).astype(np.asarray(leaf).dtype)
        return a

    if hasattr(tree, "_fields"):
        return type(tree)(*(one(f, getattr(tree, f)) for f in tree._fields))
    return jax.tree.map(lambda x: one("", x), tree)
