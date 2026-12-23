"""ICON triangle partition: ownership, local renumbering, and a host replay
of the ppermute schedule that must deliver every halo row from its owner."""

import numpy as np
import pytest

from legoesm.grids.icon_grid import create_icon_grid
from legoesm.parallel.icon_partition import local_tables, partition_icon_grid


@pytest.fixture(scope="module")
def grid():
    return create_icon_grid(3)


@pytest.mark.parametrize("n_dev,depth", [(1, 2), (4, 1), (4, 3), (7, 2)])
def test_partition_and_schedule(grid, n_dev, depth):
    lay = partition_icon_grid(grid, n_dev, depth)
    sizes = {"c": grid.n_cells, "e": grid.n_edges, "v": grid.n_vertices}
    for k in "ce":
        owned = lay.src[k][:, :lay.per[k]][lay.real[k][:, :lay.per[k]]]
        assert np.array_equal(np.sort(owned), np.arange(sizes[k]))       # each owned once
        assert not lay.real[k][:, -1].any()                               # dummy row
    # replay the schedule with global ids as the payload
    for k, send_key, recv_key in (("c", "send_cell_idx", "recv_cell_pos"),
                                  ("e", "send_edge_idx", "recv_edge_pos")):
        per, ml = lay.per[k], lay.max_l[k]
        owned_ids = lay.src[k][:, :per]
        local = np.full((n_dev, ml + 1), -7, np.int64)
        local[:, :per] = owned_ids
        for r in range(lay.schedule["n_rounds"]):
            sc = np.asarray(lay.schedule[send_key][r])
            rc = np.asarray(lay.schedule[recv_key][r])
            for u, v in lay.schedule["ppermute_perms"][r]:
                local[v, rc[v]] = owned_ids[u, sc[u]]
        halo = lay.real[k].copy()
        halo[:, :per] = False
        assert np.array_equal(local[:, :ml][halo], lay.src[k][halo])
    g = local_tables(grid, lay, sizes, nlev=20)
    for d in range(n_dev):
        own = np.flatnonzero(lay.real["c"][d, :lay.per["c"]])
        nb = g.c2e2c[d][own]
        assert (nb >= 0).all() if depth >= 1 else True
        assert np.array_equal(lay.src["c"][d][nb], np.asarray(grid.c2e2c)[lay.src["c"][d][own]])
        e = g.c2e[d][own]
        assert np.array_equal(lay.src["e"][d][e], np.asarray(grid.c2e)[lay.src["c"][d][own]])
        gid = lay.src["c"][d][own]
        assert np.array_equal(g.rbf_vec_coeff_c1[d][own], np.asarray(grid.rbf_vec_coeff_c1)[gid])
        assert np.array_equal(g.rbf_vec_coeff_c2[d][own], np.asarray(grid.rbf_vec_coeff_c2)[gid])
        if depth >= 2:                          # the edges of the neighbour cells are local
            e9 = g.c2e2c2e[d][own]
            assert (e9 >= 0).all()
            assert np.array_equal(lay.src["e"][d][e9], np.asarray(grid.c2e2c2e)[gid])
        assert np.array_equal(g.cell_area[d], np.asarray(grid.cell_area)[lay.src["c"][d]])


def test_too_many_devices_refused(grid):
    with pytest.raises(ValueError, match="without triangles"):
        partition_icon_grid(grid, grid.n_cells + 1, 1)


def test_device_owning_no_edges_is_supported():
    g0 = create_icon_grid(0)
    lay = partition_icon_grid(g0, g0.n_cells, 1)       # one triangle per device
    owned = lay.real["e"][:, :lay.per["e"]].sum(axis=1)
    assert owned.min() == 0 and owned.sum() == g0.n_edges
    d = int(np.argmin(owned))
    assert lay.real["e"][d, lay.fix["e"][d]].all()      # pads copy a real row
