"""The two duplicated columns of an ORCA mesh (``config.ew_cyclic_overlap``).

An ORCA mesh file stores the last real column again in front of the first one
and the first real column again behind the last one: of ``n`` stored columns
only ``n - 2`` are ocean, and the true east-west period is ``n - 2``.  NEMO
updates the real columns only (its output has 360 columns for the 362 of the
eORCA1 mesh) and refreshes the copies (``lbc_lnk``) before a neighbour is read.
Stepping the real columns with their own period is the same thing: every
neighbour is the right one in every operator of the step.  The copies are filled
again afterwards, so states, forcing, output and restart files keep ``n``
columns.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.grids.halo import get_halo_backend


def _on_columns(tree, n_lat, n_lon, index):
    """Reindex axis 1 of every ``(n_lat | n_lat+1, n_lon | n_lon+1, ...)`` leaf."""
    def leaf(a):
        shape = getattr(a, "shape", ())
        if (len(shape) >= 2 and shape[0] in (n_lat, n_lat + 1)
                and shape[1] in (n_lon, n_lon + 1)):
            return a[:, index(shape[1])]
        return a
    return jax.tree.map(leaf, tree)


def drop_copies(tree, n_lat, n_lon):
    """The real columns of every field of ``tree`` (``n_lon`` counts the copies).

    ``n_lon`` cells become ``n_lon - 2``; ``n_lon + 1`` faces become
    ``n_lon - 1``, the last one being the periodic image of the first.
    """
    return _on_columns(tree, n_lat, n_lon,
                       lambda n: 1 + np.arange(n - 2) % (n_lon - 2))


def fill_copies(tree, n_lat, n_lon):
    """Inverse of :func:`drop_copies`: the ``n_lon``-column form with both copies."""
    real = n_lon - 2
    return _on_columns(tree, n_lat, real,
                       lambda n: (np.arange(n + 2) - 1) % real)


def refresh_copies(tree, n_lat, n_lon):
    """The same fields with both copies set from their real columns."""
    return fill_copies(drop_copies(tree, n_lat, n_lon), n_lat, n_lon)


def drop_geometry_copies(geom, total_area=None):
    """``LatLonCGridGeometry`` of the real columns.

    ``total_area`` is for a latitude band, whose own field is the global area.
    """
    n_lat, n_lon = int(geom.n_lat), int(geom.n_lon)
    real = n_lon - 2

    def perm(p):       # stored column -> real column; the copies fold onto theirs
        return None if p is None else (p[1:-1] - 1) % real

    fold = geom.fold
    out = drop_copies(geom._replace(fold=None), n_lat, n_lon)
    return out._replace(
        n_lon=real, lon=geom.lon[1:-1],
        total_area=jnp.sum(out.area_T) if total_area is None else total_area,
        fold=fold._replace(**{k: perm(getattr(fold, k)) for k in
                              ("perm_T", "perm_v", "perm_u", "perm_f")}))


def refuse_mpi_halo():
    """The MPI halo keeps its own layout, with the fold of the stored columns."""
    if get_halo_backend() == "mpi":
        raise NotImplementedError(
            "ew_cyclic_overlap=True does not run on the MPI halo: its layout "
            "holds the north fold of the stored columns, the step runs on the "
            "real ones. Use latitude bands on devices (make_sharded_ocean_step)"
            " or one process.")


def check_copies(geom):
    """Refuse a mesh whose first and last columns are not copies of others."""
    if geom.n_lon < 4 or isinstance(geom.lon_T, jax.core.Tracer):
        return
    lon, lat = np.asarray(geom.lon_T), np.asarray(geom.lat_T)
    wrong = [int(np.sum((np.abs(np.sin((lon[:, a] - lon[:, b]) / 2)) > 1e-6)
                        | (np.abs(lat[:, a] - lat[:, b]) > 1e-6)))
             for a, b in ((0, -2), (-1, 1))]
    if any(wrong):
        raise ValueError(
            "ew_cyclic_overlap=True, but the first and last stored columns of "
            f"this grid ({geom.n_lat} x {geom.n_lon}) are not copies of columns "
            f"n_lon-2 and 1 ({wrong[0]} and {wrong[1]} rows differ in position). "
            "The option would drop two real ocean columns; switch it off for a "
            "regular lat-lon grid or a mesh without stored copies.")
