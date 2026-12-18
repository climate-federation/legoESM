#!/usr/bin/env python
"""Per-cell subgrid orography (sgh) over each cell's own footprint.

For a saved MPAS mesh (``save_mpas_mesh.py`` / ``save_voronoi_mesh``), sgh of
every cell is the area-weighted standard deviation of max(z, 0) over the
high-resolution elevation points the cell owns
(``legoesm.grids.topography.subgrid_orography_per_cell``), instead of one
block file interpolated to the cell centres.  The output .npz carries the
mesh's SHA-256 and is refused by the run on any other mesh
(``load_subgrid_orography_cells``).

``--resolved-cutoff-dx X`` (#1712) instead writes the RMS of the terrain left
after a top-hat smooth of diameter X local cell spacings
(``residual_subgrid_orography_per_cell``): a scale-based candidate that can
include relief already in the model terrain. X = ``EFFECTIVE_RESOLUTION_DX``
(3.5) is the reading the
.nc loader's scale check uses.  Unset = the footprint field, as before.

Usage:
    build_subgrid_orography_cells.py --mesh-file M.npz --mesh-sha256 H \
        --source ETOPO_2022_v1_60s_N90W180_surface.nc --out sgh_cells.npz
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np


def build(mesh_file, mesh_sha256, source, out, *, var="z", rows_per_chunk=200,
          resolved_cutoff_dx=None):
    import xarray as xr
    from legoesm.grids.voronoi_mesh_file import load_voronoi_mesh
    from legoesm.grids.topography import (
        residual_subgrid_orography_per_cell, subgrid_orography_per_cell)

    out = os.fspath(out)
    if not out.endswith(".npz"):
        out += ".npz"  # Match np.savez's filename convention before checking.
    if os.path.lexists(out):
        raise FileExistsError(f"refusing existing output: {out}")
    mesh = load_voronoi_mesh(mesh_file, expected_sha256=mesh_sha256)
    ds = xr.open_dataset(source)
    try:
        lat = np.asarray(ds["lat"].values, dtype=np.float64)
        lon = np.asarray(ds["lon"].values, dtype=np.float64)
        flip = lat[0] > lat[-1]
        z = ds[var]
        nlat = lat.size

        def read_rows(i0, i1):
            if flip:
                return np.asarray(z[nlat - i1:nlat - i0, :].values)[::-1, :]
            return np.asarray(z[i0:i1, :].values)

        sgh, mean, cnt = subgrid_orography_per_cell(
            np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
            lat[::-1] if flip else lat, lon, read_rows,
            rows_per_chunk=rows_per_chunk)
    finally:
        ds.close()
    sgh_footprint = sgh
    if resolved_cutoff_dx is not None:
        sgh = residual_subgrid_orography_per_cell(
            sgh, mean, np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
            np.asarray(mesh.areaCell), resolved_cutoff_dx)
    meta = {"method": "area-weighted std of max(z, 0) over each Voronoi cell "
                      "(nearest generator ownership)",
            "source": os.path.abspath(source), "var": var,
            "mesh_file": os.path.abspath(mesh_file),
            "min_points_per_cell": int(cnt.min())}
    if resolved_cutoff_dx is not None:
        meta["method"] = ("RMS over each Voronoi cell of max(z, 0) minus a top-hat "
                          "smooth of the cell means (disc diameter "
                          f"{float(resolved_cutoff_dx):g} local cell spacings)")
        meta["resolved_cutoff_dx"] = float(resolved_cutoff_dx)
    extra = {} if resolved_cutoff_dx is None else {"sgh_footprint": sgh_footprint}
    # Exclusive creation also closes the race between the preflight and write.
    with open(out, "xb") as stream:
        np.savez(stream, sgh=sgh, mean_elev=mean, n_src=cnt,
                 mesh_sha256=np.asarray(str(mesh_sha256).lower()),
                 metadata=np.asarray(json.dumps(meta, sort_keys=True)), **extra)
    return sgh, mean, cnt


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--mesh-file", required=True)
    p.add_argument("--mesh-sha256", required=True)
    p.add_argument("--source", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--var", default="z")
    p.add_argument("--rows-per-chunk", type=int, default=200)
    p.add_argument("--resolved-cutoff-dx", type=float, default=None,
                   help="write the residual field below a top-hat cutoff of "
                        "this many local cell spacings (#1712); unset = "
                        "footprint std")
    a = p.parse_args(argv)
    sgh, _, cnt = build(a.mesh_file, a.mesh_sha256, a.source, a.out,
                        var=a.var, rows_per_chunk=a.rows_per_chunk,
                        resolved_cutoff_dx=a.resolved_cutoff_dx)
    print(f"wrote {a.out}: {sgh.size} cells, sgh max {sgh.max():.1f} m, "
          f"min points per cell {cnt.min()}")


if __name__ == "__main__":
    main()
