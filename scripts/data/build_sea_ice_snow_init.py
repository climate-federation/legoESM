"""Snow and melt ponds on the sea ice at the first of each month, on the model's cells, from CICE restart files of one
CESM year: the start of ``sea_ice_albedo_scheme="snow_ponds"`` (``sea_ice_snow_init_file``).

    python build_sea_ice_snow_init.py --cice-r RUN/case.cice.r.*-01-00000.nc --grid RUN/case.cam.h0.1979-07.nc \\
        --resolution 6 --out OUT.npz

``--cice-r``: twelve files, one per calendar month.  ``--grid``: a CAM file on the same grid (CICE restarts hold no
coordinates).  Both fields are means over the ICE area, mapped weighted with it (bilinear):
- ``snow`` [kg/m^2 of ice]: snow volume x its density;
- ``pond`` [kg/m^2 of ice]: the pond water for which ``pond_share`` gives CICE's share of the ice under ponds
  (pond area per level ice x level share), shares above SHARE_MAX held there.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.cam6_aerosol_climatology import horizontal_weights
from legoesm.atmosphere.physics.radiation.rrtmgp.optics.cam_lininterp import lininterp_2d
from legoesm.ice.prescribed_cover import pond_share

SHARE_MAX = 0.97      # [-] pond_share reaches 1 only for infinitely much water
COVER_MIN = 1.0e-4    # [-] CICE's own threshold for prescribed ice (ice_prescribed_mod.F90)


def by_month(paths):
    """The files in calendar order; refuses anything but one per month."""
    month = {p: int(re.search(r"\.r\.\d{4}-(\d\d)-01-00000\.nc$", str(p))[1]) for p in paths}
    if sorted(month.values()) != list(range(1, 13)):
        raise ValueError(f"need one restart per calendar month, got months {sorted(month.values())}")
    return sorted(paths, key=month.get)


def read_ice(path):
    """``(ice cover, snow volume [m], pond area)`` per CELL area, summed over the thickness categories."""
    from netCDF4 import Dataset
    with Dataset(path) as d:
        d.set_auto_mask(False)
        a, v, p, lvl = (np.asarray(d[k][:], np.float64) for k in ("aicen", "vsnon", "apnd", "alvl"))
    return a.sum(0), v.sum(0), (a * p * lvl).sum(0)


def pond_water(share):
    """Pond water [kg/m^2 of ice] of a pond share: the inverse of ``pond_share``."""
    water = np.geomspace(1.0e-3, 1.0e4, 4001)
    return np.interp(np.clip(share, 0.0, SHARE_MAX), np.r_[0.0, np.asarray(pond_share(water))], np.r_[0.0, water])


def on_cells(cover, snow, pond, weights):
    """``(snow, pond water)`` [kg/m^2 of ice] on the cells from the fields of :func:`read_ice`."""
    cover, snow, pond = (np.asarray(lininterp_2d(f, *weights), np.float64) for f in (cover, snow, pond))
    ice = cover > COVER_MIN
    per_ice = [np.where(ice, f / np.where(ice, cover, 1.0), 0.0) for f in (snow, pond)]
    return constants.rho_snow * per_ice[0], pond_water(per_ice[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cice-r", nargs="+", required=True)
    ap.add_argument("--grid", required=True)
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from netCDF4 import Dataset

    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.io.git_provenance import git_provenance
    mesh = create_voronoi_mesh(a.resolution)
    lat, lon = np.asarray(mesh.latCell), np.asarray(mesh.lonCell)
    with Dataset(a.grid) as d:
        weights = horizontal_weights(np.asarray(d["lat"][:]), np.asarray(d["lon"][:]), lat, lon)
    paths = by_month(a.cice_r)
    snow, pond = (np.stack(f) for f in zip(*(on_cells(*read_ice(p), weights) for p in paths)))
    if not all(np.isfinite(f).all() and (f >= 0.0).all() for f in (snow, pond)):
        raise ValueError("non-finite or negative snow or pond water")
    meta = {"cice_r": [str(p) for p in paths], "grid": a.grid, "git": git_provenance(Path(__file__)).commit}
    np.savez(a.out, snow=snow, pond=pond, lat_cell=lat, lon_cell=lon, meta=json.dumps(meta))
    for m in range(12):
        n, s = (side & (snow[m] > 0.0) for side in (lat > 0.0, lat < 0.0))
        print(f"month {m + 1:2d}: snow depth where there is any [cm] north {100 * snow[m][n].mean() / constants.rho_snow:.1f}"
              f" south {100 * snow[m][s].mean() / constants.rho_snow:.1f}")


if __name__ == "__main__":
    main()
