"""Model-grid terrain peak of the DeepMIP Eocene geography under cell-mean vs
cell-max binning, with and without the deck's masked diffusion.

All rows go through the model's terrain product.  Control: the row the deck
selects (geography_regrid, topo_smoothing) must reproduce the driver's own
terrain maximum (printed by the driver build in the same run).

Usage (compute node): python scripts/tmp/probe_eocene_terrain_peak.py DECK
"""
import importlib.util
import subprocess
import sys
import tempfile

import numpy as np

from legoesm import constants
from legoesm.grids.geography import open_geography
from legoesm.grids.topography import grid_terrain_product


def main(deck):
    spec = importlib.util.spec_from_file_location("rc", "scripts/run/run_coupled.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    d = rc.main(["--config", deck, "--output", tempfile.mkdtemp(), "--days", "1"],
                build_only=True)
    d._atm.setup()
    a = d._atm
    grid = a.grid
    cfg = a.config
    print("sha", subprocess.check_output(["git", "rev-parse", "HEAD"]).decode().strip())
    print("deck", deck, "geography", cfg.geography, "topo_smoothing", cfg.topo_smoothing)
    driver_max = float(np.max(np.asarray(a.state.phis.data))) / constants.g

    ds = open_geography(cfg.geography)
    lat = np.asarray(ds["lat"].values, dtype=np.float64)
    lon = np.asarray(ds["lon"].values, dtype=np.float64)
    elev = np.asarray(ds["elevation"].values, dtype=np.float64)
    ds.close()
    print(f"source peak {elev.max():.1f} m on {elev.shape} grid")

    rows = {}
    for reduce, s in (("mean", 4), ("mean", 0), ("max", 0), ("max", 4)):
        z, f_land = grid_terrain_product(grid, lat, lon, elev, smoothing_passes=s,
                                         cell_reduce=reduce)
        rows[f"cell-{reduce}, smoothing {s}"] = z
    deck_reduce = "max" if cfg.geography_regrid == "binned_max" else "mean"
    deck_row = f"cell-{deck_reduce}, smoothing {cfg.topo_smoothing}"
    print(f"driver terrain max {driver_max:.1f} m (control target: {deck_row})")
    control = float(np.max(rows[deck_row]))
    if abs(control - driver_max) > 0.01:
        raise SystemExit(f"CONTROL FAILED: probe {control:.3f} m vs driver {driver_max:.3f} m")
    for k, z in rows.items():
        z = np.asarray(z)
        print(f"{k:28s} peak {z.max():8.1f} m  land mean {z[f_land > 0].mean():7.1f} m  "
              f"cells >2000 m {int((z > 2000).sum())}")


if __name__ == "__main__":
    main(sys.argv[1])
