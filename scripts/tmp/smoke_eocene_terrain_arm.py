"""1-day smoke of a DeepMIP Eocene deck under one terrain-binning arm, on ONE
GPU.  Arms: 'deck' (cell mean + the deck's smoothing), 'mean_s0' (cell mean,
no smoothing), 'max_s0' (cell MAX of the source points each cell owns, no
smoothing; patched in-process here, NOT a model option).  After the run it
prints min surface pressure and terrain max from the day-1 checkpoint.

Usage: python scripts/tmp/smoke_eocene_terrain_arm.py ARM DECK OUT
"""
import importlib.util
import pathlib
import sys

import jax
import numpy as np

from legoesm import constants


def cell_max_terrain(orig, T):
    def product(grid, lat, lon, elev, *, smoothing_passes=4, closed_cells=None, **kw):
        if closed_cells is not None and np.any(closed_cells):
            raise ValueError("cell-max arm does not handle barriers")
        _, f_land = orig(grid, lat, lon, elev, smoothing_passes=0, **kw)
        lat2, lon2 = np.deg2rad(np.meshgrid(np.asarray(lat, dtype=np.float64),
                                            np.asarray(lon, dtype=np.float64),
                                            indexing="ij"))
        owner = T.point_owner(lat2.ravel(), lon2.ravel(), np.asarray(grid.grid_lat),
                              np.asarray(grid.grid_lon), **T.grid_ownership(grid))
        z = np.zeros(np.asarray(grid.grid_lat).size)
        np.maximum.at(z, owner, np.maximum(np.asarray(elev, dtype=np.float64), 0.0).ravel())
        return np.where(f_land > 0.0, z, 0.0), f_land
    return product


def main(arm, deck, out):
    devs = jax.devices()
    print("devices", devs, flush=True)
    if len(devs) != 1 or devs[0].platform != "gpu":
        raise SystemExit(f"need exactly one visible GPU, got {devs}")
    argv = ["--config", deck, "--days", "1", "--output", out]
    if arm in ("mean_s0", "max_s0"):
        argv += ["--topo-smoothing", "0"]
    if arm == "max_s0":
        import legoesm.grids.topography as T
        T.grid_terrain_product = cell_max_terrain(T.grid_terrain_product, T)
    elif arm not in ("deck", "mean_s0"):
        raise SystemExit(f"unknown arm {arm!r}")
    spec = importlib.util.spec_from_file_location("rc", "scripts/run/run_coupled.py")
    rc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rc)
    rc.main(argv)
    ck = np.load(pathlib.Path(out) / "checkpoint_day_0001.npz")
    p_s, z = np.asarray(ck["p_s"]), np.asarray(ck["phis"]) / constants.g
    print(f"ARM {arm}: finite p_s {bool(np.all(np.isfinite(p_s)))}  min p_s {p_s.min() / 100:.1f} hPa"
          f"  terrain max {z.max():.1f} m", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
