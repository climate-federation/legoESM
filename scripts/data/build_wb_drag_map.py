#!/usr/bin/env python
"""Build the ERA5 drag map of the WB CAM6 arm (deck key ``era5_drag_map``;
definition and store: ``legoesm.training.wb_flux_climatology``).

Run by ``scripts/cluster/wb_classical/drag_map.sbatch``, which first writes the
ERA5 fields on the model grid as ``<fields>/<code>_<date>.nc``, 4 times a day
(``DRAG_HOURS``), GRIB codes 131 / 132 / 130 = u, v [m/s] and T [K] of model
level 132 (about 137 m; the 32-level arm's lowest level is at about 130 m),
134 = surface pressure [Pa], 180 / 181 = surface stress accumulated over the
hour [N m-2 s], positive into the surface.
"""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]


def read_field(path, lat_deg, lon_deg):
    """``(4, n_lat, n_lon)`` values of ``path`` in the model's latitude order."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        name = [k for k, v in ds.data_vars.items() if {"lat", "lon"} <= set(v.dims)]
        if len(name) != 1:
            raise ValueError(f"{path}: expected one (lat, lon) field, got {name}")
        x = ds[name[0]].squeeze(drop=True).sortby(
            "lat", ascending=bool(lat_deg[-1] > lat_deg[0]))
        off = max(np.abs(x.lat.values - lat_deg).max(),
                  np.abs((x.lon.values - lon_deg + 180.0) % 360.0 - 180.0).max())
        if x.shape != (4, len(lat_deg), len(lon_deg)) or off > 0.05:
            raise ValueError(f"{path}: shape {x.shape} or a {off:.2f} degree "
                             "offset does not match the model grid")
        return x.values.astype(np.float64)


def day_fields(folder, date, sigma_low, lat_deg, lon_deg):
    """``(u, v, rho, tau_x, tau_y)`` of one day, stress ON THE ATMOSPHERE [Pa]."""
    from legoesm import constants

    u, v, T, p_s, ew, ns = (read_field(Path(folder) / f"{c}_{date}.nc", lat_deg, lon_deg)
                            for c in (131, 132, 130, 134, 180, 181))
    # accumulated over one hour, positive into the surface
    return (u, v, sigma_low * p_s / (constants.R_d * T), -ew / 3600.0, -ns / 3600.0)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True)
    p.add_argument("--fields", required=True)
    a = p.parse_args(argv)
    import yaml

    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.training import scale_build as sb
    from legoesm.training import wb_flux_climatology as wfc

    yml = yaml.safe_load(open(a.config))
    sb.validate_wb_campaign_yaml(yml)
    root = sb.wb_state_cache_root(yml)
    if root is None:
        raise SystemExit(f"{a.config} names no state_cache_dir")
    grid = create_gaussian_grid(int(yml["spectral"]["n_max"]))
    sigma_low = float(create_sigma_coordinate(int(yml["nlev"])).sigma_full[-1])
    lat, lon = np.degrees(np.asarray(grid.lat)), np.degrees(np.asarray(grid.lon))
    days = [day_fields(a.fields, d, sigma_low, lat, lon) for d in wfc.DRAG_DAYS]
    u, v, rho, tx, ty = (np.concatenate(x) for x in zip(*days))
    cd = wfc.drag_coefficient(u, v, rho, tx, ty)
    # The same days of the arm's own climatology: a flipped grid or sign fails.
    clim = wfc.FluxClimatology(wfc.store_path(root, grid),
                               sb.wb_era5_config(argparse.Namespace(mode="physics"), yml).flux_zarr)
    ref = np.mean([clim.frames(f"{d}T{h:02d}", 0)[0, 2] for d in wfc.DRAG_DAYS
                   for h in wfc.DRAG_HOURS], axis=0)
    r = np.corrcoef(ref, tx.mean(axis=0).ravel())[0, 1]
    print(f"mean zonal stress against the arm's climatology: correlation {r:.3f}")
    if r < 0.7:
        raise SystemExit("the ERA5 stress does not match the arm's climatology")
    path = wfc.drag_map_path(root, grid, sigma_low)
    sha = subprocess.run(["git", "-C", str(_REPO), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    np.savez(path, cd=cd.astype(np.float32), lat=lat, lon=lon, sigma_low=sigma_low,
             days=np.array(wfc.DRAG_DAYS), git_sha=sha)
    print(f"drag map {path}: median {np.median(cd):.2e}, "
          f"{int((cd <= wfc.DRAG_CD_LIMITS[0]).sum())} columns at the lower and "
          f"{int((cd >= wfc.DRAG_CD_LIMITS[1]).sum())} at the upper limit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
