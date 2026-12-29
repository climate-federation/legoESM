"""Input and result of the "same terrain as before the geography file" test.

Imports nothing newer than the topography loader, so that the commit before the
geography file (acd8798d83) can run it (see ``tests/_code_at_commit.py``).
"""
from __future__ import annotations

import tempfile
from pathlib import Path

import jax
import numpy as np
import xarray as xr

from legoesm.core import precision
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.topography import TopographyConfig, load_real_topography
from legoesm.grids.voronoi import create_voronoi_mesh


def terrain_case(folder):
    """``(grids, loader config, geography file)``: one random terrain and land
    fraction, once as two files and once as a geography file.  fp32 policy with
    x64 on, as in the production runs of that time."""
    jax.config.update("jax_enable_x64", True)
    # other test modules change both at import; the autouse fixture restores them
    precision.set_policy(precision.PrecisionPolicy.fp32())
    precision.clear_module_overrides()
    folder = Path(folder)
    rng = np.random.default_rng(0)
    lat_e, lon_e = np.arange(89.5, -90.0, -1.0), np.arange(-179.5, 180.0, 1.0)
    z = rng.normal(0.0, 2000.0, (lat_e.size, lon_e.size))
    lat_m, lon_m = np.arange(-89.0, 90.0, 2.0), np.arange(1.0, 360.0, 2.0)
    f = (rng.uniform(0.0, 1.0, (lat_m.size, lon_m.size))
         * (rng.uniform(size=(lat_m.size, lon_m.size)) > 0.5))
    elevation, mask, geography = (str(folder / n) for n in ("e.nc", "m.nc", "g.nc"))
    xr.Dataset({"z": (("latitude", "longitude"), z, {"units": "m"})},
               coords={"latitude": lat_e, "longitude": lon_e}).to_netcdf(elevation)
    xr.Dataset({"sftlf": (("lat", "lon"), f)},
               coords={"lat": lat_m, "lon": lon_m}).to_netcdf(mask)
    xr.Dataset({"elevation": (("lat", "lon"), z, {"units": "m"}),
                "land_fraction": (("lat_lf", "lon_lf"), f)},
               coords={"lat": lat_e, "lon": lon_e, "lat_lf": lat_m, "lon_lf": lon_m},
               attrs={"legoesm_geography_version": 1}).to_netcdf(geography)
    config = TopographyConfig(source="file", path=elevation, elev_var="z", lat_var="latitude",
                              lon_var="longitude", smoothing_passes=4,
                              land_mask_path=mask, land_mask_var="sftlf")
    grids = {"mpas3": create_voronoi_mesh(3), "latlon": create_latlon_grid(45, 90)}
    return grids, config, geography


def as_arrays(terrains):
    return {f"{name}/{field}": np.asarray(x) for name, terrain in terrains.items()
            for field, x in zip(("phis", "f_land"), terrain, strict=True)}


def loader_terrain():
    with tempfile.TemporaryDirectory() as folder:
        grids, config, _ = terrain_case(folder)
        return as_arrays({n: load_real_topography(g, config=config) for n, g in grids.items()})
