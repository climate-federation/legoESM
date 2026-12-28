"""Observed monthly burned area 2001-2023 on the land driver's lat-lon grid (``forcing.burned_area_file``).

Source: ``BURNED_AREA`` of the DifferLand-Global driver file (Zenodo 10.5281/zenodo.13984225, v6): GFED5
2001-2020, continued with cross-calibrated MODIS burned area 2021-2023; share of a whole 0.25 degree
cell that burns in the month.  The product counts deforestation and cropland fires too.

Usage::

    python scripts/data/build_burned_area.py --source differland_global_driver_v6.nc --resolution 90 --out burned_area_2deg_2001_2023.nc
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))
from run_lmip_biophys import grid_latlon_rad, make_grid

from legoesm.land.forcing import burned_share_of_land

FIRST_YEAR = 2001


def build(source, out, resolution):
    lat, lon = (np.rad2deg(np.asarray(a, float)).reshape(resolution, 2 * resolution) for a in grid_latlon_rad(make_grid('latlon', resolution)))
    lat, lon = lat[:, 0], lon[0]
    with netCDF4.Dataset(source) as src, netCDF4.Dataset(out, 'w') as dst:
        native_lat, native_lon = (np.asarray(src[k][:], float) for k in ('lat', 'lon'))
        water = np.ma.filled(src['WATER'][:].astype(float), np.nan).reshape(-1, native_lat.size, native_lon.size)[0]
        land = np.where(np.isfinite(water), 1 - water / 100, 0.)                  # percent of a whole cell; missing over the ocean
        years = np.arange(FIRST_YEAR, FIRST_YEAR + len(src.dimensions['time']) // 12)
        for name, values in (('year', years), ('month', np.arange(1, 13)), ('lat', lat), ('lon', lon)):
            dst.createDimension(name, len(values))
            dst.createVariable(name, values.dtype, (name,))[:] = values
        share = dst.createVariable('burned_area', 'f8', ('year', 'month', 'lat', 'lon'), zlib=True, chunksizes=(1, 12, lat.size, lon.size))
        share.long_name, share.units = 'share of the land that burns in the month', '1'
        dst.source, dst.history = str(source), ' '.join(sys.argv)
        for k, year in enumerate(years):
            burned = np.ma.filled(src['BURNED_AREA'][12 * k:12 * k + 12].astype(float), np.nan)
            share[k] = burned_share_of_land(np.nan_to_num(burned), land, native_lat, native_lon, lat, lon)      # no data: deserts and ice
            print(year, f'largest monthly share {share[k].max():.2f}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--source', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--resolution', type=int, default=90)
    a = ap.parse_args()
    build(a.source, a.out, a.resolution)
