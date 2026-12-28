"""Share of the land that burns in every month of 1700-2025, on the land driver's lat-lon grid (``forcing.burned_area_file``).

Deforestation fires are left out (land-use change counts them); crop-residue and peat fires are in.

* 2001-2020: GFED5 burned area (Zenodo 10.5281/zenodo.7668424, ``BA.zip``), all fires minus deforestation.
* 2021-2023: burned area of the DifferLand-Global driver file (Zenodo 10.5281/zenodo.13984225, v6; MODIS
  scaled to GFED5), minus the deforestation share of 2016-2020 of each cell and calendar month.
* 1750-2000: CO2 emissions of the CMIP7 fires (BB4CMIP7, without deforestation) divided by the emission per
  burned area of the same cell over 2001-2020.  Changes of the fuel therefore count as changes of area.
  Cells that emit less than ``LEAST_FUEL`` keep their mean year of 2001-2020: their emissions tell nothing.
* 1700-1749 repeat 1750; 2024 and 2025 repeat 2023.

A month that would burn more than ``MOST`` of the land (coasts, where the products disagree on the land) is cut
there; the lost area is printed.

Usage::

    python scripts/data/build_burned_area.py --gfed5 BA/ --emissions .../DRES-CMIP-BB4CMIP7-2-1 \\
        --driver differland_global_driver_v6.nc --out burned_area_2deg_1700_2025.nc
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))
from run_lmip_biophys import grid_latlon_rad, make_grid

from legoesm import constants
from legoesm.grids.regridding import conservative_regrid_latlon
from legoesm.land.observation_operators import DAYS_IN_MONTH

FIRST, EMISSIONS, OBSERVED, DRIVER, LAST = 1700, range(1750, 2024), range(2001, 2021), range(2021, 2024), 2025
RECENT = 5                                   # last observed years whose deforestation share 2021-2023 take
MOST = .9
LEAST_FUEL = .02                             # [kg CO2 per burned m2]; 99 % of the area that burns emits more than .08


def cell_area(lat, nlon):
    """Area of the cells of a regular grid [km2], ``(nlat, 1)``."""
    half = np.deg2rad(abs(lat[1] - lat[0])) / 2
    band = np.sin(np.deg2rad(lat) + half) - np.sin(np.deg2rad(lat) - half)
    return (band * 2 * np.pi / nlon * (constants.R_earth / 1e3) ** 2)[:, None]


def emission_reader(folder):
    """``year -> (12, lat, lon)`` CO2 of all fires but deforestation [kg/m2 a month], and the native grid."""
    def variable(name):
        parts = {}
        for path in sorted(Path(folder).rglob(f'{name}_input4MIPs_*.nc')):
            ds = netCDF4.Dataset(path)
            if ds['time'].calendar not in ('noleap', '365_day'):
                raise ValueError(f'{path}: expected months of a 365-day year')
            v = ds[name]
            v.set_var_chunk_cache(size=2 ** 31, nelems=4001)              # a chunk holds many years
            parts[int(path.stem[-13:-9])] = v
        if not parts:
            raise FileNotFoundError(f'no {name} under {folder}')
        def year(y):
            first = max(k for k in parts if k <= y)
            return np.ma.filled(parts[first][12 * (y - first):12 * (y - first) + 12].astype(float), 0.)
        return year, next(iter(parts.values())).group()
    co2, grid = variable('CO2')
    share, _ = variable('CO2percentageDEFO')
    seconds = 86400. * np.array(DAYS_IN_MONTH)[:, None, None]
    def emission(y):
        return co2(y) * (1 - share(y) / 100) * seconds
    return emission, np.asarray(grid['latitude'][:], float), np.asarray(grid['longitude'][:], float)


def build(gfed5, emissions, driver, out, resolution):
    lat, lon = (np.rad2deg(np.asarray(a, float)).reshape(resolution, -1) for a in grid_latlon_rad(make_grid('latlon', resolution)))
    lat, lon = lat[:, 0], lon[0]
    def mean(x, native):                                                  # (month, lat, lon) mean over whole model cells
        return np.moveaxis(conservative_regrid_latlon(np.moveaxis(x, 0, -1), *native, lat, lon), -1, 0)

    burned, cleared = [], []                                              # shares of the whole cell, 2001-2020
    for y in OBSERVED:
        months = []
        for m in range(1, 13):
            with netCDF4.Dataset(Path(gfed5) / f'BA{y}{m:02d}.nc') as ds:
                native = np.asarray(ds['lat'][:], float), np.asarray(ds['lon'][:], float)
                months.append([np.nan_to_num(np.ma.filled(ds[k][0].astype(float), np.nan)) for k in ('Total', 'Defo')])
        total, defo = (mean(x / cell_area(native[0], len(native[1])), native) for x in np.moveaxis(np.array(months), 1, 0))
        burned.append(total - defo)
        cleared.append(defo)
    burned, cleared = np.array(burned), np.array(cleared)
    if burned.min() < -1e-12:
        raise ValueError('more deforestation fires than fires')
    burned = np.maximum(burned, 0.)                                       # round-off of the difference
    area = dict(zip(OBSERVED, burned))

    with netCDF4.Dataset(driver) as ds:
        native = np.asarray(ds['lat'][:], float), np.asarray(ds['lon'][:], float)
        water = np.ma.filled(ds['WATER'][:].astype(float), np.nan).reshape(-1, len(native[0]), len(native[1]))[:1]
        land = mean(np.where(np.isfinite(water), 1 - water / 100, 0.), native)[0]            # missing over the ocean
        recent, gone = burned[-RECENT:].sum(0), cleared[-RECENT:].sum(0)
        kept = np.where(recent + gone > 0, recent / np.where(recent + gone > 0, recent + gone, 1.), 1.)
        for y in DRIVER:
            t = 12 * (y - OBSERVED[0])
            area[y] = kept * mean(np.nan_to_num(np.ma.filled(ds['BURNED_AREA'][t:t + 12].astype(float), np.nan)), native)

    emission, *native = emission_reader(emissions)
    emitted = {y: mean(emission(y), native) for y in EMISSIONS if y <= OBSERVED[-1]}
    reference = sum(emitted[y].sum(0) for y in OBSERVED)
    usable = reference > LEAST_FUEL * burned.sum((0, 1))
    per_emission = np.where(usable, burned.sum((0, 1)) / np.where(usable, reference, 1.), 0.)
    area |= {y: np.where(usable, emitted[y] * per_emission, burned.mean(0)) for y in EMISSIONS if y < OBSERVED[0]}

    km2 = land * cell_area(lat, len(lon))
    with netCDF4.Dataset(out, 'w') as ds:
        for name, values in (('year', np.arange(FIRST, LAST + 1)), ('month', np.arange(1, 13)), ('lat', lat), ('lon', lon)):
            ds.createDimension(name, len(values))
            ds.createVariable(name, values.dtype, (name,))[:] = values
        share = ds.createVariable('burned_area', 'f4', ('year', 'month', 'lat', 'lon'), zlib=True, chunksizes=(1, 12, len(lat), len(lon)))
        share.long_name, share.units = 'share of the land that burns in the month, without deforestation fires', '1'
        ds.source = f'GFED5 {gfed5}; BB4CMIP7 {emissions}; DifferLand {driver}'
        ds.history = ' '.join(sys.argv)
        for k, y in enumerate(range(FIRST, LAST + 1)):
            of_land = np.where(land > 0, area[min(max(y, EMISSIONS[0]), DRIVER[-1])] / np.where(land > 0, land, 1.), 0.)
            share[k] = np.minimum(of_land, MOST)
            lost = np.maximum(of_land - MOST, 0.)
            print(f'{y}: {(np.minimum(of_land, MOST) * km2).sum() / 1e4:.0f} Mha' +
                  (f', {(lost * km2).sum() / 1e4:.3f} Mha cut in {(lost > 0).sum()} cell-months' if lost.any() else ''), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gfed5', required=True, help='folder of the monthly GFED5 files BAyyyymm.nc')
    ap.add_argument('--emissions', required=True, help='folder of the BB4CMIP7 version')
    ap.add_argument('--driver', required=True, help='DifferLand-Global driver file')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resolution', type=int, default=90)
    a = ap.parse_args()
    build(a.gfed5, a.emissions, a.driver, a.out, a.resolution)
