#!/usr/bin/env python
"""Wood that people take from the land in every year of 1700-2025, on the land driver's lat-lon grid (``land_use_change.harvest_file``).

From LUH2 or LUH3, as carbon of the wood above the ground [gC a year per m2 of the whole cell, water included]:

* ``fuelwood``, ``timber``: the trees that are cut (``*_bioh``), split by the data's own shares of firewood and
  commercial biofuel, and of industrial roundwood.  Part of it stays in the forest: LUH2 raised the harvest of every
  country by 30 % for that (Hurtt et al. 2020, doi:10.5194/gmd-13-5425-2020, section 2.5).  Wood from cleared land is not in it.
* ``regrown``: forest that is cleared while as much farmland of the same quarter-degree cell goes back to forest
  (:func:`legoesm.land.surface_data.sources.luh2.cleared_where_as_much_regrows`), with the carbon that LUH2 gives
  secondary land (``secmb``) and, for old growth, the potential vegetation (``ptbio``).

A year holds what leads from its plant cover to that of the next.  The years after the last one of the data repeat it.

Usage::

    python scripts/data/build_land_use_harvest.py --transitions transitions_LUH2_GCB2026.nc \\
        --management management_LUH2_GCB2026.nc --states states_LUH2_GCB2026.nc \\
        --static staticData_quarterdeg.nc --out wood_harvest_luh2gcb2026_2deg_1700_2025.nc
"""
from __future__ import annotations

import argparse
from functools import partial
from multiprocessing import get_context
from pathlib import Path
import sys

import netCDF4
import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))
from run_lmip_biophys import grid_latlon_rad, make_grid

from legoesm.grids.regridding import conservative_regrid_latlon
from legoesm.land.forcing.wood_harvest import NAMES
from legoesm.land.surface_data.sources.luh2 import calendar_years, cleared_where_as_much_regrows

FIRST, LAST = 1700, 2025
GRAMS = 1e3                                  # per kg
FUEL, TIMBER = ('fulwd', 'combf'), ('rndwd',)


def one_year(files, lat, lon, year):
    """``(name, lat, lon)`` of ``NAMES`` for one year of the data [gC a year per m2 of cell]."""
    transitions, management, states, static = (xr.open_dataset(files[k], decode_times=False)
                                               for k in ('transitions', 'management', 'states', 'static'))
    def read(ds, name):
        v = ds[name].isel(time=int(np.flatnonzero(calendar_years(ds) == year)[0])) if 'time' in ds[name].dims else ds[name]
        return np.nan_to_num(v.transpose('lat', 'lon').values.astype(float))
    grid = [np.asarray(static[k].values, float) for k in ('lat', 'lon')]
    for ds in (transitions, management, states):
        if not all(np.array_equal(ds[k], g) for k, g in zip(('lat', 'lon'), grid, strict=True)):
            raise ValueError(f"{ds.encoding['source']}: not on the grid of {files['static']}")
    cut = sum(read(transitions, n) for n in transitions.data_vars if n.endswith('_bioh')) * GRAMS / (read(static, 'carea') * 1e6)
    shares = {n: read(management, n) for n in FUEL + TIMBER}
    if not np.allclose(sum(shares.values())[cut > 0], 1., atol=1e-3):
        raise ValueError(f'{year}: fuel and timber do not add up to the harvest')
    regrown = cleared_where_as_much_regrows(
        {n: read(transitions, n) for n in transitions.data_vars if '_to_' in n and {'primf', 'secdf'} & set(n.split('_to_'))},
        read(states, 'secmb') * GRAMS, read(static, 'ptbio') * GRAMS)
    timber = cut * sum(shares[n] for n in TIMBER)
    out = conservative_regrid_latlon(np.stack([cut - timber, timber, regrown], axis=-1), *grid, lat, lon)
    return np.maximum(np.moveaxis(out, -1, 0), 0.)                       # round-off of the difference


def build(files, out, resolution, processes=1, lon_start=0.):
    lat, lon = (np.rad2deg(np.asarray(a, float)).reshape(resolution, -1) for a in grid_latlon_rad(make_grid('latlon', resolution, lon_start)))
    lat, lon = lat[:, 0], lon[0]
    known = set.intersection(*(set(calendar_years(xr.open_dataset(files[k], decode_times=False)).tolist())
                               for k in ('transitions', 'management', 'states')))
    years = [min(y, max(known)) for y in range(FIRST, LAST + 1)]
    if missing := sorted(set(years) - known):
        raise ValueError(f'the data lack the years {missing}')
    once = sorted(set(years))
    of_year = partial(one_year, files, lat, lon)
    if processes == 1:
        table = {y: of_year(y) for y in once}
    else:
        with get_context('spawn').Pool(processes) as pool:
            table = dict(zip(once, pool.map(of_year, once), strict=True))
    from legoesm.grids.latlon import create_latlon_grid
    area = np.asarray(create_latlon_grid(resolution).area, float)
    with netCDF4.Dataset(out, 'w') as ds:
        for name, values in (('year', np.arange(FIRST, LAST + 1)), ('lat', lat), ('lon', lon)):
            ds.createDimension(name, len(values))
            ds.createVariable(name, values.dtype, (name,))[:] = values
        for k, (name, text) in enumerate(zip(NAMES, ('trees cut for fuel', 'trees cut for timber', 'forest cleared where as much grows back'), strict=True)):
            v = ds.createVariable(name, 'f4', ('year', 'lat', 'lon'), zlib=True, chunksizes=(1, len(lat), len(lon)))
            v.long_name, v.units = f'carbon of the wood above the ground of {text}, per area of the whole cell', 'gC m-2 yr-1'
            v[:] = np.stack([table[y][k] for y in years])
        ds.source = '; '.join(f'{k} {v}' for k, v in files.items())
        ds.history = ' '.join(sys.argv)
    for y in once:
        print(y, 'PgC a year:', ', '.join(f'{n} {(x * area).sum() / 1e15:.3f}' for n, x in zip(NAMES, table[y], strict=True)), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('transitions', 'management', 'states', 'static'):
        ap.add_argument(f'--{name}', required=True, help=f'LUH2 or LUH3 {name} file')
    ap.add_argument('--out', required=True)
    ap.add_argument('--resolution', type=int, default=90)
    ap.add_argument('--lon-start', type=float, default=0., help='grid.lon_start of the run')
    ap.add_argument('--processes', type=int, default=1)
    a = ap.parse_args()
    build({k: getattr(a, k) for k in ('transitions', 'management', 'states', 'static')}, a.out, a.resolution, a.processes, a.lon_start)
