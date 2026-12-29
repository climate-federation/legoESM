#!/usr/bin/env python
"""Monthly fluorescence as TROPOMI measures it: on the 0.25-degree grid of the carbon fit's satellite file and around flux towers.

Source: TROPOSIF, daily files "L2B" (Guanter et al. 2021, Earth Syst. Sci. Data 13, 5423, doi:10.5194/essd-13-5423-2021), May 2018 to
today, free without an account at https://data-portal.s5p-pal.com/products/troposif.html .  Taken is the fluorescence at 740 nm from the
743-758 nm window, as mean of the day [mW m-2 sr-1 nm-1].  The files hold only good soundings (view below 60 degrees, sun
below 70 degrees from the zenith, cloud below 0.8); here only those with less than MOST_CLOUD count.  Negative values are noise around a
small signal and stay: without them every mean would be too high.

Zero level: over bare ground (10-40 N) the year 2019 averages -0.02, between -0.01 and -0.03 over the months, and land with
hardly a leaf reads 0.00 +- 0.02.  Nothing is corrected for that; at towers 0.02 are some 0.3 gC/m2/day of photosynthesis.

    build_tropomi_fluorescence.py fetch --first 2018-05 --last 2023-12 --folder L2B               # 300 MB a day
    build_tropomi_fluorescence.py grid  --folder L2B --like DRIVER.nc --towers TOWERS.csv --out tropomi.nc

``TOWERS.csv`` has the columns lat and lon [deg] of flux towers.  The means around them serve ``fit_fluorescence_network.py``: a tower
sees some 100 ha, the grid cell 60,000.
"""
from __future__ import annotations

import argparse
import functools
import json
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

CATALOGUE = 'https://data-portal.s5p-pal.com/api/s5p-l2/search?collections=L2B_SIF___&limit=100&datetime={}T12:00:00Z/{}T12:00:00Z'
MOST_CLOUD = .5
AROUND_TOWER_KM = 12.
KM_PER_DEGREE = 111.2


def catalogue(month):
    """{day: (address, size)} of a month.  A file runs from about midnight to midnight and belongs to the day whose noon it covers."""
    first = np.datetime64(month, 'M')
    days = np.arange(first, first + 1, dtype='datetime64[D]')
    with urllib.request.urlopen(CATALOGUE.format(days[0], days[-1]), timeout=300) as answer:
        found = json.load(answer)['features']
    files = {}
    for f in found:
        start = np.datetime64(f['properties']['start_datetime'][:19])
        product = f['assets']['product']
        files[str((start + np.timedelta64(12, 'h')).astype('datetime64[D]'))] = product['href'], product['file:size']
    missing = [str(d) for d in days if str(d) not in files]
    if missing:
        raise ValueError(f'the catalogue has no file for {missing}')
    return {str(d): files[str(d)] for d in days}


def fetch(day, address, size, folder):
    """Stores a day unless it is there in full."""
    path = Path(folder) / f'{day}.nc'
    if path.exists() and path.stat().st_size == size:
        return path
    part = path.with_suffix('.part')
    with urllib.request.urlopen(address, timeout=900) as answer, part.open('wb') as f:
        while block := answer.read(1 << 22):
            f.write(block)
    if part.stat().st_size != size:
        raise OSError(f'{day}: {part.stat().st_size} bytes of {size}')
    return part.replace(path)


def soundings(path):
    """lat, lon [deg] and fluorescence [mW m-2 sr-1 nm-1] of a day's soundings with little cloud."""
    import netCDF4
    with netCDF4.Dataset(path) as ds:
        product = ds['PRODUCT']
        read = lambda name: np.ma.filled(product[name][:].astype(float), np.nan)
        lat, lon, value, cloud = map(read, ('latitude', 'longitude', 'SIF_Corr_743', 'SUPPORT_DATA/INPUT_DATA/cloud_fraction_L2'))
    good = np.isfinite(lat + lon + value) & (cloud < MOST_CLOUD)
    return lat[good], lon[good], value[good]


def month_sums(paths, lat, lon, towers):
    """(number, sum) of the soundings in every grid cell and around every tower (tower, 2) [deg]."""
    step_lat, step_lon = lat[1] - lat[0], lon[1] - lon[0]
    cells, near = np.zeros((2, lat.size * lon.size)), np.zeros((2, len(towers)))
    for path in paths:
        y, x, value = soundings(path)
        row = np.clip(np.rint((y - lat[0]) / step_lat).astype(int), 0, lat.size - 1)
        cell = row * lon.size + np.rint((x - lon[0]) / step_lon).astype(int) % lon.size
        cells += np.bincount(cell, minlength=cells.shape[1]), np.bincount(cell, value, cells.shape[1])
        order = np.argsort(y)
        y, x, value = y[order], x[order], value[order]
        for k, (north, east) in enumerate(towers):
            band = slice(*np.searchsorted(y, (north - AROUND_TOWER_KM / KM_PER_DEGREE, north + AROUND_TOWER_KM / KM_PER_DEGREE)))
            across = ((x[band] - east + 180) % 360 - 180) * np.cos(np.deg2rad(north))
            inside = np.hypot(y[band] - north, across) * KM_PER_DEGREE < AROUND_TOWER_KM
            near[:, k] += inside.sum(), value[band][inside].sum()
    return cells.reshape(2, lat.size, lon.size), near


def grid(folder, like, towers, out, workers):
    import xarray as xr
    if Path(out).exists():
        raise FileExistsError(out)
    with xr.open_dataset(like) as ds:
        lat, lon = np.asarray(ds.lat, float), np.asarray(ds.lon, float)
    if not (np.allclose(np.diff(lat), lat[1] - lat[0]) and np.isclose(abs(lon[1] - lon[0]) * lon.size, 360)):
        raise ValueError(f'{like}: need an even grid around the globe')
    towers = np.atleast_1d(np.genfromtxt(towers, delimiter=',', names=True))
    towers = np.stack([towers['lat'], towers['lon']], axis=1)
    by_month = {}
    for path in sorted(Path(folder).glob('????-??-??.nc')):
        by_month.setdefault(path.stem[:7], []).append(path)
    with ProcessPoolExecutor(workers) as pool:
        sums = list(pool.map(functools.partial(month_sums, lat=lat, lon=lon, towers=towers), by_month.values()))
    count, total = (np.stack([s[0][k] for s in sums]) for k in (0, 1))
    near_count, near_total = (np.stack([s[1][k] for s in sums]) for k in (0, 1))
    mean = lambda total, count: np.divide(total, count, out=np.full(total.shape, np.nan), where=count > 0).astype('f4')
    unit = dict(units='mW m-2 sr-1 nm-1', long_name='far-red fluorescence at 740 nm, mean of the day, mean of the soundings')
    number = dict(long_name='number of soundings')
    ds = xr.Dataset(dict(
        fluorescence=(('time', 'lat', 'lon'), mean(total, count), unit), soundings=(('time', 'lat', 'lon'), count.astype('i4'), number),
        tower_fluorescence=(('time', 'tower'), mean(near_total, near_count), unit), tower_soundings=(('time', 'tower'), near_count.astype('i4'), number),
        tower_lat=('tower', towers[:, 0]), tower_lon=('tower', towers[:, 1]), days=('time', [len(p) for p in by_month.values()])),
        coords=dict(time=np.array(list(by_month), 'datetime64[M]').astype('datetime64[ns]'), lat=lat, lon=lon),
        attrs=dict(source='TROPOSIF L2B, Guanter et al. 2021, doi:10.5194/essd-13-5423-2021', cloud_below=MOST_CLOUD, around_tower_km=AROUND_TOWER_KM))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out, encoding={k: dict(zlib=True, complevel=2) for k in ('fluorescence', 'soundings')})
    return ds


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    task = p.add_subparsers(dest='task', required=True)
    f, g = task.add_parser('fetch'), task.add_parser('grid')
    for q in (f, g):
        q.add_argument('--folder', type=Path, required=True, help='daily files, YYYY-MM-DD.nc')
    f.add_argument('--first', required=True, help='month YYYY-MM')
    f.add_argument('--last', required=True, help='month YYYY-MM')
    g.add_argument('--like', type=Path, required=True, help='file whose lat and lon are the grid')
    g.add_argument('--towers', type=Path, required=True, help='CSV with columns lat, lon [deg]')
    g.add_argument('--out', type=Path, required=True)
    g.add_argument('--workers', type=int, default=16)
    a = p.parse_args(argv)
    if a.task == 'grid':
        ds = grid(a.folder, a.like, a.towers, a.out, a.workers)
        print(f'{a.out}: {ds.sizes["time"]} months, {int(ds.days.sum())} days, {int(ds.soundings.sum())} soundings, {ds.sizes["tower"]} towers')
        return
    a.folder.mkdir(parents=True, exist_ok=True)
    for month in np.arange(np.datetime64(a.first, 'M'), np.datetime64(a.last, 'M') + 1):
        with ThreadPoolExecutor(4) as pool:                                       # four at a time: the portal serves everybody
            list(pool.map(lambda item: fetch(item[0], *item[1], a.folder), catalogue(month).items()))
        print(month, 'complete', flush=True)


if __name__ == '__main__':
    main()
