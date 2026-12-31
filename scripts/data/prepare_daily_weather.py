#!/usr/bin/env python
"""Daily weather -> the six-hourly weather of a run's columns, which the land driver reads with ``forcing.source: prepared_columns``.

Every day keeps its means.  Within the day

* temperature and longwave radiation (added), humidity and wind (as a ratio) follow the average daily cycle of the month at the place,
* sunlight follows the height of the sun,
* rain and snow fall as on that day of the same month whose amount was most similar (method of fragments); the driver parts
  them by temperature, as it does with CRU-JRA,
* pressure stays the same.

World totals of 2010 from the daily means of CRU-JRA made six-hourly in this way, against CRU-JRA itself (runs at 2 degrees):
photosynthesis +1.2 %, evaporation +1.4 % (wet leaves +3.4 %), runoff -2.4 %.  With values that do not change within the day
wet leaves evaporate 16 % more and plants 8 % less; with the cycle but even rain, wet leaves 14 % more.

Cycle and days come from years of CRU-JRA v4.10 (``--within``), on which the model's parameters were fitted.  The files hold the
run's land only.  The daily file is on the run's own grid, with the names and units of the ALMA convention: Tair [K], Qair [kg/kg], Psurf [Pa], Wind [m/s], SWdown and
LWdown [W/m2], Rainf and Snowf [kg/m2/s].  It begins on January 1; February 29 is left out.  A forecast ends within its last year:
``--days`` says after how many days, and the driver finds no weather beyond the day after.

    prepare_daily_weather.py --daily weather_2010.nc --year 2010 --run-config RUN.yaml --out FOLDER \\
        --crujra FORCING_ROOT --cache FOLDER --within 2008 2009 2011 2012
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import netCDF4
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'run'))
from run_lmip_biophys import args_from_config, build_land_model, grid_latlon_rad, land_fraction_of, make_grid

from legoesm.land.forcing import LandForcingColumns, keep_forcing_columns, prepared_columns_file
from legoesm.land.forcing.solar import cos_solar_zenith
from legoesm.land.lmip_config import load_config
from legoesm.land.observation_operators import DAYS_IN_MONTH

MONTH = np.repeat(np.arange(12), DAYS_IN_MONTH)
ADDED, RATIO = ('tbot', 'flds'), ('qbot', 'wind')
DAILY = {'tbot': ('Tair',), 'qbot': ('Qair',), 'psrf': ('Psurf',), 'wind': ('Wind',), 'fsds': ('SWdown',), 'flds': ('LWdown',),
         'prectmms': ('Rainf', 'Snowf')}
# Lowest and highest value, lowest and highest mean over the days and columns of a file: other units or sums over the day fall outside.
PLAUSIBLE = {'tbot': (150., 345., 240., 310.), 'qbot': (0., .06, .002, .02), 'psrf': (3e4, 1.1e5, 8e4, 1.03e5), 'wind': (0., 80., .5, 15.),
             'fsds': (-1., 600., 80., 300.), 'flds': (30., 700., 200., 450.), 'prectmms': (-1e-7, .03, 5e-6, 1e-4)}


def by_day(x):
    """(day, 4, column) of six-hourly values."""
    return np.asarray(x, np.float64).reshape(365, 4, -1)


def daily_cycle(years):
    """``{name: (month, 4, column)}``: what a six-hour value is on average more than (ADDED), or relative to (RATIO), the mean of its day."""
    cycle = {}
    for name in ADDED + RATIO:
        parts = []
        for year in years:
            x = by_day(year[name])
            mean = np.stack([x[MONTH == m].mean(0) for m in range(12)])
            day = mean.mean(1, keepdims=True)
            parts.append(mean - day if name in ADDED else mean / np.where(day > 0, day, 1.))
        cycle[name] = np.mean(parts, axis=0)
    return cycle


def rain_of_the_day(amount, years):
    """(day, 4, column) of rain with the daily means ``amount``: each day takes the shares of the most similar day of its month in ``years``."""
    rain = np.empty((365, 4, amount.shape[1]))
    for m in range(12):
        days = np.flatnonzero(MONTH == m)
        seen = np.concatenate([by_day(year['prectmms'])[days] for year in years])
        size = seen.mean(1)
        share = np.where(size[:, None] > 0, seen / np.where(size > 0, size, 1.)[:, None], 1.)
        for d in days:
            like = np.abs(size - amount[d]).argmin(0)
            rain[d] = amount[d] * np.take_along_axis(share, like[None, None], 0)[0]
    return rain


def sun_of_the_day(mean, lat, lon):
    """(day, 4, column) of sunlight with the daily means ``mean``, by the sun's height at the hours of the six (as the driver does within six hours)."""
    sun, hours = np.empty((365, 4, len(lat))), np.arange(24.)
    for d in range(365):
        height = np.asarray(cos_solar_zenith(lat[None], lon[None], (d + hours / 24)[:, None], hours[:, None]))
        day = height.mean(0)
        sun[d] = np.where(day > 1e-6, mean[d] * height.reshape(4, 6, -1).mean(1) / np.where(day > 1e-6, day, 1.), mean[d])
    return sun


def six_hourly(daily, years, lat, lon):
    """The fields of :class:`LandForcingColumns` from daily means ``{name: (365, column)}`` and six-hourly ``years``; ``lat``, ``lon`` in radians."""
    even = lambda x: np.repeat(np.asarray(x, np.float64)[:, None], 4, axis=1)
    cycle = daily_cycle(years)
    new = {'psrf': even(daily['psrf']), 'fsds': sun_of_the_day(daily['fsds'], lat, lon), 'prectmms': rain_of_the_day(daily['prectmms'], years)}
    new |= {k: even(daily[k]) + cycle[k][MONTH] for k in ADDED} | {k: even(daily[k]) * cycle[k][MONTH] for k in RATIO}
    return {k: v.reshape(1460, -1).astype(np.float32) for k, v in new.items()}


def read_daily(path, year, lat_deg, lon_deg, days=365):
    """``{name: (365, column)}`` of a year whose first ``days`` the file holds; the day after repeats the last one, then NaN.
    Raises on another grid, on other days, on gaps and on values that these units cannot have."""
    calendar = [(year, m + 1, d + 1) for m, n in enumerate(DAYS_IN_MONTH) for d in range(n)]
    with netCDF4.Dataset(path) as ds:
        time = ds['time']
        dates = [(t.year, t.month, t.day) for t in netCDF4.num2date(time[:], time.units, getattr(time, 'calendar', 'standard'))]
        keep = [t[1:] != (2, 29) for t in dates]
        if [t for t, k in zip(dates, keep) if k] != calendar[:days]:
            raise ValueError(f"{path}: not the first {days} days of {year}, but {len(dates)} from {dates[0]} to {dates[-1]}")
        lat, lon = (np.asarray(ds[k][:], np.float64) for k in ('lat', 'lon'))
        rows, cols = (np.abs((a[:, None] - b + 180) % 360 - 180) for a, b in ((lat, lat_deg), (lon, lon_deg)))
        i, j = rows.argmin(0), cols.argmin(0)
        if max(rows.min(0).max(), cols.min(0).max()) > 1e-3:
            raise ValueError(f"{path}: not on the grid of the run")
        out = {}
        for name, parts in DAILY.items():
            x = sum(np.ma.filled(ds[p][:].astype(np.float64), np.nan) for p in parts)[keep][:, i, j]
            low, high, low_mean, high_mean = PLAUSIBLE[name]
            if not (low <= x.min() and x.max() <= high and low_mean <= x.mean() <= high_mean):
                raise ValueError(f"{path}: {'+'.join(parts)} from {x.min():.4g} to {x.max():.4g}, mean {x.mean():.4g}: gaps or other units")
            out[name] = np.concatenate([np.maximum(x, 0.), x[-1:], np.full((364, x.shape[1]), np.nan)])[:365]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument('--daily', type=Path, required=True)
    p.add_argument('--year', type=int, required=True)
    p.add_argument('--run-config', type=Path, required=True)
    p.add_argument('--crujra', type=Path, required=True)
    p.add_argument('--cache', type=Path, required=True, help='folder for the six-hourly weather of these years on the run\'s columns')
    p.add_argument('--within', type=int, nargs='+', required=True)
    p.add_argument('--days', type=int, default=365)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    args = args_from_config(load_config(a.run_config), argparse.Namespace(output_dir='', restart_from=''))
    grid = make_grid(args.grid_type, args.resolution, args.lon_start)
    places = grid_latlon_rad(grid)
    land = np.flatnonzero(land_fraction_of(args, grid, build_land_model(args, grid)[2]) > args.land_frac_min)
    lat, lon = (np.asarray(x, np.float64)[land] for x in places)
    daily = read_daily(a.daily, a.year, np.rad2deg(lat), np.rad2deg(lon), a.days)
    years = []
    for year in a.within:
        with np.load(keep_forcing_columns(*places, year=year, data_dir=a.crujra, cache_dir=a.cache)) as z:
            clocks = {k: z[k] for k in ('time_s', 'time_s_solar', 'interval_start_means')}
            years.append({k: z[k][:, land] for k in (*ADDED, *RATIO, 'prectmms')})
    new = six_hourly(daily, years, lat, lon)
    a.out.mkdir(parents=True, exist_ok=True)
    out = prepared_columns_file(a.out, a.year)
    part = out.with_suffix('.part.npz')
    np.savez(part, column=land, lat_deg=np.rad2deg(lat), lon_deg=np.rad2deg(lon), **LandForcingColumns(**new, **clocks, year=a.year)._asdict())
    part.replace(out)
    print(f'{out}: {land.size} columns, ' + ', '.join(f'{k} {np.nanmean(v):.5g}' for k, v in new.items()))


if __name__ == '__main__':
    main()
