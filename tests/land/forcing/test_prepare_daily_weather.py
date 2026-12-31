"""Daily weather made six-hourly for the land driver (scripts/data/prepare_daily_weather.py)."""
import sys
from pathlib import Path

import jax
import netCDF4
import numpy as np
import pytest
import yaml

from legoesm.land.forcing import cru_jra, disaggregate_forcing

jax.config.update('jax_enable_x64', True)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts/data'))
import prepare_daily_weather as P

LAT, LON = (np.deg2rad(a).ravel() for a in np.meshgrid(np.arange(-67.5, 90, 45), np.arange(0., 360, 45), indexing='ij'))      # latlon, resolution 4
N = LAT.size


def year(seed):
    """Six-hourly weather with a daily cycle of its own at every place, and rain in a third of the six hours."""
    r = np.random.default_rng(seed)
    x = {k: lo + (hi - lo) * r.random((1460, N)) for k, lo, hi in
         (('tbot', 270., 300.), ('flds', 200., 400.), ('qbot', .002, .012), ('wind', 1., 8.), ('psrf', 9e4, 1e5), ('fsds', 0., 400.))}
    x['tbot'] = np.repeat(x['tbot'][::4], 4, axis=0) + np.tile(np.array([-3., -1., 4., 0.]), 365)[:, None] * np.linspace(.5, 1.5, N) + r.random((1460, N))
    x['prectmms'] = np.where(r.random((1460, N)) < .33, 1e-4 * r.random((1460, N)), 0.)
    return x


def means(x):
    return {k: P.by_day(v).mean(1) for k, v in x.items()}


def test_every_day_keeps_its_means():
    days = means(year(1))
    new = P.six_hourly(days, [year(2), year(3)], LAT, LON)
    assert set(new) == set(P.DAILY)
    for k, v in new.items():
        np.testing.assert_allclose(P.by_day(v).mean(1), days[k], rtol=1e-6, atol=1e-12, err_msg=k)
        assert v.min() >= 0, k


def test_temperature_follows_the_cycle_of_the_place_and_rain_the_most_similar_day():
    seen, other = year(2), year(3)
    new = P.six_hourly(means(seen), [seen, other], LAT, LON)
    np.testing.assert_allclose(new['prectmms'], seen['prectmms'], rtol=1e-6, atol=1e-12)                            # its own days are the most similar ones
    t = P.by_day(new['tbot'])
    january = (t - t.mean(1, keepdims=True))[:31].mean(0)
    want = np.mean([(d - d.mean(1, keepdims=True))[:31].mean(0) for d in (P.by_day(x['tbot']) for x in (seen, other))], axis=0)
    np.testing.assert_allclose(january, want, atol=1e-3)
    assert np.all(january.argmax(0) == 2) and np.ptp(january[2]) > 1.                                               # warmest in the third six hours, each place by its own amount
    dry = {**means(seen), 'prectmms': np.zeros((365, N))}
    assert P.six_hourly(dry, [other], LAT, LON)['prectmms'].max() == 0


def test_a_year_of_daily_files_reaches_the_driver(tmp_path):
    clock = np.arange(1460) * 21600.                                                                                 # CRU-JRA's: the start of the six hours
    days, clocks = means(year(1)), dict(time_s=clock, time_s_solar=clock, interval_start_means=True)
    config = {'grid': {'type': 'latlon', 'resolution': 4}, 'physics': {'land_mode': 'multilayer', 'surface_scheme': 'simple_seb', 'bulk_scheme': 'constant'},
              'forcing': {'source': 'prepared_columns', 'data_dir': str(tmp_path / 'ready'), 'year_start': 2012, 'year_end': 2012}, 'surfdata': {'path': '/none'},
              'time': {'dt': 3600.0, 'n_steps': 4, 'start_doy': 0.0}, 'output': {'tapes': [{'name': 'step', 'freq': 'step', 'average': 'inst', 'vars': ['T_sfc']}]}}
    (tmp_path / 'run.yaml').write_text(yaml.safe_dump(config))
    for s in (2, 3):
        np.savez(tmp_path / f'seen{s}.npz', **year(s), **clocks)
    with netCDF4.Dataset(tmp_path / 'daily.nc', 'w') as ds:                                                          # north first, from 180 W, with a February 29
        for name, size in (('time', 366), ('lat', 4), ('lon', 8)):
            ds.createDimension(name, size)
        ds.createVariable('lat', 'f8', ('lat',))[:], ds.createVariable('lon', 'f8', ('lon',))[:] = np.arange(67.5, -90, -45), np.arange(-180., 180, 45)
        for name, parts in P.DAILY.items():
            x = np.insert(days[name], 59, 1e30, axis=0).reshape(366, 4, 8)
            for k, part in enumerate(parts):
                share = 1. if len(parts) == 1 else (.7, .3)[k]
                ds.createVariable(part, 'f8', ('time', 'lat', 'lon'))[:] = share * np.roll(x, 4, axis=2)[:, ::-1]
    argv = ['--daily', str(tmp_path / 'daily.nc'), '--year', '2012', '--run-config', str(tmp_path / 'run.yaml'), '--out', str(tmp_path / 'ready'),
            '--within', str(tmp_path / 'seen2.npz'), str(tmp_path / 'seen3.npz')]
    P.main(argv)
    want = P.six_hourly(days, [year(2), year(3)], LAT, LON)
    times, places = np.arange(24 * 200, 24 * 202) * 3600., np.array([5, 17, 17])
    got = cru_jra.stage_forcing(LAT, LON, times, year=2012, data_dir=tmp_path / 'ready', source='prepared_columns', columns=places)
    cols = cru_jra.LandForcingColumns(**{k: v[:, places] for k, v in want.items()}, **clocks)
    plain = disaggregate_forcing(cols, LAT[places], LON[places], times)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-6), got, plain)
    assert np.asarray(got.precip_total).max() > 0
    with pytest.raises(ValueError, match="lon_deg is not that of the run's columns"):
        cru_jra.stage_forcing(LAT, LON + .01, times, year=2012, data_dir=tmp_path / 'ready', source='prepared_columns')
    with pytest.raises(FileNotFoundError):
        cru_jra.stage_forcing(LAT, LON, times, year=2013, data_dir=tmp_path / 'ready', source='prepared_columns')
    config['grid']['lon_start'] = 22.5
    (tmp_path / 'run.yaml').write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='not on the grid of the run'):
        P.main(argv)
