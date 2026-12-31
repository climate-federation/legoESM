"""Daily weather made six-hourly for the land driver (scripts/data/prepare_daily_weather.py)."""
import sys
from pathlib import Path

import jax
import netCDF4
import numpy as np
import pytest
import yaml

from legoesm import constants
from legoesm.land.forcing import cru_jra, disaggregate_forcing

jax.config.update('jax_enable_x64', True)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'scripts/data'))
import prepare_daily_weather as P

from tests.land.forcing.test_cru_jra_v4 import _write_v4
from tests.land.integration.test_run_lmip_biophys import _write_surfdata

LAT, LON = (np.deg2rad(a).ravel() for a in np.meshgrid(np.arange(-67.5, 90, 45), np.arange(0., 360, 45), indexing='ij'))      # latlon, resolution 4
N = LAT.size
LAND = np.arange(8, N)                                                                                                             # the runs below leave out the southern row
CLOCKS = dict(time_s=np.arange(1460) * 21600., time_s_solar=np.arange(1460) * 21600., interval_start_means=True)                   # CRU-JRA's: the start of the six hours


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
    hourly = disaggregate_forcing(cru_jra.LandForcingColumns(**new, **CLOCKS), LAT, LON, np.arange(8760) * 3600.)           # and in the steps of the model
    for k, v in (('prectmms', hourly.precip_total), ('flds', hourly.lw_down), ('fsds', hourly.sw_down)):
        np.testing.assert_allclose(np.asarray(v).reshape(365, 24, N).mean(1), days[k], rtol=1e-6, atol=1e-12, err_msg=k)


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


def daily_file(path, days, dates='days since 2012-01-01', skip=0):
    """A daily file with north first, from 180 W, nothing in its southern row and nonsense on February 29 of a leap year."""
    with netCDF4.Dataset(path, 'w') as ds:
        for name, size in (('time', 366 - skip), ('lat', 4), ('lon', 8)):
            ds.createDimension(name, size)
        ds.createVariable('lat', 'f8', ('lat',))[:], ds.createVariable('lon', 'f8', ('lon',))[:] = np.arange(67.5, -90, -45), np.arange(-180., 180, 45)
        time = ds.createVariable('time', 'f8', ('time',))
        time.units, time[:] = dates, np.arange(366 - skip) + .5
        for name, parts in P.DAILY.items():
            x = np.insert(days[name], 59, 1e30, axis=0).reshape(366, 4, 8)[:366 - skip]
            x[:, 0] = np.nan
            for k, part in enumerate(parts):
                share = 1. if len(parts) == 1 else (.7, .3)[k]
                ds.createVariable(part, 'f8', ('time', 'lat', 'lon'))[:] = share * np.roll(x, 4, axis=2)[:, ::-1]


@pytest.fixture
def ready(tmp_path):
    """The command line for the year 2012, with two years of raw CRU-JRA to take the cycle from."""
    config = {'grid': {'type': 'latlon', 'resolution': 4}, 'physics': {'land_mode': 'multilayer', 'surface_scheme': 'simple_seb', 'bulk_scheme': 'constant'},
              'forcing': {'source': 'prepared_columns', 'data_dir': str(tmp_path / 'ready'), 'year_start': 2012, 'year_end': 2012},
              'surfdata': {'path': str(tmp_path / 'map.nc')}, 'land_lat_min': -60.,
              'time': {'dt': 3600.0, 'n_steps': 4, 'start_doy': 0.0}, 'output': {'tapes': [{'name': 'step', 'freq': 'step', 'average': 'inst', 'vars': ['T_sfc']}]}}
    (tmp_path / 'run.yaml').write_text(yaml.safe_dump(config))
    _write_surfdata(tmp_path / 'map.nc', nlat=4, nlon=8)
    for y, s in ((2009, 2), (2011, 3)):
        raw = {v: x.reshape(1460, 4, 8) for v, x in zip(('tmp', 'dlwrf', 'spfh', 'pres', 'ugrd'), (year(s)[k] for k in ('tbot', 'flds', 'qbot', 'psrf', 'wind')))}
        _write_v4(tmp_path / 'raw', y, lat=np.arange(-67.5, 90, 45), lon=np.arange(0., 360, 45),
                  value=raw | {'vgrd': np.zeros((1460, 4, 8)), 'pre': 21600 * year(s)['prectmms'].reshape(1460, 4, 8)})
    return ['--daily', str(tmp_path / 'daily.nc'), '--year', '2012', '--run-config', str(tmp_path / 'run.yaml'), '--out', str(tmp_path / 'ready'),
            '--crujra', str(tmp_path / 'raw'), '--cache', str(tmp_path / 'cache'), '--within', '2009', '2011']


def test_a_year_of_daily_files_reaches_the_driver(tmp_path, ready):
    days = means(year(1))
    daily_file(tmp_path / 'daily.nc', days)
    P.main(ready)
    want = P.six_hourly(days, [year(2), year(3)], LAT, LON)
    times, places = np.arange(24 * 200, 24 * 202) * 3600., np.array([8, 17, 17])
    read = lambda y, lon=LON, columns=places: cru_jra.stage_forcing(LAT, lon, times, year=y, data_dir=tmp_path / 'ready', source='prepared_columns', columns=columns)
    cols = cru_jra.LandForcingColumns(**{k: v[:, places] for k, v in want.items()}, **CLOCKS)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-5), read(2012), disaggregate_forcing(cols, LAT[places], LON[places], times))
    assert np.asarray(read(2012).precip_total).max() > 0
    with pytest.raises(ValueError, match="lon_deg is not that of the run's columns"):
        read(2012, LON + .01)
    for some, message in ((np.array([5, 17, 31]), 'no weather for 1 of 3 columns'), (None, 'no weather for 8 of 32 columns')):
        with pytest.raises(ValueError, match=message):
            read(2012, columns=some)
    with pytest.raises(FileNotFoundError):
        read(2013)
    (tmp_path / 'ready/columns_2012.npz').rename(tmp_path / 'ready/columns_2013.npz')
    with pytest.raises(ValueError, match='holds the year 2012'):
        read(2013)


def test_a_forecast_has_no_weather_after_its_end(tmp_path, ready):
    daily_file(tmp_path / 'daily.nc', means(year(1)), skip=184)                                                      # to June 30
    with pytest.raises(ValueError, match='not the first 365 days of 2012'):
        P.main(ready)
    P.main([*ready, '--days', '181'])
    with np.load(tmp_path / 'ready/columns_2012.npz') as z:
        assert np.isfinite(z['tbot'][:4 * 182]).all() and np.isnan(z['tbot'][4 * 182:]).all()
    june = cru_jra.stage_forcing(LAT, LON, np.arange(24 * 170, 24 * 181) * 3600., year=2012, data_dir=tmp_path / 'ready', source='prepared_columns', columns=LAND)
    assert all(np.isfinite(np.asarray(a)).all() for a in jax.tree.leaves(june))


@pytest.mark.parametrize('spoil, message', [
    (dict(dates='days since 2013-01-01'), 'not the first 365 days of 2012'),
    (dict(tbot=lambda x: x - constants.T_freeze), 'Tair .* gaps or other units'),
    (dict(prectmms=lambda x: x * 86400.), r'Rainf\+Snowf .* gaps or other units'),
    (dict(prectmms=lambda x: x / 1000.), r'Rainf\+Snowf .* gaps or other units'),
    (dict(fsds=lambda x: x * 86400.), 'SWdown .* gaps or other units'),
    (dict(wind=lambda x: np.where(np.arange(N) == 9, np.nan, x)), 'Wind .* gaps or other units')])
def test_other_days_units_and_gaps_are_refused(tmp_path, ready, spoil, message):
    days = means(year(1))
    daily_file(tmp_path / 'daily.nc', days | {k: f(days[k]) for k, f in spoil.items() if callable(f)}, **{k: v for k, v in spoil.items() if not callable(v)})
    with pytest.raises(ValueError, match=message):
        P.main(ready)


def test_another_grid_is_refused(tmp_path, ready):
    daily_file(tmp_path / 'daily.nc', means(year(1)))
    config = yaml.safe_load((tmp_path / 'run.yaml').read_text())
    config['grid']['lon_start'] = 22.5
    (tmp_path / 'run.yaml').write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match='not on the grid of the run'):
        P.main(ready)
