"""Photosynthesis per fluorescence of every plant type, learned at flux towers."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from legoesm.land import observation_operators as op

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('fit_fluorescence_slopes', ROOT / 'scripts/run/fit_fluorescence_slopes.py')
F = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F)
NF, NVG, CRO, EBF = (op.DRIVER_PLANT_COVER.index(k) for k in ('NF', 'NVG', 'CRO', 'EBF'))


def test_a_type_with_many_towers_has_its_own_slope_and_one_with_few_leans_on_all():
    kind = np.r_[np.full(16, NF), np.full(4, CRO), 7]                                        # the last cell has no tower
    cell = np.repeat(np.arange(20), 12)
    seen = np.random.default_rng(0).uniform(.05, .4, 240)
    records = dict(fluorescence=seen, photosynthesis=seen * np.where(cell < 16, 40., 20.), cell=cell)
    got, all_of_them = F.slopes(records, kind), records['photosynthesis'].sum() / seen.sum()
    np.testing.assert_allclose(got[[NF, CRO]], [all_of_them ** .2 * 40. ** .8, all_of_them ** .5 * 20. ** .5], rtol=1e-12)
    np.testing.assert_allclose(np.delete(got, [NF, CRO]), all_of_them, rtol=1e-12)


def test_noise_on_either_side_leaves_the_slope():
    """A regression of fluorescence on photosynthesis would find half of the response here."""
    r = np.random.default_rng(1)
    cell, true = np.repeat(np.arange(400), 25), r.exponential(4., 10000)
    records = dict(photosynthesis=true + r.normal(0, 4., 10000), fluorescence=true / 30. + r.normal(0, .03, 10000), cell=cell)
    assert abs(F.slopes(records, np.full(400, CRO))[CRO] / 30. - 1) < .02
    assert np.polyfit(records['photosynthesis'], records['fluorescence'], 1)[0] * 30. < .55


def test_score_tells_the_level():
    kind, cell = np.array([NF, CRO]), np.repeat([0, 1], 3)
    records = dict(fluorescence=np.array([.1, .2, .3, .1, .2, .3]), photosynthesis=np.array([3., 6., 9., 4., 8., 12.]), cell=cell)
    slopes = np.full(10, 30.); slopes[CRO] = 20.
    got = F.score(slopes, records, kind)
    assert got['level_by_plants'] == pytest.approx(dict(NF=1., CRO=2.)) and got['level'] == pytest.approx(42. / 30.)
    assert got['n'] == 6 and got['towers'] == 2 and got['rmse'] == pytest.approx(np.sqrt((4 + 16 + 36) / 6))


def test_tower_months_without_quality_or_beyond_any_flux_are_missing():
    fields = dict(gpp_fluxnet=np.array([5., -31., 39.7, 5., 5., np.nan]), gpp_fluxnet_weight=np.array([1., 1., 1., 0., np.nan, 1.]))
    np.testing.assert_array_equal(op.tower_flux(fields.get, 'gpp_fluxnet'), [5.] + [np.nan] * 5)
    vapour = dict(et_fluxnet=np.array([2.1, 21.]), et_fluxnet_weight=np.ones(2))
    np.testing.assert_allclose(op.tower_flux(vapour.get, 'et_fluxnet'), [2.5, np.nan])       # as if the energy balance closed


def test_held_towers_touch_no_training_record_and_the_file_holds_what_the_fit_needs(tmp_path, monkeypatch):
    """A small world: 1-degree cells of a satellite file, 2-degree model columns, one tower in every third cell."""
    import xarray as xr
    import yaml
    lat, lon = np.arange(-19.5, 20.), np.arange(-180., 180., 2.)[:20] + .5
    r, shape = np.random.default_rng(0), (48, len(lat), len(lon))
    cover = {n: r.uniform(0, 5, shape[1:]) for n in op.DRIVER_PLANT_COVER}
    cover['NF'][:, ::2] += 80.; cover['CRO'][:, 1::2] += 80.; cover['CRO'][0, 0] = np.nan          # sea
    gpp = np.where((np.arange(shape[1] * shape[2]) % 3 == 0).reshape(shape[1:]), r.uniform(0, 15, shape), np.nan)
    gpp[5, 3, 0] = 39.7
    fields = dict(gpp_fluxnet=gpp, gpp_fluxnet_weight=np.ones(shape), et_fluxnet=gpp / 5, et_fluxnet_weight=np.ones(shape), LCSPP=.03 * np.nan_to_num(gpp, nan=3.))
    time = np.arange('2018-01', '2022-01', dtype='datetime64[M]').astype('datetime64[ns]')
    xr.Dataset({k: (('time', 'lat', 'lon'), v) for k, v in fields.items()} | {k: (('lat', 'lon'), v) for k, v in cover.items()},
               coords=dict(time=time, lat=lat, lon=lon)).to_netcdf(tmp_path / 'driver.nc')
    columns = np.arange(-19., 20., 2.), np.arange(-179., -141., 4.) + .5
    records, cells = F.tower_records(tmp_path / 'driver.nc', 2019, 2021)
    assert set(np.unique(records['year'])) == {2019, 2020, 2021} and np.abs(records['photosynthesis']).max() <= 15.
    np.testing.assert_allclose(records['fluorescence'], .03 * records['photosynthesis'])
    masks, held = F.split(records, cells, 2021, columns)
    weights = op.spatial_weights(lat, lon, *columns)
    column = np.full(held.size, -1); column[np.asarray(weights.src_indices)] = np.arange(len(weights.src_indices))[:, None]
    assert held.sum() == np.ceil(.2 * (cells['tower'] & (cells['kind'] == NF)).sum()) + np.ceil(.2 * (cells['tower'] & (cells['kind'] == CRO)).sum())
    for name in ('train', 'held_years'):
        assert masks[name].any() and not np.isin(column[records['cell'][masks[name]]], column[held]).any(), name
    assert np.all(records['year'][masks['train'] | masks['held_towers']] < 2021) and np.all(records['year'][masks['held_years']] == 2021)
    monkeypatch.setattr(F, 'MODEL_COLUMNS', columns)
    (tmp_path / 'c.yaml').write_text(yaml.safe_dump(dict(driver_file=str(tmp_path / 'driver.nc'), first_year=2019, last_year=2021, held_out_from=2021,
                                                         fluorescence_slopes=str(tmp_path / 'new/slopes.npz'))))
    F.main(['--config', str(tmp_path / 'c.yaml')])
    with np.load(tmp_path / 'new/slopes.npz') as got:
        np.testing.assert_array_equal(got['held_cells'], held)
        np.testing.assert_allclose(got['slopes'], 1 / .03)
        assert set(json.loads(str(got['scores']))) == {'slopes', 'train', 'held_towers', 'held_years'}
    with pytest.raises(FileExistsError):
        F.main(['--config', str(tmp_path / 'c.yaml')])
