"""The network between photosynthesis and fluorescence, learned at flux towers."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from legoesm.land import observation_operators as op

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('fit_fluorescence_network', ROOT / 'scripts/run/fit_fluorescence_network.py')
F = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F)
NF, NVG, CRO, EBF = (op.DRIVER_PLANT_COVER.index(k) for k in ('NF', 'NVG', 'CRO', 'EBF'))


def towers(seed, n=60, months=24):
    """Records of towers whose yield rises with sunlight, falls in dry air and is lower in needle forest; their stands differ from
    the land around by some 30 %, and single months of both sides err."""
    r = np.random.default_rng(seed)
    cell, cover = np.repeat(np.arange(n), months), np.zeros((10, n))
    cover[NF], cover[CRO] = np.where(np.arange(n) % 2, 90., 0.), np.where(np.arange(n) % 2, 0., 90.)
    weather = np.stack([r.uniform(3, 30, len(cell)), r.uniform(.2, .7, len(cell)), r.uniform(-5, 28, len(cell)), r.uniform(-1, 3, len(cell))], 1)
    light = .06 * np.exp(.5 * np.tanh((weather[:, 0] - 16) / 8) - .15 * (weather[:, 3] - 1) - .4 * (cover[NF, cell] > 0))
    grown = r.gamma(2., 2.5, len(cell))
    records = dict(photosynthesis=grown + r.normal(0, 1., len(cell)), weather=weather, cell=cell, year=np.full(len(cell), 2019),
                   fluorescence=grown * light * np.exp(r.normal(0, .3, n))[cell] + r.normal(0, .03, len(cell)))
    return records, cover, light


def test_the_yield_is_found_through_the_scatter_of_towers():
    records, cover, _ = towers(0)
    network = F.learn(records, cover)
    assert set(network) == {'centre', 'spread', *op.FLUORESCENCE_WEIGHTS} and network['inner'].shape == (F.STARTS, 4, F.HIDDEN)
    known = np.maximum(records['photosynthesis'], 0.)
    assert np.sum(known * op.fluorescence_yield(network, records['weather'], cover[:, records['cell']])) == pytest.approx(records['fluorescence'].sum(), rel=1e-9)
    other, cover, light = towers(1)                                                   # other places
    got = op.fluorescence_yield(network, other['weather'], cover[:, other['cell']])
    assert abs(got.mean() / light.mean() - 1) < .08                                    # errors of photosynthesis do not lower it
    assert np.corrcoef(np.log(got), np.log(light))[0, 1] > .95
    wrong = lambda told: np.std(np.log(told / light))
    assert wrong(got) < .4 * wrong(np.full(len(light), got.mean()))                    # one number for all leaves more than twice the error


def test_one_odd_tower_does_not_bend_the_response_to_weather():
    """A stand that glows three times as much as the others, seen for years under a strong sun, says nothing about a strong sun."""
    r, cell = np.random.default_rng(0), np.r_[np.repeat(np.arange(20), 24), np.full(240, 20)]
    weather = np.stack([np.where(cell < 20, r.uniform(3, 30, len(cell)), r.uniform(24, 30, len(cell))), r.uniform(.2, .7, len(cell)),
                        r.uniform(-5, 28, len(cell)), r.uniform(-1, 3, len(cell))], 1)
    records = dict(photosynthesis=np.full(len(cell), 5.), weather=weather, cell=cell, fluorescence=np.where(cell < 20, .3, .9))
    network = F.learn(records, np.zeros((10, 21)))
    dim, bright = op.fluorescence_yield(network, np.array([[8., .45, 12., 1.], [27., .45, 12., 1.]]), np.zeros((10, 2)))
    assert abs(np.log(bright / dim)) < .15


def test_score_tells_the_level_in_both_directions(monkeypatch):
    cells = dict(kind=np.array([NF, CRO]), cover=np.zeros((10, 2)))
    records = dict(fluorescence=np.array([.1, .2, .3, .1, .2, .3]), photosynthesis=np.array([2., 4., 6., 4., 8., 12.]), weather=np.zeros((6, 4)), cell=np.repeat([0, 1], 3))
    monkeypatch.setattr(op, 'fluorescence_yield', lambda network, weather, cover: np.full(6, .05))
    got = F.score(None, records, cells)
    assert got['level_by_plants'] == pytest.approx(dict(NF=1., CRO=.5)) and got['level'] == pytest.approx(1.2 / 1.8)
    assert got['n'] == 6 and got['towers'] == 2 and got['rmse_photosynthesis'] == pytest.approx(np.sqrt((4 + 16 + 36) / 6))
    assert got['r2_fluorescence'] == pytest.approx(1 - (.01 + .04 + .09) / 6 / np.var([.1, .2, .3]))


def test_tower_months_without_quality_or_beyond_any_flux_are_missing():
    fields = dict(gpp_fluxnet=np.array([5., -31., 39.7, 5., 5., np.nan]), gpp_fluxnet_weight=np.array([1., 1., 1., 0., np.nan, 1.]))
    np.testing.assert_array_equal(op.tower_flux(fields.get, 'gpp_fluxnet'), [5.] + [np.nan] * 5)
    vapour = dict(et_fluxnet=np.array([2.1, 21.]), et_fluxnet_weight=np.ones(2))
    np.testing.assert_allclose(op.tower_flux(vapour.get, 'et_fluxnet'), [2.5, np.nan])       # as if the energy balance closed


def test_held_towers_touch_no_training_record_and_the_file_holds_what_the_fit_needs(tmp_path, monkeypatch):
    """A small world: 1-degree cells of a satellite file, 2-degree model columns, one tower in every third cell, two in the first,
    one on irrigated land; TROPOMI flies from 2019 on."""
    import xarray as xr
    import yaml
    lat, lon = np.arange(-19.5, 20.), np.arange(-180., 180., 2.)[:20] + .5
    r, shape = np.random.default_rng(0), (48, len(lat), len(lon))
    cover = {n: r.uniform(0, 5, shape[1:]) for n in op.DRIVER_PLANT_COVER}
    cover['NF'][:, ::2] += 80.; cover['CRO'][:, 1::2] += 80.; cover['CRO'][0, 0] = np.nan          # sea
    has_tower = (np.arange(shape[1] * shape[2]) % 3 == 0).reshape(shape[1:])
    gpp = np.where(has_tower, r.uniform(0, 15, shape), np.nan)
    gpp[20, 3, 0] = 39.7
    fields = dict(gpp_fluxnet=gpp, gpp_fluxnet_weight=np.ones(shape), et_fluxnet=gpp / 5, et_fluxnet_weight=np.ones(shape),
                  SOLR=r.uniform(8, 25, shape), T_mean=r.uniform(5, 28, shape), VPD=r.uniform(1, 20, shape))
    time = np.arange('2018-01', '2022-01', dtype='datetime64[M]').astype('datetime64[ns]')
    xr.Dataset({k: (('time', 'lat', 'lon'), v) for k, v in fields.items()} | {k: (('lat', 'lon'), v) for k, v in cover.items()},
               coords=dict(time=time, lat=lat, lon=lon)).to_netcdf(tmp_path / 'driver.nc')
    i, j = np.nonzero(has_tower)
    i, j = np.r_[i[0], i], np.r_[j[0], j]                                                          # two towers share the first cell
    number = np.full((36, len(i)), 40); number[:, 0], number[:, 1], number[5, 7] = 10, 30, 19
    seen = .06 * np.nan_to_num(gpp[12:, i, j]); seen[:, 0] += .4; seen[:, 1] -= .4 / 3                 # they agree on average only
    xr.Dataset(dict(tower_fluorescence=(('time', 'tower'), seen), tower_soundings=(('time', 'tower'), number),
                    tower_lat=('tower', lat[i] + .3), tower_lon=('tower', lon[j] - .3)), coords=dict(time=time[12:])).to_netcdf(tmp_path / 'tropomi.nc')
    watered = np.zeros((1171, *shape[1:]), np.int8); watered[1170, 30, 12] = 1                       # in 2020, the last training year
    for name, prefix, v in (('states', '', np.ones_like(watered)), ('management', 'irrig_', watered)):
        xr.Dataset({prefix + c: (('time', 'lat', 'lon'), v) for c in ('c3ann', 'c4ann', 'c3per', 'c4per', 'c3nfx')}, coords=dict(lat=lat, lon=lon)).to_netcdf(tmp_path / f'{name}.nc')
    cfg = dict(driver_file=str(tmp_path / 'driver.nc'), fluorescence_file=str(tmp_path / 'tropomi.nc'), land_use_states=str(tmp_path / 'states.nc'),
               land_use_management=str(tmp_path / 'management.nc'), first_year=2018, last_year=2021, held_out_from=2021, fluorescence_network=str(tmp_path / 'new/network.npz'))
    columns = np.arange(-19., 20., 2.), np.arange(-179., -141., 4.) + .5
    records, cells = F.tower_records(cfg)
    assert set(np.unique(records['year'])) == {2019, 2020, 2021} and np.abs(records['photosynthesis']).max() <= 15.
    known = np.isfinite(gpp[12:]) & (gpp[12:] <= 30) & np.isfinite(cover['CRO']) & (watered[1170] == 0)
    assert has_tower[30, 12] and not cells['tower'][30 * 20 + 12]
    assert len(records['cell']) == known.sum() - (1 if known[5, i[7], j[7]] else 0)                 # 19 soundings are too few
    np.testing.assert_allclose(records['fluorescence'], .06 * records['photosynthesis'], atol=1e-12)
    first = records['cell'] == records['cell'][0]
    row, col = divmod(records['cell'][0], len(lon))
    want = op.fluorescence_weather(*(fields[k][12, row, col][None] for k in op.FLUORESCENCE_WEATHER), lat[[row]], '2019-01')
    np.testing.assert_allclose(records['weather'][first][0], want[0], rtol=1e-6)
    masks, held = F.split(records, cells, 2021, columns)
    weights = op.spatial_weights(lat, lon, *columns)
    column = np.full(held.size, -1); column[np.asarray(weights.src_indices)] = np.arange(len(weights.src_indices))[:, None]
    assert held.sum() == np.ceil(.2 * (cells['tower'] & (cells['kind'] == NF)).sum()) + np.ceil(.2 * (cells['tower'] & (cells['kind'] == CRO)).sum())
    for name in ('train', 'held_years'):
        assert masks[name].any() and not np.isin(column[records['cell'][masks[name]]], column[held]).any(), name
    assert np.all(records['year'][masks['train'] | masks['held_towers']] < 2021) and np.all(records['year'][masks['held_years']] == 2021)
    monkeypatch.setattr(F, 'MODEL_COLUMNS', columns)
    (tmp_path / 'c.yaml').write_text(yaml.safe_dump(cfg))
    F.main(['--config', str(tmp_path / 'c.yaml')])
    with np.load(tmp_path / 'new/network.npz') as got:
        np.testing.assert_array_equal(got['held_cells'], held)
        np.testing.assert_allclose(op.fluorescence_yield(got, records['weather'], cells['cover'][:, records['cell']]), .06, rtol=.01)
        assert set(json.loads(str(got['scores']))) == {'train', 'held_towers', 'held_years'}
    with pytest.raises(FileExistsError):
        F.main(['--config', str(tmp_path / 'c.yaml')])


def test_a_tower_at_the_edge_does_not_train_beside_a_held_one():
    """Two towers in every second column, one at either edge.  One of them is held out, so none may train, though rounding lists some of them in the empty column next door."""
    lat, lon = np.arange(720) * .25 - 89.875, np.arange(1440) * .25 + .125
    columns = np.arange(-89., 90., 2.), np.arange(0., 360., 2.) + 1e-14 * np.random.default_rng(0).choice([-1, 1], 180)
    pair = np.arange(90)
    cell = 360 * lon.size + np.r_[(16 * pair - 4) % lon.size, 16 * pair + 3]
    kind, tower = np.full(lat.size * lon.size, -1), np.zeros(lat.size * lon.size, bool)
    kind[cell], tower[cell] = np.r_[pair, pair], True
    masks, held = F.split(dict(year=np.full(180, 2019), cell=cell), dict(kind=kind, tower=tower, lat=lat, lon=lon), 2021, columns)
    assert held.sum() == masks['held_towers'].sum() == 90 and not masks['train'].any()
