"""Fluorescence from photosynthesis: the relation itself, and how it is learned at flux towers."""
import importlib.util
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land import observation_operators as op

ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location('fit_fluorescence_relation', ROOT / 'scripts/run/fit_fluorescence_relation.py')
F = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(F)
NF, NVG, CRO = (op.DRIVER_PLANT_COVER.index(k) for k in ('NF', 'NVG', 'CRO'))


def relation(seed=0, plants=0.):
    r = np.random.default_rng(seed)
    return op.FluorescenceRelation(tuple(jnp.asarray(r.normal(size=s)) for s in ((6, 4), (5, 6), (1, 5))), tuple(jnp.asarray(r.normal(size=n)) for n in (6, 5, 1)),
                                   plants * jnp.ones(10), jnp.array([5., 15., 10., 8.]), jnp.array([4., 7., 10., 6.]), jnp.array(.2), jnp.array(.1),
                                   jnp.array([2., -20., 0.]), jnp.array([30., 35., 40.]))


def test_it_never_falls_with_photosynthesis():
    r = np.random.default_rng(1)
    gpp, weather, cover = r.uniform(-1, 40, 400), r.uniform(-60, 60, (400, 3)), r.uniform(0, 100, (400, 10))
    for seed in range(5):
        slope = jax.vmap(jax.grad(lambda g, w, c: op.fluorescence(relation(seed, .3), g, w, c)))(gpp, weather, cover)
        assert float(slope.min()) >= 0. and float(slope.max()) > 1e-6


def test_plants_count_by_their_share_of_the_vegetated_part():
    r, weather = relation()._replace(plants=jnp.zeros(10).at[NF].set(np.log(.5)).at[CRO].set(np.log(2.)).at[NVG].set(7.)), jnp.array([20., 12., 6.])
    cover = np.zeros((4, 10))
    cover[0, NF], cover[1, CRO], cover[2, [NF, CRO, NVG]], cover[3, NVG] = 80., 80., (30., 10., 60.), 100.
    got = op.fluorescence(r, jnp.full(4, 6.), jnp.tile(weather, (4, 1)), cover)
    plain = lambda gpp: op.fluorescence(relation(), jnp.array([gpp]), weather[None], np.ones((1, 10)))[0]
    np.testing.assert_allclose(got, [plain(3.), plain(12.), plain(6. * (.75 * .5 + .25 * 2.)), plain(6.)], rtol=1e-12)
    months = op.fluorescence(r, jnp.full((12, 4), 6.), jnp.tile(weather, (12, 4, 1)), cover)          # months first, as in the fit
    np.testing.assert_allclose(months, np.tile(got, (12, 1)), rtol=1e-12)


def test_the_file_gives_back_the_relation_and_what_came_with_it(tmp_path):
    op.save_relation(tmp_path / 'r.npz', relation(3, .2), held_cells=np.array([True, False]), scores='{}')
    got, rest = op.load_relation(tmp_path / 'r.npz')
    jax.tree.map(np.testing.assert_array_equal, got, relation(3, .2))
    assert set(rest) == {'held_cells', 'scores'} and rest['held_cells'].tolist() == [True, False]


def test_weather_no_tower_has_seen_is_refused():
    weather = np.array([[2., -20., 0.], [30., 35., 40.], [31., 0., 5.], [10., -21., 5.], [10., 0., np.nan]])
    assert op.weather_in_range(relation(), weather).tolist() == [True, True, False, False, False]


def test_tower_months_without_quality_or_beyond_any_flux_are_missing():
    fields = dict(gpp_fluxnet=np.array([5., -31., 39.7, 5., 5., np.nan]), gpp_fluxnet_weight=np.array([1., 1., 1., 0., np.nan, 1.]))
    np.testing.assert_array_equal(op.tower_flux(fields.get, 'gpp_fluxnet'), [5.] + [np.nan] * 5)
    vapour = dict(et_fluxnet=np.array([2.1, 21.]), et_fluxnet_weight=np.ones(2))
    np.testing.assert_allclose(op.tower_flux(vapour.get, 'et_fluxnet'), [2.5, np.nan])       # as if the energy balance closed


def synthetic(cells, seed=0, months=60):
    """Two plant types; the first gives half the fluorescence for the same photosynthesis."""
    r = np.random.default_rng(seed)
    kind, n = np.repeat(np.arange(cells) % 2, months), cells * months
    cover = np.zeros((n, 10)); cover[np.arange(n), np.where(kind == 0, NF, CRO)] = 100.
    weather = np.column_stack((r.uniform(5, 30, n), r.uniform(-5, 30, n), r.uniform(2, 25, n)))
    gpp = r.uniform(0, 15, n)
    signal = 1 - np.exp(-np.where(kind == 0, .5, 1.) * gpp * (.5 + weather[:, 0] / 30) / 12)
    return dict(photosynthesis=gpp, weather=weather, cover=cover, fluorescence=.5 * signal + r.normal(0, .02, n), cell=np.repeat(np.arange(cells), months))


def test_a_known_relation_is_found_and_tells_the_level_at_new_towers(monkeypatch):
    monkeypatch.setattr(F, 'UPDATES', 1500)
    fit, curve = F.train(synthetic(30), synthetic(8, 1), 30)
    kind = np.where(np.arange(20) % 2 == 0, NF, CRO)
    got = F.score(fit, synthetic(20, 2), kind)
    assert got['r2'] > .95 and got['towers'] == 20 and abs(got['best_factor'] - 1) < .11
    assert all(abs(v - 1) < .16 for v in got['best_factor_by_plants'].values())
    factor = np.exp(np.asarray(fit.plants))
    assert factor[NF] / factor[CRO] < .7                                                   # pulled towards 1 by the prior, not all the way
    np.testing.assert_allclose(np.delete(factor, [NF, CRO]), 1., atol=1e-6)                # plants no tower stands in keep 1
    again, _ = F.train(synthetic(30), synthetic(8, 1), 30)
    jax.tree.map(np.testing.assert_array_equal, fit, again)
    assert curve.min() < .3 * curve[0]


def test_held_towers_touch_no_training_record_and_the_file_holds_what_the_fit_needs(tmp_path, monkeypatch):
    """A small world: 1-degree cells of a satellite file, 2-degree model columns, one tower in every third cell."""
    import xarray as xr
    import yaml
    lat, lon = np.arange(-19.5, 20.), np.arange(-180., 180., 2.)[:20] + .5
    r, shape = np.random.default_rng(0), (48, len(lat), len(lon))
    cover = {n: r.uniform(0, 5, shape[1:]) for n in op.DRIVER_PLANT_COVER}
    cover['NF'][:, ::2] += 80.; cover['CRO'][:, 1::2] += 80.; cover['CRO'][0, 0] = np.nan          # sea
    weather = dict(SOLR=r.uniform(5, 30, shape), T_min=r.uniform(0, 10, shape), T_max=r.uniform(10, 30, shape), VPD=r.uniform(2, 25, shape))
    gpp = np.where((np.arange(shape[1] * shape[2]) % 3 == 0).reshape(shape[1:]), r.uniform(0, 15, shape), np.nan)
    gpp[5, 3, 0] = 39.7
    fields = weather | dict(gpp_fluxnet=gpp, gpp_fluxnet_weight=np.ones(shape), et_fluxnet=gpp / 5, et_fluxnet_weight=np.ones(shape), LCSPP=.03 * np.nan_to_num(gpp, nan=3.))
    time = np.arange('2018-01', '2022-01', dtype='datetime64[M]').astype('datetime64[ns]')
    xr.Dataset({k: (('time', 'lat', 'lon'), v) for k, v in fields.items()} | {k: (('lat', 'lon'), v) for k, v in cover.items()},
               coords=dict(time=time, lat=lat, lon=lon)).to_netcdf(tmp_path / 'driver.nc')
    columns = np.arange(-19., 20., 2.), np.arange(-179., -141., 4.) + .5
    records, cells = F.tower_records(tmp_path / 'driver.nc', 2019, 2021)
    assert set(np.unique(records['year'])) == {2019, 2020, 2021} and np.abs(records['photosynthesis']).max() <= 15.
    np.testing.assert_allclose(records['fluorescence'], .03 * records['photosynthesis'])
    first = records['cell'][0]
    np.testing.assert_allclose(records['weather'][0, 1], (weather['T_min'] + weather['T_max'])[12].ravel()[first] / 2)
    masks, held = F.split(records, cells, 2021, columns)
    weights = op.spatial_weights(lat, lon, *columns)
    column = np.full(held.size, -1); column[np.asarray(weights.src_indices)] = np.arange(len(weights.src_indices))[:, None]
    assert held.sum() == np.ceil(.2 * (cells['tower'] & (cells['kind'] == NF)).sum()) + np.ceil(.2 * (cells['tower'] & (cells['kind'] == CRO)).sum())
    for name in ('train', 'check', 'held_years'):
        assert masks[name].any() and not np.isin(column[records['cell'][masks[name]]], column[held]).any(), name
    assert not (set(records['cell'][masks['train']]) & set(records['cell'][masks['check']]))
    assert np.all(records['year'][masks['train'] | masks['check'] | masks['held_towers']] < 2021) and np.all(records['year'][masks['held_years']] == 2021)
    monkeypatch.setattr(F, 'UPDATES', 50); monkeypatch.setattr(F, 'MODEL_COLUMNS', columns)
    (tmp_path / 'c.yaml').write_text(yaml.safe_dump(dict(driver_file=str(tmp_path / 'driver.nc'), first_year=2019, last_year=2021, held_out_from=2021,
                                                         fluorescence_relation=str(tmp_path / 'new/relation.npz'))))
    F.main(['--config', str(tmp_path / 'c.yaml')])
    got, rest = op.load_relation(tmp_path / 'new/relation.npz')
    np.testing.assert_array_equal(rest['held_cells'], held)
    np.testing.assert_array_equal(got.upper, records['weather'][masks['train']].max(0))
    assert set(json.loads(str(rest['scores']))) >= {'train', 'held_towers', 'held_years', 'plants'}
    with pytest.raises(FileExistsError):
        F.main(['--config', str(tmp_path / 'c.yaml')])
