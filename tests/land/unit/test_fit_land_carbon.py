"""Leaf-area fit: network, series, hand-on of states, left-out places, resume and scoring.

The land model is replaced by a one-line leaf balance here; the real hourly step is in
tests/land/integration/test_fit_land_carbon_step.py.
"""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import equinox as eqx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.carbon import init_carbon_state

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/run'))
SPEC = importlib.util.spec_from_file_location('fit_land_carbon', ROOT / 'scripts/run/fit_land_carbon.py')
T = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(T)
N, YEARS = 40, range(2001, 2008)                     # 2001-2005 train, 2006-2007 held out


def leaf_balance(values, batch, start):
    """Leaf carbon after one year; every parameter and every initial pool matters (sorted: jit reorders dicts)."""
    state, pool = start
    pool = pool * jnp.exp(sum(v * 10. ** -i for i, (_, v) in enumerate(sorted(values['initial'].items()))))
    share = sum((i + 1) * v / getattr(T.CarbonConfig(), k) for i, (k, v) in enumerate(sorted(values['parameters'].items()))) / 66
    pool = .5 * pool + batch.forcing.mean(0) * share
    leaf = pool / values['parameters']['LCMA'] * (1 + .1 * jnp.arange(12))[:, None]
    zero = jnp.zeros_like(pool)
    failed = zero if batch.model is None else batch.model
    return dict(LAI=leaf, GPP=3. * leaf, LE=40. * leaf ** 2, biomass=pool[None]), dict(failed=failed, unsolved=zero, undone=zero), (state + 1, pool)


def unused_observations(cfg, ex, years, places):
    """Another field for every check; fluorescence only from 2003 on, towers at four places."""
    y, m, x = np.meshgrid(np.asarray(years), np.arange(12), places, indexing='ij')
    checks = {name: 1. + .1 * k + np.sin(x * (k + 1.) + m + y) for k, name in enumerate(T.CHECKS)}
    checks['LCSPP'][y < 2003] = np.nan
    for name in ('et_fluxnet', 'gpp_fluxnet'):
        checks[name][x % 10 != 7] = np.nan
    return checks


class World:
    """Stands in for Experiment: 40 places of two plant types, one of them never vegetated."""
    def __init__(self, cfg):
        self.n, self.n_pft = N, 2
        self.lat, self.lon = jnp.linspace(-1., 1., N), jnp.linspace(0., 6., N)
        self.pft, self.land = np.arange(N) % 2, np.ones(N, bool)
        self.vegetated = np.arange(N) != 3
        self.area = 1. + np.arange(N) % 3
        self.woody = np.ones(N)
        self.failing = {}
    def forcing(self, year, places):
        return (100. + 10. * (year - 2000) + np.arange(N)[places] / 10)[None] * np.ones((4, 1))     # unique per place-year
    def january(self, year, places):
        return (np.zeros(len(places)), 50. + np.arange(N, dtype=float)[places]), None
    def batch(self, forcings, places, frozen_fraction):
        forcing = np.concatenate(forcings, axis=1)
        failed = jnp.asarray([self.failing.get((float(f), 0), 0.) for f in forcing[0]])
        return T.Batch(jnp.asarray(forcing), None, None, failed, None, 3600., None, None, 1, 0)


@pytest.fixture
def cfg(monkeypatch):
    world = World(None)
    monkeypatch.setattr(T, 'Experiment', lambda cfg: world)
    monkeypatch.setattr(T, 'forward_year', leaf_balance)
    # New compiled functions: jit would otherwise reuse the trace of another test's land model.
    monkeypatch.setattr(T, 'misfit_gradient', eqx.filter_jit(eqx.filter_value_and_grad(T.misfit, has_aux=True)))
    monkeypatch.setattr(T, 'run_year', eqx.filter_jit(leaf_balance))
    monkeypatch.setattr(T, 'identity', lambda cfg: np.arange(32, dtype=np.uint8))
    truth = {y: np.full((12, N), 1.5 + .1 * (y - 2000)) for y in YEARS}
    truth[2002][3, 5] = np.nan
    monkeypatch.setattr(T, 'load_leaf_area', lambda cfg, ex, years: {y: truth[y] for y in years})
    biomass = np.where(np.arange(N) == 8, np.nan, np.linspace(75., 105., N))
    monkeypatch.setattr(T, 'load_biomass', lambda cfg, ex: biomass)
    monkeypatch.setattr(T, 'start_from_biomass', lambda start, observed, woody: (start[0], start[1] + .1 * np.nan_to_num(observed) * woody))
    monkeypatch.setattr(T, 'load_checks', unused_observations)
    return dict(first_year=2001, held_out_from=2006, last_year=2007, held_out_places=.1, seed=3, series=2, updates=6,
                learning_rate=.01, adam_b1=.5, clip_norm=1., prior_weight=.01, remat_chunk_steps=1, kept_blocks=0, world=world)


def rows(out):
    return [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]


def test_network_starts_at_the_defaults_and_stays_inside_bounds():
    x = T.static_predictors(jnp.linspace(-1.5, 1.5, 9), jnp.linspace(0., 6., 9), jnp.arange(9) % 2, 2)
    net = T.init_network(x.shape[1], key=jax.random.PRNGKey(4))
    values = T.place_values(net, net, x)
    for name, v in values['parameters'].items():
        np.testing.assert_allclose(v, getattr(T.CarbonConfig(), name), rtol=1e-14)
    assert all(np.all(np.asarray(v) == 0) for v in values['initial'].values()) and float(T.prior(values)) < 1e-25
    moved = T.place_values(jax.tree.map(lambda a: 1.5 * a, net), net, x)
    for name, v in moved['parameters'].items():
        lo, hi = T.__param_spec__['CarbonConfig']['params'][name]['bounds']
        assert np.all((v >= lo) & (v <= hi)) and np.ptp(v) > 0
    # Every layer receives a gradient although all outputs are still at the defaults.
    grad = eqx.filter_grad(lambda n: sum(jnp.sum(v) for v in jax.tree.leaves(T.place_values(n, net, x))))(net)
    T.assert_no_inert({jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_leaves_with_path(grad)})


def test_series_move_on_by_one_year_and_never_collide():
    visits = [T.series_years(u, 5, 19) for u in range(40)]
    assert all(len(set(v)) == 5 for v in visits)
    assert all((b - a) % 19 == 1 for old, new in zip(visits, visits[1:]) for a, b in zip(old, new))
    assert np.bincount(np.ravel(visits), minlength=19).min() >= 10
    assert all(len(set(T.series_years(u, s, n))) == s for n in range(1, 20) for s in range(1, n + 1) for u in range(n))


def test_hand_on_gives_the_end_to_the_next_year_but_not_from_a_left_out_place():
    starts = [dict(a=np.full(2, float(y)), b=np.full((2, 3), float(y))) for y in range(4)]
    end = dict(a=jnp.array([10., 11., 30., 31.]), b=jnp.arange(12.).reshape(4, 3) + 100)
    T.hand_on(starts, [0, 3], end, np.array([[False, True], [False, False]]))
    np.testing.assert_array_equal(starts[1]['a'], [10., 1.])
    np.testing.assert_array_equal(starts[1]['b'], [[100., 101., 102.], [1., 1., 1.]])
    for y in (0, 2, 3):                                           # first year, untouched year; year 3 has no successor
        np.testing.assert_array_equal(starts[y]['a'], [y, y])


def test_update_direction_is_the_gradient_of_misfit_plus_prior(cfg, tmp_path, monkeypatch):
    """Chain rule through network, repetition over series and first-year pools, against one direct gradient."""
    world, seen = cfg['world'], {}
    class Spy:
        def __init__(self, tx): self.tx = tx
        def init(self, p): return self.tx.init(p)
        def update(self, g, s, p):
            seen.setdefault('g', g); seen.setdefault('p', p); return self.tx.update(g, s, p)
    chain = T.optax.chain
    monkeypatch.setattr(T.optax, 'chain', lambda *a: Spy(chain(*a)))
    init = T.init_network
    calls = []                                                    # start away from the defaults, so the prior pulls too
    def moved(n_input, *, key):
        calls.append(key); return init(n_input, key=key)
    monkeypatch.setattr(T, 'init_network', moved)
    values_of = T.place_values
    away = lambda net: jax.tree.map(lambda a: 1.2 * a, net)
    monkeypatch.setattr(T, 'place_values', lambda net, reference, x: values_of(away(net), reference, x))
    T.train({**cfg, 'updates': 1}, tmp_path)
    places = T.training_places(cfg, world); n = len(places)
    x = T.static_predictors(world.lat[places], world.lon[places], jnp.asarray(world.pft[places]), 2)
    ref = init(x.shape[1], key=jax.random.PRNGKey(3)); assert len(calls) == 1
    assert float(T.prior(T.place_values(ref, ref, x))) > 1e-4
    observed = dict(LAI=np.stack([T.load_leaf_area(None, None, [y])[y][:, places] for y in range(2001, 2006)]),
                    biomass=np.stack([T.load_biomass(None, None)[None, places]] * 5))
    area = world.area[places]; w = {k: np.isfinite(o) * area for k, o in observed.items()}
    mean = {k: np.nansum(o * w[k]) / w[k].sum() for k, o in observed.items()}
    var = {k: np.nansum((o - mean[k]) ** 2 * w[k]) / w[k].sum() for k, o in observed.items()}
    def direct(net):
        values, total = T.place_values(net, ref, x), .01 * T.prior(T.place_values(net, ref, x))
        for y in T.series_years(0, 2, 5):
            v = values if y == 0 else {**values, 'initial': {k: jnp.zeros(n) for k in values['initial']}}
            start = T.start_from_biomass(world.january(2001 + y, places)[0], T.load_biomass(None, None)[places], world.woody[places])
            model = leaf_balance(v, world.batch([world.forcing(2001 + y, places)], places, None), start)[0]
            for k, o in observed.items():
                err = jnp.where(jnp.isfinite(o[y]), model[k] - jnp.nan_to_num(o[y]), 0.) ** 2
                total += jnp.sum(err * area) / w[k][y].sum() / var[k] / 2
        return total
    want = eqx.filter_grad(direct)(ref)
    for a, b in zip(jax.tree.leaves(seen['g']), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-13)


def test_interrupted_fit_ends_bit_identical_and_lowers_the_misfit(cfg, tmp_path, monkeypatch):
    whole, split = tmp_path / 'whole', tmp_path / 'split'
    T.train(cfg, whole)
    save, count = T.save_checkpoint, []
    def dies(payload, path):                                      # killed after the log line, before its checkpoint
        count.append(1)
        if len(count) in (1, 4, 8): raise KeyboardInterrupt       # updates 1, 3 and 6: the first and the last included
        save(payload, path)
    monkeypatch.setattr(T, 'save_checkpoint', dies)
    for _ in range(3):
        with pytest.raises(KeyboardInterrupt):
            T.train({**cfg, 'updates': 6}, split)
    monkeypatch.setattr(T, 'save_checkpoint', save)
    T.train(cfg, split)
    assert (whole / 'latest.eqx').read_bytes() == (split / 'latest.eqx').read_bytes()
    a, b = (np.load(k / 'parameters.npz') for k in (whole, split))
    assert int(b['update']) == 6 and all(np.array_equal(a[k], b[k]) for k in a.files)
    assert a['by_type_place'].tolist() == list(range(N))          # the bare place as well
    row, kind = np.searchsorted(a['by_type_place'], a['place']), cfg['world'].pft[a['place']]
    for k in T.PARAMETERS:                                        # a place's own type gives its own value, the other type another
        np.testing.assert_allclose(a[f'by_type_{k}'][row, kind], a[k], rtol=1e-14)
    assert np.abs(a['by_type_LCMA'][row, 1 - kind] - a['LCMA']).min() > 0
    drop = lambda r: {k: v for k, v in r.items() if k != 'seconds'}
    assert list(map(drop, rows(whole))) == list(map(drop, rows(split))) and len(rows(whole)) == 6
    T.train({**cfg, 'updates': 6}, whole)                         # finished: nothing left to do
    assert len(rows(whole)) == 6
    monkeypatch.setattr(T, 'identity', lambda cfg: np.zeros(32, np.uint8))
    with pytest.raises(ValueError, match='another configuration'):
        T.train(cfg, whole)
    long = tmp_path / 'long'
    T.train({**cfg, 'updates': 60, 'learning_rate': .03}, long)
    r = rows(long)
    assert r[-1]['misfit'] < .3 * r[0]['misfit']
    assert all(r[-1]['misfit_by_stream'][k] < .5 * r[0]['misfit_by_stream'][k] for k in ('LAI', 'biomass'))
    assert all(abs(sum(line['misfit_by_stream'].values()) / line['misfit'] - 1) < 1e-12 for line in r)


def test_nothing_starts_after_the_stop_time(cfg, tmp_path):
    T.train(cfg, tmp_path, stop_at=0.)
    assert not (tmp_path / 'latest.eqx').exists()


@pytest.mark.parametrize('kind', ['failed', 'nan'])
def test_a_failing_place_year_is_left_out_named_and_changes_nothing_else(cfg, tmp_path, monkeypatch, kind):
    monkeypatch.setattr(T, 'FAILED_SHARE', .05)
    world = cfg['world']; places = T.training_places(cfg, world)
    victim = (float(world.forcing(2003, places)[0, 7]), 0)
    if kind == 'nan':
        def balance(values, batch, start):
            monthly, shares, end = leaf_balance(values, batch._replace(model=None), start)
            monthly['LAI'] = jnp.where(batch.model > 0, jnp.nan, monthly['LAI'])
            return monthly, shares, end
        monkeypatch.setattr(T, 'forward_year', balance)
    world.failing = {victim: 1.}
    T.train({**cfg, 'updates': 1}, tmp_path / 'a')
    assert rows(tmp_path / 'a')[0]['left_out'] == [[2003, int(places[7])]]
    # The same fit with that place-year weighted zero: its misfit and gradient are then exactly zero.
    world.failing = {}
    monkeypatch.setattr(T, 'forward_year', leaf_balance)
    monkeypatch.setattr(T, 'misfit_gradient', eqx.filter_jit(eqx.filter_value_and_grad(T.misfit, has_aux=True)))
    real = T.misfit_gradient
    def unobserved(values, batch, start, target, weight):
        weight = {k: np.where(np.asarray(batch.forcing[0]) == victim[0], 0., w) for k, w in weight.items()}
        return real(values, batch, start, target, weight)
    monkeypatch.setattr(T, 'misfit_gradient', unobserved)
    T.train({**cfg, 'updates': 1}, tmp_path / 'b')
    a, b = (np.load(tmp_path / k / 'parameters.npz') for k in 'ab')
    for k in T.PARAMETERS:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-13)
    assert not np.allclose(a['LCMA'], T.CarbonConfig().LCMA, rtol=1e-6)


def test_too_many_failures_stop_the_fit_and_keep_the_last_checkpoint(cfg, tmp_path):
    world = cfg['world']; places = T.training_places(cfg, world)
    world.failing = {(float(world.forcing(2002, places)[0, 0]), 0): 1.}      # one of 70 place-years is above one in a thousand
    with pytest.raises(FloatingPointError, match='2002'):
        T.train(cfg, tmp_path)
    assert len(rows(tmp_path)) == 1                                          # 2001 and 2003 went through first
    first = int(T.load_checkpoint(_template(cfg, places), tmp_path / 'latest.eqx')[3])
    assert first == 1


def _template(cfg, places):
    x = T.static_predictors(cfg['world'].lat[places], cfg['world'].lon[places], jnp.asarray(cfg['world'].pft[places]), 2)
    net = T.init_network(x.shape[1], key=jax.random.PRNGKey(cfg['seed']))
    adam = T.optax.chain(T.optax.clip_by_global_norm(1.), T.optax.adam(T.optax.cosine_decay_schedule(.01, 6), b1=.5))
    return (net, adam.init(eqx.filter(net, eqx.is_array)), [cfg['world'].january(y, places)[0] for y in range(2001, 2006)],
            np.asarray(0), np.arange(32, dtype=np.uint8))


def test_free_run_scores_default_and_fitted_and_survives_an_interruption(cfg, tmp_path, monkeypatch):
    T.train({**cfg, 'updates': 40, 'learning_rate': .03}, tmp_path)
    T.evaluate(cfg, tmp_path)
    whole = {k: v for k, v in np.load(tmp_path / 'free_run.npz').items()}
    scores = json.loads((tmp_path / 'scores.json').read_text())
    assert whole['LAI'].shape == (7, 12, 2, N - 1) and whole['biomass'].shape == (7, 1, 2, N - 1) and 3 not in whole['place']
    assert all(s['valid'] and s['broken_place_years'] == s['unsolved'] == s['undone'] == 0. for k, s in scores.items() if k != 'provenance')
    for places in ('training', 'held-out'):
        for years in ('training', 'held-out'):
            for stream in ('', ', biomass'):
                assert scores[f'fitted, {places} places, {years} years{stream}']['rmse'] < scores[f'default, {places} places, {years} years{stream}']['rmse']
    # Observations the fit never saw.
    trained, held = whole['trained'], whole['years'] >= 2006
    seen, area, counted = unused_observations(None, None, YEARS, whole['place']), cfg['world'].area[whole['place']], 0
    for name, field, weight in (('ET', 'ET', area), ('et_fluxnet', 'ET', 0 * area + 1), ('gpp_fluxnet', 'GPP', 0 * area + 1), ('LCSPP', 'GPP', area)):
        np.testing.assert_array_equal(whole[f'observed_{name}'], seen[name])
        for places, p in (('training', trained), ('held-out', ~trained)):
            for years, t in (('training', ~held), ('held-out', held)):
                key, o = f'fitted, {places} places, {years} years, {name}', seen[name][t][..., p]
                assert (key in scores) == bool(np.isfinite(o).any())             # nothing seen, no score
                if key in scores:
                    counted += 1
                    expected = T.score(whole[field][t][:, :, 1][..., p], o, weight[p])
                    assert expected.keys() - scores[key].keys() == ({'rmse', 'bias'} if name == 'LCSPP' else set())
                    for k in ('n', 'r') if name == 'LCSPP' else expected:
                        np.testing.assert_allclose(scores[key][k], expected[k], rtol=1e-12)
    assert 8 < counted < 16
    # Free running: the default arm is the leaf balance applied seven times to the first start.
    world = cfg['world']; places = whole['place']; default = T.CarbonConfig()
    values = dict(parameters={k: jnp.full(N - 1, getattr(default, k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(N - 1) for k in T.INITIAL_POOLS})
    start = T.start_from_biomass(world.january(2001, places)[0], T.load_biomass(None, None)[places], world.woody[places])
    for k, year in enumerate(YEARS):
        monthly, _, start = leaf_balance(values, world.batch([world.forcing(year, places)], places, None), start)
        monthly['ET'] = monthly['LE'] * 86400. / 2.501e6                         # const-ok: written out to check W/m2 -> mm/day
        for stream in ('LAI', 'GPP', 'ET', 'biomass'):
            np.testing.assert_allclose(whole[stream][k, :, 0], monthly[stream], rtol=1e-13)
    (tmp_path / 'free_run.eqx').unlink()
    save, count = T.save_checkpoint, []
    def dies(payload, path):
        save(payload, path); count.append(1)
        if len(count) == 3: raise KeyboardInterrupt
    monkeypatch.setattr(T, 'save_checkpoint', dies)
    with pytest.raises(KeyboardInterrupt):
        T.evaluate(cfg, tmp_path)
    monkeypatch.setattr(T, 'save_checkpoint', save)
    T.evaluate(cfg, tmp_path)
    for k, v in np.load(tmp_path / 'free_run.npz').items():
        np.testing.assert_array_equal(v, whole[k])
    fitted = dict(np.load(tmp_path / 'parameters.npz'))           # same update number, other values
    np.savez(tmp_path / 'parameters.npz', **{**fitted, 'LCMA': fitted['LCMA'] * 1.01})
    with pytest.raises(ValueError, match='other fitted parameters'):
        T.evaluate(cfg, tmp_path)
    # Another processor sees another main plant type or another place: refused before anything is run.
    for wrong in ({'main_type': np.where(np.arange(N - 1) == 7, 1 - fitted['main_type'], fitted['main_type'])},
                  {'place': np.where(fitted['place'] == 4, 3, fitted['place'])}):
        np.savez(tmp_path / 'parameters.npz', **{**fitted, **wrong})
        with pytest.raises(ValueError, match='other vegetated places or plant types'):
            T.evaluate(cfg, tmp_path)


def test_score_is_weighted_and_refuses_a_missing_prediction():
    o = np.array([1., 2., np.nan, 4.]); p = np.array([2., 2., np.nan, 3.])
    s = T.score(p, o, np.array([1., 2., 5., 1.]))
    assert s['n'] == 3
    np.testing.assert_allclose((s['bias'], s['rmse']), (0., np.sqrt(.5)), atol=1e-15)
    np.testing.assert_allclose(T.score(3 * o + 1, o, np.ones(4))['r'], 1.)
    with pytest.raises(FloatingPointError):
        T.score(np.array([1., np.nan]), np.array([1., 2.]), 1.)


def test_a_score_that_rests_on_unsolved_hours_is_marked_invalid():
    clean = {k: np.zeros((3, 500)) for k in ('failed', 'unsolved', 'undone')}
    assert T.exposure(clean) == dict(broken_place_years=0., unsolved=0., undone=0., valid=True)
    for name, value in (('failed', 1e-4), ('unsolved', 1.1 * T.UNSOLVED_CAP), ('undone', 1.1 * T.UNDONE_CAP)):
        shares = {**clean, name: clean[name].copy()}
        shares[name][1, :2] = value                   # 2 of 1,500 place-years, above one in a thousand
        assert not T.exposure(shares)['valid'], name
    assert not T.exposure({**clean, 'unsolved': clean['unsolved'] + 1.1 * T.UNSOLVED_MEAN_CAP})['valid']


def test_shipped_config_loads_and_a_wrong_key_is_refused(tmp_path):
    import yaml
    path = ROOT / 'config/lmip/gcb2026_leaf_area_fit.yaml'
    cfg = T.load_fit_config(path)
    assert cfg['held_out_from'] == 2020 and cfg['series'] == 5
    for broken in ({**cfg, 'lr': 1.}, {k: v for k, v in cfg.items() if k != 'seed'}, {**cfg, 'series': 20}, {**cfg, 'held_out_from': 2024}):
        (tmp_path / 'c.yaml').write_text(yaml.safe_dump(broken))
        with pytest.raises(ValueError):
            T.load_fit_config(tmp_path / 'c.yaml')


def test_unsolved_hours_book_no_uptake_and_a_nonfinite_place_fails_alone(monkeypatch):
    """Place 0 is unsolved in hour 0, place 1 returns a NaN flux in hour 1, place 2 is healthy."""
    def step(state, forcing, model, *a, carbon_state, **kw):
        t = forcing
        unsolved = jnp.array([True, False, False]) & (t == 0)
        surface = NS(held=jnp.zeros(3, bool), fallback=unsolved, fallback_rejected=jnp.array([False, False, True]) & (t == 2),
                     gpp=jnp.where(unsolved, 9., 3.))
        response = NS(lhflx=jnp.where((t == 1) & (jnp.arange(3) == 1), jnp.nan, 7.))
        lost = carbon_state.C_wood * (1 - (1 - model.carbon.tor_wood) ** (1 / 24))                 # no growth; unsolved hours keep the pools
        return state, response, carbon_state._replace(C_wood=carbon_state.C_wood - jnp.where(surface.fallback | surface.fallback_rejected, 0., lost)), surface
    class State(T.NamedTuple):
        theta_soil: jnp.ndarray
        canopy_x: jnp.ndarray
    class Carbon(T.NamedTuple):
        C_fol: jnp.ndarray
        C_lab: jnp.ndarray
        C_root: jnp.ndarray
        C_wood: jnp.ndarray
    class Model(T.NamedTuple):
        carbon: object
    monkeypatch.setattr(T, 'step_multilayer_land_with_diagnostics', lambda *a, **k: step(*a, **k))
    monkeypatch.setattr(T, 'apply_canopy_updater', lambda *a: (NS(FNonVeg=jnp.zeros(3)), None))
    monkeypatch.setattr(T, 'bad_places', lambda tree, n: jnp.isnan(tree[1].lhflx))
    values = dict(parameters={k: jnp.full(3, getattr(T.CarbonConfig(), k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(3) for k in T.INITIAL_POOLS})
    batch = T.Batch(jnp.arange(4), None, None, Model(T.CarbonConfig()), jnp.zeros(3), 3600., jnp.zeros(4, int), jnp.array([4] + [1] * 11), 2, 1)
    start = State(jnp.ones((3, 1)), jnp.full((3, 2), jnp.nan)), Carbon(*(jnp.full(3, 160.) for _ in range(4)))
    monthly, shares, _ = T.forward_year(values, batch, start)
    np.testing.assert_allclose(monthly['GPP'][0], np.array([.75, 1., .75]) * 3 * 86400)
    np.testing.assert_allclose(monthly['biomass'], np.zeros((1, 3)), atol=1e-6)                    # no growth holds no wood
    np.testing.assert_allclose(shares['unsolved'], [.25, 0., .25])
    np.testing.assert_allclose(shares['undone'], [0., 0., .25])
    np.testing.assert_allclose(shares['failed'], [0., .25, 0.])


def test_wood_at_rest_is_what_the_growth_of_a_year_holds_at_the_default_lifetime():
    default, hours = T.CarbonConfig(), 365 * 24
    growth, tor = np.array([1.2, .3, -.02]), default.tor_wood * np.array([1., 2.5, .4])          # gC/m2/day
    lost = lambda tor: 1. - (1. - tor) ** (1. / 24)                                              # as in the land step
    before = wood = np.array([25000., 900., 700.])
    for _ in range(hours):
        wood = wood * (1. - lost(tor)) + growth / 24
    np.testing.assert_allclose(T.wood_at_rest(before, wood, tor, 365.), growth / 24 / lost(default.tor_wood), rtol=1e-5)


def test_wood_starts_at_the_observed_biomass_where_trees_grow():
    class Carbon(T.NamedTuple):
        C_fol: np.ndarray
        C_wood: np.ndarray
    start = 'state', Carbon(np.arange(4.), np.full(4, 9000.))
    state, carbon = T.start_from_biomass(start, np.array([4000., np.nan, 300., 0.]), np.array([1., 1., 0., .2]))
    assert state == 'state' and carbon.C_wood.tolist() == [4000., 9000., 9000., 0.] and carbon.C_fol.tolist() == [0., 1., 2., 3.]


def test_biomass_is_the_mean_of_the_training_years_and_needs_all_of_them(monkeypatch):
    asked = []
    def month(name):
        asked.append(name)
        return dict(biomass=NS(value=np.array([1., 2., np.nan if name == '2002-07' else 3.]) * int(name[3])))
    monkeypatch.setattr(T, 'driver_months', lambda cfg, ex: month)
    np.testing.assert_array_equal(T.load_biomass(dict(first_year=2001, held_out_from=2004), None), [2., 4., np.nan])
    assert asked == ['2001-07', '2002-07', '2003-07']


def test_unused_observations_come_in_calendar_order_at_the_places_asked_for(monkeypatch):
    """Value = product, year, month and place in one number."""
    streams = [*T.CHECKS, 'LAI']
    month = lambda name: {k: NS(value=1e6 * i + 100. * int(name.replace('-', '')) + np.arange(20)) for i, k in enumerate(streams)}
    monkeypatch.setattr(T, 'driver_months', lambda cfg, ex: month)
    read = T.load_checks(None, None, [2003, 2004], np.array([4, 9]))
    assert set(read) == {'ET', 'et_fluxnet', 'gpp_fluxnet', 'LCSPP'}
    for i, k in enumerate(T.CHECKS):
        assert read[k].shape == (2, 12, 2) and read[k][1, 2].tolist() == [1e6 * i + 20040304, 1e6 * i + 20040309]


def test_the_first_days_keep_their_solutions_and_the_others_are_solved_again(monkeypatch):
    """Three days of four hours at five places; sin stands for the canopy solve."""
    days, hours, n = 3, 4, 5
    def step(state, forcing, model, *a, carbon_state, **kw):
        root = checkpoint_name(jnp.sin(carbon_state.C_fol), T.ROOT)
        zero = jnp.zeros(n)
        return (state, NS(lhflx=zero), carbon_state._replace(C_fol=carbon_state.C_fol + root ** 2),
                NS(held=zero > 0, fallback=zero > 0, fallback_rejected=zero > 0, gpp=zero))
    class State(T.NamedTuple):
        theta_soil: jnp.ndarray
        canopy_x: jnp.ndarray
    class Model(T.NamedTuple):
        carbon: object
    monkeypatch.setattr(T, 'step_multilayer_land_with_diagnostics', step)
    monkeypatch.setattr(T, 'apply_canopy_updater', lambda *a: (NS(FNonVeg=jnp.zeros(n)), None))
    monkeypatch.setattr(T, 'bad_places', lambda tree, n: jnp.zeros(n, bool))
    carbon = T.CarbonConfig()
    values = dict(parameters={k: jnp.full(n, getattr(carbon, k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(n) for k in T.INITIAL_POOLS})
    batch = T.Batch(jnp.zeros((days * hours, n)), None, None, Model(carbon), jnp.zeros(n), 3600., jnp.zeros(days * hours, int),
                    jnp.array([days * hours] + [1] * 11), hours, 0)
    start = State(jnp.ones((n, 1)), jnp.zeros((n, 6))), init_carbon_state((n,), carbon)
    slopes = {}
    for kept, solved in ((0, 2), (2, 3), (3, 1), (240, 1)):                    # times each solve stands in the program, both parts of the year together
        slope = jax.grad(lambda v: T.misfit(v, batch._replace(kept_blocks=kept), start, dict(LAI=jnp.ones((12, n))), dict(LAI=jnp.ones(n)))[0])
        program, slopes[kept] = jax.make_jaxpr(slope)(values), slope(values)
        assert str(program).count('= sin ') == solved
        there = next(e for e in program.eqns if e.primitive.name == 'scan')
        stored = [v.aval.shape for v in there.outvars[there.params['num_carry']:]]
        first = min(kept, days) or days
        assert sorted(s for s in stored if s[:2] != (first, n)) == ([(first, hours, n)] if kept else []), 'the solutions of the kept days, else only states at the start of a day'
    assert float(jnp.abs(slopes[0]['initial']['C_fol']).min()) > 0
    for kept in (2, 3, 240):
        jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-13), slopes[kept], slopes[0])


def test_bad_places_names_only_the_place_with_a_nonfinite_entry():
    tree = (jnp.array([1., jnp.nan, 3.]), None, jnp.ones((3, 4)).at[2, 1].set(jnp.inf), jnp.array([1, 2, 3]))
    assert np.asarray(T.bad_places(tree, 3)).tolist() == [False, True, True]


def test_weather_is_staged_once_a_year_for_all_vegetated_places(tmp_path, monkeypatch):
    from legoesm.core.coupling_fields import AtmToSurface
    calls = []
    def stage(lat, lon, times, *, year, **kw):
        calls.append(year)
        return AtmToSurface(**{f: jnp.asarray(np.random.default_rng([year, i]).random((3, 5))) for i, f in enumerate(AtmToSurface._fields)
                               if f not in AtmToSurface._field_defaults})
    monkeypatch.setattr(T, 'stage_forcing', stage)
    (tmp_path / 'raw').mkdir(); (tmp_path / 'raw/a.nc').write_text('1')
    ex = object.__new__(T.Experiment)
    ex.cfg, ex.lat, ex.lon, ex.times, ex.co2 = dict(forcing_cache=str(tmp_path / 'kept')), 0, 0, 0, {2001: 1., 2002: 1.}
    ex.args = NS(forcing_dir=str(tmp_path / 'raw'), forcing_source='', forcing_cache_dir='', prefix='', suffix='', k_neighbors=4)
    ex.vegetated = np.array([True, False, False, True, True])
    code = tmp_path / 'code.py'; code.write_text('1'); monkeypatch.setattr(T, 'WEATHER_CODE', (NS(__file__=str(code)),))
    first = ex.forcing(2001, np.array([0, 3]))
    again = ex.forcing(2001, np.array([0, 3]))
    assert calls == [2001]
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(again), strict=True):
        np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(first.sw_down, np.random.default_rng([2001, 0]).random((3, 5))[:, [0, 3]])
    ex.args.root_depth = 'another plant setting'
    np.testing.assert_array_equal(ex.forcing(2001, np.array([4, 0])).sw_down, np.random.default_rng([2001, 0]).random((3, 5))[:, [4, 0]])
    assert calls == [2001]                            # neither other places nor plant settings need new weather
    ex.forcing(2002, np.array([0, 3]))
    (tmp_path / 'raw/a.nc').write_text('changed'); ex.forcing(2001, np.array([0, 3]))
    ex.args.k_neighbors = 1; ex.forcing(2001, np.array([0, 3]))
    ex.co2[2001] = 2.; ex.forcing(2001, np.array([0, 3]))
    code.write_text('2'); ex.forcing(2001, np.array([0, 3]))
    assert calls == [2001, 2002, 2001, 2001, 2001, 2001] and len(list((tmp_path / 'kept').iterdir())) == 6
    with pytest.raises(ValueError, match='vegetated'):
        ex.forcing(2001, np.array([0, 1]))


def test_the_fingerprint_of_a_fit_follows_every_input(tmp_path, monkeypatch):
    names = ('lmip.yaml', 'driver.nc', 'surface.nc', 'co2.txt', 'restart_2001_d000h00.npz', 'weather/tmp.nc')
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(name)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(T, 'load_config', lambda path: NS(
        surfdata=dict(path=tmp_path / 'surface.nc'), forcing=dict(co2_file=tmp_path / 'co2.txt', data_dir=tmp_path / 'weather')))
    cfg = dict(lmip_config=str(tmp_path / 'lmip.yaml'), driver_file=str(tmp_path / 'driver.nc'), restart_dir=str(tmp_path),
               first_year=2001, held_out_from=2002)
    seen = [T.identity(cfg).tobytes()]
    for name in names:
        (tmp_path / name).write_text('another content')
        seen.append(T.identity(cfg).tobytes())
    assert len(set(seen)) == len(names) + 1
    assert T.identity(cfg).tobytes() == seen[-1]
