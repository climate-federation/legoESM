"""Leaf-area fit: network, series, hand-on of states, left-out places, resume and scoring.

The land model is replaced by a one-line leaf balance here; the real hourly step is in
tests/land/integration/test_fit_land_carbon_step.py.
"""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import equinox as eqx
import jax
from jax.ad_checkpoint import checkpoint_name
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.land.carbon import init_carbon_state
from legoesm.land.carbon.global_init import with_fitted_parameters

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
    share = sum((i + 1) * v / getattr(T.CarbonConfig(), k) for i, (k, v) in enumerate(sorted(values['parameters'].items()))) / 91
    pool = .5 * pool + batch.forcing.mean(0) * share
    leaf = pool / values['parameters']['LCMA'] * (1 + .1 * jnp.arange(12))[:, None]
    zero = jnp.zeros_like(pool)
    failed = zero if batch.model is None else batch.model
    return (dict(LAI=leaf, GPP=3. * leaf, ET=.7 * leaf ** 2, TWS=500. + 90. * leaf, biomass=pool[None]),
            dict(failed=failed, unsolved=zero, undone=zero), (state + 1, pool))


def observations(cfg, ex, years, places):
    """Leaf area and biomass near the leaf balance; for each other stream another field: fluorescence only from
    2003 on, storage with one year missing, towers at five places, one of which a held-out tower touches.  Last, what
    photosynthesis yields of fluorescence."""
    y, m, x = np.meshgrid(np.asarray(years), np.arange(12), places, indexing='ij')
    seen = {name: 1. + .1 * k + np.sin(x * (k + 1.) + m + y) for k, name in enumerate(T.COMPARED)}
    seen['LAI'] = np.where((y == 2002) & (m == 3) & (x == 5), np.nan, 1.5 + .1 * (y - 2000))
    seen['biomass'] = np.where(x == 8, np.nan, 75. + 30. * x / (N - 1))[:, :1]
    seen['TROPOMI'][y < 2003] = np.nan
    seen['GRACE'][y == 2004] = np.nan
    for name in T.TOWERS:
        seen[name][~np.isin(x, (7, 17, 24, 27, 37))] = np.nan         # 24 is a held-out place
    return seen, np.asarray(places) != 17, np.where(y < 2003, 0., .06 + .02 * np.cos(x + 2. * m + y))


class World:
    """Stands in for Experiment: 40 places of two plant types, one of them never vegetated."""
    def __init__(self, cfg):
        self.n, self.n_pft = N, 2
        self.lat, self.lon = jnp.linspace(-1., 1., N), jnp.linspace(0., 6., N)
        self.pft, self.land = np.arange(N) % 2, np.ones(N, bool)
        self.vegetated = np.arange(N) != 3
        self.area = 1. + np.arange(N) % 3
        self.woody = np.ones(N)
        self.cover = np.where(np.arange(N) % 5 == 1, .5, np.where(np.arange(N) == 9, 0., 1.))
        self.failing = {}
    def forcing(self, year, places):
        return (100. + 10. * (year - 2000) + np.arange(N)[places] / 10)[None] * np.ones((4, 1))     # unique per place-year
    def climate(self):
        return np.cos(np.arange(1., N + 1)[:, None] * np.arange(1, 4))
    def january(self, year, places):
        return (np.zeros(len(places)), 50. + np.arange(N, dtype=float)[places]), None
    def batch(self, years, forcings, places, frozen_fraction):
        forcing = np.concatenate(forcings, axis=1)
        failed = jnp.asarray([self.failing.get((float(f), 0), 0.) for f in forcing[0]])
        return T.Batch(jnp.asarray(forcing), None, None, failed, None, 3600., None, None, 1, 0, 0., None)


def compiled_anew():
    """The gradient of the misfit under the land model of this test.  The lambda is what makes it new: two
    Equinox wrappers of one function count as the same and would reuse the program of another test's land model."""
    return eqx.filter_jit(eqx.filter_value_and_grad(lambda *a: T.misfit_in_a_row(*a), has_aux=True))


@pytest.fixture
def cfg(monkeypatch):
    world = World(None)
    monkeypatch.setattr(T, 'Experiment', lambda cfg: world)
    for steps in ('hourly', 'daily'):
        monkeypatch.setitem(T.STEPS, steps, lambda cfg: world)
    monkeypatch.setattr(T, 'forward_year', leaf_balance)
    monkeypatch.setattr(T, 'misfit_gradient', compiled_anew())
    monkeypatch.setattr(T, 'run_year', eqx.filter_jit(leaf_balance))
    monkeypatch.setattr(T, 'identity', lambda cfg: np.arange(32, dtype=np.uint8))
    monkeypatch.setattr(T, 'load_observed', observations)
    monkeypatch.setattr(T, 'start_from_biomass', lambda start, observed, woody: (start[0], start[1] + .1 * np.nan_to_num(observed) * woody))
    return dict(steps='hourly', network_width=32, start_network='', first_year=2001, held_out_from=2006, last_year=2007, held_out_places=.1, seed=3, network=0, fold=[], series=2, updates=6,
                learning_rate=.01, adam_b1=.5, clip_norm=1., prior_weight=.01, remat_chunk_steps=1, kept_blocks=0, world=world,
                streams=dict(LAI=1., biomass=1.))


def rows(out):
    return [json.loads(line) for line in (out / 'updates.jsonl').read_text().splitlines()]


def test_network_starts_at_the_defaults_and_stays_inside_bounds():
    kind = np.array([2, 4, 7, 9, 12, 14, 15, 16, 3])
    x = T.static_predictors(jnp.linspace(-1.5, 1.5, 9), jnp.linspace(0., 6., 9), kind, 17)
    leaf_area = np.linspace(.4, 5., 17)
    net, default = T.init_network(x.shape[1], 16, key=jax.random.PRNGKey(4)), T.plant_defaults(kind, leaf_area)
    values = T.place_values(net, net, x, default)
    leaves = dict(leaf_lifespan=[3.3092, 1.4025, 1.1, 1.3233, 1.1, 1.1, 1.1, 1.1, 1.1], LCMA=1 / np.array([.01, .019, .0308, .01798, .04024, .03846, .035, .05, .02018]),      # leaf_long and slatop of clm5_params.c171117
                  half_share_lai=leaf_area[kind] * .235 / .765)                                                          # .235: what f_fol and f_lab take together
    for name, v in values['parameters'].items():
        np.testing.assert_allclose(v, leaves.get(name, getattr(T.CarbonConfig(), name)), rtol=1e-13)
    assert all(np.all(np.asarray(v) == 0) for v in values['initial'].values()) and float(T.prior(values, default)) < 1e-25
    moved = T.place_values(jax.tree.map(lambda a: 1.5 * a, net), net, x, default)
    for name, v in moved['parameters'].items():
        lo, hi = T.__param_spec__['CarbonConfig']['params'][name]['bounds']
        assert np.all((v >= lo) & (v <= hi)) and np.ptp(v) > 0
    # The network cannot take wood away from the plants: it starts as observed and is lost at the default rate.
    first = T.with_first_pools(init_carbon_state((9,), T.CarbonConfig())._replace(C_wood=jnp.full(9, 9000.)), moved)
    assert 'tor_wood' not in moved['parameters'] and np.all(first.C_wood == 9000.) and np.ptp(first.C_root) > 0
    # The same step away from the default costs more where the table values are well known.
    step = lambda group, name, v: float(T.prior({**values, group: {**values[group], name: v}}, default))
    for name, width in (('tor_root', 1.), ('LCMA', .35), ('leaf_lifespan', .35), ('leaf_capacity_scale', .35), ('stomatal_slope_scale', .25)):
        np.testing.assert_allclose(step('parameters', name, values['parameters'][name] * np.exp(.1)), (.1 / width) ** 2, rtol=1e-9)
    np.testing.assert_allclose(step('initial', 'C_fol', jnp.full(9, .1)), .1 ** 2, rtol=1e-9)
    # Every layer receives a gradient although all outputs are still at the defaults.
    grad = eqx.filter_grad(lambda n: sum(jnp.sum(v) for v in jax.tree.leaves(T.place_values(n, net, x, default))))(net)
    T.assert_no_inert({jax.tree_util.keystr(k): v for k, v in jax.tree_util.tree_leaves_with_path(grad)})
    # Leaf life starts close to its lower limit in most plants; the network must still be able to move it, and nothing else with it.
    life = jax.grad(lambda delta: jnp.sum(T.place_values(((), lambda x: x), ((), jnp.zeros_like), delta, default)['parameters']['leaf_lifespan']))(jnp.zeros((9, len(T.PARAMETERS + T.INITIAL_POOLS))))
    (lo, hi), v, column = T.__param_spec__['CarbonConfig']['params']['leaf_lifespan']['bounds'], values['parameters']['leaf_lifespan'], T.PARAMETERS.index('leaf_lifespan')
    np.testing.assert_allclose(life[:, column], (v - lo) * (hi - v) / (hi - lo), rtol=1e-9)
    assert life[:, column].min() > .04 and np.all(np.delete(life, column, axis=1) == 0)                             # [years] per unit of the network's output


def test_leaf_area_of_a_plant_type_is_the_mean_of_its_places_by_area():
    lai = np.full((2, 12, 5), np.nan)                              # type 0 at places 0, 1; type 2 at 2, 3, 4, the last never seen; type 1 nowhere
    lai[:, :, 0], lai[0, 3:5, 1], lai[1, 6, 1], lai[:, 5, 2], lai[:, :, 3] = 1., 2., 5., .5, 1.5
    got = T.leaf_area_of_types(lai, np.array([0, 0, 2, 2, 2]), np.array([1., 3., 1., 1., 9.]), 3)
    np.testing.assert_allclose(got, [(1. + 3. * 3.) / 4., (1. + 9. + .5 + 1.5) / 6., 1.], rtol=1e-14)
    np.testing.assert_array_equal(T.leaves(np.array([1., 1., 0.]), np.array([.5, 1., 0.])), [2., 1., 0.])       # of the plant-covered part
    for wrong in (.02, np.nan, 40.):
        with pytest.raises(ValueError, match='outside its range'):
            T.plant_defaults(np.array([0, 1]), np.array([1., wrong]))


def test_a_run_reads_the_file_that_the_fit_writes(tmp_path):
    world, default = World(None), T.CarbonConfig(leaf_allocation='by_leaf_area')
    x = T.predictors(world, world.climate(), np.arange(N), world.pft)
    start = T.init_network(x.shape[1], 32, key=jax.random.PRNGKey(4))
    fitted = jax.tree.map(lambda a: 1.5 * a, start)
    leaf_area = np.array([1.5, 3.])
    T.save_parameters(tmp_path / 'parameters.npz', world, world.climate(), fitted, start, leaf_area, 7, np.arange(3))
    values, degrees = T.place_values(fitted, start, x, T.plant_defaults(world.pft, leaf_area))['parameters'], [np.rad2deg(np.asarray(v)) for v in (world.lat, world.lon)]
    fixed, _ = with_fitted_parameters(default, tmp_path / 'parameters.npz', *degrees)
    yearly, _ = with_fitted_parameters(default, tmp_path / 'parameters.npz', *degrees, main_type=np.stack([world.pft, 0 * world.pft]))
    for name in T.PARAMETERS:
        d = getattr(default, name)
        np.testing.assert_allclose(getattr(fixed, name), np.where(world.vegetated, values[name], d), rtol=1e-12)
        np.testing.assert_allclose(getattr(yearly, name), [np.where(world.pft == 1, values[name], d), np.full(N, d)], rtol=1e-12)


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


@pytest.mark.parametrize('steps, series, pieces', [('hourly', 2, [[0], [2]]), ('daily', 1, [[0, 1, 2, 3, 4]])])
def test_update_direction_is_the_gradient_of_misfit_plus_prior(cfg, tmp_path, monkeypatch, steps, series, pieces):
    """Chain rule through network, years in a row, repetition over series and first-year pools, against one direct gradient;
    and in hourly steps every end of a year becomes the next one's start."""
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
    def moved(n_input, width, *, key):
        calls.append(key); return init(n_input, width, key=key)
    monkeypatch.setattr(T, 'init_network', moved)
    values_of = T.place_values
    away = lambda net: jax.tree.map(lambda a: 1.2 * a, net)
    monkeypatch.setattr(T, 'place_values', lambda net, reference, x, default: values_of(away(net), reference, x, default))
    streams = dict(LAI=1., biomass=1., TROPOMI=.5, gpp_fluxnet=2., et_fluxnet=1., GRACE=3.)
    T.train({**cfg, 'updates': 1, 'streams': streams, 'steps': steps, 'series': series}, tmp_path)
    places = T.training_places(cfg, world); n = len(places)
    handed_on = T.load_checkpoint(_template({**cfg, 'steps': steps}, places), tmp_path / 'latest.eqx')[2]
    lai, covered = observations(None, None, range(2001, 2006), places)[0]['LAI'], world.cover[places]
    lai = np.where(covered > 0, lai / np.where(covered > 0, covered, 1.), np.nan)
    leaf_area = T.leaf_area_of_types(lai, world.pft[places], world.area[places], 2)
    x, default = T.predictors(world, world.climate(), places, world.pft[places]), T.plant_defaults(world.pft[places], leaf_area)
    ref = init(x.shape[1], 32, key=jax.random.PRNGKey(3)); assert len(calls) == 2                     # the fit's and the template's
    assert float(T.prior(T.place_values(ref, ref, x, default), default)) > 1e-4
    observed, towers_ok, light = observations(None, None, range(2001, 2006), places)
    field = dict(LAI='LAI', biomass='biomass', TROPOMI='GPP', gpp_fluxnet='GPP', et_fluxnet='ET', GRACE='TWS')
    target, each, var = {}, {}, {}
    for k in streams:                                             # towers count the same, and only where no held-out one is near
        tower = k.endswith('fluxnet')
        target[k] = np.where(towers_ok, observed[k], np.nan) if tower else observed[k]
        each[k] = np.ones(n) if tower else world.area[places]
        w = np.isfinite(target[k]) * each[k]
        mean = np.nansum(target[k] * w) / w.sum()
        var[k] = np.nansum((target[k] - mean) ** 2 * w) / w.sum() * w.sum() / 5            # per value of an average year
    assert 0 < np.isfinite(target['gpp_fluxnet']).sum() < np.isfinite(observed['gpp_fluxnet']).sum()
    def direct(net, ends=None):
        values, total = T.place_values(net, ref, x, default), .01 * T.prior(T.place_values(net, ref, x, default), default)
        for y in np.concatenate(pieces):
            v = values if y == 0 else {**values, 'initial': {k: jnp.zeros(n) for k in values['initial']}}
            if y in [p[0] for p in pieces]:
                start = T.start_from_biomass(world.january(2001 + y, places)[0], observed['biomass'][0, 0], world.woody[places])
            model, _, start = leaf_balance(v, world.batch([2001 + y], [world.forcing(2001 + y, places)], places, None), start)
            if ends is not None:
                ends[y] = start
            for k, o in target.items():
                here, seen = model[field[k]], np.isfinite(o[y])
                if k == 'GRACE':
                    here = here - jnp.sum(here * seen, axis=0) / max(seen[:, 0].sum(), 1)  # the same months at every place
                if k == 'TROPOMI':
                    here = here * light[y]
                total += streams[k] * jnp.sum(jnp.where(seen, here - jnp.nan_to_num(o[y]), 0.) ** 2 * each[k]) / var[k] / sum(map(len, pieces))
        return total
    want = eqx.filter_grad(direct)(ref)
    for a, b in zip(jax.tree.leaves(seen['g']), jax.tree.leaves(want), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-13)
    direct(ref, ends := {})
    assert len(handed_on) == (5 if steps == 'hourly' else 1)
    for y in ends if steps == 'hourly' else ():
        for a, b in zip(handed_on[y + 1], ends[y], strict=True):
            np.testing.assert_allclose(a, b, rtol=1e-12)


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


def test_trees_start_with_the_observed_biomass_also_when_it_does_not_train(cfg, tmp_path, monkeypatch):
    start, given = T.start_from_biomass, []
    monkeypatch.setattr(T, 'start_from_biomass', lambda s, biomass, woody: given.append(biomass) or start(s, biomass, woody))
    T.train({**cfg, 'updates': 1, 'streams': dict(LAI=1.)}, tmp_path)
    assert len(given) == 5 and np.nanmax(given[0]) > 100. and set(rows(tmp_path)[0]['misfit_by_stream']) == {'LAI'}


def test_nothing_starts_after_the_stop_time(cfg, tmp_path):
    T.train(cfg, tmp_path, stop_at=0.)
    assert not (tmp_path / 'latest.eqx').exists()


@pytest.mark.parametrize('kind, steps', [('failed', 'hourly'), ('nan', 'hourly'), ('steep', 'hourly'), ('failed', 'daily'), ('nan', 'daily'), ('steep', 'daily')])
def test_a_failing_place_year_is_left_out_named_and_changes_nothing_else(cfg, tmp_path, monkeypatch, kind, steps):
    """Kind 'steep': beside a place with an infinite misfit, which must not hide it by raising the mean misfit.
    With years in a row the place is left out in all of them."""
    monkeypatch.setattr(T, 'FAILED_SHARE', .06)
    cfg = {**cfg, 'steps': steps, 'series': 2 if steps == 'hourly' else 1}
    world = cfg['world']; places = T.training_places(cfg, world); victims = [7, 9] if kind == 'steep' else [7]
    marks = world.forcing(2003, places)[0, victims]
    if kind != 'failed':
        def balance(values, batch, start):
            monthly, shares, end = leaf_balance(values, batch._replace(model=None), start)
            leaf = monthly['LAI']
            steep = leaf + 1e9 * (leaf - jax.lax.stop_gradient(leaf))        # the same leaves, their slope a billion times as large
            monthly['LAI'] = jnp.select([batch.model == 1., batch.model == 2.], [jnp.nan if kind == 'nan' else steep, jnp.inf], leaf)
            return monthly, shares, end
        monkeypatch.setattr(T, 'forward_year', balance)
    world.failing = {(float(x), 0): 1. + i for i, x in enumerate(marks)}
    T.train({**cfg, 'updates': 1}, tmp_path / 'a')
    assert rows(tmp_path / 'a')[0]['left_out'] == [[y, int(places[v])] for v in victims for y in ([2003] if steps == 'hourly' else range(2001, 2006))]
    # The same fit with those place-years weighted zero: their misfit and gradient are then exactly zero.
    world.failing = {}
    monkeypatch.setattr(T, 'forward_year', leaf_balance)
    monkeypatch.setattr(T, 'misfit_gradient', compiled_anew())
    real = T.misfit_gradient
    def unobserved(values, rows, start):
        there = np.any([np.isin(np.asarray(batch.forcing[0]), marks) for batch, *_ in rows], axis=0)
        return real(values, [(batch, target, {k: np.where(there, 0., w) for k, w in weight.items()}, light) for batch, target, weight, light in rows], start)
    monkeypatch.setattr(T, 'misfit_gradient', unobserved)
    T.train({**cfg, 'updates': 1}, tmp_path / 'b')
    a, b = (np.load(tmp_path / k / 'parameters.npz') for k in 'ab')
    for k in T.PARAMETERS:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-13)
    assert not np.allclose(a['LCMA'], T.CarbonConfig().LCMA, rtol=1e-6)


@pytest.mark.parametrize('steps', ['hourly', 'daily'])
def test_a_fold_does_not_train_and_its_misfit_is_told(cfg, tmp_path, monkeypatch, steps):
    """Other observations at the places of the fold change their misfit and nothing else."""
    cfg = {**cfg, 'steps': steps, 'series': 2 if steps == 'hourly' else 1}
    world = cfg['world']; places = T.training_places(cfg, world)
    folds = np.array([T.places_of_fold({**cfg, 'fold': [k, 5]}, world.pft[places]) for k in range(5)])
    assert np.all(folds.sum(0) == 1) and not T.places_of_fold(cfg, world.pft[places]).any()
    for kind in (0, 1):
        assert np.ptp(folds[:, world.pft[places] == kind].sum(1)) <= 1
    prior, asked = T.prior, []
    monkeypatch.setattr(T, 'prior', lambda values, default: asked.append(len(values['parameters']['LCMA'])) or prior(values, default))
    T.train({**cfg, 'fold': [1, 5]}, tmp_path / 'fold')
    assert set(asked) == {np.sum(~folds[1])}
    T.train(cfg, tmp_path / 'all')
    def others(cfg, ex, years, places):
        seen, towers_ok, light = observations(cfg, ex, years, places)
        return {name: np.where(folds[1], 1.7 * v, v) for name, v in seen.items()}, towers_ok, light
    monkeypatch.setattr(T, 'load_observed', others)
    T.train({**cfg, 'fold': [1, 5]}, tmp_path / 'others')
    fold, all_places, changed = (np.load(tmp_path / k / 'parameters.npz') for k in ('fold', 'all', 'others'))
    for k in T.PARAMETERS:
        np.testing.assert_allclose(changed[k], fold[k], rtol=1e-12, err_msg=k)
    assert not np.allclose(fold['LCMA'], all_places['LCMA'], rtol=1e-6)
    a, b, whole = (rows(tmp_path / k) for k in ('fold', 'others', 'all'))
    for name in cfg['streams']:
        assert all(x['misfit_of_fold'][name] > 0 for x in a) and not np.isclose(a[-1]['misfit_of_fold'][name], b[-1]['misfit_of_fold'][name], rtol=1e-3)
        assert whole[0]['misfit_of_fold'][name] == 0
    # A fold that fails stops no fit, and has no misfit that could look good.
    world.failing = {(float(x), 0): 1. for y in range(2001, 2006) for x in world.forcing(y, places[folds[1]])[0]}
    T.train({**cfg, 'fold': [1, 5], 'updates': 1}, tmp_path / 'failing')
    assert all(np.isnan(v) for v in rows(tmp_path / 'failing')[0]['misfit_of_fold'].values())


def test_a_run_takes_the_mean_of_fits_that_began_with_other_networks(cfg, tmp_path):
    for k in (0, 1):
        T.train({**cfg, 'network': k}, tmp_path / str(k))
    files = [str(tmp_path / k / 'parameters.npz') for k in '01']
    T.main(['--config', 'unread', '--out', str(tmp_path / 'mean'), '--mean-of', *files])
    one, other, mean = (dict(np.load(f)) for f in (*files, tmp_path / 'mean/parameters.npz'))
    assert set(mean) == set(one) and not np.allclose(one['LCMA'], other['LCMA'], rtol=1e-6)
    for k in ('LCMA', 'by_type_LCMA', 'initial_C_fol'):
        np.testing.assert_allclose(mean[k], (one[k] + other[k]) / 2, rtol=1e-14)
    for k in ('place', 'main_type', 'by_type_place', 'update'):
        np.testing.assert_array_equal(mean[k], one[k])
    assert mean['identity'].dtype == one['identity'].dtype and not np.array_equal(mean['identity'], one['identity'])
    np.savez(tmp_path / 'later.npz', **{**other, 'update': other['update'] + 1})
    with pytest.raises(ValueError, match='number of updates'):
        T.mean_parameters(tmp_path / 'x.npz', [files[0], tmp_path / 'later.npz'])


def test_steepness_is_the_slope_per_unit_of_the_networks_output_over_the_misfit():
    """Pools count in the first year only; a place with little misfit left is measured by the mean one,
    to which a place that is left out already (NaN) adds nothing."""
    rng, n = np.random.default_rng(0), len(T.PARAMETERS + T.INITIAL_POOLS)
    values, chain = jax.vjp(lambda delta: T.place_values(((), lambda x: x), ((), jnp.zeros_like), delta, T.plant_defaults(np.arange(1, 9), np.ones(17))),
                            jnp.asarray(rng.normal(size=(8, n))))                    # the network's output itself
    slopes = jax.tree.map(lambda v: rng.normal(size=8), values)
    is_first, misfit = np.repeat([True, False], 4), np.array([1., 2., 3., 1e-9, 1., 2., 3., np.nan])
    used = {**slopes, 'initial': {k: a * is_first for k, a in slopes['initial'].items()}}
    expected = np.abs(chain(jax.tree.map(jnp.asarray, used))[0]).max(1) / np.maximum(misfit, misfit[:-1].mean())
    np.testing.assert_allclose(T.steepness(slopes, values, is_first, misfit), expected, rtol=1e-12)


def test_too_many_failures_stop_the_fit_and_keep_the_last_checkpoint(cfg, tmp_path):
    world = cfg['world']; places = T.training_places(cfg, world)
    world.failing = {(float(world.forcing(2002, places)[0, 0]), 0): 1.}      # one of 70 place-years is above one in a thousand
    with pytest.raises(FloatingPointError, match='2002'):
        T.train(cfg, tmp_path)
    assert len(rows(tmp_path)) == 1                                          # 2001 and 2003 went through first
    first = int(T.load_checkpoint(_template(cfg, places), tmp_path / 'latest.eqx')[3])
    assert first == 1


def _template(cfg, places):
    x = T.predictors(cfg['world'], cfg['world'].climate(), places, cfg['world'].pft[places])
    net = T.init_network(x.shape[1], cfg['network_width'], key=jax.random.PRNGKey(cfg['seed']))
    adam = T.optax.chain(T.optax.clip_by_global_norm(1.), T.optax.adam(T.optax.cosine_decay_schedule(.01, 6), b1=.5))
    return (net, adam.init(eqx.filter(net, eqx.is_array)), [cfg['world'].january(y, places)[0] for y in T.start_years(cfg)],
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
    # Every other stream is scored as well: storage without the mean of each year; of the towers only held-out ones as such,
    # because one at a held-out place (24) has taught the network of the fluorescence.
    held, places, world = whole['years'] >= 2006, whole['place'], cfg['world']
    seen, towers_ok, light = observations(None, None, YEARS, places)
    np.testing.assert_array_equal(whole['fluorescence_yield'], light)
    area, counted = world.area[places], 0
    for name, field in (('ET', 'ET'), ('et_fluxnet', 'ET'), ('gpp_fluxnet', 'GPP'), ('TROPOMI', 'GPP'), ('GRACE', 'TWS')):
        tower = name.endswith('fluxnet')
        used, kept_out = (whole['trained'] & towers_ok, ~towers_ok) if tower else (whole['trained'], ~whole['trained'])
        weight = 0 * area + 1 if tower else area
        np.testing.assert_array_equal(whole[f'observed_{name}'], seen[name])
        for where, p in (('training', used), ('held-out', kept_out)):
            for years, t in (('training', ~held), ('held-out', held)):
                key, o, here = f'fitted, {where} places, {years} years, {name}', seen[name][t][..., p], whole[field][t][:, :, 1][..., p]
                assert (key in scores) == bool(np.isfinite(o).any())             # nothing seen, no score
                if key in scores:
                    counted += 1
                    if name == 'GRACE':
                        here = here - here.mean(1, keepdims=True)
                    if name == 'TROPOMI':
                        here = here * light[t][..., p]
                    for k, v in T.score(here, o, weight[p]).items():
                        np.testing.assert_allclose(scores[key][k], v, rtol=1e-12)
    assert 12 < counted <= 20
    # Free running: the default arm is the leaf balance applied seven times to the first start.
    default = T.CarbonConfig()
    values = dict(parameters={k: jnp.full(N - 1, getattr(default, k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(N - 1) for k in T.INITIAL_POOLS})
    start = T.start_from_biomass(world.january(2001, places)[0], seen['biomass'][0, 0], world.woody[places])
    for k, year in enumerate(YEARS):
        monthly, _, start = leaf_balance(values, world.batch([year], [world.forcing(year, places)], places, None), start)
        for stream in monthly:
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
    # The places of a fold did not train: they count as held out.
    np.savez(tmp_path / 'parameters.npz', **fitted)
    fold, training = {**cfg, 'fold': [1, 5]}, T.training_places(cfg, world)
    T.evaluate(fold, tmp_path)
    np.testing.assert_array_equal(places[np.load(tmp_path / 'free_run.npz')['trained']], training[~T.places_of_fold(fold, world.pft[training])])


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
    assert T.load_config(ROOT / cfg['lmip_config']).land_frac_min == 1e-12       # above the 7e-20 that rounding leaves in an ocean cell, below any real share (from 1e-7)
    assert cfg['held_out_from'] == 2020 and cfg['series'] == 5
    assert set(cfg['streams']) == set(T.COMPARED) - {'ET'}                       # the GLEAM product is for scores only
    daily = T.load_fit_config(ROOT / 'config/lmip/gcb2026_leaf_area_fit_daily.yaml')
    differ = {'steps', 'series', 'updates', 'learning_rate', 'start_network', 'restart_dir'}
    assert {k: v for k, v in cfg.items() if k not in differ} == {k: v for k, v in daily.items() if k not in differ}
    for broken in ({**daily, 'series': 2}, {**cfg, 'steps': 'weekly'}, {**cfg, 'steps': 'daily'}, {**cfg, 'streams': {}}, {**cfg, 'streams': {'LAI': 1., 'NBE': 1.}}, {**cfg, 'lr': 1.}, {**cfg, 'fold': [5, 5]}, {k: v for k, v in cfg.items() if k != 'seed'}, {**cfg, 'series': 20}, {**cfg, 'held_out_from': 2024}):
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
        response = NS(surface_mass_flux=jnp.where((t == 1) & (jnp.arange(3) == 1), jnp.nan, 3e-5))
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
        soil_grid: object = None
    monkeypatch.setattr(T, 'step_multilayer_land_with_diagnostics', lambda *a, **k: step(*a, **k))
    monkeypatch.setattr(T, 'make_soil_grid', lambda grid: NS(dz=jnp.array([.5])))
    monkeypatch.setattr(T.observations, 'total_water_storage', lambda state, dz: 1000. * dz[0] * state.theta_soil[:, 0])
    monkeypatch.setattr(T, 'apply_canopy_updater', lambda *a: (NS(FNonVeg=jnp.zeros(3)), None))
    monkeypatch.setattr(T, 'bad_places', lambda tree, n: jnp.isnan(tree[1].surface_mass_flux))
    values = dict(parameters={k: jnp.full(3, getattr(T.CarbonConfig(), k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(3) for k in T.INITIAL_POOLS})
    batch = T.Batch(jnp.arange(4), None, None, Model(T.CarbonConfig()), jnp.zeros(3), 3600., jnp.zeros(4, int),
                    jnp.array([4] + [1] * 11), 2, 1, jnp.array([0., 0., .1]), jnp.zeros((12, 3)))
    start = State(jnp.ones((3, 1)), jnp.full((3, 2), jnp.nan)), Carbon(*(jnp.full(3, 160.) for _ in range(4)))
    monthly, shares, _ = T.forward_year(values, batch, start)
    np.testing.assert_allclose(monthly['GPP'][0], np.array([.75, 1., .75]) * 3 * 86400)
    np.testing.assert_allclose(monthly['TWS'][0], 500.)
    np.testing.assert_allclose(monthly['ET'][0, [0, 2]], 3e-5 * 86400)                             # kg/m2/s -> mm/day
    np.testing.assert_allclose(monthly['biomass'], [[0., 0., .1 / np.log1p(-T.CarbonConfig().tor_wood)]], atol=1e-6)      # no growth holds no wood, and harvest needs some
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
    np.testing.assert_allclose(T.wood_at_rest(before, wood, tor, 365., 0.), growth / 24 / lost(default.tor_wood), rtol=1e-5)
    np.testing.assert_allclose(T.wood_at_rest(before, before, default.tor_wood, 365., 0.), before, rtol=1e-12)     # in balance with all its losses, fires included
    harvest = np.array([.5, .1, 0.])                                                             # growth is what dies and what people take
    np.testing.assert_allclose(24 * lost(default.tor_wood) * T.wood_at_rest(before, wood, tor, 365., harvest) + harvest, growth, rtol=1e-5)


def test_wood_taken_is_the_mean_harvest_of_the_training_years_where_trees_grow(tmp_path):
    import netCDF4
    lat, lon, tree = np.array([-45., 45.]), np.array([0., 180.]), np.array([.5, 1., 0., 1.])
    with netCDF4.Dataset(tmp_path / 'wood.nc', 'w') as ds:
        for name, values in (('year', [2001, 2002, 2003]), ('lat', lat), ('lon', lon)):
            ds.createDimension(name, len(values)); ds.createVariable(name, 'f8', (name,))[:] = values
        for name, amount in (('fuelwood', 30.), ('timber', 50.), ('regrown', 20.)):              # 100 gC/m2 of the cell in 2001, 300 in 2002
            ds.createVariable(name, 'f8', ('year', 'lat', 'lon'))[:] = amount * np.array([1., 3., 99.])[:, None, None] * np.array([[1., 0.], [1., 1.]])
    cover = np.zeros((1, 4, 17)); cover[0, :, 4], cover[0, :, 14] = tree, 1. - tree              # rainforest and grass
    columns = NS(lat=np.deg2rad(np.repeat(lat, 2)), lon=np.deg2rad(np.tile(lon, 2)), woody=tree, gsd=NS(f_land=np.array([[1., 1., 1., .4]]), pft_frac=cover))
    taken = T.wood_taken(dict(harvest_file=tmp_path / 'wood.nc', first_year=2001, held_out_from=2003), columns)
    np.testing.assert_allclose(taken * 365, 1.3 * 200. * np.array([1., 0., 0., 2.5]), rtol=1e-6)


def test_a_batch_holds_the_fires_of_its_years_and_what_belongs_to_its_places(monkeypatch):
    monkeypatch.setattr(T, 'slice_canopy_updater', lambda canopy, index: index)
    ex = object.__new__(T.Experiment)
    ex.n, ex.lat, ex.month, ex.canopy, ex.model = 4, np.arange(4.), np.zeros(2, int), None, dict(fire=np.arange(4.))
    ex.args, ex.cfg, ex.harvest = NS(dt=3600.), dict(remat_chunk_steps=1, kept_blocks=0), 10. * np.arange(4)
    ex.burned_area = {year: year + np.arange(12)[:, None] / 100 + np.arange(4) / 10 for year in (2001, 2002)}
    batch = ex.batch([2002, 2001], [np.zeros((2, 3))] * 2, np.array([3, 0, 2]), None)
    np.testing.assert_allclose(batch.burned_area, np.array([2002.3, 2002., 2002.2, 2001.3, 2001., 2001.2]) + np.arange(12)[:, None] / 100)
    assert batch.harvest.tolist() == [30., 0., 20.] * 2 and batch.model['fire'].tolist() == [3., 0., 2.] * 2


def test_wood_starts_at_the_observed_biomass_where_trees_grow():
    class Carbon(T.NamedTuple):
        C_fol: np.ndarray
        C_wood: np.ndarray
    start = 'state', Carbon(np.arange(4.), np.full(4, 9000.))
    state, carbon = T.start_from_biomass(start, np.array([4000., np.nan, 300., 0.]), np.array([1., 1., 0., .2]))
    assert state == 'state' and carbon.C_wood.tolist() == [4000., 9000., 9000., 0.] and carbon.C_fol.tolist() == [0., 1., 2., 3.]


def test_reader_brings_yield_tower_correction_and_storage_rule_to_their_columns(tmp_path):
    """Two rows of eight columns with four native cells each; every rule bites at another column."""
    import xarray as xr
    lat, lon, everywhere = np.arange(.5, 4.), np.arange(.5, 16.), lambda v: np.full((4, 16), v)
    at = lambda row, column: np.s_[2 * row:2 * row + 2, 2 * column:2 * column + 2]
    month = {k: everywhere(1.) for k in ('LAI', 'ET', 'agb_yan', 'bgb_yan', 'LWE_uncertainty', 'gpp_fluxnet_weight', 'et_fluxnet_weight')}
    month |= dict(SOLR=everywhere(9.), T_mean=everywhere(9.), VPD=everywhere(9.), LWE_normalized=everywhere(7.), gpp_fluxnet=everywhere(np.nan), et_fluxnet=everywhere(np.nan))
    month['et_fluxnet'][1, 0] = 2.1                                                          # one tower among the four cells of a column
    month['gpp_fluxnet'][1, 0] = month['gpp_fluxnet'][1, 8] = 5.                             # the second on irrigated land
    still = {k: everywhere(0.) for k in (*T.DRIVER_PLANT_COVER, 'WATER')} | dict(MAP=everywhere(800.), MAT=everywhere(9.), GRA=everywhere(80.))
    still['GRA'][:2, 2], still['EBF'][:2, 2] = 0., 80.                                       # the west of column 1 is forest
    still['WATER'][at(0, 2)], still['WET'][at(1, 2)], still['MAP'][at(0, 3)], still['MAT'][at(1, 3)] = 10., 10., 2000., 1.
    xr.Dataset({k: (('time', 'lat', 'lon'), v[None]) for k, v in month.items()} | {k: (('lat', 'lon'), v) for k, v in still.items()},
               coords=dict(time=[np.datetime64('2010-01-16')], lat=lat, lon=lon)).to_netcdf(tmp_path / 'driver.nc')
    crops, wet = ('c3ann', 'c4ann', 'c3per', 'c4per', 'c3nfx'), everywhere(0.)
    wet[at(0, 4)] = .4
    for name, prefix, v in (('states', '', everywhere(.1)), ('management', 'irrig_', wet)):  # a fifth of column 4 is irrigated
        xr.Dataset({prefix + c: (('time', 'lat', 'lon'), np.stack([v] * 3)) for c in crops}, coords=dict(lat=lat, lon=lon)).to_netcdf(tmp_path / f'{name}.nc')
    xr.Dataset(dict(fluorescence=(('time', 'lat', 'lon'), everywhere(.1)[None]), soundings=(('time', 'lat', 'lon'), everywhere(99)[None])),
               coords=dict(time=[np.datetime64('2010-01-01')], lat=lat, lon=lon)).to_netcdf(tmp_path / 'tropomi.nc')
    by_plants = np.where(np.array(T.DRIVER_PLANT_COVER) == 'EBF', .3, 0.)[None]                # nothing but forests changes the yield
    network = dict(centre=np.zeros(4), spread=np.ones(4), constant=np.zeros(1), plants=by_plants, inner=np.zeros((1, 4, 2)), shift=np.zeros((1, 2)), outer=np.zeros((1, 2)))
    cfg = dict(fluorescence_file=tmp_path / 'tropomi.nc', driver_file=tmp_path / 'driver.nc', land_use_states=tmp_path / 'states.nc', land_use_management=tmp_path / 'management.nc', held_out_from=853)
    ice, held = np.zeros((1, 16)), np.zeros((4, 16), bool)
    ice[0, 8 + 6], held[3, 3] = .3, True
    ex = NS(lat=np.deg2rad(np.repeat([1., 3.], 8)), lon=np.deg2rad(np.tile(np.arange(1., 16., 2.), 2)), held_towers=held.reshape(-1),
            fluorescence_network=network, gsd=NS(f_land=1 - ice, f_glacier=ice, f_lake=0 * ice))
    read, towers_ok = T.driver_months(cfg, ex)
    got = {k: np.asarray(v.value).reshape(2, 8) for k, v in read('2010-01').items()}
    np.testing.assert_allclose(got['TROPOMI'], .1)
    np.testing.assert_allclose(got['yield'], np.where(np.arange(16).reshape(2, 8) == 1, (np.exp(.8 * .3) + 1) / 2, 1.))
    np.testing.assert_allclose(got['et_fluxnet'][0, 0], 2.5)
    assert np.argwhere(np.isfinite(got['gpp_fluxnet'])).tolist() == [[0, 0]]
    assert np.isnan(got['et_fluxnet']).sum() == 15 and np.flatnonzero(~towers_ok).tolist() == [8 + 1]
    kept = np.ones((2, 8), bool)
    kept[0, 2:5] = kept[1, 2:4] = kept[:, 5:] = False                                         # water, rain, irrigation; wetland, cold; near ice
    np.testing.assert_array_equal(np.isfinite(got['GRACE']), kept)


def test_observations_come_in_calendar_order_at_the_places_asked_for(monkeypatch):
    """Value = stream, year, month and place in one number."""
    names = [*T.COMPARED, 'yield']
    def month(name):
        read = {k: NS(value=1e6 * i + 100. * int(name.replace('-', '')) + np.arange(20)) for i, k in enumerate(names)}
        if name == '2003-07':
            read['biomass'].value[9] = read['yield'].value[4] = np.nan
        return read
    monkeypatch.setattr(T, 'driver_months', lambda cfg, ex: (month, np.arange(20) != 9))
    warmth, cover = np.full((2, 12, 20), 280.), np.zeros((20, 17))              # mean of two years: place 4 is frozen in January, 9 has conifers and one warm month
    warmth[0, 0, 4], warmth[1, 6, 9], cover[9, 1:3] = 260., 300., .2
    ex = NS(weather_months=lambda: (warmth, None), gsd=NS(pft_frac=cover[None]))
    got, towers_ok, light = T.load_observed(dict(held_out_from=2004), ex, [2002, 2003, 2004], np.array([4, 9]))
    leaves = np.isfinite(got['LAI'])
    assert leaves.shape == (3, 12, 2) and not leaves[:, 0, 0].any() and leaves[1:, 1:, 0].all() and leaves[:, 6, 1].all() and leaves[..., 1].sum() == 3
    assert leaves[0, :, 0].tolist() == [False] * 6 + [True] * 6                                     # one MODIS sensor until June 2002
    first = 1e6 * names.index('yield') + 100 * 200307
    assert light.shape == (3, 12, 2) and light[1, 6].tolist() == [0., first + 9] and light[1, 7].tolist() == [first + 104, first + 109]     # 0 where it saw nothing
    assert set(got) == set(T.COMPARED) and towers_ok.tolist() == [True, False]
    for i, k in enumerate(names):
        if k in ('LAI', 'ET', 'gpp_fluxnet', 'et_fluxnet', 'TROPOMI'):
            assert got[k].shape == (3, 12, 2) and got[k][2, 6].tolist() == [1e6 * i + 20040704, 1e6 * i + 20040709]
    i = 1e6 * names.index('biomass')                              # July, mean of the training years only, all of them needed
    assert got['biomass'].shape == (3, 1, 2) and got['biomass'][2, 0, 0] == i + 100 * (200207 + 200307) / 2 + 4 and np.isnan(got['biomass'][:, 0, 1]).all()


def test_leaf_area_counts_where_the_satellite_sees_leaves():
    """Columns: birch, a third conifers, just below the limit of conifers, larch; months at -1, 1, 9 and 11 degrees."""
    cover = np.zeros((4, 17))
    cover[0, 8], cover[1, [1, 2]], cover[2, [1, 2]], cover[3, 3] = 1., [.11, .22], [.1, .19], 1.
    warmth = T.constants.T_freeze + np.array([-1., 1., 9., 11.])[:, None] * np.ones(4)
    assert T.leaves_seen(warmth, cover).T.tolist() == [[False, True, True, True], [False, False, False, True], [False, True, True, True], [False, True, True, True]]


def test_water_storage_loses_its_trend_and_the_mean_of_each_year():
    """Places: seasonal swing with a slow loss; a fast loss; one seen only half a year at a time; a steady one seen in a single year."""
    years, months = 6, np.arange(12)
    t = (np.arange(years)[:, None] + months / 12)[..., None]
    swing = 20. * np.sin(2 * np.pi * months / 12)[None, :, None]
    storage = 1000. + swing - t * np.array([4., 40., 4., 4.])
    storage[4:, :, 0] += 500.                                     # held-out years do not enter the trend
    storage[:, 6:, 2] = np.nan
    storage[0, :, 3], storage[1:, :, 3] = 1000., np.nan
    got = T.storage_targets(storage, np.arange(years) < 4)
    wave = np.sin(2 * np.pi * months / 12)
    slope = np.polyfit(t[:4, :, 0].ravel(), np.tile(20. * wave, 4), 1)[0]                  # a swing leaves a small trend of its own
    np.testing.assert_allclose(got[:, :, 0], np.tile(20. * wave - slope * (months - 5.5) / 12, (years, 1)), atol=1e-9)
    assert np.isnan(got[:, :, 1]).all() and np.isnan(got[:, :, 3]).all()
    assert np.isnan(got[:, 6:, 2]).all() and np.isfinite(got[:, :6, 2]).all()
    np.testing.assert_allclose(got[:, :6, 2].mean(1), 0., atol=1e-9)
    gap = storage.copy(); gap[1, :7, 0] = np.nan                  # five months are too few for a mean of that year
    assert np.isnan(T.storage_targets(gap, np.arange(years) < 4)[1, :, 0]).all()


def test_water_storage_counts_only_where_the_model_has_the_water():
    """Rows of six columns around the globe; each limit is met by one column and broken by another."""
    fine = dict(open_water=np.zeros(30), irrigated=np.zeros(30), rain=np.full(30, 800.), warmth=np.full(30, 12.), glacier=np.zeros(30))
    fine['open_water'][[0, 1]], fine['irrigated'][[2, 3]], fine['rain'][[4, 5]] = (5., 5.1), (5., 5.1), (1500., 1501.)
    fine['open_water'][11], fine['glacier'][[18, 27]] = np.nan, (.2, .01)                   # unknown; third row, first column; too little ice
    fine['warmth'][[8, 9]] = 5., 4.9
    kept = T.storage_places(**fine, rows=5).reshape(5, 6)
    near_ice = [[r, c] for r in (2, 3, 4) for c in (5, 0, 1)]                               # across the seam of the map
    assert sorted(np.argwhere(~kept).tolist()) == sorted([[0, 1], [0, 3], [0, 5], [1, 3], [1, 5], *near_ice])


def test_irrigated_share_of_a_cell_adds_its_crops(tmp_path):
    import xarray as xr
    lat, lon = np.array([10.25, 10.]), np.array([-.25, 0., .25, 179.75])                   # the land-use files run from north to south
    crops, r = ('c3ann', 'c4ann', 'c3per', 'c4per', 'c3nfx'), np.random.default_rng(5)
    area, wet = ({c: r.random((3, 2, 4)) for c in crops} for _ in range(2))
    area['c4per'][2, 0, 1] = np.nan                                                         # sea
    for name, prefix, fields in (('states', '', area), ('management', 'irrig_', wet)):
        xr.Dataset({prefix + c: (('time', 'lat', 'lon'), v) for c, v in fields.items()}, coords=dict(lat=lat, lon=lon)).to_netcdf(tmp_path / f'{name}.nc')
    cfg = dict(land_use_states=tmp_path / 'states.nc', land_use_management=tmp_path / 'management.nc', held_out_from=853)
    got = T.observations.irrigated_share(cfg, np.array([10., 10.25]), np.array([0., .25, 179.75, 359.75])).reshape(2, 4)
    whole = 100 * sum(np.nan_to_num(area[c][2] * wet[c][2]) for c in crops)
    np.testing.assert_allclose(got, whole[::-1][:, [1, 2, 3, 0]])
    with pytest.raises(KeyError):
        T.observations.irrigated_share(cfg, np.array([10.1]), np.array([0.]))


def test_departures_ignore_the_amount_and_the_months_not_seen():
    storage, seen = np.random.default_rng(1).random((2, 12, 3)), np.ones((2, 12, 3), bool)
    seen[1, 4:, 2] = False
    a, b = T.departures(storage, seen), T.departures(storage + 700., seen)
    np.testing.assert_allclose(a, b, atol=1e-12)
    np.testing.assert_allclose(a[1, :, 2], storage[1, :, 2] - storage[1, :4, 2].mean())
    np.testing.assert_allclose(a[0].mean(0), 0., atol=1e-15)


def test_the_first_days_keep_their_solutions_and_the_others_are_solved_again(monkeypatch):
    """Three days of four hours at five places; sin stands for the canopy solve."""
    days, hours, n = 3, 4, 5
    def step(state, forcing, model, *a, carbon_state, **kw):
        root = checkpoint_name(jnp.sin(carbon_state.C_fol), T.ROOT)
        zero = jnp.zeros(n)
        return (state, NS(surface_mass_flux=zero), carbon_state._replace(C_fol=carbon_state.C_fol + root ** 2),
                NS(held=zero > 0, fallback=zero > 0, fallback_rejected=zero > 0, gpp=zero))
    class State(T.NamedTuple):
        theta_soil: jnp.ndarray
        canopy_x: jnp.ndarray
    class Model(T.NamedTuple):
        carbon: object
        soil_grid: object = None
    monkeypatch.setattr(T, 'step_multilayer_land_with_diagnostics', step)
    monkeypatch.setattr(T, 'make_soil_grid', lambda grid: NS(dz=None))
    monkeypatch.setattr(T.observations, 'total_water_storage', lambda state, dz: jnp.zeros(n))
    monkeypatch.setattr(T, 'apply_canopy_updater', lambda *a: (NS(FNonVeg=jnp.zeros(n)), None))
    monkeypatch.setattr(T, 'bad_places', lambda tree, n: jnp.zeros(n, bool))
    carbon = T.CarbonConfig()
    values = dict(parameters={k: jnp.full(n, getattr(carbon, k)) for k in T.PARAMETERS}, initial={k: jnp.zeros(n) for k in T.INITIAL_POOLS})
    batch = T.Batch(jnp.zeros((days * hours, n)), None, None, Model(carbon), jnp.zeros(n), 3600., jnp.zeros(days * hours, int),
                    jnp.array([days * hours] + [1] * 11), hours, 0, 0., jnp.zeros((12, n)))
    start = State(jnp.ones((n, 1)), jnp.zeros((n, 6))), init_carbon_state((n,), carbon)
    slopes = {}
    for kept, solved in ((0, 2), (2, 3), (3, 1), (240, 1)):                    # times each solve stands in the program, both parts of the year together
        slope = jax.grad(lambda v: T.misfit(v, batch._replace(kept_blocks=kept), start, dict(LAI=jnp.ones((12, n))), dict(LAI=jnp.ones(n)), None)[0])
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
    names = ('lmip.yaml', 'driver.nc', 'tropomi.nc', 'network.npz', 'states.nc', 'management.nc', 'harvest.nc', 'burned.nc', 'surface.nc', 'co2.txt', 'restart_2001_d000h00.npz', 'lmip_biophys.monthly.2001.nc', 'lmip_biophys.daily.2001.nc', 'start.eqx', 'weather/tmp.nc',
             'once/lmip_biophys.monthly.2001.nc', 'twice/lmip_biophys.monthly.2001.nc', 'wide/lmip_biophys.monthly.2001.nc')
    for name in names:
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(name)
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(T, 'load_config', lambda path: NS(
        surfdata=dict(path=tmp_path / 'surface.nc'), forcing=dict(co2_file=tmp_path / 'co2.txt', burned_area_file=tmp_path / 'burned.nc', data_dir=tmp_path / 'weather')))
    cfg = dict(lmip_config=str(tmp_path / 'lmip.yaml'), driver_file=str(tmp_path / 'driver.nc'), fluorescence_file=str(tmp_path / 'tropomi.nc'),
               fluorescence_network=str(tmp_path / 'network.npz'), restart_dir=str(tmp_path),
               land_use_states=str(tmp_path / 'states.nc'), land_use_management=str(tmp_path / 'management.nc'),
               harvest_file=str(tmp_path / 'harvest.nc'), start_network=str(tmp_path / 'start.eqx'), steps='daily', first_year=2001, held_out_from=2002,
               leaf_area_runs=[str(tmp_path / 'once'), str(tmp_path / 'twice')], stomata_run=str(tmp_path / 'wide'))
    seen = [T.identity(cfg).tobytes()]
    for name in names:
        (tmp_path / name).write_text('another content')
        seen.append(T.identity(cfg).tobytes())
    assert len(set(seen)) == len(names) + 1
    assert T.identity(cfg).tobytes() == seen[-1]


def monthly_file(folder, year, parameters, rule={}, **fields):
    """Monthly means of a run with the file ``parameters`` on the grid of two by four columns, in the same weather whatever the run."""
    import hashlib
    import xarray as xr
    fields = dict(T_air=np.full((12, 8), 270. + year - 2000), precip=np.full((12, 8), 2e-5)) | fields
    xr.Dataset({k: (('time', 'lat', 'lon'), v.reshape(12, 2, 4)) for k, v in fields.items()} | dict(n_steps=('time', 24. * np.array(T.observations.DAYS_IN_MONTH))),
               coords=dict(time=np.arange(12.), lat=[-20., 60.], lon=[0., 90., 180., 270.]),
               attrs=dict(year_label=str(year), tape_average='mean', dt=3600., carbon_parameters=f'{parameters} md5 {hashlib.md5(parameters.read_bytes()).hexdigest()}', **rule)
               ).to_netcdf(folder / f'lmip_biophys.monthly.{year}.nc')


def daily_world(tmp_path, share='half_share_lai'):
    """An experiment in daily steps at five of eight columns (one without plants), whose hourly run used other leaf traits than the default
    and the rule for the share of the leaves that ``share`` belongs to."""
    import hashlib
    import xarray as xr
    from legoesm.land.carbon import CarbonConfig
    from legoesm.land.carbon.fire import clm5_fire_params
    rng, n, place = np.random.default_rng(0), 8, np.array([1, 2, 4, 5, 6])
    ex = object.__new__(T.DailyExperiment)
    ex.crowding = rng.uniform(-.4, 1.5, (12, n))
    south_north, west_east = np.array([-20., 60.]), np.array([0., 90., 180., 270.])
    ex.n, ex.lat, ex.lon = n, jnp.deg2rad(np.repeat(south_north, 4)), jnp.deg2rad(np.tile(west_east, 2))
    ex.vegetated, ex.cover = np.isin(np.arange(n), place), np.where(np.arange(n) == 5, 0., 1.)
    ex.cfg = dict(restart_dir=str(tmp_path), first_year=2001, held_out_from=2003)
    fire = clm5_fire_params(np.where(np.isin(np.arange(17), (4, 14)), .5, 0.) * np.ones((n, 1)), np.full(n, .4))
    ex.model, ex.harvest, ex.burned_area = NS(carbon=CarbonConfig(scheme='differland', leaf_allocation='by_leaf_area', fire=fire)), np.full(n, .02), {y: np.where(np.arange(12)[:, None] == y - 1995, .1, 0.) * np.ones(n) for y in (2001, 2002)}
    np.savez(tmp_path / 'run.npz', place=place, lat=np.rad2deg(ex.lat[place]), lon=np.rad2deg(ex.lon[place]), leaf_capacity_scale=np.linspace(.6, 1.4, 5), stomatal_slope_scale=np.linspace(1.3, .7, 5), **{share: np.full(5, .3)})
    shape, factor = (365, 2, 4), lambda kelvin: np.exp(CarbonConfig().Q10_exp * (kelvin - CarbonConfig().T_ref_ra))
    light = np.full(shape, .6)
    light[0, 0, 1], light[1, 0, 1] = 0., 1.                                  # a day without sun and one without night
    stamp = hashlib.md5((tmp_path / 'run.npz').read_bytes()).hexdigest()
    rule = {} if share == 'f_fol' else dict(leaf_allocation='by_leaf_area')
    for year in (2002, 2001):
        run = dict(LAI=rng.uniform(.5, 5., shape) * ex.cover.reshape(2, 4), GPP=rng.uniform(1., 9., shape) * ex.cover.reshape(2, 4), sunlit=light, precip=np.full(shape, 2e-5),
                   respiration_warmth=light * factor(300.) + (1 - light) * factor(290.), respiration_warmth_sunlit=light * factor(300.))
        xr.Dataset({k: (('time', 'lat', 'lon'), v) for k, v in run.items()} | dict(n_steps=('time', np.full(365, 24.))), coords=dict(time=np.arange(365.), lat=south_north, lon=west_east),
                   attrs=dict(year_label=str(year), tape_average='mean', dt=3600., carbon_parameters=f"{tmp_path / 'run.npz'} md5 {stamp}",
                              **rule)).to_netcdf(tmp_path / f'lmip_biophys.daily.{year}.nc')
    # Water of the same run and of three others: few leaves, more leaves, few leaves with a larger stomatal slope.
    few = rng.uniform(.5, 2., (12, 8)) * ex.cover
    for folder, lai, slope in (('.', 1.3 * few, None), ('few', few, 1.), ('more', 2 * few, 1.), ('wide', few, 1.5)):
        (tmp_path / folder).mkdir(exist_ok=True)
        file = tmp_path / folder / ('run.npz' if slope is None else 'fit.npz')
        if slope is not None:
            np.savez(file, place=place, lat=np.rad2deg(ex.lat[place]), lon=np.rad2deg(ex.lon[place]), leaf_capacity_scale=np.full(5, 1.1), stomatal_slope_scale=slope * np.linspace(.8, 1.2, 5))
        for year in (2001, 2002):
            monthly_file(tmp_path / folder, year, file, rule=rule if folder == '.' else {}, LAI=lai, ET=rng.uniform(1., 3., (12, 8)), water_storage=rng.uniform(400., 500., (12, 8)))
    ex.cfg |= dict(leaf_area_runs=[str(tmp_path / 'few'), str(tmp_path / 'more')], stomata_run=str(tmp_path / 'wide'))
    pools = init_carbon_state((5,), ex.model.carbon)._replace(C_fol=jnp.linspace(60., 200., 5), C_wood=jnp.full(5, 9000.))
    return ex, place, {k: v.reshape(-1, n)[:, place] for k, v in run.items()}, (None, pools)


@pytest.mark.parametrize('share', ['half_share_lai', 'reserve_share', 'f_fol'])
def test_daily_steps_take_photosynthesis_and_warmth_from_the_hourly_run(tmp_path, share):
    import xarray as xr
    ex, place, run, _ = daily_world(tmp_path, share)
    potential, light, ground, rain, _ = ex.forcing(2001, place)
    capacity, slope = np.linspace(.6, 1.4, 5), np.linspace(1.3, .7, 5)
    absorbed, crowding = -np.expm1(-.5 * run['LAI']), np.repeat(ex.crowding[:, place], T.observations.DAYS_IN_MONTH, axis=0)
    np.testing.assert_allclose(potential * absorbed / (1 + crowding * absorbed) * capacity ** .65 * slope ** .08, run['GPP'], rtol=1e-6)
    np.testing.assert_array_equal(light, run['sunlit'])
    np.testing.assert_allclose(ground[2:], np.array([300., 290.])[None, :, None] * np.ones((363, 2, 5)), rtol=1e-12)
    np.testing.assert_allclose(ground[:2, :, 0], [[290., 290.], [300., 300.]], rtol=1e-12)                          # without sun or night both parts have the day's
    assert rain.shape == (365, 5) and np.all(potential[:, 3] == 0) and np.all(np.delete(potential, 3, 1) > 0)       # the fourth place has no plants
    with open(tmp_path / 'run.npz', 'ab') as f: f.write(b' ')
    with pytest.raises(ValueError, match='not the one that the run of 2001 used'):
        ex.forcing(2001, place)
    other = xr.load_dataset(tmp_path / 'lmip_biophys.daily.2002.nc')
    for wrong in (dict(), dict(year_label='2003', tape_average='inst'), dict(year_label='2003', dt=1800.)):          # another year, moments, half of the hours
        other.assign_attrs(wrong).to_netcdf(tmp_path / 'lmip_biophys.daily.2003.nc')
        with pytest.raises(ValueError, match='not the means of all of 2003'):
            ex.forcing(2003, place)
    ex.lon = ex.lon[::-1]
    with pytest.raises(ValueError, match='on the grid of the fit'):
        ex.forcing(2001, place)


def test_evaporation_and_water_storage_answer_leaves_and_stomata_as_in_the_hourly_runs(tmp_path):
    import xarray as xr
    ex, place = daily_world(tmp_path)[:2]
    run, few, more, wide = ({k: v[:, place] for k, v in zip(('ET', 'water_storage', 'LAI'), ex.run_means('monthly', 2002, 'ET', 'water_storage', 'LAI', folder=f)[0])}
                            for f in (None, *ex.cfg['leaf_area_runs'], ex.cfg['stomata_run']))
    slope = np.linspace(1.3, .7, 5)                                          # of the run that gives the potential
    def moved(lai, slope):
        return T.water_of_year(ex.water(2002, place), jnp.asarray(lai), jnp.asarray(slope))
    for a, b in zip(moved(run['LAI'], slope), (run['ET'], run['water_storage']), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-12)
    ex.cfg['restart_dir'] = ex.cfg['leaf_area_runs'][0]                      # exact at the three runs that tell the answers
    plants = np.arange(5) != 3                                               # the fourth place has no plants: nothing answers leaves
    for lai, factor, want in ((more['LAI'], 1., more), (few['LAI'], 1.5, wide)):
        for a, k in zip(moved(lai, factor * np.linspace(.8, 1.2, 5)), ('ET', 'water_storage'), strict=True):
            np.testing.assert_allclose(np.asarray(a)[:, plants], want[k][:, plants], rtol=1e-12)
            assert np.all(np.isfinite(a))
    path = tmp_path / 'wide/lmip_biophys.monthly.2002.nc'
    whole = xr.load_dataset(path)
    for other in (whole.assign_attrs(burned_area='none'), whole.assign(T_air=whole.T_air + 1.), whole.assign(LAI=1.1 * whole.LAI)):
        other.to_netcdf(path)
        with pytest.raises(ValueError, match='larger stomatal slope alone in 2002'):
            ex.water(2002, place)
    whole.assign(ET=whole.ET.where((whole.lat > 0) | (whole.lon != 90.))).to_netcdf(path)
    with pytest.raises(ValueError, match='of every place in 2002 are needed'):
        ex.water(2002, place)
    for name, factor in (('leaf_capacity_scale', 1.01), ('stomatal_slope_scale', .5)):                               # another trait as well, or a smaller slope
        with np.load(tmp_path / 'wide/fit.npz') as f:
            fit = {**f, name: factor * f[name]}
        np.savez(tmp_path / 'wide/other.npz', **fit)
        monthly_file(tmp_path / 'wide', 2002, tmp_path / 'wide/other.npz', **{k: np.asarray(whole[k]).reshape(12, 8) for k in ('LAI', 'ET', 'water_storage')})
        with pytest.raises(ValueError, match='larger stomatal slope alone in 2002'):
            ex.water(2002, place)
    path = tmp_path / 'lmip_biophys.monthly.2002.nc'
    ex.cfg['restart_dir'] = str(tmp_path)
    run = xr.load_dataset(path)
    run.assign(precip=1.1 * run.precip).to_netcdf(path)
    with pytest.raises(ValueError, match='restart_dir: its run had other weather in 2002'):
        ex.water(2002, place)


def test_the_crowding_of_the_leaves_comes_from_the_calendar_months_of_two_runs(tmp_path):
    """Means of the training years, leaf area of the plant-covered part; a pair that differs in anything else in one year is refused."""
    import xarray as xr
    from legoesm.land.carbon.daily_year import leaf_crowding
    ex, rng, shape = daily_world(tmp_path)[0], np.random.default_rng(5), (2, 12, 8)
    ex.cover, ex.vegetated = np.where(np.arange(8) == 5, 0., .8), np.isin(np.arange(8), (1, 2, 4, 5, 6))                       # 5: a main plant type that covers nothing
    lai, gpp = rng.uniform(.3, 3., shape[1:]) * ex.cover, rng.uniform(1., 5., shape)
    runs = {'once': (gpp, lai), 'twice': (gpp * rng.uniform(1., 1.6, shape), 2 * lai)}
    for name, (g, a) in runs.items():
        (tmp_path / name).mkdir()
        for k, year in enumerate((2001, 2002)):
            xr.Dataset(dict(GPP=(('time', 'lat', 'lon'), g[k].reshape(12, 2, 4)), LAI=(('time', 'lat', 'lon'), a.reshape(12, 2, 4)), T_air=(('time', 'lat', 'lon'), np.full((12, 2, 4), 280. + k)),
                            precip=(('time', 'lat', 'lon'), np.full((12, 2, 4), 2e-5)), n_steps=('time', 24. * np.array(T.observations.DAYS_IN_MONTH))),
                       coords=dict(time=np.arange(12.), lat=[-20., 60.], lon=[0., 90., 180., 270.]),
                       attrs=dict(year_label=str(year), tape_average='mean', dt=3600., carbon_parameters=f'/{name}/fit.npz md5 0a1b')).to_netcdf(tmp_path / name / f'lmip_biophys.monthly.{year}.nc')
    ex.cfg = {**ex.cfg, 'leaf_area_runs': [str(tmp_path / name) for name in runs]}
    found, plants = ex.leaf_crowding(), np.arange(8) != 5
    want = leaf_crowding(gpp.mean(0), lai / .8, runs['twice'][0].mean(0), 2 * lai / .8)
    np.testing.assert_allclose(found[:, plants], np.asarray(want)[:, plants], rtol=1e-12)
    assert found.shape == (12, 8) and np.all(found[:, 5] == 0) and (abs(found) > .1).mean() > .5
    once, twice = ex.cfg['leaf_area_runs']
    ex.cfg['leaf_area_runs'] = [twice, once]
    with pytest.raises(ValueError, match='first of the run with fewer leaves'):
        ex.leaf_crowding()
    ex.cfg['leaf_area_runs'] = [once, twice]
    paths = [tmp_path / f'twice/lmip_biophys.monthly.{year}.nc' for year in (2001, 2002)]
    before, whole = (xr.load_dataset(path) for path in paths)
    path = paths[1]
    for other in (whole.assign_attrs(carbon_parameters='/twice/fit.npz md5 2c3d'), whole.assign_attrs(burned_area='none'), whole.assign(T_air=before.T_air)):
        other.to_netcdf(path)
        with pytest.raises(ValueError, match='same weather, settings and carbon parameters in 2002'):
            ex.leaf_crowding()
    whole.assign(GPP=whole.GPP.where((whole.lat > 0) | (whole.lon != 90.))).to_netcdf(path)                                    # nothing at a place with plants
    with pytest.raises(ValueError, match='of every place are needed'):
        ex.leaf_crowding()


def test_the_climate_of_the_years_of_the_fit_comes_from_the_runs_monthly_files(tmp_path):
    import xarray as xr
    ex = object.__new__(T.Experiment)
    ex.cfg, ex.n, ex.vegetated = dict(restart_dir=str(tmp_path), first_year=2001, held_out_from=2003), 8, np.arange(8) != 3
    ex.lat, ex.lon = jnp.deg2rad(np.repeat([-20., 60.], 4)), jnp.deg2rad(np.tile([0., 90., 180., 270.], 2))
    air, rain = np.random.default_rng(1).uniform(260., 300., (2, 12, 2, 4)), np.random.default_rng(2).uniform(1e-6, 1e-4, (2, 12, 2, 4))
    for y in (2001, 2002):
        xr.Dataset(dict(T_air=(('time', 'lat', 'lon'), air[y - 2001]), precip=(('time', 'lat', 'lon'), rain[y - 2001]), n_steps=('time', 24. * np.asarray(T.observations.DAYS_IN_MONTH))), coords=dict(time=np.arange(12.), lat=[-20., 60.], lon=[0., 90., 180., 270.]),
                   attrs=dict(year_label=str(y), tape_average='mean', dt=3600., carbon_parameters='default')).to_netcdf(tmp_path / f'lmip_biophys.monthly.{y}.nc')
    warmth, water = ex.weather_months()
    np.testing.assert_array_equal(warmth, air.reshape(2, 12, 8))
    np.testing.assert_allclose(water, 86400. * rain.reshape(2, 12, 8), rtol=1e-12)                                  # mm a day
    np.testing.assert_array_equal(ex.climate(), T.climate_predictors(warmth, water, ex.vegetated))


def test_a_year_in_daily_steps_gives_the_streams_and_their_slopes(tmp_path):
    ex, place, _, start = daily_world(tmp_path)
    batch = ex.batch([2001, 2002], [ex.forcing(y, place) for y in (2001, 2002)], place, None)
    start = jax.tree.map(lambda a: jnp.concatenate((a, a)), start)
    values = dict(parameters={k: jnp.full(10, float(getattr(T.CarbonConfig(), k))) for k in T.PARAMETERS},
                  initial={k: jnp.where(jnp.arange(10) < 5, .2, 0.) for k in T.INITIAL_POOLS})
    monthly, shares, (state, end) = T.run_year(values, batch, start)
    assert state is None and set(monthly) == set(T.COMPARED.values()) and monthly['LAI'].shape == monthly['GPP'].shape == (12, 10) and monthly['biomass'].shape == (1, 10)
    assert all(np.all(np.asarray(v) == 0) for v in shares.values())
    assert np.all(monthly['LAI'][0, [0, 1, 2, 4]] > monthly['LAI'][0, [5, 6, 7, 9]]) and np.all(np.asarray(monthly['LAI'])[:, [3, 8]] == 0)
    for name, water in zip(('ET', 'TWS'), T.water_of_year(batch.water, monthly['LAI'], values['parameters']['stomatal_slope_scale']), strict=True):
        np.testing.assert_allclose(monthly[name], water, rtol=1e-12)                                                # with the fit's own leaves and stomata
    one = T.run_year(jax.tree.map(lambda v: v[5:], values), ex.batch([2002], [ex.forcing(2002, place)], place, None), jax.tree.map(lambda a: a[5:], start))
    np.testing.assert_allclose(one[0]['GPP'], monthly['GPP'][:, 5:], rtol=1e-12)                                    # years side by side do not touch each other
    config = T.CarbonConfig()
    before, after = start[1].C_wood[5:], end.C_wood[5:]
    np.testing.assert_allclose(monthly['biomass'][0, 5:], T.wood_at_rest(before, after, config.tor_wood, 365., .02), rtol=1e-12)
    observed = dict(LAI=1.3 * monthly['LAI'], biomass=.8 * monthly['biomass'], TROPOMI=.05 * monthly['GPP'].at[:6].set(jnp.nan),
                    et_fluxnet=1.1 * monthly['ET'], GRACE=.7 * (monthly['TWS'] - monthly['TWS'].mean(0)).at[3].set(jnp.nan))
    weight, light = {k: jnp.full(10, w) for k, w in dict(LAI=1., biomass=1e-7, TROPOMI=30., et_fluxnet=1., GRACE=1e-3).items()}, jnp.full((12, 10), .06)
    # Two years in a row: the second begins where the first ended, and with those pools as they are.
    rows = [(batch, observed, weight, light), (ex.batch([2002, 2001], [ex.forcing(y, place) for y in (2002, 2001)], place, None), observed, weight, light)]
    misfit = eqx.filter_jit(T.misfit_in_a_row)
    total, (each, _, ends) = misfit(values, rows, start)
    np.testing.assert_allclose(total, sum(np.sum(e) for e in each.values()), rtol=1e-12)
    assert all(e.shape == (2, 10) for e in each.values())
    second = T.run_year({**values, 'initial': {k: jnp.zeros(10) for k in T.INITIAL_POOLS}}, rows[1][0], (state, end))[2]
    np.testing.assert_allclose(ends[1][1].C_wood, second[1].C_wood, rtol=1e-12)
    assert all(e.min() > 0 for k, e in each.items() if k in ('et_fluxnet', 'GRACE'))
    for group, name in (('parameters', 'leaf_lifespan'), ('parameters', 'half_share_lai'), ('parameters', 'leaf_capacity_scale'), ('parameters', 'stomatal_slope_scale'), ('initial', 'C_fol')):
        moved = lambda h: {**values, group: {**values[group], name: values[group][name] + h}}  # noqa: B023
        error = lambda h: float(misfit(moved(h), rows, start)[0])  # noqa: B023
        slope = T.misfit_gradient(values, rows, start)[1][group][name]
        assert np.all(np.asarray(slope)[[0, 1, 2, 4]] != 0)
        np.testing.assert_allclose(slope.sum(), (error(1e-5) - error(-1e-5)) / 2e-5, rtol=1e-5)


def test_places_shared_out_over_devices_get_the_same_slopes(tmp_path):
    """Five places on a machine with seven devices: five of them take one each.  In a process of its own, because JAX counts its devices once."""
    code = """
import sys
from pathlib import Path
import jax, numpy as np
import test_fit_land_carbon as here
T = here.T
ex, place, _, start = here.daily_world(Path(sys.argv[1]))
values = lambda x: dict(parameters={k: np.full(5, x * getattr(T.CarbonConfig(), k)) for k in T.PARAMETERS}, initial={k: np.linspace(-.2, .2, 5) for k in T.INITIAL_POOLS})
seen = dict(LAI=np.full((12, 5), 2.), biomass=np.full((1, 5), 9000.), TROPOMI=np.where(np.arange(12)[:, None] > 4, .4, np.nan) * np.ones(5), GRACE=np.sin(np.arange(12.))[:, None] * np.ones(5))
rows = [(ex.batch([y], [ex.forcing(y, place)], place, None), seen, dict(LAI=np.ones(5), biomass=np.full(5, 1e-7), TROPOMI=30., GRACE=1e-3), np.full((12, 5), .06)) for y in (2001, 2002)]
gradient, laid_out = T.shared_out(values(1.), rows, start)
assert len(jax.devices()) == 7 and all([part.data.shape for part in batch.potential.addressable_shards] == [(365, 1)] * 5 for batch, *_ in laid_out)
for x in (1., 1.1):
    (_, aux), slopes = gradient(values(x), laid_out, start)
    (_, plain_aux), plain = T.misfit_gradient(values(x), rows, start)
    assert np.all(np.asarray(plain['initial']['C_fol'])[[0, 1, 2, 4]] != 0)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-12), (aux, slopes), (plain_aux, plain))
"""
    env = {**os.environ, 'JAX_PLATFORMS': 'cpu', 'XLA_FLAGS': '--xla_force_host_platform_device_count=7', 'PYTHONPATH': os.pathsep.join([str(Path(__file__).parent), *sys.path])}
    run = subprocess.run([sys.executable, '-c', code, str(tmp_path)], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-3000:]


def test_a_fit_starts_from_the_network_of_another_one(cfg, tmp_path, monkeypatch):
    """But not from one whose outputs were other parameters, or that was trained in other years or at other places, some of which would count as held out."""
    T.train({**cfg, 'learning_rate': .03}, tmp_path / 'first')
    again = {**cfg, 'updates': 1, 'learning_rate': 1e-12, 'start_network': str(tmp_path / 'first/network.eqx')}
    T.train(again, tmp_path / 'second')
    for other in (dict(seed=9), dict(held_out_from=2005)):
        with pytest.raises(ValueError, match='in other years or at other places'):
            T.train({**again, **other}, tmp_path / 'third')
    a, b = (np.load(tmp_path / k / 'parameters.npz') for k in ('first', 'second'))
    for k in T.PARAMETERS:
        np.testing.assert_allclose(b[k], a[k], rtol=1e-7, err_msg=k)
        assert np.abs(a[k] / getattr(T.CarbonConfig(), k) - 1).max() > 1e-3
    monkeypatch.setattr(T, 'PARAMETERS', T.PARAMETERS[::-1])
    with pytest.raises(ValueError, match='trained for other parameters'):
        T.train(again, tmp_path / 'third')


def test_climate_predictors_are_standardised_over_the_vegetated_columns():
    season = np.cos(2 * np.pi * (np.arange(12) - 6.5) / 12)[:, None]
    warmth = np.stack([T.constants.T_freeze + np.array([-10., 5., 25., 99.]) + np.array([20., 10., 1., 0.]) * season + d for d in (-1., 1.)])
    rain = np.tile(np.array([1., 2., 8., 0.]) * (1. + np.array([0., .5, .9, 0.]) * season), (2, 1, 1))
    x = T.climate_predictors(warmth, rain, np.array([True, True, True, False]))
    assert x.shape == (4, 6) and np.isfinite(x).all()
    np.testing.assert_allclose(x[:3].mean(0), 0., atol=1e-12)
    np.testing.assert_allclose(x[:3].std(0), 1., rtol=1e-12)
    assert np.all(np.diff(x[:3, [0, 1, 3, 5]], axis=0) > 0)              # warmer, milder winter, wetter, longer season from place to place
    world = World(None)                                                    # and the network gets the climate of the place, beside its position and plant type
    known = T.predictors(world, world.climate(), np.array([2, 5]), np.array([0, 1]))
    np.testing.assert_array_equal(known, jnp.concatenate((T.static_predictors(world.lat[jnp.array([2, 5])], world.lon[jnp.array([2, 5])], jnp.array([0, 1]), 2), world.climate()[[2, 5]]), axis=1))
