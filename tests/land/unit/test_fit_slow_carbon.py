"""Second stage of the land carbon fit: turnover of wood and soil from maps of their stocks."""
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/run'))
_spec = importlib.util.spec_from_file_location('fit_slow_carbon', ROOT / 'scripts/run/fit_slow_carbon.py')
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

from legoesm.land.carbon.config import CarbonConfig
from legoesm.land.carbon.global_init import with_fitted_parameters
from legoesm.land.carbon.slow_pools import TAPE, slow_flows

TYPES = np.array([4, 6, 14])


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


def world(n=60, years=40):
    """Places of three plant types with their own flows; a third of them loses half its wood and becomes grass in year 20."""
    r = np.random.default_rng(0)
    kind = TYPES[np.arange(n) % 3]
    pools = {'C_wood': 9000., 'C_som_active': 300., 'C_som_slow': 4000., 'C_som_passive': 6000.}
    loss = {'wood_litter': 1., 'wood_deficit_draw': .1, 'wood_fire': .05, 'a_wood': 1.2, 'lit_to_som': .5, 'som_active_fire': .01,
            'som_active_loss': .8, 'som_slow_loss': .25, 'som_passive_loss': .06}
    tape = {k: v * r.uniform(.8, 1.2, (2, n)) for k, v in (pools | loss).items()}
    assert set(tape) == set(TAPE)
    by_year = np.tile(kind, (years, 1))
    left = np.ones((years, n))
    cut = np.arange(n) % 9 == 0
    by_year[20:, cut], left[20, cut] = 14, .5
    history = S.History(slow_flows(tape), np.linspace(0., 1., years), left, np.full((1 + years, n), 30.), by_year, np.full(n, 800.),
                        np.where(np.arange(years) >= 30, .1, 0.))
    leaf = sys.modules.get('fit_land_carbon') or __import__('fit_land_carbon')
    lat, lon = np.radians(r.uniform(-60, 70, n)), np.radians(r.uniform(0, 360, n))
    return history, leaf.static_predictors(lat, lon, jnp.asarray(S.first_plants(by_year)), 17), kind


def test_true_factors_are_found_and_hold_at_places_left_out():
    history, predictors, kind = world()
    truth = jnp.ones(17).at[TYPES].set([2., .7, 1.4]), jnp.ones(17).at[TYPES].set([.6, 1.5, .5]), jnp.ones(17).at[TYPES].set([1., .8, 2.])
    table = [jnp.tile(t[kind][:, None], (1, 17)) for t in truth]
    observed = {k: np.asarray(v) for k, v in S.stocks(*table, history, CarbonConfig()).items()}
    out = np.arange(len(kind)) % 10 == 3
    area = np.ones(len(kind))
    fit, log, networks = S.train(history, predictors, {k: np.where(out, np.nan, v) for k, v in observed.items()}, area, CarbonConfig(), seed=1, n_type=17, updates=800)
    assert log[-1] < .02 * log[0]
    assert len(fit) == 3
    for f, again in zip(fit, S.factors(*networks, predictors, 17), strict=True):                 # what main keeps for other grids
        np.testing.assert_array_equal(f, again)
    for f in fit:
        np.testing.assert_allclose(f[:, 0], 1.)
    before, after = (S.score(S.stocks(*f, history, CarbonConfig()), observed, area, out) for f in ((jnp.ones_like(fit[0]),) * 3, fit))
    for name in S.ERRORS:
        assert after[name]['places'] == out.sum()
        assert after[name]['log_rmse'] < .06 < .25 < before[name]['log_rmse'], (name, before, after)


def test_the_factors_of_a_place_outlast_its_plants():
    """Else the stocks under today's crops are explained by crops whose soil keeps carbon for long, and new fields gain carbon."""
    history, predictors, kind = world(n=9)
    np.testing.assert_array_equal(S.first_plants(history.kind), kind)         # not the grass of the places that lose their trees
    np.testing.assert_array_equal(S.first_plants(np.array([[0, 0, 4], [0, 0, 13], [0, 15, 0], [0, 13, 0]])), [0, 15, 4])
    changing = np.array([[0, 4], [15, 4]])                                                       # one of 71,254 places of a half-degree map
    np.testing.assert_array_equal(S.first_plants(changing), [15, 4])
    S.refuse_plants_in_one_of_the_first_two_years(changing[:, 1:])
    with pytest.raises(ValueError, match='only one of the first two years'):                     # the fit itself cannot take it
        S.refuse_plants_in_one_of_the_first_two_years(changing)
    net = S.init_dense_mlp(predictors.shape[-1], 3, 32, 3, key=jax.random.PRNGKey(0))
    trained = S.init_dense_mlp(predictors.shape[-1], 3, 32, 3, key=jax.random.PRNGKey(1))
    for f in S.factors(trained, net, predictors, 17):
        assert f.shape == (9, 17) and np.ptp(f[:, 1]) > .01
        np.testing.assert_allclose(f[:, 1:], np.tile(f[:, 1:2], (1, 16)), rtol=1e-12)
        np.testing.assert_allclose(f[:, 0], 1.)


def test_every_year_uses_the_factors_of_its_plant_type():
    history, _, kind = world(n=18)
    one = np.ones((18, 17))
    grass = one.copy()
    grass[:, 14] = 3.
    before, after = (S.stocks(f, one, one, history, CarbonConfig())['biomass'] - 800. for f in (one, grass))
    always, cut = kind == 14, np.arange(18) % 9 == 0
    assert not np.any(always & cut)
    np.testing.assert_allclose(after[~always & ~cut], before[~always & ~cut], rtol=1e-12)
    # Grass from the first year on: near a third of the wood.  From year 20 on: the wood of the trees is still going.
    assert np.all(after[always] < .45 * before[always])
    assert np.all((.45 * before[cut] < after[cut]) & (after[cut] < .95 * before[cut]))


def test_factors_start_at_one_and_stay_inside_the_declared_bounds():
    _, predictors, _ = world(n=9)
    net = S.init_dense_mlp(predictors.shape[-1], 3, 32, 3, key=jax.random.PRNGKey(0))
    unit = S.factors(net, net, predictors, 17)
    assert len(unit) == 3
    for f in unit:
        np.testing.assert_allclose(f, 1., rtol=1e-12)
    # One output of the network, one factor.
    head = net[1]
    for i in range(3):
        moved = net[0], S.eqx.tree_at(lambda l: l.bias, head, head.bias.at[i].add(.5))
        now = S.factors(moved, net, predictors, 17)
        assert [bool(np.any(np.abs(f - 1.) > 1e-3)) for f in now] == [j == i for j in range(3)]
    far = jax.tree.map(lambda a: 40. * a if hasattr(a, 'shape') else a, net)
    wood, soil, litter = S.factors(far, net, predictors, 17)
    default, spec = CarbonConfig(), S.__param_spec__['CarbonConfig']['params']
    to_soil = litter * default.decomp_rate
    for name, value in (('tor_wood', wood * default.tor_wood), ('tor_som_slow', soil * default.tor_som_slow), ('tor_som_passive', soil * default.tor_som_passive),
                        ('decomp_rate', to_soil), ('tor_litter', default.decomp_rate + default.tor_litter - to_soil)):
        low, high = spec[name]['bounds']
        assert np.all((low * (1 - 1e-12) <= value) & (value <= high * (1 + 1e-12))), name
    assert all(np.all(np.abs(f[:, 1:] - 1.) > .1) for f in (wood, soil, litter)), 'pushed to the bounds'


def test_unobserved_places_have_no_say_and_a_floor_limits_small_stocks():
    observed = {'biomass': jnp.array([np.nan, 0., 1000.]), 'soil': jnp.array([5000., np.nan, 0.])}
    r = S.residuals({'biomass': jnp.array([7., 500., 1000.]), 'soil': jnp.array([5000., 9., 1000.])}, observed)
    np.testing.assert_allclose(r['biomass'], [0., np.log(2.) / .3, 0.])
    np.testing.assert_allclose(r['soil'], [0., 0., np.log(2.) / .5])


def test_yearly_output_must_be_complete_on_land(tmp_path):
    import netCDF4
    def write(name, wood, times=1, island=0.):
        with netCDF4.Dataset(tmp_path / name, 'w') as d:
            for dim, size in (('time', times), ('lat', 2), ('lon', 2)):
                d.createDimension(dim, size)
            d.createVariable('land_fraction', 'f8', ('lat', 'lon'))[:] = [[1., .3], [island, 0.]]
            d.createVariable('C_wood', 'f8', ('time', 'lat', 'lon'))[:] = np.tile(np.array(wood, float).reshape(2, 2), (times, 1, 1))
        return tmp_path / name
    whole, gap = write('a.nc', [1., 2., np.nan, 4.]), write('b.nc', [1., np.nan, 3., 4.])
    got = S.read_tapes([whole, whole], ['C_wood'], np.array([0, 1, 2]))
    np.testing.assert_array_equal(got['C_wood'], [[1., 2., 0.]] * 2)
    for bad in (gap, write('d.nc', [1., 2., np.nan, 4.], island=np.nan)):
        with pytest.raises(ValueError, match='missing values on land'):
            S.read_tapes([whole, bad], ['C_wood'], np.array([0, 1, 2]))
    with pytest.raises(ValueError, match='one year'):
        S.read_tapes([write('c.nc', [1., 2., 3., 4.], times=2)], ['C_wood'], np.array([0]))


def test_new_rates_join_the_parameters_of_the_first_stage(tmp_path):
    lat, lon = np.array([-60., -20., 20., 60.]), np.array([0., 90., 180., 270.])
    land, place, kind = np.array([0, 2, 3]), np.array([2, 3]), np.array([4, 2])
    default = CarbonConfig()
    first = dict(place=place, main_type=kind, lat=lat[place], lon=lon[place], by_type_place=land, update=40, identity=np.zeros(3), initial_C_wood=np.zeros(2),
                 LCMA=np.full(2, 60.), by_type_LCMA=np.full((3, 17), 60.))
    np.savez(tmp_path / 'first.npz', **first)
    wood, soil = np.full((3, 17), 1.5), np.linspace(.6, 1.4, 51).reshape(3, 17)
    litter = 1.6 - .4 * soil
    S.write_parameters(tmp_path / 'second.npz', S.first_stage(tmp_path / 'first.npz', land), kind, land, wood, soil, litter)
    got, _ = with_fitted_parameters(default, tmp_path / 'second.npz', lat, lon)
    np.testing.assert_allclose(got.tor_wood, [default.tor_wood] * 2 + [1.5 * default.tor_wood] * 2)
    np.testing.assert_allclose(got.tor_som_slow[2:], default.tor_som_slow * soil[[1, 2], kind])
    np.testing.assert_allclose(got.LCMA[2:], 60.)
    np.testing.assert_allclose(got.decomp_rate[2:], default.decomp_rate * litter[[1, 2], kind])
    np.testing.assert_allclose(got.decomp_rate + got.tor_litter, default.decomp_rate + default.tor_litter)
    changed = np.array([[0, 0, 4, 2], [14, 0, 13, 2]])
    got, _ = with_fitted_parameters(default, tmp_path / 'second.npz', lat, lon, main_type=changed)
    np.testing.assert_allclose(got.tor_som_passive[1], default.tor_som_passive * np.array([soil[0, 14], 1., soil[1, 13], soil[2, 2]]))
    for name, places, reason in (('first', land + 1, 'other places'), ('second', land, "other rates.*'decomp_rate'.*'tor_wood'")):
        with pytest.raises(ValueError, match=reason):
            S.first_stage(tmp_path / f'{name}.npz', places)
    (tmp_path / 'parameters.npz').touch()
    needed = [x for name in ('config', 'run-config', 'fitted', 'start', 'years', 'soil') for x in (f'--{name}', 'x')]
    with pytest.raises(FileExistsError):
        S.main([*needed, '--out', str(tmp_path)])
