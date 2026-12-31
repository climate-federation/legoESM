"""The networks of the land carbon fit, asked at the places of another grid."""
import sys
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/run'))
import fitted_parameters_on_grid as G

from legoesm.land.carbon.config import CarbonConfig
from legoesm.land.carbon.global_init import with_fitted_parameters

N_TYPE, LEAF_AREA = 17, np.linspace(1., 5., 17)


@pytest.fixture(autouse=True)
def x64():
    with jax.enable_x64(True):
        yield


def grid(n, seed):
    """Places anywhere on Earth: a fifth is water, a fourth of the land bare."""
    r = np.random.default_rng(seed)
    pft, land = r.choice([0, 4, 13, 15], n), r.uniform(size=n) > .2
    return SimpleNamespace(n=n, lat=jnp.asarray(r.uniform(-1., 1.2, n)), lon=jnp.asarray(r.uniform(0., 6.28, n)), pft=pft, n_pft=N_TYPE,
                           land=land, vegetated=land & (pft > 0)), r.normal(size=(n, 6))


def networks(template, seed):
    """A trained network and the one it began with."""
    r = np.random.default_rng(seed)
    return jax.tree.map(lambda a: a + .1 * r.normal(size=a.shape), template), template


def one_fit(seed, width=16):
    return G.Fit(*networks(G.leaf.init_network(5 + N_TYPE + 6, width, key=jax.random.PRNGKey(seed)), seed), LEAF_AREA, 7, np.full(32, seed, np.uint8))


def answer(fit, ex, climate, places, pft):
    return G.leaf.place_values(fit.network, fit.reference, G.leaf.predictors(ex, climate, places, pft), G.leaf.plant_defaults(pft, LEAF_AREA))['parameters']


def test_new_places_get_the_mean_answer_of_the_networks(tmp_path):
    (new, climate), fits = grid(50, 1), [one_fit(s) for s in (3, 4)]
    turnover, first = networks(G.slow.init_network(5 + N_TYPE, 0), 5), np.where(np.arange(50) % 2, new.pft, 4)
    G.write(tmp_path / 'both.npz', new, climate, fits, turnover, first)
    assert sorted(p.name for p in tmp_path.iterdir()) == ['both.npz']
    z, places, land = np.load(tmp_path / 'both.npz'), np.flatnonzero(new.vegetated), np.flatnonzero(new.land)
    np.testing.assert_array_equal(z['place'], places)
    for name in ('Bday', 'LCMA', 'leaf_capacity_scale'):
        np.testing.assert_allclose(z[name], np.mean([answer(f, new, climate, places, new.pft[places])[name] for f in fits], axis=0), rtol=1e-12)
        assert np.ptp(z[name][new.pft[places] == 13]) > 0                          # not one value for a plant type
    wood = np.asarray(G.slow.factors(*turnover, G.leaf.static_predictors(new.lat[land], new.lon[land], jnp.asarray(first[land]), N_TYPE), N_TYPE)[0])
    np.testing.assert_allclose(z['by_type_tor_wood'], CarbonConfig().tor_wood * wood, rtol=1e-12)
    lat, lon = np.rad2deg(new.lat), np.rad2deg(new.lon)
    carbon, _ = with_fitted_parameters(CarbonConfig(leaf_allocation='by_leaf_area'), tmp_path / 'both.npz', lat, lon, main_type=new.pft)      # what a run does
    np.testing.assert_allclose(np.asarray(carbon.Bday)[places], z['Bday'], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(carbon.tor_wood)[places], z['tor_wood'], rtol=1e-12)
    with pytest.raises(ValueError, match='without a climate'):
        G.write(tmp_path / 'none.npz', new, np.where(np.arange(50)[:, None] == land[0], np.nan, climate), fits)


def test_land_that_the_run_leaves_out_gets_no_parameters():
    cover = np.zeros((1, 32, N_TYPE))
    cover[0, np.arange(32), np.tile([0, 4], 16)] = 1.                                            # bare ground and trees in turn
    gsd = SimpleNamespace(f_land=np.where(np.arange(32) == 9, 0., 1.)[None], pft_frac=cover)
    for south, first in ((-90., 0), (-60., 8)):                                                  # the southern row lies at 67.5 S
        p = G.places_of(SimpleNamespace(land_frac_min=0., land_lat_min=south), G.make_grid('latlon', 4), gsd, np.arange(N_TYPE) > 0)
        want = np.setdiff1d(np.arange(first, 32), [9])
        np.testing.assert_array_equal(np.flatnonzero(p.land), want)
        np.testing.assert_array_equal(np.flatnonzero(p.vegetated), want[want % 2 == 1])


def test_a_climate_beyond_the_range_of_the_fit_counts_as_its_edge():
    of_fit = np.random.default_rng(0).uniform(-3., 9., (40, 6))
    inside = G.standardised(of_fit, of_fit)
    np.testing.assert_allclose([inside.mean(0), inside.std(0)], [np.zeros(6), np.ones(6)], atol=1e-12)
    np.testing.assert_array_equal(G.standardised(of_fit.max(0)[None] + [[0.], [5.]], of_fit), np.tile(inside.max(0), (2, 1)))
    assert np.isnan(G.standardised(np.full((1, 6), np.inf), of_fit)).all()                       # what is no climate gets no edge


def test_a_network_that_does_not_give_its_stored_values_is_refused(tmp_path):
    (ex, climate), fit = grid(30, 2), one_fit(6)
    config = (ROOT / 'config/lmip/gcb2026_leaf_area_fit.yaml').read_text()
    (tmp_path / 'config.yaml').write_text(''.join('network_width: 16\n' if line.startswith('network_width') else line for line in config.splitlines(True)))
    G.leaf.save_parameters(tmp_path / 'parameters.npz', ex, climate, *fit)
    seen = np.r_[2001, 2019, np.zeros(ex.n), np.frombuffer(' '.join(G.leaf.PARAMETERS + G.leaf.INITIAL_POOLS).encode(), np.uint8).astype(int), LEAF_AREA]
    G.leaf.save_checkpoint((fit.network, fit.reference, seen), tmp_path / 'network.eqx')
    again = G.stored_fit(tmp_path, ex, climate)
    np.testing.assert_array_equal(again.leaf_area, LEAF_AREA)
    assert again.update == 7
    with pytest.raises(ValueError, match='does not give the stored'):
        G.stored_fit(tmp_path, ex, climate + .1)
    other_plants = SimpleNamespace(**{**vars(ex), 'pft': np.where(ex.pft == 13, 15, ex.pft)})
    with pytest.raises(ValueError, match='does not give the stored main_type'):
        G.stored_fit(tmp_path, other_plants, climate)
    with np.load(tmp_path / 'parameters.npz') as z:
        table = z['by_type_Bday'].copy()
        table[0, 5] *= 1.01                                                                      # what a place would get if it had other plants
        np.savez(tmp_path / 'parameters.npz', **{**z, 'by_type_Bday': table})
    with pytest.raises(ValueError, match='does not give the stored by_type_Bday'):
        G.stored_fit(tmp_path, ex, climate)

    turnover, land = networks(G.slow.init_network(5 + N_TYPE, 0), 8), np.flatnonzero(ex.land)
    known = G.leaf.static_predictors(ex.lat[land], ex.lon[land], jnp.asarray(ex.pft[land]), N_TYPE)
    G.leaf.save_checkpoint(turnover, tmp_path / 'network.eqx')
    factors = dict(zip(('wood_factor', 'soil_factor', 'litter_factor'), G.slow.factors(*turnover, known, N_TYPE)))
    np.savez(tmp_path / 'stocks.npz', land=land, first_type=ex.pft[land], **factors)
    G.stored_turnover(tmp_path, ex)
    np.savez(tmp_path / 'stocks.npz', land=land, first_type=ex.pft[land], **factors | {'soil_factor': 1.01 * factors['soil_factor']})
    with pytest.raises(ValueError, match='does not give the stored'):
        G.stored_turnover(tmp_path, ex)
