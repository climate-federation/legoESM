"""Start-state matching: leaf area reaches the target and no carbon is lost."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    'build_fit_start_state', Path(__file__).resolve().parents[3] / 'scripts/data/build_fit_start_state.py')
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)


def test_excess_leaf_carbon_goes_to_litter():
    fol, lab, lit = np.array([300., 50., 200., 0., 100.]), np.array([60., 10., 40., 5., 20.]), np.full(5, 7.)
    target = np.array([2., 3., 0., 1., np.nan])
    f, l, t = B.match_leaf_carbon(fol, lab, lit, 50., target)
    # Too leafy: on target. Too bare, leafless or without a target: untouched.
    np.testing.assert_allclose(f / 50., [2., 1., B.MIN_LAI, 0., 2.])
    np.testing.assert_allclose(l[0] / lab[0], f[0] / fol[0])
    np.testing.assert_array_equal(l[[1, 3, 4]], lab[[1, 3, 4]])
    np.testing.assert_allclose(f + l + t, fol + lab + lit, rtol=1e-14)


@pytest.mark.parametrize('T', [288., 298.])
def test_corrected_roots_are_near_the_balance_of_the_hourly_model(T):
    """Twelve years of the carbon step from the corrected state: the roots of grass and savanna stay within a fifth."""
    import jax
    import jax.numpy as jnp
    from legoesm.land.carbon.carbon_cycle import step_carbon_differland
    from legoesm.land.carbon.config import CarbonConfig, CarbonState
    woody = np.array([1., .5, .2, 0.])
    full = lambda v: jnp.full(4, v)

    def run(woody, wood, root, years):
        c = CarbonConfig(scheme='differland', woody=jnp.asarray(woody))

        def hour(s, h):
            sun = jnp.where((h % 24 >= 6) & (h % 24 < 18), 500., 0.)
            return step_carbon_differland(s, full(sun), full(T), full(380.), full(1.), full(0.), h // 24 % 365.,
                                          full(3e-5), c, 3600.)[0], None
        start = CarbonState(full(20.), full(50.), jnp.asarray(root), jnp.asarray(wood), *(full(v) for v in (100., 300., 3e3, 6e3)))
        end, _ = jax.jit(lambda s: jax.lax.scan(hour, s, jnp.arange(8760 * years)))(start)
        return np.asarray(end.C_wood), np.asarray(end.C_root)

    c = CarbonConfig()
    all_wood = run(np.ones(4), full(9000.), full(300.), 12)
    wood, root = B.only_trees_grow_wood(*all_wood, woody, T, c)
    np.testing.assert_allclose(wood, woody * all_wood[0])
    np.testing.assert_allclose(root[0], all_wood[1][0])
    own = run(woody, wood, root, 12)[1]
    assert np.all(own > 100.), 'alive'
    np.testing.assert_allclose(root, own, rtol=.2)
    turnover_only = all_wood[1] * (1. + (1. - woody) * 3.)
    assert np.all(turnover_only[2:] > 1.3 * own[2:]), 'without their respiration the roots start far too large'


def test_all_years_start_with_the_carbon_of_one_year_and_their_own_soil(tmp_path, monkeypatch):
    """Three places: a larch that dies until 2016, a forest too leafy for the satellite, sea."""
    import netCDF4
    import sys
    from types import SimpleNamespace
    from legoesm.land.carbon.config import CarbonConfig
    lat, lon = np.array([60.]), np.array([0., 120., 240.])
    carbon = CarbonConfig(LCMA=50., woody=np.array([1., .5, 0.]))
    world = SimpleNamespace(n=3, lat=np.radians(np.repeat(lat, 3)), lon=np.radians(lon), area=np.ones(3), land=np.array([True, True, False]),
                            model=SimpleNamespace(carbon=carbon))
    satellite = np.stack([np.full((12, 3), 2.), np.full((12, 3), 1.)])                          # 2001, 2016
    monkeypatch.setitem(sys.modules, 'fit_land_carbon', SimpleNamespace(
        load_fit_config=lambda path: None, Experiment=lambda cfg: world, load_observed=lambda cfg, ex, years, places: ({'LAI': satellite[..., places]}, None, None)))
    with netCDF4.Dataset(tmp_path / 'map.nc', 'w') as d:
        for name, size in (('time', 12), ('lat', 1), ('lon', 3)):
            d.createDimension(name, size)
        d.createVariable('lat', 'f8', 'lat')[:], d.createVariable('lon', 'f8', 'lon')[:] = lat, lon
        d.createVariable('LAI', 'f8', ('time', 'lat', 'lon'))[:] = 1.
    (tmp_path / 'run').mkdir()
    for year, leaves in ((2001, [40., 200., 0.]), (2016, [0., 300., 0.])):
        pools = dict(C_lab=[10., 20., 0.], C_fol=leaves, C_root=[170., 90., 0.], C_wood=[4000., 800., 0.], C_lit=[5., 5., 0.],
                     C_som_active=[7., 7., 0.], C_som_slow=[8., 8., 0.], C_som_passive=[9., 9., 0.])
        np.savez(tmp_path / 'run' / f'restart_{year}_d000h00.npz', T_soil=np.full((3, 2), 270. + (year - 2000)),
                 **{f'carbon_{k}': np.array(v) * (1. if year == 2001 or k == 'C_fol' else .1) for k, v in pools.items()})
    monkeypatch.setattr(sys, 'argv', ['build', '--config', '-', '--prescribed', str(tmp_path / 'map.nc'), '--source', str(tmp_path / 'run'),
                                      '--out', str(tmp_path / 'out'), '--years', '2001', '2016', '--carbon-of', '2001', '--all-plants-grew-wood'])
    B.main()
    first, last = (np.load(tmp_path / 'out' / f'restart_{y}_d000h00.npz') for y in (2001, 2016))
    np.testing.assert_allclose(first['T_soil'], 271.)
    np.testing.assert_allclose(last['T_soil'], 286.)                                            # the soil of its own year
    np.testing.assert_allclose(last['carbon_C_fol'], [40., 50., 0.])                            # larch alive; forest at the satellite's leaf area of 2016
    np.testing.assert_allclose(first['carbon_C_fol'], [40., 100., 0.])
    np.testing.assert_allclose(last['carbon_C_lit'], [5., 5. + 150. + 15., 0.])
    np.testing.assert_allclose(last['carbon_C_wood'], [4000., 400., 0.])                        # the trees' share of the wood of 2001
    np.testing.assert_allclose(last['carbon_C_root'][0], 170.)
    np.testing.assert_allclose(last['carbon_C_som_slow'], [8., 8., 0.])


def test_missing_satellite_months_take_the_map():
    obs, pre = np.full((12, 1), 3.), np.full((12, 1), 1.)
    obs[:6] = np.nan
    assert B.yearly_target(obs, pre)[0] == 2.


def test_map_on_another_grid_is_refused():
    lat, lon = np.array([-45., 45.]), np.array([0., 120., 240.])
    col_lat, col_lon = np.repeat(lat, 3), np.tile(lon, 2)
    v = np.arange(72.).reshape(12, 2, 3)
    np.testing.assert_array_equal(B.on_model_columns(v, lat, lon, col_lat, col_lon - 360.), v.reshape(12, 6))
    for wrong in ((lat[::-1], lon), (lat, lon + 120.), (lat, lon[:2])):
        with pytest.raises(ValueError, match='not on the model columns'):
            B.on_model_columns(v, *wrong, col_lat, col_lon)
