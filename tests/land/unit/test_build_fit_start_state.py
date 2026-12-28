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


def test_corrected_wood_and_roots_are_the_balance_of_the_woody_share():
    """The pools at which growth and turnover balance, for the same net production."""
    from legoesm.land.carbon.carbon_cycle import sequential_allocation
    from legoesm.land.carbon.config import CarbonConfig
    c, woody = CarbonConfig(), np.array([1., .3, 0.])
    _, _, root, wood = (float(v) for v in sequential_allocation(3., c.f_fol, c.f_lab, c.f_root))
    new_wood, new_root = B.only_trees_grow_wood(wood / c.tor_wood, root / c.tor_root, woody, c.f_root)
    np.testing.assert_allclose(new_wood, woody * wood / c.tor_wood)
    np.testing.assert_allclose(new_root, (root + (1 - woody) * wood) / c.tor_root)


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
