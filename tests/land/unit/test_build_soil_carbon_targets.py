"""Soil-carbon target builder: HWSD stock arithmetic, 1->2 deg conservation, WoSIS profile QC."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/data/build_soil_carbon_targets.py"


def _mod():
    spec = importlib.util.spec_from_file_location("bsct", _SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules["bsct"] = m
    spec.loader.exec_module(m)
    return m


def _rows(smu, seq, share, oc, bd, cf, wrb="CM", layers=("D1", "D2", "D3", "D4", "D5")):
    return [dict(HWSD2_SMU_ID=smu, SEQUENCE=seq, SHARE=share, LAYER=l, ORG_CARBON=oc,
                 BULK=bd, COARSE=cf, WRB2=wrb) for l in layers]


def test_hwsd_stock_share_weighted_product_and_special_units():
    m = _mod()
    df = pd.DataFrame(
        _rows(1, 1, 60, 1.0, 1.2, 0) + _rows(1, 2, 40, 2.0, 1.0, 50)        # two components
        + _rows(2, 1, 100, -1, -1, -1, wrb="WR")                           # open water
        + _rows(3, 1, 100, 1.0, 1.5, 0, layers=("D1",))                    # shallow: D2-D5 absent
        + [dict(HWSD2_SMU_ID=3, SEQUENCE=1, SHARE=100, LAYER=l, ORG_CARBON=None, BULK=None,
                COARSE=None, WRB2="CM") for l in ("D2", "D3", "D4", "D5")])
    s = m.hwsd_smu_stock(df)
    c1 = 1.0 / 100 * 1200 * 1.0                 # 12 kgC/m2 over 1 m
    c2 = 2.0 / 100 * 1000 * 1.0 * 0.5           # 10 kgC/m2
    assert np.isclose(s[1], 0.6 * c1 + 0.4 * c2)
    assert np.isnan(s[2])
    assert np.isclose(s[3], 1.0 / 100 * 1500 * 0.2)


def test_onedeg_to_model_conserves_carbon_and_aligns_cells():
    m = _mod()
    rng = np.random.default_rng(0)
    lat1 = 89.5 - np.arange(180.0)
    lon1 = -179.5 + np.arange(360.0)
    mean1 = rng.uniform(0, 30, (180, 360)); frac1 = rng.uniform(0, 1, (180, 360))
    stock, vfrac, a2 = m.onedeg_to_model(mean1, frac1, lat1, lon1)
    a1 = m.cell_area_m2(np.r_[lat1 + 0.5, lat1[-1] - 0.5], 1.0)
    tot1 = (mean1 * frac1 * a1[:, None]).sum()
    tot2 = np.nansum(stock * vfrac * a2[:, None])
    assert np.isclose(tot1, tot2, rtol=1e-12)
    one = np.zeros((180, 360)); one[90, 180] = 1.0                       # 1 deg cell centred lon 0.5, lat -0.5
    st, vf, _ = m.onedeg_to_model(one * 5.0, one, lat1, lon1)
    assert np.argwhere(vf > 0).tolist() == [[44, 0]]                     # model cell lat -1, lon 0


def test_wosis_profile_requires_full_cover_and_scales_small_gaps():
    m = _mod()
    lay = pd.DataFrame(dict(
        profile_id=[1, 1, 2, 2, 3],
        upper_depth=[0, 50, 0, 60, 0], lower_depth=[45, 120, 30, 100, 100],
        orgc=[10.0, 5.0, 10.0, 5.0, 10.0], bd=[1.0, 1.2, 1.0, 1.0, 1.0], cfvo=[None, 0, 0, 0, 20]))
    p = m.wosis_profile_stock(lay)
    assert list(p.index) == [1, 3]               # profile 2 has a 30 cm gap
    s1 = (10 / 1000 * 1000 * 0.45 + 5 / 1000 * 1200 * 0.5) * 100 / 95
    assert np.isclose(p.loc[1, "stock"], s1)
    assert np.isclose(p.loc[3, "stock"], 10 / 1000 * 1000 * 1.0 * 0.8)


def test_wosis_columns_average_and_sigma():
    m = _mod()
    prof = pd.DataFrame(dict(latitude=[0.5, 0.7, -50.0], longitude=[0.2, -0.9, 10.0],
                             stock=[10.0, 14.0, 5.0]))
    mean, sig, n = m.wosis_columns(prof)
    assert n[45, 0] == 2 and np.isclose(mean[45, 0], 12.0)
    assert np.isclose(sig[45, 0], np.sqrt(4.0 / 2 + 36.0))
    assert n[20, 5] == 1 and n.sum() == 3


def test_hwsd_absent_layer_code_minus7_is_zero_stock_not_fill_or_invalid():
    import pytest
    m = _mod()
    top = ("D1", "D2"); deep = ("D3", "D4", "D5")
    df = pd.DataFrame(
        _rows(1, 1, 100, 2.0, 1.2, 10, wrb="CR", layers=top)              # Cryosol over permafrost
        + _rows(1, 1, 100, -7, -7, -7, wrb="CR", layers=deep)
        + _rows(2, 1, 100, 1.0, 1.4, 0, wrb="LP", layers=("D1",))          # Leptosol over rock
        + _rows(2, 1, 100, None, -7, -7, wrb="LP", layers=("D2",) + deep))
    s = m.hwsd_smu_stock(df)
    assert np.isclose(s[1], 2.0 / 100 * 1200 * (0.2 + 0.2) * 0.9)          # D1+D2 only
    assert np.isclose(s[2], 1.0 / 100 * 1400 * 0.2)                        # no 2% OC fill below D1
    with pytest.raises(ValueError, match="D1"):
        m.hwsd_smu_stock(pd.DataFrame(_rows(3, 1, 100, -7, -7, -7, wrb="LP")))
    with pytest.raises(ValueError, match="measured ORG_CARBON"):
        m.hwsd_smu_stock(pd.DataFrame(_rows(4, 1, 100, 1.0, 1.2, 0, layers=("D1",))
                                      + _rows(4, 1, 100, 1.0, -7, -7, layers=("D2",))))


def test_soil_share_weights_area_by_water_glacier_urban_only():
    m = _mod()
    df = pd.DataFrame(
        _rows(1, 1, 60, 1.0, 1.2, 0) + _rows(1, 2, 40, -1, -1, -1, wrb="WR")        # 60 % soil, 40 % water
        + _rows(2, 1, 70, 1.0, 1.2, 0) + _rows(2, 2, 30, -6, -6, -6, wrb="CM")      # no-data: unknown soil
        + _rows(3, 1, 100, -2, -2, -2, wrb="GG")                                   # all glacier
        + _rows(4, 1, 50, 1.0, 1.2, 0) + _rows(4, 2, 50, None, 1.2, 0))           # missing OC: unknown soil
    share = m.hwsd_smu_soil_share(df)
    stock = m.hwsd_smu_stock(df)
    assert np.allclose(share[1:5], [0.6, 1.0, 0.0, 1.0])
    assert np.isclose(stock[1], 12.0) and np.isclose(stock[2], 12.0) and np.isclose(stock[4], 12.0)
    assert np.isnan(stock[3])


def test_soil_weighted_onedeg_uses_ratio_of_means_and_zero_frac_for_empty_cells():
    from legoesm.land.surface_data.aggregate import area_weighted_block_mean
    m = _mod()
    # one coarse cell of two equal pixels: (stock 10, share 0.2) and (stock 2, share 0.8)
    # plus an empty coarse cell (no valid pixel)
    v = np.array([[10.0, 2.0, 0.0, 0.0]]); s = np.array([[0.2, 0.8, 1.0, 1.0]])
    valid = np.array([[True, True, False, False]])
    mean_layers, frac_any = area_weighted_block_mean(
        np.stack([v * s, s], -1), valid, np.ones(1), 1, 2)
    mean1, frac1 = m.soil_weighted_onedeg(mean_layers, frac_any)
    assert np.isclose(mean1[0, 0], 3.6)                   # (10*0.2 + 2*0.8) / (0.2 + 0.8)
    assert np.isclose(frac1[0, 0], 0.5)                   # soil area 1.0 of 2 pixels
    assert np.isnan(mean1[0, 1]) and frac1[0, 1] == 0.0   # no NaN area leaks into 2 deg sums


def test_peat_and_permafrost_soils_can_be_left_out():
    m = _mod()
    df = pd.DataFrame(
        _rows(1, 1, 30, 35.0, 0.2, 0, wrb="HS") + _rows(1, 2, 50, 1.0, 1.2, 0) + _rows(1, 3, 20, -1, -1, -1, wrb="WR")
        + _rows(2, 1, 100, 2.0, 1.2, 0, wrb="CR")
        + _rows(3, 1, 100, 1.0, 1.2, 0))
    mineral = df[~df["WRB2"].isin(m.PEAT_AND_PERMAFROST)]
    np.testing.assert_allclose(m.component_share(df, mineral), [0.0, 50 / 80, 0.0, 1.0])
    np.testing.assert_allclose(m.component_share(df, df), [0.0, 1.0, 1.0, 1.0])
    all_soils, left = m.hwsd_smu_stock(df), m.hwsd_smu_stock(mineral)
    np.testing.assert_allclose(all_soils[1:], [(30 * 70.0 + 50 * 12.0) / 80, 24.0, 12.0])
    np.testing.assert_allclose([left[1], left[3]], 12.0)
    assert np.isnan(left[2])
