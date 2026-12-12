"""Unit tests for scripts/validate/landbench/compare_pardig_mswep.py (tiny synthetic arrays)."""

from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[4]


def _load():
    spec = importlib.util.spec_from_file_location(
        "compare_pardig_mswep", _REPO / "scripts" / "validate" / "landbench" / "compare_pardig_mswep.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


m = _load()


def test_daily_total_mm_unit_conversion():
    # constant 0.001 m/h for 96 quarter-hours = 24 mm/day
    assert np.allclose(m.daily_total_mm(np.full((96, 2, 3), 1e-3)), 24.0)


def test_daily_total_mm_requires_96_steps():
    with pytest.raises(ValueError):
        m.daily_total_mm(np.zeros((95, 2, 2)))


def test_daily_total_mm_nan_is_fatal():
    x = np.zeros((96, 2, 2)); x[5, 0, 0] = np.nan
    with pytest.raises(ValueError):
        m.daily_total_mm(x)


def test_sample_days_every_5th_and_hash_stable():
    d = m.sample_days("2001-01-01", "2020-12-31", 5)
    assert d[0] == "2001-01-01" and d[1] == "2001-01-06" and d[-1] <= "2020-12-31"
    assert len(d) == 1461
    assert m.days_hash(d) == m.days_hash(list(d)) != m.days_hash(d[1:])


LAT = np.array([-60.0, -10.0, 30.0, 40.0, 60.0, 80.0])
LON = np.array([-100.0, 0.0, 120.0])


def test_class_masks():
    orog = np.zeros((6, 3)); orog[0, 2] = 2000.0
    land = np.ones((6, 3), bool); land[1, 1] = False
    c = m.class_masks(LAT, LON, orog, land)
    assert set(c) == {"gauge_dense", "mountains", "high_lat", "tropics", "rest"}
    # CONUS: lat 30,40 lon -100 ; Europe: lat 40,60 lon 0 (35-72N, -11..40E)
    assert c["gauge_dense"][2, 0] and c["gauge_dense"][3, 0] and c["gauge_dense"][3, 1] and c["gauge_dense"][4, 1]
    assert not c["gauge_dense"][2, 2]
    assert c["mountains"].sum() == 1 and c["mountains"][0, 2]
    assert c["high_lat"][4].all() and c["high_lat"][5].all() and not c["high_lat"][3].any()
    assert c["tropics"][1].sum() == 2          # lat -10; ocean cell (1,1) excluded
    assert not c["tropics"][1, 1]
    for k in c:
        assert not (c[k] & ~land).any()        # land only
    union = c["gauge_dense"] | c["mountains"] | c["high_lat"] | c["tropics"]
    assert (c["rest"] == (land & ~union)).all()
    assert c["rest"][0, 0] and c["rest"][0, 1]  # lat -60, plain land


def test_class_stats_bias_and_r():
    lat = np.array([0.0, 60.0])
    ref = np.stack([np.full((2, 1), v) for v in (1.0, 2.0, 3.0)])      # (days, lat, lon) mm/day
    test = 1.1 * ref
    mask = np.ones((2, 1), bool)
    s = m.class_stats(ref, test, mask, lat)
    assert s["n_cells"] == 2
    assert s["rel_bias"] == pytest.approx(0.1)
    assert s["ref_mm_yr"] == pytest.approx(2.0 * m.DAYS_PER_YEAR)
    assert s["r"] == pytest.approx(1.0)


def test_class_stats_area_weighting():
    lat = np.array([0.0, 60.0])           # cos weights 1 and 0.5
    ref = np.array([[[2.0], [2.0]]]); test = np.array([[[2.0], [4.0]]])
    s = m.class_stats(ref, test, np.ones((2, 1), bool), lat)
    assert s["ref_mm_yr"] == pytest.approx(2.0 * m.DAYS_PER_YEAR)
    assert s["test_mm_yr"] == pytest.approx((2 * 1 + 4 * 0.5) / 1.5 * m.DAYS_PER_YEAR)


def test_self_comparison_zero_bias_r_one():
    rng = np.random.default_rng(0)
    a = rng.gamma(1.0, 2.0, size=(6, 4, 5))
    s = m.class_stats(a, a.copy(), np.ones((4, 5), bool), np.array([-30., -10., 10., 30.]))
    assert s["rel_bias"] == 0.0 and s["r"] == pytest.approx(1.0)


def test_failing_classes_threshold():
    st = {"a": {"rel_bias": 0.05}, "b": {"rel_bias": -0.11}, "c": {"rel_bias": 0.10}}
    assert m.failing_classes(st, 0.10) == ["b"]
    assert m.failing_classes({"a": {"rel_bias": float("nan")}}, 0.10) == ["a"]


def test_class_stats_empty_or_nan_fatal():
    a = np.ones((2, 2, 2))
    with pytest.raises(ValueError):
        m.class_stats(a, a, np.zeros((2, 2), bool), np.array([0., 1.]))
    b = a.copy(); b[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        m.class_stats(a, b, np.ones((2, 2), bool), np.array([0., 1.]))


def test_regrid_is_conservative_and_constant_preserving():
    # 0.1 deg -> 0.25 deg conservative: constant field stays constant (needs jax; skipped if absent)
    pytest.importorskip("jax")
    lat_s = np.arange(-1.45, 1.46, 0.1)[:30]; lon_s = np.arange(0.05, 3.0, 0.1)
    lat_t = np.arange(-1.375, 1.376, 0.25)[:10]; lon_t = np.arange(0.125, 2.9, 0.25)[:10]
    w = m.make_regridder(lat_s, lon_s, lat_t, lon_t)
    out = w(np.full((lat_s.size, lon_s.size), 3.0))
    assert out.shape == (lat_t.size, lon_t.size) and np.allclose(out[2:-2, 2:-2], 3.0)


def test_high_lat_boundary_is_55N():
    lat = np.array([54.0, 56.0]); lon = np.array([100.0])
    c = m.class_masks(lat, lon, np.zeros((2, 1)), np.ones((2, 1), bool))
    assert (not c["high_lat"][0, 0]) and c["high_lat"][1, 0]
