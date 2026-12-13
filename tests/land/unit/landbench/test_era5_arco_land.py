"""Unit tests for scripts/data/landbench/download/era5_arco_land.py (synthetic dataset, no network)."""
from __future__ import annotations

import importlib.util
import pathlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

_REPO = pathlib.Path(__file__).resolve().parents[4]
VARS = ["2m_temperature", "total_precipitation"]


@pytest.fixture(scope="module")
def m():
    p = _REPO / "scripts/data/landbench/download/era5_arco_land.py"
    spec = importlib.util.spec_from_file_location("era5_arco_land", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample(v, rng, n):
    # physically plausible values inside the pack range of each synthetic variable
    return (rng.random((n, 3, 4)) * 30 + 260 if v == "2m_temperature" else rng.random((n, 3, 4)) * 1e-3).astype(np.float32)


def _ds(n_hours=48, start="2000-01-01", nan_hours=()):
    t = pd.date_range(start, periods=n_hours, freq="h")
    lat, lon = np.array([10.0, 0.0, -10.0]), np.array([0.0, 90.0, 180.0, 270.0])
    rng = np.random.default_rng(0)
    d = {v: (("time", "latitude", "longitude"),
             _sample(v, rng, n_hours)) for v in VARS}
    lsm = np.zeros((n_hours, 3, 4), np.float32)
    lsm[:, 0, 1] = 1.0
    lsm[:, 1, 2] = 0.2
    lsm[:, 2, 3] = 1.0
    d["land_sea_mask"] = (("time", "latitude", "longitude"), lsm)
    ds = xr.Dataset(d, coords={"time": t, "latitude": lat, "longitude": lon})
    for h in nan_hours:
        for v in VARS:
            ds[v][h] = np.nan
    return ds


def test_land_index_keeps_any_positive_fraction(m):
    lsm = np.array([[0, 1.0, 0], [0.2, 0, 0]], np.float32)
    np.testing.assert_array_equal(m.land_index(lsm), [1, 3])


def test_land_index_ignores_nan(m):
    assert m.land_index(np.array([[np.nan, 0.5]]))[0] == 1


def test_extract_hour_matches_direct_indexing(m):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    out = m.extract_hour(ds, np.datetime64("2000-01-01T05"), VARS, idx)
    for v in VARS:
        ref = ds[v].isel(time=5).values.ravel()[idx]
        np.testing.assert_array_equal(out[v], ref)
        assert out[v].dtype == np.float32 and out[v].shape == idx.shape


def test_extract_hour_all_nan_is_missing(m):
    ds = _ds(nan_hours=(3,))
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    with pytest.raises(m.MissingHour):
        m.extract_hour(ds, np.datetime64("2000-01-01T03"), VARS, idx)


def test_extract_hour_absent_time_is_missing(m):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    with pytest.raises(m.MissingHour):
        m.extract_hour(ds, np.datetime64("2001-01-01T00"), VARS, idx)


def test_extract_hour_read_error_retried_then_missing(m, monkeypatch):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    calls = []
    real = m._read

    def bad(ds_, v, t):
        calls.append(1)
        raise OSError("boom")

    monkeypatch.setattr(m, "_read", bad)
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(m.MissingHour):
        m.extract_hour(ds, np.datetime64("2000-01-01T00"), VARS, idx)
    assert len(calls) == m.RETRIES
    monkeypatch.setattr(m, "_read", real)


def _make(m, tmp_path, ds, start="2000-01-01", end="2000-01-02T23"):
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    path = tmp_path / "s.zarr"
    m.create_store(path, ds, VARS, idx, pd.date_range(start, end, freq="h"), source="synthetic")
    return path, idx


def test_store_layout_and_coords(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    st = xr.open_zarr(path)
    assert st[VARS[0]].dims == ("time", "cell")
    raw = xr.open_zarr(path, consolidated=False, mask_and_scale=False)
    assert raw[VARS[0]].dtype == np.int16 and raw[VARS[0]].attrs["_FillValue"] == -32768
    assert raw[VARS[0]].attrs["scale_factor"] == 0.01 and raw[VARS[0]].attrs["add_offset"] == 273.15
    assert st.sizes == {"time": 48, "cell": 3}
    np.testing.assert_array_equal(st.lat.values, [10.0, 0.0, -10.0])
    np.testing.assert_array_equal(st.lon.values, [90.0, 180.0, 270.0])
    assert st.attrs["source"] == "synthetic"
    assert (zarr.open_group(path)["hour_status"][:] == 0).all()


def test_fill_writes_values_and_resume_skips(m, tmp_path, monkeypatch):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    n = m.fill_range(path, ds, VARS, idx, "2000-01-01", "2000-01-02T23", threads=2)
    assert n == 48
    st = xr.open_zarr(path)
    for v in VARS:
        ref = ds[v].values.reshape(48, -1)[:, idx]
        assert np.abs(st[v].values - ref).max() <= m.PACK[v][0] / 2 * (1 + 1e-6) + 1e-6
    assert (zarr.open_group(path)["hour_status"][:] == 1).all()
    seen = []
    monkeypatch.setattr(m, "extract_hour", lambda *a, **k: seen.append(1))
    assert m.fill_range(path, ds, VARS, idx, "2000-01-01", "2000-01-02T23", threads=2) == 0
    assert seen == []


def test_partial_block_is_redone(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    g = zarr.open_group(path)
    g["hour_status"][0:24] = 1  # day 1 done, day 2 not -> only unfinished day redone
    n = m.fill_range(path, ds, VARS, idx, "2000-01-01", "2000-01-02T23", threads=2, block="D")
    assert n == 24


def test_missing_hour_recorded_not_zero_filled(m, tmp_path):
    ds = _ds(nan_hours=(7,))
    path, idx = _make(m, tmp_path, ds)
    m.fill_range(path, ds, VARS, idx, "2000-01-01", "2000-01-02T23", threads=2)
    g = zarr.open_group(path)
    assert g["hour_status"][7] == m.MISSING and (g["hour_status"][:7] == 1).all()
    st = xr.open_zarr(path)
    assert np.isnan(st[VARS[0]].values[7]).all()
    raw = zarr.open_group(path)[VARS[0]][:]
    assert (raw[7] == -32768).all() and (np.delete(raw, 7, axis=0) != -32768).all()  # fill only for the missing hour
    assert m.audit(path) == ["2000-01-01T07:00"]
    assert xr.open_zarr(path).attrs["missing_hours"] == ["2000-01-01T07:00"]


def test_audit_fails_on_unwritten_hours(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    with pytest.raises(RuntimeError, match="unwritten"):
        m.audit(path)


def test_create_store_rejects_mismatched_existing(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    with pytest.raises(ValueError):
        m.create_store(path, ds, VARS, idx[:1], pd.date_range("2000-01-01", "2000-01-02T23", freq="h"), source="x")
    # identical re-create is a no-op
    m.create_store(path, ds, VARS, idx, pd.date_range("2000-01-01", "2000-01-02T23", freq="h"), source="x")


PACKED = [
    "2m_temperature", "2m_dewpoint_temperature", "surface_pressure", "10m_u_component_of_wind",
    "10m_v_component_of_wind", "surface_solar_radiation_downwards", "surface_thermal_radiation_downwards",
    "total_precipitation"]


def test_pack_table_is_the_voted_one(m):
    from legoesm import constants
    assert constants.T_freeze == 273.15
    assert m.PACK == {
        "2m_temperature": (0.01, constants.T_freeze), "2m_dewpoint_temperature": (0.01, constants.T_freeze),
        "surface_pressure": (2.0, 77500.0), "10m_u_component_of_wind": (0.005, 0.0),
        "10m_v_component_of_wind": (0.005, 0.0), "surface_solar_radiation_downwards": (360.0, 1.17e7),
        "surface_thermal_radiation_downwards": (360.0, 1.17e7), "total_precipitation": (5e-6, 0.1638)}
    assert list(m.VARS) == PACKED


@pytest.mark.parametrize("v", PACKED)
def test_pack_roundtrip_within_half_scale(m, v):
    sc, off = m.PACK[v]
    x = off + np.random.default_rng(1).uniform(-32000, 32000, 5000) * sc
    code = m.pack(v, x.astype(np.float32))
    assert code.dtype == np.int16
    assert np.abs(m.unpack(v, code) - x).max() <= sc / 2 + abs(x).max() * 1.2e-7  # + float32 input rounding


@pytest.mark.parametrize("v", PACKED)
def test_pack_out_of_range_raises_no_clip(m, v):
    sc, off = m.PACK[v]
    for bad in (off + 32767.6 * sc, off - 32767.6 * sc, np.nan):
        with pytest.raises(ValueError):
            m.pack(v, np.array([off, bad]))
    m.pack(v, np.array([off + 32767 * sc, off - 32767 * sc]))  # edge codes are legal
    assert m.pack(v, np.array([off - 32767 * sc]))[0] == -32767  # never the fill code


def test_pack_uses_round_half_even(m):
    sc, off = m.PACK["10m_u_component_of_wind"]
    assert list(m.pack("10m_u_component_of_wind", np.array([0.5 * sc, 1.5 * sc, 2.5 * sc]))) == [0, 2, 2]
