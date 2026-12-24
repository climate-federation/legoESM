"""Unit tests for scripts/data/landbench/download/era5_arco_land.py (synthetic dataset, no network)."""
from __future__ import annotations

import importlib.util
import json
import pathlib

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

from legoesm import constants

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


def test_extract_hour_read_error_retried_then_raises(m, monkeypatch):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    calls, sleeps = [], []

    def bad(ds_, v, t):
        calls.append(1)
        raise OSError("boom")

    monkeypatch.setattr(m, "_read", bad)
    monkeypatch.setattr(m.time, "sleep", sleeps.append)
    with pytest.raises(OSError):  # transient failure must NOT become a recorded gap
        m.extract_hour(ds, np.datetime64("2000-01-01T00"), VARS, idx)
    assert len(calls) == m.RETRIES == 6
    assert sleeps == [1, 2, 4, 8, 16] and max(sleeps) <= 60


def test_backoff_capped_at_60(m):
    assert [m._backoff(k) for k in (0, 5, 6, 10)] == [1, 32, 60, 60]


def test_misspelled_variable_raises(m, monkeypatch):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    sleeps = []
    monkeypatch.setattr(m.time, "sleep", sleeps.append)
    with pytest.raises(KeyError, match="not in the source"):
        m.extract_hour(ds, np.datetime64("2000-01-01T00"), ["2m_temprature"], idx)
    assert sleeps == []  # fails at once, not after retries


def _make(m, tmp_path, ds, start="2000-01-01", end="2000-01-02T23"):
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    path = tmp_path / "s.zarr"
    m.create_store(path, ds, VARS, idx, pd.date_range(start, end, freq="h"), source="synthetic",
                   fingerprint="fp")
    return path, idx


def _fill(m, path, ds, idx, start="2000-01-01", end="2000-01-02T23", **kw):
    return m.fill_range(path, ds, VARS, idx, start, end, source="synthetic", fingerprint="fp", **kw)


def test_store_layout_and_coords(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    st = xr.open_zarr(path)
    assert st[VARS[0]].dims == ("time", "cell")
    raw = xr.open_zarr(path, consolidated=False, mask_and_scale=False)
    assert raw[VARS[0]].dtype == np.int16 and raw[VARS[0]].attrs["_FillValue"] == -32768
    assert raw[VARS[0]].attrs["scale_factor"] == 0.01 and raw[VARS[0]].attrs["add_offset"] == constants.T_freeze
    assert st.sizes == {"time": 48, "cell": 3}
    np.testing.assert_array_equal(st.lat.values, [10.0, 0.0, -10.0])
    np.testing.assert_array_equal(st.lon.values, [90.0, 180.0, 270.0])
    assert st.attrs["source"] == "synthetic"
    assert (zarr.open_group(path)["hour_status"][:] == 0).all()


def test_fill_writes_values_and_resume_skips(m, tmp_path, monkeypatch):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    n = _fill(m, path, ds, idx, threads=2)
    assert n == 48
    st = xr.open_zarr(path)
    for v in VARS:
        ref = ds[v].values.reshape(48, -1)[:, idx]
        assert np.abs(st[v].values - ref).max() <= m.PACK[v][0] / 2 * (1 + 1e-6) + 1e-6
    assert (zarr.open_group(path)["hour_status"][:] == 1).all()
    seen = []
    monkeypatch.setattr(m, "extract_hour", lambda *a, **k: seen.append(1))
    assert _fill(m, path, ds, idx, threads=2) == 0
    assert seen == []


def test_partial_block_is_redone(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    g = zarr.open_group(path)
    g["hour_status"][0:24] = 1  # day 1 done, day 2 not -> only unfinished day redone
    n = _fill(m, path, ds, idx, threads=2, block="D")
    assert n == 24


def test_missing_hour_recorded_not_zero_filled(m, tmp_path):
    ds = _ds(nan_hours=(7,))
    path, idx = _make(m, tmp_path, ds)
    _fill(m, path, ds, idx, threads=2)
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
        m.create_store(path, ds, VARS, idx[:1], pd.date_range("2000-01-01", "2000-01-02T23", freq="h"), source="synthetic", fingerprint="fp")
    # identical re-create is a no-op
    m.create_store(path, ds, VARS, idx, pd.date_range("2000-01-01", "2000-01-02T23", freq="h"), source="synthetic", fingerprint="fp")


PACKED = [
    "2m_temperature", "2m_dewpoint_temperature", "surface_pressure", "10m_u_component_of_wind",
    "10m_v_component_of_wind", "surface_solar_radiation_downwards", "surface_thermal_radiation_downwards",
    "total_precipitation"]


def test_pack_table_is_the_voted_one(m):
    from legoesm import constants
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


# ---- fix round 1 ----
def test_fill_refuses_unaligned_range(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    for start, end in [("2000-01-01T01", "2000-01-02T23"), ("2000-01-01T00", "2000-01-02T10")]:
        with pytest.raises(ValueError, match="aligned"):
            _fill(m, path, ds, idx, start=start, end=end, threads=2)
    assert (zarr.open_group(path)["hour_status"][:] == 0).all()
    _fill(m, path, ds, idx, end="2000-01-02T23", threads=2)  # aligned; also ends at n_time


def test_init_refuses_start_not_at_00utc(m, tmp_path):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    with pytest.raises(ValueError, match="00 UTC"):
        m.create_store(tmp_path / "x.zarr", ds, VARS, idx, pd.date_range("2000-01-01T03", periods=48, freq="h"),
                       source="s", fingerprint="fp")
    assert not (tmp_path / "x.zarr").exists()


def test_array_fill_value_is_fill_code_so_absent_chunk_is_nan(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    assert all(zarr.open_group(path)[v].fill_value == -32768 for v in VARS)
    assert np.isnan(xr.open_zarr(path, consolidated=False)[VARS[0]].values).all()  # nothing written yet


def test_audit_detects_deleted_chunk(m, tmp_path):
    import shutil
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    _fill(m, path, ds, idx, threads=2)
    assert m.audit(path) == []
    shutil.rmtree(path / VARS[1] / "c" / "1")  # second time chunk (hours 24-47) of one variable
    with pytest.raises(RuntimeError, match="chunk"):
        m.audit(path)


def test_interrupted_init_is_not_accepted(m, tmp_path):
    import shutil
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    shutil.rmtree(path / "hour_status")  # what a crash between template and hour_status would leave
    with pytest.raises(ValueError):
        m.create_store(path, ds, VARS, idx, pd.date_range("2000-01-01", "2000-01-02T23", freq="h"),
                       source="synthetic", fingerprint="fp")


def test_init_leaves_no_partial_store_on_failure(m, tmp_path, monkeypatch):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    def boom(*a, **k):
        raise RuntimeError("crash")

    monkeypatch.setattr(zarr.Group, "create_array", boom)  # crash after the coords are written
    with pytest.raises(RuntimeError):
        m.create_store(tmp_path / "y.zarr", ds, VARS, idx, pd.date_range("2000-01-01", periods=48, freq="h"),
                       source="s", fingerprint="fp")
    assert not (tmp_path / "y.zarr").exists()


def test_read_failure_is_fatal_block_stays_unwritten(m, tmp_path, monkeypatch):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    monkeypatch.setattr(m, "_read", lambda *a: (_ for _ in ()).throw(OSError("net")))
    monkeypatch.setattr(m.time, "sleep", lambda s: None)
    with pytest.raises(OSError):
        _fill(m, path, ds, idx, threads=2)
    assert (zarr.open_group(path)["hour_status"][:] == 0).all()


def test_hour_absent_from_arco_axis_is_missing(m, tmp_path):
    ds = _ds(n_hours=24)  # ARCO "axis" ends after day 1
    path, idx = _make(m, tmp_path, ds)
    _fill(m, path, ds, idx, threads=2)
    s = zarr.open_group(path)["hour_status"][:]
    assert (s[:24] == 1).all() and (s[24:] == m.MISSING).all()


def test_fill_refuses_idx_mismatch(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    with pytest.raises(ValueError, match="cell_index"):
        _fill(m, path, ds, idx[:-1], threads=2)


def test_fill_refuses_url_or_fingerprint_mismatch(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    with pytest.raises(ValueError, match="source"):
        m.fill_range(path, ds, VARS, idx, "2000-01-01", "2000-01-02T23", source="other", fingerprint="fp")
    with pytest.raises(ValueError, match="fingerprint"):
        m.fill_range(path, ds, VARS, idx, "2000-01-01", "2000-01-02T23", source="synthetic", fingerprint="zz")


def test_fill_refuses_wrong_dims(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    bad = ds.assign({VARS[0]: ds[VARS[0]].transpose("time", "longitude", "latitude")})
    with pytest.raises(ValueError, match="dims"):
        _fill(m, path, bad, idx, threads=2)


def _zmeta(n_time=10, dtype="<f4", chunks=(1, 3, 4), scale=1.0, last_updated="x", extra_root=None):
    dims = {"_ARRAY_DIMENSIONS": ["time", "latitude", "longitude"]}
    root = {"last_updated": last_updated, **(extra_root or {})}
    return {"metadata": {
        ".zattrs": root, ".zgroup": {"zarr_format": 2},
        "time/.zarray": {"shape": [n_time], "dtype": "<i8", "chunks": [n_time]},
        "time/.zattrs": {"_ARRAY_DIMENSIONS": ["time"]},
        "latitude/.zarray": {"shape": [3], "dtype": "<f8", "chunks": [3]},
        "latitude/.zattrs": {"_ARRAY_DIMENSIONS": ["latitude"]},
        "t2m/.zarray": {"shape": [n_time, 3, 4], "dtype": dtype, "chunks": list(chunks)},
        "t2m/.zattrs": {**dims, "scale": scale}}}


LAT, LON = np.array([10.0, 0.0, -10.0]), np.array([0.0, 90.0, 180.0, 270.0])


def test_fingerprint_tolerates_time_growth_and_last_updated_only(m):
    f = m.canonical_fingerprint
    base = f(_zmeta(), LAT, LON)
    assert f(_zmeta(n_time=2000, last_updated="y"), LAT, LON) == base
    for kw in ({"dtype": "<f8"}, {"chunks": (2, 3, 4)}, {"scale": 2.0}, {"extra_root": {"other_root_attr": "z"}}):
        assert f(_zmeta(**kw), LAT, LON) != base, kw
    assert f(_zmeta(), LAT + 1e-3, LON) != base and f(_zmeta(), LAT, LON[::-1]) != base


def test_fingerprint_valid_time_root_attrs_excluded_array_attrs_counted(m):
    f = m.canonical_fingerprint
    base = f(_zmeta(extra_root={"valid_time_stop_era5t": "2026-12-07"}), LAT, LON)
    assert f(_zmeta(extra_root={"valid_time_stop_era5t": "2026-12-09", "valid_time_start": "1940"}), LAT, LON) == base
    assert f(_zmeta(extra_root={"valid_time_stop_era5t": "2026-12-07", "other": 1}), LAT, LON) != base
    a, b = _zmeta(), _zmeta()
    a["metadata"]["t2m/.zattrs"]["valid_time_x"] = 1
    b["metadata"]["t2m/.zattrs"]["valid_time_x"] = 2
    assert f(a, LAT, LON) != f(b, LAT, LON)


def test_volatile_attrs_extracts_root_only(m):
    z = _zmeta(extra_root={"valid_time_stop": "a", "other": 1})
    z["metadata"]["t2m/.zattrs"]["valid_time_x"] = 1
    assert m.volatile_root_attrs(z) == {"last_updated": "x", "valid_time_stop": "a"}


def test_existing_store_must_match_source_and_fingerprint(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    times = pd.date_range("2000-01-01", "2000-01-02T23", freq="h")
    for kw in ({"source": "other", "fingerprint": "fp"}, {"source": "synthetic", "fingerprint": "zz"}):
        with pytest.raises(ValueError, match="source|fingerprint"):
            m.create_store(path, ds, VARS, idx, times, **kw)


def test_losing_initializer_with_other_fingerprint_raises(m, tmp_path, monkeypatch):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    path = tmp_path / "r.zarr"
    times = pd.date_range("2000-01-01", "2000-01-02T23", freq="h")
    real, calls = m.os.rename, []

    def rn(a, b):
        if not calls:
            calls.append(1)
            m.create_store(path, ds, VARS, idx, times, source="synthetic", fingerprint="winner")
        return real(a, b)

    monkeypatch.setattr(m.os, "rename", rn)
    with pytest.raises(ValueError, match="fingerprint"):
        m.create_store(path, ds, VARS, idx, times, source="synthetic", fingerprint="loser")
    assert sorted(x.name for x in tmp_path.iterdir()) == ["r.zarr"]


def test_fill_refuses_changed_latitude_values_same_shape(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    bad = ds.assign_coords(latitude=ds.latitude.values + 0.25)
    with pytest.raises(ValueError, match="latitude"):
        _fill(m, path, bad, idx, threads=2)


def test_audit_requires_every_variable(m, tmp_path):
    import shutil
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    _fill(m, path, ds, idx, threads=2)
    shutil.rmtree(path / VARS[1])
    with pytest.raises(RuntimeError, match="missing variable"):
        m.audit(path)


def _filled(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    _fill(m, path, ds, idx, threads=2)
    return path


def test_audit_detects_corrupt_chunk(m, tmp_path):
    path = _filled(m, tmp_path)
    f = path / VARS[0] / "c" / "0" / "0"
    f.write_bytes(b"\x00garbage-not-a-zstd-frame" * 4)
    with pytest.raises(RuntimeError, match="chunk"):
        m.audit(path)


def test_audit_detects_fill_code_inside_ok_hour(m, tmp_path):
    path = _filled(m, tmp_path)
    zarr.open_group(path)[VARS[1]][30, 1] = np.int16(-32768)
    with pytest.raises(RuntimeError, match="FILL"):
        m.audit(path)


def test_audit_detects_data_inside_missing_hour(m, tmp_path):
    path = _filled(m, tmp_path)
    zarr.open_group(path)["hour_status"][5] = m.MISSING
    with pytest.raises(RuntimeError, match="MISSING"):
        m.audit(path)


def test_mixed_status_block_is_redone_whole(m, tmp_path):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    g = zarr.open_group(path)
    _fill(m, path, ds, idx, end="2000-01-01T23", threads=2)  # block 1 genuinely done
    g["hour_status"][24:30] = 1  # block 2 half done: must NOT be skipped
    assert _fill(m, path, ds, idx, threads=2, block="D") == 24
    assert (g["hour_status"][:] == 1).all()
    assert m.audit(path) == []


def test_concurrent_init_race_one_store_layout_check_passes(m, tmp_path, monkeypatch):
    ds = _ds()
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    path = tmp_path / "r.zarr"
    times = pd.date_range("2000-01-01", "2000-01-02T23", freq="h")
    real, calls = m.os.rename, []

    def rn(a, b):
        if not calls:  # a competing process publishes its store just before ours
            calls.append(1)
            m.create_store(path, ds, VARS, idx, times, source="synthetic", fingerprint="fp")
        return real(a, b)

    monkeypatch.setattr(m.os, "rename", rn)
    m.create_store(path, ds, VARS, idx, times, source="synthetic", fingerprint="fp")
    assert sorted(x.name for x in tmp_path.iterdir()) == ["r.zarr"]  # no stray staging dirs
    assert "hour_status" in xr.open_zarr(path, consolidated=False)


def test_staging_dir_names_are_unique(m, tmp_path):
    assert m._staging(tmp_path / "a.zarr") != m._staging(tmp_path / "a.zarr")


def test_interrupted_block_is_redone_with_correct_values(m, tmp_path, monkeypatch):
    ds = _ds()
    path, idx = _make(m, tmp_path, ds)
    real = m.extract_hour

    def flaky(ds_, t, vars, idx_):
        if t == np.datetime64("2000-01-02T05"):
            raise RuntimeError("interrupted")
        return real(ds_, t, vars, idx_)

    monkeypatch.setattr(m, "extract_hour", flaky)
    with pytest.raises(RuntimeError, match="interrupted"):
        _fill(m, path, ds, idx, threads=2, block="D")
    g = zarr.open_group(path)
    assert (g["hour_status"][:24] == 1).all() and (g["hour_status"][24:] == 0).all()
    g[VARS[0]][24:48] = np.int16(123)  # debris: data written, status not (crash between the two writes)
    monkeypatch.setattr(m, "extract_hour", real)
    assert _fill(m, path, ds, idx, threads=2, block="D") == 24
    st = xr.open_zarr(path, consolidated=False)
    assert (zarr.open_group(path)["hour_status"][:] == 1).all()
    for v in VARS:
        ref = ds[v].values.reshape(48, -1)[:, idx]
        assert np.abs(st[v].values - ref).max() <= m.PACK[v][0] / 2 * (1 + 1e-6) + 1e-6
    assert m.audit(path) == []


# ---- task 4: finite values outside the pack range ----
U10 = "10m_u_component_of_wind"
V3 = VARS + [U10]
T48 = pd.date_range("2000-01-01", "2000-01-02T23", freq="h")
REC30 = {"hour": "2000-01-02T06:00", "var": U10, "cell": 1, "value": float(np.float32(-196.8))}
REC5 = {**REC30, "hour": "2000-01-01T05:00"}


def _ds_u10(bad=-196.8, hours=(30,), cell=(1, 2)):
    ds = _ds()
    u = np.full((48, 3, 4), 3.0, np.float32)
    for h in hours:
        u[h, cell[0], cell[1]] = bad  # (1, 2) is store cell 1
    return ds.assign({U10: (("time", "latitude", "longitude"), u)})


def _oor_init(m, tmp_path, ds):
    idx = m.land_index(ds.land_sea_mask.isel(time=0).values)
    path = tmp_path / "o.zarr"
    m.create_store(path, ds, V3, idx, T48, source="synthetic", fingerprint="fp")
    return path, idx


def _oor_fill(m, path, ds, idx, start="2000-01-01", end="2000-01-02T23", **kw):
    return m.fill_range(path, ds, V3, idx, start, end, source="synthetic", fingerprint="fp", threads=2, **kw)


def _oor_store(m, tmp_path, ds):
    path, idx = _oor_init(m, tmp_path, ds)
    _oor_fill(m, path, ds, idx)
    return path, idx


def _side(path, day):
    return path.with_name(path.name + ".out_of_range") / f"{day}T00.json"


def test_out_of_range_value_is_fill_at_that_cell_only_and_recorded(m, tmp_path):
    ds = _ds_u10()
    path, idx = _oor_store(m, tmp_path, ds)
    g = zarr.open_group(path)
    u = g[U10][:]
    assert u[30, 1] == m.FILL and (np.delete(u.ravel(), 30 * 3 + 1) == m.pack(U10, np.array([3.0]))[0]).all()
    st = xr.open_zarr(path, consolidated=False)
    for v in VARS:
        assert np.abs(st[v].values - ds[v].values.reshape(48, -1)[:, idx]).max() <= m.PACK[v][0] / 2 * (1 + 1e-6) + 1e-6
    assert (g["hour_status"][:] == m.OK).all()
    assert json.loads(_side(path, "2000-01-02").read_text()) == [REC30]  # file of the 24 h chunk holding the hour
    assert not _side(path, "2000-01-01").exists() and not (path / "out_of_range").exists()
    assert m.audit(path, V3) == []
    assert zarr.open_group(path).attrs["out_of_range_values"] == [REC30]
    g["hour_status"][:] = 0  # block redone from a clean source: stale record file removed
    _oor_fill(m, path, _ds_u10(bad=3.0), idx)
    assert not _side(path, "2000-01-02").exists()
    assert m.audit(path, V3) == [] and zarr.open_group(path).attrs["out_of_range_values"] == []


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_non_finite_value_in_ok_hour_still_fatal(m, tmp_path, bad):
    ds = _ds_u10(bad=bad)
    with pytest.raises(ValueError, match="pack range or NaN"):
        _oor_store(m, tmp_path, ds)
    assert (zarr.open_group(tmp_path / "o.zarr")["hour_status"][:] == 0).all()
    assert not (tmp_path / "o.zarr.out_of_range").exists()


def test_audit_raises_if_recorded_position_is_not_fill(m, tmp_path):
    path, _ = _oor_store(m, tmp_path, _ds_u10())
    zarr.open_group(path)[U10][30, 1] = np.int16(5)
    with pytest.raises(RuntimeError, match="does not hold FILL"):
        m.audit(path, V3)
    with pytest.raises(RuntimeError, match="does not hold FILL"):  # also when vars excludes the record's variable
        m.audit(path, VARS)


def test_audit_raises_on_unrecorded_fill_in_ok_hour(m, tmp_path):
    path, _ = _oor_store(m, tmp_path, _ds_u10())
    _side(path, "2000-01-02").unlink()
    with pytest.raises(RuntimeError, match="FILL code inside an OK hour"):
        m.audit(path, V3)


def test_crash_after_record_publication_retry_other_range_no_stale_or_duplicate(m, tmp_path, monkeypatch):
    ds = _ds_u10()
    path, idx = _oor_init(m, tmp_path, ds)
    real = m.os.replace

    def crash(a, b):  # record file published, then the job dies before the status write
        real(a, b)
        if str(b).endswith(".json"):  # zarr also writes chunks via os.replace
            raise RuntimeError("killed")

    monkeypatch.setattr(m.os, "replace", crash)
    with pytest.raises(RuntimeError, match="killed"):
        _oor_fill(m, path, ds, idx)  # one monthly block over both days
    assert _side(path, "2000-01-02").exists() and (zarr.open_group(path)["hour_status"][:] == 0).all()
    monkeypatch.setattr(m.os, "replace", real)
    _oor_fill(m, path, ds, idx, start="2000-01-02", block="D")  # retry with a different aligned range
    _oor_fill(m, path, ds, idx, end="2000-01-01T23", block="D")
    assert m.audit(path, V3) == []
    assert zarr.open_group(path).attrs["out_of_range_values"] == [REC30]


def test_two_disjoint_fills_both_keep_their_records(m, tmp_path):
    ds = _ds_u10(hours=(5, 30))
    path, idx = _oor_init(m, tmp_path, ds)
    _oor_fill(m, path, ds, idx, end="2000-01-01T23")
    _oor_fill(m, path, ds, idx, start="2000-01-02")
    assert json.loads(_side(path, "2000-01-01").read_text()) == [REC5]
    assert json.loads(_side(path, "2000-01-02").read_text()) == [REC30]
    m.audit(path, V3)
    assert zarr.open_group(path).attrs["out_of_range_values"] == [REC5, REC30]


def test_create_store_refuses_existing_record_dir(m, tmp_path):
    ds = _ds_u10()
    (tmp_path / "o.zarr.out_of_range").mkdir()
    with pytest.raises(ValueError, match="out_of_range"):
        _oor_init(m, tmp_path, ds)
    assert not (tmp_path / "o.zarr").exists()


@pytest.mark.parametrize("bad, match", [
    ({"var": "foo"}, "undeclared variable"),
    ({"cell": -1}, "cell not an int"),
    ({"cell": 3}, "cell not an int"),
    ({"cell": 1.0}, "cell not an int"),
    ({"cell": True}, "cell not an int"),
    ({"hour": "2001-01-01T00:00"}, "outside the store time axis"),
    ("missing", "is not OK"),
    ("duplicate", "duplicate"),
])
def test_audit_rejects_invalid_records(m, tmp_path, bad, match):
    path, _ = _oor_store(m, tmp_path, _ds_u10())
    side = _side(path, "2000-01-02")
    if bad == "missing":
        zarr.open_group(path)["hour_status"][30] = m.MISSING
    elif bad == "duplicate":
        side.with_name("2000-01-03T00.json").write_text(json.dumps([REC30]))
    else:
        side.write_text(json.dumps([REC30, {**REC30, **bad}]))
    with pytest.raises(RuntimeError, match=match):
        m.audit(path, V3)
    assert "out_of_range_values" not in zarr.open_group(path).attrs


# ---- task 4 review round 2 ----
def _untouched(m, path):
    g = zarr.open_group(path)
    assert (g["hour_status"][:] == 0).all() and all((g[v][:] == m.FILL).all() for v in V3)
    assert not path.with_name(path.name + ".out_of_range").exists()


@pytest.mark.parametrize("block", ["h", "6h"])
def test_fill_refuses_block_starting_inside_a_store_chunk(m, tmp_path, block):
    ds = _ds_u10()
    path, idx = _oor_init(m, tmp_path, ds)
    with pytest.raises(ValueError, match="starts inside"):
        _oor_fill(m, path, ds, idx, block=block)
    _untouched(m, path)


def test_fill_refuses_vars_other_than_store_variables(m, tmp_path):
    ds = _ds_u10()
    path, idx = _oor_init(m, tmp_path, ds)
    for vs in (VARS, V3[::-1]):
        with pytest.raises(ValueError, match="store variables"):
            m.fill_range(path, ds, vs, idx, "2000-01-01", "2000-01-02T23", source="synthetic", fingerprint="fp")
    _untouched(m, path)


def test_audit_duplicate_detected_on_resolved_hour(m, tmp_path):
    path, _ = _oor_store(m, tmp_path, _ds_u10())
    _side(path, "2000-01-02").write_text(json.dumps([REC30, {**REC30, "hour": "2000-01-02T06:00:00"}]))
    with pytest.raises(RuntimeError, match="duplicate"):
        m.audit(path, V3)
