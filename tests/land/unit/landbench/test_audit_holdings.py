"""Unit tests for scripts/data/landbench/audit_holdings.py (synthetic files only)."""

from __future__ import annotations

import importlib.util
import pathlib
import zipfile

import numpy as np
import pandas as pd
import xarray as xr

_REPO = pathlib.Path(__file__).resolve().parents[4]
_DIR = _REPO / "scripts" / "data" / "landbench"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _write_year(path, year, res=0.25):
    t = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    lat = np.arange(-1.0, 1.0 + res / 2, res)
    lon = np.arange(0.0, 2.0, res)
    sm = np.zeros((t.size, lat.size, lon.size), np.float32)
    xr.Dataset({"SM": (("time", "lat", "lon"), sm)},
               coords={"time": t, "lat": lat, "lon": lon}).to_netcdf(path)


def test_audit_one_netcdf(tmp_path):
    m = _load("audit_holdings")
    _write_year(tmp_path / "sm_2001.nc", 2001)
    _write_year(tmp_path / "sm_2002.nc", 2002)
    r = m.audit_one("sm", str(tmp_path / "sm_*.nc"))
    assert r["n_files"] == 2
    assert r["time_start"] == "2001-01-01"
    assert r["time_end"] == "2002-12-31"
    assert r["dt"] == "1D"
    assert r["grid_res"] == 0.25
    assert r["variables"] == ["SM"]
    assert r["gapfill_hint"] is False


def test_audit_one_fluxnet_zip(tmp_path):
    m = _load("audit_holdings")
    ts = pd.date_range("2009-01-01 00:00", periods=96, freq="30min")
    df = pd.DataFrame({
        "TIMESTAMP_START": ts.strftime("%Y%m%d%H%M"),
        "TIMESTAMP_END": (ts + pd.Timedelta("30min")).strftime("%Y%m%d%H%M"),
        "LE_F_MDS": 1.0, "LE_F_MDS_QC": 0,
    })
    z = tmp_path / "FLX_XX-Abc_FLUXNET2015_FULLSET_2009-2009_1-4.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("FLX_XX-Abc_FLUXNET2015_FULLSET_DD_2009-2009_1-4.csv", "TIMESTAMP,X\n20090101,1\n")
        zf.writestr("FLX_XX-Abc_FLUXNET2015_FULLSET_HH_2009-2009_1-4.csv", df.to_csv(index=False))
    r = m.audit_one("fx", str(tmp_path / "*.zip"))
    assert r["dt"] == "30min"
    assert "LE_F_MDS_QC" in r["variables"]
    assert r["time_start"] == "2009-01-01"  # midnight -> date only
    assert r["time_end"] == "2009-01-02T23:30"


def test_gapfill_hint(tmp_path):
    m = _load("audit_holdings")
    _write_year(tmp_path / "x_GAPFILLED_2001.nc", 2001)
    assert m.audit_one("g", str(tmp_path / "*.nc"))["gapfill_hint"] is True


def test_missing_glob_does_not_raise(tmp_path):
    m = _load("audit_holdings")
    assert m.audit_one("none", str(tmp_path / "nope*.nc")) == {"n_files": 0}


def test_holdings_schema():
    h = _load("holdings").HOLDINGS
    assert h
    for v in h.values():
        assert v["class"] in {"target", "optional_eval", "forcing", "ancillary"}
        assert v["glob"].startswith("/")
