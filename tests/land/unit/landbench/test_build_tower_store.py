"""Unit tests for scripts/data/landbench/build_tower_store.py (synthetic files only).

Needs PYTHONPATH with packages/*/ and src (the module imports clean_fluxnet from a script that imports legoesm).
"""
from __future__ import annotations

import importlib.util
import io
import pathlib
import zipfile

import numpy as np
import pandas as pd
import pytest

_REPO = pathlib.Path(__file__).resolve().parents[4]


@pytest.fixture(scope="module")
def m():
    p = _REPO / "scripts/data/landbench/build_tower_store.py"
    spec = importlib.util.spec_from_file_location("build_tower_store", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_measured_only_keeps_qc0(m):
    df = pd.DataFrame({"LE_F_MDS": [1.0, 2, 3, 4, 5], "LE_F_MDS_QC": [0, 1, 2, 3, 0]})
    out = m.measured_only(df, "LE_F_MDS", "LE_F_MDS_QC")
    np.testing.assert_array_equal(out, [1, np.nan, np.nan, np.nan, 5])


def test_sentinel_is_nan(m):
    df = pd.DataFrame({"H_F_MDS": [-9999.0, 7.0], "H_F_MDS_QC": [0, 0]})
    out = m.measured_only(df, "H_F_MDS", "H_F_MDS_QC")
    assert np.isnan(out[0]) and out[1] == 7.0


def test_gpp_masked_by_nee_qc(m):
    idx = pd.date_range("2014-01-01", periods=3, freq="30min")
    raw = pd.DataFrame({"NEE_VUT_REF": [1.0, 2, 3], "NEE_VUT_REF_QC": [0, 2, 0],
                        "GPP_NT_VUT_REF": [9.0, 9, 9], "RECO_NT_VUT_REF": [8.0, 8, 8],
                        "NETRAD": [100.0, -9999, 5000], "SW_IN_POT": [0.0, 50, -9999]}, index=idx)
    t = m.target_frame(raw)
    np.testing.assert_array_equal(t.GPP_NT_VUT_REF, [9, np.nan, 9])
    np.testing.assert_array_equal(t.RECO_NT_VUT_REF, [8, np.nan, 8])
    np.testing.assert_array_equal(t.NETRAD, [100, np.nan, np.nan])  # sentinel and out-of-range dropped
    np.testing.assert_array_equal(t.SW_IN_POT, [0, 50, np.nan])
    assert t.LE_F_MDS.isna().all()  # absent columns -> NaN, not error


def test_merge_releases_later_release_wins_per_site_year(m):
    def frame(start, end, val):
        i = pd.date_range(start, end, freq="30min", inclusive="left", name="time")
        return pd.DataFrame({"LE_F_MDS": val}, index=i)
    old = frame("2013-12-31", "2015-01-02", 1.0)  # straddles 2013-2015
    new = frame("2014-01-01", "2015-01-01", 2.0)  # overlap year 2014 only
    out = m.merge_releases([("old", old), ("new", new)])
    assert out.index.is_unique and out.index.is_monotonic_increasing
    assert (out[out.index.year == 2014].source == "new").all()
    assert (out[out.index.year == 2014].LE_F_MDS == 2.0).all()
    assert (out[out.index.year == 2013].source == "old").all()
    assert (out[out.index.year == 2015].source == "old").all()
    assert len(out[out.index.year == 2014]) == len(new)  # no splice, no duplicates


def _csv(step_min, n, tag="HH"):
    t = pd.date_range("2014-01-01", periods=n, freq=f"{step_min}min")
    d = pd.DataFrame({"TIMESTAMP_START": t.strftime("%Y%m%d%H%M"), "LE_F_MDS": np.arange(n, dtype=float),
                      "LE_F_MDS_QC": 0, "SW_IN_POT": 1.0})
    return d.to_csv(index=False)


def test_hr_site_keeps_hourly_dt(m, tmp_path):
    zp = tmp_path / "FLX_AA-Hr1_FLUXNET2015_FULLSET_2014-2014_1-4.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("FLX_AA-Hr1_FLUXNET2015_FULLSET_HR_2014-2014_1-4.csv", _csv(60, 48))
        z.writestr("FLX_AA-Hr1_FLUXNET2015_ERAI_HH_1989-2014_1-4.csv", "junk")
    found = m.discover({k: {"glob": str(zp)} if k == "fluxnet2015" else {"glob": str(tmp_path / "none*")}
                        for k in ("fluxnet2015", "ameriflux_2025", "icos_2025")})
    assert list(found) == ["AA-Hr1"] and len(found["AA-Hr1"]) == 1  # ERA member skipped
    _, _, member = found["AA-Hr1"][0]
    raw = m.read_member(zipfile.ZipFile(zp).open(member))
    assert m.dt_native_minutes(raw.index) == 60


def test_build_store_end_to_end(m, tmp_path):
    import xarray as xr
    from PIL import Image
    zp = tmp_path / "FLX_AA-Hr1_FLUXNET2015_FULLSET_2014-2014_1-4.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("FLX_AA-Hr1_FLUXNET2015_FULLSET_HR_2014-2014_1-4.csv", _csv(60, 48))
    zq = tmp_path / "FLX_AA-Hh1_FLUXNET2015_FULLSET_2014-2014_1-4.zip"
    with zipfile.ZipFile(zq, "w") as z:
        z.writestr("FLX_AA-Hh1_FLUXNET2015_FULLSET_HH_2014-2014_1-4.csv", _csv(30, 96))
    sites = {"AA-Hr1": [("fluxnet2015:a", str(zp), "FLX_AA-Hr1_FLUXNET2015_FULLSET_HR_2014-2014_1-4.csv")],
             "AA-Hh1": [("fluxnet2015:b", str(zq), "FLX_AA-Hh1_FLUXNET2015_FULLSET_HH_2014-2014_1-4.csv")]}
    meta = pd.DataFrame({"lat": [10.5], "lon": [20.5], "igbp": ["ENF"]}, index=["AA-Hr1"])  # AA-Hh1 has no meta
    beck = tmp_path / "beck.tif"
    pix = np.zeros((180, 360), np.uint8)
    pix[79, 200] = 27  # lat 10.5 -> row 79, lon 20.5 -> col 200 (1 deg pixels)
    im = Image.fromarray(pix, mode="P")
    im.save(beck)
    out = str(tmp_path / "s.zarr")
    kept, tot = m.build_store(sites, meta, str(beck), out, t0="2014-01-01 00:00", t1="2014-01-03 23:30", log=lambda *_: None)
    ds = xr.open_zarr(out, consolidated=False).load()
    assert ds.koppen.sel(site="AA-Hr1").item() == "Dfc" and ds.koppen.sel(site="AA-Hh1").item() == ""
    assert ds.dt_native.sel(site="AA-Hr1").item() == 60 and ds.dt_native.sel(site="AA-Hh1").item() == 30
    le = ds.LE_F_MDS.sel(site="AA-Hr1").values
    assert np.isfinite(le[0::2][:48]).all() and np.isnan(le[1::2][:48]).all()  # hourly stamps only
    assert np.isfinite(ds.LE_F_MDS.sel(site="AA-Hh1").values[:96]).all()
    assert np.isnan(ds.LE_F_MDS.sel(site="AA-Hh1").values[96:]).all()
    assert "git_sha" in ds.attrs and "run_start_utc" in ds.attrs
