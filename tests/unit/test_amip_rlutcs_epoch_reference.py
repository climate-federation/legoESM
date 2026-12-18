"""#2109 clear-sky OLR split: the exact-sum decomposition and the run-month parser."""
from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest
import xarray as xr

_P = (pathlib.Path(__file__).resolve().parents[2]
      / "scripts" / "validate" / "amip_bias" / "rlutcs_epoch_reference.py")


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("_amipbias_rlutcs_epoch", _P)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


def test_decompose_recovers_offsets_and_closes(mod):
    mod.selftest()
    rng = np.random.default_rng(1)
    f = [rng.random((4, 5)) * 100 for _ in range(6)]
    t = mod.decompose(*f)
    np.testing.assert_allclose(t["A"], t["M"] + t["W"] + t["E"] + t["B"] + t["S"], atol=1e-12)
    np.testing.assert_allclose(t["M"], f[0] - f[5])
    np.testing.assert_allclose(t["W"], f[5] - f[4])


def test_one_per_year_refuses_duplicate_standing_in_for_missing(mod):
    times = np.array(["2001-01-01", "2002-01-01", "2002-01-01"], dtype="datetime64[ns]")
    da = xr.DataArray([1.0, 2.0, 3.0], dims="time", coords={"time": times})
    with pytest.raises(SystemExit):
        mod._one_per_year(da, 1, [2001, 2002, 2003], "x")


def test_finite_refuses_nan(mod):
    with pytest.raises(SystemExit):
        mod._finite("x", np.array([1.0, np.nan]))


@pytest.mark.parametrize("t,want", [(380.5, (1980, 1)), (196.5, (1979, 7)), (15.0, (1979, 1)),
                                    (364.5, (1979, 12))])
def test_run_year_month(mod, t, want):
    d = xr.Dataset(coords={"time": ("time", [t], {"units": "days since 1979-01-01",
                                                  "calendar": "noleap"})})
    assert mod.run_year_month(d) == want


def test_run_year_month_refuses_other_calendar(mod):
    d = xr.Dataset(coords={"time": ("time", [10.0], {"units": "days since 1979-01-01",
                                                     "calendar": "standard"})})
    with pytest.raises(SystemExit):
        mod.run_year_month(d)


def test_one_per_year_keeps_exact_years(mod):
    times = np.array(["2001-01-01", "2001-07-01", "2002-01-01"], dtype="datetime64[ns]")
    da = xr.DataArray([1.0, 5.0, 3.0], dims="time", coords={"time": times})
    assert float(mod._one_per_year(da, 1, [2001, 2002], "x").mean()) == 2.0


def _manifest(tmp_path, argv):
    import json
    (tmp_path / "r").mkdir()
    (tmp_path / "r" / "run_manifest.json").write_text(json.dumps({"run": {"argv": argv}}))


@pytest.mark.parametrize("start,days,ym,want", [(360, 30, (1980, 1), (1, 25)),
                                                (180, 30, (1979, 7), (1, 29)),
                                                (0, 365, (1979, 2), (1, 28))])
def test_simulated_days(mod, tmp_path, monkeypatch, start, days, ym, want):
    argv = ["run_amip.py", "--days", str(days)]
    if start:
        argv += ["--restart-from", f"/x/start_day_{start:04d}.npz"]
    _manifest(tmp_path, argv)
    monkeypatch.setattr(mod.rb, "ROOT", str(tmp_path))
    assert mod.simulated_days("r", *ym) == want


def _daily_nc(path, b0, b1, value=250.0):
    d = xr.Dataset({"rlutcs": (("time", "lat", "lon"), np.full((1, 2, 2), value)),
                    "time_bnds": (("time", "bnds"), np.array([[b0, b1]], dtype="datetime64[ns]"))},
                   coords={"time": np.array([b0], dtype="datetime64[ns]"),
                           "lat": [0.0, 1.0], "lon": [0.0, 1.0]})
    d.to_netcdf(path)
    return str(path)


def test_window_of_wrong_month_is_refused(mod, tmp_path):
    p = _daily_nc(tmp_path / "w.nc", "1979-07-01T12:30", "1979-07-29T12:30")
    assert float(mod._era5_daily_mean(p, 1979, 7, 1, 29, "w").mean()) == 250.0
    with pytest.raises(SystemExit):
        mod._era5_daily_mean(p, 1980, 1, 1, 25, "w")
    with pytest.raises(SystemExit):
        mod._era5_daily_mean(p, 1979, 7, 1, 31, "w")


def test_nan_reference_refused_before_time_mean(mod):
    times = np.array(["2001-01-01", "2002-01-01"], dtype="datetime64[ns]")
    da = xr.DataArray([[1.0, np.nan], [2.0, 3.0]], dims=("time", "x"), coords={"time": times})
    with pytest.raises(SystemExit):
        mod._one_per_year(da, 1, [2001, 2002], "x")


def test_binned_refuses_nonfinite_cell_sharing_a_bin(mod):
    # 10 x 10 one-degree cells fill one 5-degree bin each; one inf among valid cells.
    v = np.full((10, 10), 250.0)
    v[2, 3] = np.inf
    da = xr.DataArray(v, dims=("lat", "lon"),
                      coords={"lat": np.arange(10) + 0.5, "lon": np.arange(10) + 0.5})
    good = xr.DataArray(np.full((10, 10), 250.0), dims=("lat", "lon"), coords=da.coords)
    mlat, mlon = np.array([2.5, 7.5]), np.array([2.5, 7.5])
    np.testing.assert_allclose(mod._binned(good, mlat, mlon, "ok"), 250.0)
    with pytest.raises(SystemExit):
        mod._binned(da, mlat, mlon, "planted inf")
