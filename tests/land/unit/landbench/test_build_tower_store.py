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


def test_all_targets_covered(m):
    assert set(m.QC_TARGETS) | {"NETRAD"} == set(m.TARGETS)


def _qc_targets():  # derived from the module so a new target cannot escape the parametrisation
    p = _REPO / "scripts/data/landbench/build_tower_store.py"
    spec = importlib.util.spec_from_file_location("build_tower_store_params", p)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return sorted(mod.QC_TARGETS)


@pytest.fixture(params=_qc_targets())
def qc_var(request):
    return request.param


def test_every_target_keeps_only_own_qc0(m, qc_var):
    """Every QC column is bad (1) except the one QC_TARGETS maps this variable to ([0, 1, 0])."""
    idx = pd.date_range("2014-01-01", periods=3, freq="30min")
    raw = pd.DataFrame({v: [10.0, 20, 30] for v in m.QC_TARGETS}, index=idx)
    for qc in set(m.QC_TARGETS.values()):
        raw[qc] = 1
    raw[m.QC_TARGETS[qc_var]] = [0, 1, 0]
    t = m.target_frame(raw)
    np.testing.assert_array_equal(t[qc_var], [10, np.nan, 30])
    for other in m.QC_TARGETS:
        if m.QC_TARGETS[other] != m.QC_TARGETS[qc_var]:
            assert t[other].isna().all()  # a different QC column (all bad) must not leak through


def test_qc_mapping_hardcoded_and_opposing_flags(m):
    expected = {"LE_F_MDS": "LE_F_MDS_QC", "H_F_MDS": "H_F_MDS_QC", "G_F_MDS": "G_F_MDS_QC",
                "NEE_VUT_REF": "NEE_VUT_REF_QC", "GPP_NT_VUT_REF": "NEE_VUT_REF_QC",
                "RECO_NT_VUT_REF": "NEE_VUT_REF_QC", "SWC_F_MDS_1": "SWC_F_MDS_1_QC", "TS_F_MDS_1": "TS_F_MDS_1_QC"}
    assert m.QC_TARGETS == expected
    idx = pd.date_range("2014-01-01", periods=2, freq="30min")
    raw = pd.DataFrame({v: [10.0, 10.0] for v in expected}, index=idx)
    for qc in set(expected.values()):
        raw[qc] = 1
    raw["NEE_VUT_REF_QC"] = [0, 1]  # NEE good at t0 only
    raw["LE_F_MDS_QC"] = [1, 0]  # LE good at t1 only (opposite)
    t = m.target_frame(raw)
    for v in ("NEE_VUT_REF", "GPP_NT_VUT_REF", "RECO_NT_VUT_REF"):
        np.testing.assert_array_equal(t[v], [10, np.nan])
    np.testing.assert_array_equal(t.LE_F_MDS, [np.nan, 10])
    for v in ("H_F_MDS", "G_F_MDS", "SWC_F_MDS_1", "TS_F_MDS_1"):
        assert t[v].isna().all()


def test_inf_is_nan_and_does_not_block_fallback(m):
    df = pd.DataFrame({"LE_F_MDS": [np.inf, -np.inf, 3.0], "LE_F_MDS_QC": [0, 0, 0]})
    np.testing.assert_array_equal(m.measured_only(df, "LE_F_MDS", "LE_F_MDS_QC"), [np.nan, np.nan, 3])
    idx = pd.date_range("2014-01-01", periods=4, freq="30min", name="time")
    old = m.target_frame(pd.DataFrame({"LE_F_MDS": 1.0, "LE_F_MDS_QC": 0}, index=idx))
    new = m.target_frame(pd.DataFrame({"LE_F_MDS": np.inf, "LE_F_MDS_QC": 0}, index=idx))  # +inf with QC 0
    assert new.LE_F_MDS.isna().all()
    out = m.merge_releases([("old", old), ("new", new)])
    assert (out.source_LE_F_MDS == "old").all() and (out.LE_F_MDS == 1.0).all()


def test_value_without_qc_column_is_nan(m):
    idx = pd.date_range("2014-01-01", periods=2, freq="30min")
    raw = pd.DataFrame({v: [1.0, 2.0] for v in m.QC_TARGETS}, index=idx)  # no QC columns at all
    t = m.target_frame(raw)
    assert t[list(m.QC_TARGETS)].isna().all().all()


def test_netrad_range_and_ancillary(m):
    idx = pd.date_range("2014-01-01", periods=3, freq="30min")
    raw = pd.DataFrame({"NETRAD": [100.0, -9999, 5000], "SW_IN_POT": [0.0, 50, -9999]}, index=idx)
    t = m.target_frame(raw)
    np.testing.assert_array_equal(t.NETRAD, [100, np.nan, np.nan])
    np.testing.assert_array_equal(t.SW_IN_POT, [0, 50, np.nan])


def _frame(start, end, **cols):
    i = pd.date_range(start, end, freq="30min", inclusive="left", name="time")
    return pd.DataFrame({k: v for k, v in cols.items()}, index=i).astype(float)


def test_merge_newer_wins_per_variable_year_not_per_timestep(m):
    old = _frame("2014-01-01", "2015-01-01", LE=1.0, H=1.0)
    # newer release covers only the first half of 2014; its LE is entirely missing (QC -> NaN)
    new = _frame("2014-01-01", "2014-07-01", LE=np.nan, H=2.0)
    out = m.merge_releases([("old", old), ("new", new)])
    y = out[out.index.year == 2014]
    assert out.index.is_unique and out.index.is_monotonic_increasing
    # H: newer has values in 2014 -> whole year from new: old rows after new's span NOT kept
    assert (y.source_H == "new").all()
    assert (y.H[y.index < "2014-07-01"] == 2.0).all() and y.H[y.index >= "2014-07-01"].isna().all()
    # LE: newer has zero kept values in 2014 -> whole year from old
    assert (y.source_LE == "old").all() and (y.LE == 1.0).all()
    assert out.attrs["n_fallback"] == 1


def test_merge_unique_years_and_dedup_contract(m):
    a = _frame("2013-12-31", "2014-01-02", LE=1.0)
    b = _frame("2014-01-01", "2014-01-03", LE=2.0)
    out = m.merge_releases([("a", a), ("b", b)])
    assert (out[out.index.year == 2013].source_LE == "a").all()
    assert (out[out.index.year == 2014].source_LE == "b").all()
    with pytest.raises(ValueError):
        m.merge_releases([("dup", pd.concat([a, a]))])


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


def _beck(tmp_path):
    from PIL import Image
    pix = np.zeros((180, 360), np.uint8)
    pix[79, 200] = 27  # lat 10.5 -> row 79, lon 20.5 -> col 200 (1 deg pixels)
    beck = tmp_path / "beck.tif"
    Image.fromarray(pix, mode="P").save(beck)
    return str(beck)


def _zip(tmp_path, site, tag, text):
    zp = tmp_path / f"FLX_{site}_FLUXNET2015_FULLSET_2014-2014_1-4.zip"
    name = f"FLX_{site}_FLUXNET2015_FULLSET_{tag}_2014-2014_1-4.csv"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(name, text)
    return (f"fluxnet2015:{zp.name}", str(zp), name)


def test_build_store_end_to_end(m, tmp_path):
    import xarray as xr
    hh = _csv(30, 96)
    # one duplicated timestamp row + 2 rows before the axis start
    lines = hh.splitlines()
    early = ["201312312330,1.0,0,1.0", "201312312300,1.0,0,1.0"]
    hh = "\n".join([lines[0], *early, *lines[1:], lines[3]]) + "\n"
    sites = {"AA-Hr1": [_zip(tmp_path, "AA-Hr1", "HR", _csv(60, 48))], "AA-Hh1": [_zip(tmp_path, "AA-Hh1", "HH", hh)]}
    meta = pd.DataFrame({"lat": [10.5], "lon": [20.5], "igbp": ["ENF"]}, index=["AA-Hr1"])  # AA-Hh1 has no meta
    out = str(tmp_path / "s.zarr")
    m.build_store(sites, meta, _beck(tmp_path), out, t0="2014-01-01 00:00", t1="2014-01-03 23:30", log=lambda *_: None)
    ds = xr.open_zarr(out).load()  # DEFAULT (consolidated) open must see the end-of-run attrs
    assert ds.koppen.sel(site="AA-Hr1").item() == "Dfc" and ds.koppen.sel(site="AA-Hh1").item() == ""
    assert ds.dt_native.sel(site="AA-Hr1").item() == 60 and ds.dt_native.sel(site="AA-Hh1").item() == 30
    le = ds.LE_F_MDS.sel(site="AA-Hr1").values
    assert np.isfinite(le[0::2][:48]).all() and np.isnan(le[1::2][:48]).all()  # hourly stamps only
    assert np.isfinite(ds.LE_F_MDS.sel(site="AA-Hh1").values[:96]).all()
    assert np.isnan(ds.LE_F_MDS.sel(site="AA-Hh1").values[96:]).all()
    assert "git_sha" in ds.attrs and "run_start_utc" in ds.attrs and "run_end_utc" in ds.attrs
    assert ds.attrs["time_convention"] == "TIMESTAMP_START, local standard time"
    assert ds.attrs["n_duplicate_timestamps_dropped"] == 1 and ds.attrs["n_rows_outside_axis_dropped"] == 2
    srcmap = __import__("json").loads(ds.attrs["source_by_site_year_var"])
    assert ds.attrs["release_labels"][srcmap["AA-Hr1"]["2014"]["LE_F_MDS"]].startswith("fluxnet2015:")


def test_site_mixing_hr_and_hh_raises(m, tmp_path):
    old = pd.read_csv(io.StringIO(_csv(60, 48)))  # hourly release carries the only SWC
    old["SWC_F_MDS_1"], old["SWC_F_MDS_1_QC"] = 5.0, 0
    pz = tmp_path / "old.zip"
    name = "FLX_AA-Mix_FLUXNET2015_FULLSET_HR_2014-2014_1-4.csv"
    with zipfile.ZipFile(pz, "w") as z:
        z.writestr(name, old.to_csv(index=False))
    new = _zip(tmp_path, "AA-Mix", "HH", _csv(30, 96))  # newest, half-hourly, no SWC: LE from here, SWC from old
    sites = {"AA-Mix": [("fluxnet2015:old.zip", str(pz), name), new]}
    out = str(tmp_path / "m.zarr")
    with pytest.raises(ValueError, match=r"AA-Mix.*2014"):  # HR (only SWC) + HH (LE) contribute in one site-year
        m.build_store(sites, pd.DataFrame(columns=["lat", "lon", "igbp"]), _beck(tmp_path), out,
                      t0="2014-01-01 00:00", t1="2014-01-03 23:30", log=lambda *_: None)


def test_dt_native_year_differs_between_years(m, tmp_path):
    import xarray as xr
    t = pd.date_range("2014-12-31 00:00", periods=96, freq="60min")  # hourly in 2014 and 2015 (4 days)
    a = pd.DataFrame({"TIMESTAMP_START": t.strftime("%Y%m%d%H%M"), "LE_F_MDS": 1.0, "LE_F_MDS_QC": 0})
    t2 = pd.date_range("2016-01-01 00:00", periods=96, freq="30min")
    b = pd.DataFrame({"TIMESTAMP_START": t2.strftime("%Y%m%d%H%M"), "LE_F_MDS": 1.0, "LE_F_MDS_QC": 0})
    sites = {"AA-Chg": [_zip(tmp_path, "AA-Chg", "HR", a.to_csv(index=False))]}
    zp = tmp_path / "second.zip"
    nm = "FLX_AA-Chg_FLUXNET2015_FULLSET_HH_2016-2016_1-4.csv"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr(nm, b.to_csv(index=False))
    sites["AA-Chg"].append(("fluxnet2015:second.zip", str(zp), nm))
    out = str(tmp_path / "c.zarr")
    m.build_store(sites, pd.DataFrame(columns=["lat", "lon", "igbp"]), _beck(tmp_path), out,
                  t0="2014-12-31 00:00", t1="2016-01-04 23:30", log=lambda *_: None)
    ds = xr.open_zarr(out).load()
    assert [ds.dt_native_year.sel(site="AA-Chg", year=y).item() for y in (2014, 2015, 2016)] == [60, 60, 30]


def test_site_with_no_rows_in_axis_is_dropped(m, tmp_path):
    import xarray as xr
    sites = {"AA-Hh1": [_zip(tmp_path, "AA-Hh1", "HH", _csv(30, 96))]}
    old = _csv(30, 96).replace("2014", "1995")  # all rows before the axis
    sites["AA-Old"] = [_zip(tmp_path, "AA-Old", "HH", old)]
    out = str(tmp_path / "d.zarr")
    m.build_store(sites, pd.DataFrame(columns=["lat", "lon", "igbp"]), _beck(tmp_path), out,
                  t0="2014-01-01 00:00", t1="2014-01-03 23:30", log=lambda *_: None)
    ds = xr.open_zarr(out).load()
    assert list(ds.site.values) == ["AA-Hh1"]
    assert ds.attrs["sites_dropped_no_rows_in_axis"] == ["AA-Old"] and ds.attrs["n_sites_dropped_no_rows_in_axis"] == 1
    assert ds.attrs["n_rows_outside_axis_dropped"] == 96  # the dropped site's rows are still counted


def test_hh_and_hr_members_of_one_zip_keep_their_own_rows(m, tmp_path):
    import xarray as xr
    hr = _csv(60, 48)  # 2014-01-01..02 hourly, LE = 0..47
    t = pd.date_range("2015-01-01", periods=96, freq="30min")
    hh = pd.DataFrame({"TIMESTAMP_START": t.strftime("%Y%m%d%H%M"), "LE_F_MDS": 7.0, "LE_F_MDS_QC": 0}).to_csv(index=False)
    zp = tmp_path / "AMERIFLUX_X.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("X/AMF_AA-Two_FLUXNET_FULLSET_HR_2014-2014_3-5.csv", hr)
        z.writestr("X/AMF_AA-Two_FLUXNET_FULLSET_HH_2015-2015_3-5.csv", hh)
    found = m.discover({"fluxnet2015": {"glob": str(tmp_path / "none*")}, "ameriflux_2025": {"glob": str(zp)},
                        "icos_2025": {"glob": str(tmp_path / "none*")}})
    labels = [l for l, _, _ in found["AA-Two"]]
    assert len(labels) == 2 and len(set(labels)) == 2  # one label per member, not per zip
    out = str(tmp_path / "t.zarr")
    m.build_store(found, pd.DataFrame(columns=["lat", "lon", "igbp"]), _beck(tmp_path), out,
                  t0="2014-01-01 00:00", t1="2015-01-02 23:30", log=lambda *_: None)
    ds = xr.open_zarr(out).load()
    le = ds.LE_F_MDS.sel(site="AA-Two")
    assert le.sel(time="2014-01-01 00:00").item() == 0.0 and le.sel(time="2014-01-01 01:00").item() == 1.0
    assert np.isnan(le.sel(time="2014-01-01 00:30").item())  # hourly member: no half-hour value
    assert le.sel(time="2015-01-01 00:30").item() == 7.0
    assert [ds.dt_native_year.sel(site="AA-Two", year=y).item() for y in (2014, 2015)] == [60, 30]
    labs = ds.attrs["release_labels"]
    sm = __import__("json").loads(ds.attrs["source_by_site_year_var"])["AA-Two"]
    assert labs[sm["2014"]["LE_F_MDS"]].endswith("HR_2014-2014_3-5.csv") and labs[sm["2015"]["LE_F_MDS"]].endswith("HH_2015-2015_3-5.csv")


def test_duplicate_member_labels_raise(m, tmp_path):
    z = _zip(tmp_path, "AA-Dup", "HH", _csv(30, 96))
    with pytest.raises(ValueError, match="duplicate member labels"):
        m.build_store({"AA-Dup": [z, z]}, pd.DataFrame(columns=["lat", "lon", "igbp"]), _beck(tmp_path),
                      str(tmp_path / "x.zarr"), t0="2014-01-01 00:00", t1="2014-01-03 23:30", log=lambda *_: None)


# ---- daily re-aggregation from measured steps (Task 3) ----
def _day(m_, n_days=1, dt=30, measured=None, polar=False):
    """(hh, sw, dt_minutes): hh = step index (float), sw>0 for steps 12..35 (day), else night; polar -> all day."""
    import xarray as xr
    t = pd.date_range("2014-01-01", periods=48 * n_days, freq="30min")
    k = np.arange(t.size) % 48
    sw = np.where((k >= 12) & (k < 36), 500.0, 0.0)
    if polar:
        sw = np.full(t.size, 500.0)
    hh = np.arange(t.size, dtype=float)
    if dt == 60:
        hh[k % 2 == 1] = np.nan
        sw[k % 2 == 1] = np.nan
    if measured is not None:
        hh[~measured] = np.nan
    mk = lambda a: xr.DataArray(a, dims="time", coords={"time": t})
    return mk(hh), mk(sw), dt


def test_daily_full_day_equals_mean(m):
    hh, sw, dt = _day(m)
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert d.item() == pytest.approx(float(hh.mean()))
    assert d.coverage_day.item() == 1.0 and d.coverage_night.item() == 1.0


def test_daily_night_gap_fails_even_if_overall_above_threshold(m):
    meas = np.ones(48, bool)
    meas[[0, 1, 2, 3, 4, 5, 6, 7, 8]] = False  # 9 of 24 night steps missing: 39/48 = 0.81 overall (a combined rule passes), night 15/24
    hh, sw, dt = _day(m, measured=meas)
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert np.isnan(d.item())
    assert d.coverage_night.item() == pytest.approx(15 / 24) and d.coverage_day.item() == 1.0


def test_daily_all_night_measured_day_085(m):
    meas = np.ones(48, bool)
    meas[[12, 13, 14, 15]] = False  # 20/24 = 0.8333 day
    meas[[16]] = False  # 19/24 = 0.79 -> fails
    hh, sw, dt = _day(m, measured=meas)
    assert np.isnan(m.daily_from_measured(hh, 0.8, sw, dt).item())
    meas[16] = True
    hh, sw, dt = _day(m, measured=meas)
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    v, k = hh.values, np.arange(48)
    day, night = (k >= 12) & (k < 36), ~((k >= 12) & (k < 36))
    assert d.item() == pytest.approx((24 * v[meas & day].mean() + 24 * v[meas & night].mean()) / 48)
    assert d.coverage_day.item() == pytest.approx(20 / 24)


def test_daily_stratified_differs_from_plain_mean(m):
    meas = np.ones(48, bool)
    meas[:4] = False  # 20/24 night measured (0.833 >= 0.8)
    hh, sw, dt = _day(m, measured=meas)
    hh.values[:] = np.where((np.arange(48) >= 12) & (np.arange(48) < 36), 10.0, 0.0)
    hh.values[~meas] = np.nan
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert float(np.nanmean(hh.values)) == pytest.approx(240 / 44)  # plain mean of measured: NOT the answer
    assert d.item() == pytest.approx(5.0)  # (24*10 + 24*0) / 48


def test_daily_inf_is_not_measured(m):
    hh, sw, dt = _day(m)
    hh.values[:10] = np.inf  # 10 night steps unmeasured: night 14/24 -> NaN
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert np.isnan(d.item()) and d.coverage_night.item() == pytest.approx(14 / 24)


def test_daily_every_interval_must_be_30_min(m):
    hh, sw, dt = _day(m, n_days=1)
    t = hh.time.values.copy()
    t[30:] = t[30:] + np.timedelta64(30, "m")  # a gap after row 29: 48 rows, first interval fine
    with pytest.raises(AssertionError, match="30 min"):
        m.daily_from_measured(hh.assign_coords(time=t), 0.8, sw.assign_coords(time=t), dt)


def test_build_daily_store_refuses_store_without_qc_rule(m, tmp_path):
    import xarray as xr
    t = pd.date_range("2014-01-01", periods=48, freq="30min")
    src = xr.Dataset({v: (("site", "time"), np.zeros((1, 48), "float32")) for v in m.VARS},
                     coords={"site": ["a"], "time": t, "year": [2014]})
    src.to_zarr(str(tmp_path / "n.zarr"))
    with pytest.raises(ValueError, match="qc_rule"):
        m.build_daily_store(str(tmp_path / "n.zarr"), str(tmp_path / "o.zarr"), log=lambda *_: None)


def test_daily_exactly_at_threshold_passes(m):
    # 10-step toy: 8/10 measured must pass (exact 0.8)
    import xarray as xr
    t = pd.date_range("2014-01-01", periods=48, freq="30min")
    sw2 = np.where(np.arange(48) < 10, 500.0, 0.0)  # 10 day steps, 38 night
    h = np.arange(48.0)
    h[[0, 1]] = np.nan
    mk = lambda a: xr.DataArray(a, dims="time", coords={"time": t})
    assert np.isfinite(m.daily_from_measured(mk(h), 0.8, mk(sw2), 30).item())


def test_daily_hourly_site_off_hours_not_missing(m):
    hh, sw, dt = _day(m, dt=60)
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert d.item() == pytest.approx(float(np.nanmean(hh.values)))
    assert d.coverage_day.item() == 1.0 and d.coverage_night.item() == 1.0


def test_daily_polar_day_only_day_rule(m):
    meas = np.ones(48, bool)
    meas[:9] = False  # 39/48 = 0.8125
    hh, sw, dt = _day(m, measured=meas, polar=True)
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert d.item() == pytest.approx(float(hh.values[meas].mean()))
    assert np.isnan(d.coverage_night.item())
    meas[:10] = False  # 38/48 = 0.79
    hh, sw, dt = _day(m, measured=meas, polar=True)
    assert np.isnan(m.daily_from_measured(hh, 0.8, sw, dt).item())


def test_daily_missing_sw_gives_nan_and_two_days_independent(m):
    hh, sw, dt = _day(m, n_days=2)
    sw[5] = np.nan  # day 1 only
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert np.isnan(d.values[0]) and np.isfinite(d.values[1])
    assert str(d.time.values[1])[:10] == "2014-01-02"


def test_daily_dt_per_year_zero_gives_nan(m):
    import xarray as xr
    hh, sw, _ = _day(m)
    dty = xr.DataArray([0], dims="year", coords={"year": [2014]})
    assert np.isnan(m.daily_from_measured(hh, 0.8, sw, dty).item())


def test_daily_default_min_frac_is_named_constant(m):
    assert m.MIN_DAILY_COVERAGE == 0.8
    import inspect
    assert inspect.signature(m.daily_from_measured).parameters["min_frac"].default == m.MIN_DAILY_COVERAGE


def test_build_daily_store_end_to_end(m, tmp_path):
    import xarray as xr
    hh = _csv(30, 96)  # 2 days of LE 0..95, QC 0, SW_IN_POT = 1 (all "day")
    z = _zip(tmp_path, "AA-Day", "HH", hh)
    src = str(tmp_path / "hh.zarr")
    m.build_store({"AA-Day": [z]}, pd.DataFrame(columns=["lat", "lon", "igbp"]), _beck(tmp_path), src,
                  t0="2014-01-01 00:00", t1="2014-01-03 23:30", log=lambda *_: None)
    out = str(tmp_path / "daily.zarr")
    m.build_daily_store(src, out, log=lambda *_: None)
    ds = xr.open_zarr(out).load()
    le = ds.LE_F_MDS.sel(site="AA-Day").values
    assert le[0] == pytest.approx(np.arange(48).mean()) and le[1] == pytest.approx(np.arange(48, 96).mean())
    assert np.isnan(le[2])  # third day has no data
    assert ds.LE_F_MDS_coverage_day.sel(site="AA-Day").values[:2].tolist() == [1.0, 1.0]
    assert np.isnan(ds.LE_F_MDS_coverage_day.sel(site="AA-Day").values[2])  # sw missing -> unclassifiable
    assert np.isnan(ds.LE_F_MDS_coverage_night.sel(site="AA-Day").values[0])  # no night steps
    assert ds.attrs["min_daily_coverage"] == 0.8 and "rule" in ds.attrs and ds.attrs["git_sha"]


def test_daily_all_steps_missing_sw_present(m):
    hh, sw, dt = _day(m, measured=np.zeros(48, bool))
    d = m.daily_from_measured(hh, 0.8, sw, dt)
    assert np.isnan(d.item()) and d.coverage_day.item() == 0.0 and d.coverage_night.item() == 0.0


def test_daily_axis_asserts(m):
    hh, sw, dt = _day(m, n_days=2)
    with pytest.raises(AssertionError, match="00:00"):
        m.daily_from_measured(hh.isel(time=slice(1, 49)), 0.8, sw.isel(time=slice(1, 49)), dt)
    with pytest.raises(AssertionError, match="same time"):
        m.daily_from_measured(hh, 0.8, sw.assign_coords(time=sw.time + np.timedelta64(30, "m")), dt)
    with pytest.raises(AssertionError, match="whole"):
        m.daily_from_measured(hh.isel(time=slice(0, 47)), 0.8, sw.isel(time=slice(0, 47)), dt)


def test_daily_store_empty_site_list_does_not_crash(m, tmp_path):
    import xarray as xr
    t = pd.date_range("2014-01-01", periods=48, freq="30min")
    src = xr.Dataset({v: (("site", "time"), np.zeros((0, 48), "float32")) for v in m.VARS},
                     coords={"site": np.array([], str), "time": t, "year": [2014], "lat": ("site", []), "lon": ("site", []),
                             "igbp": ("site", np.array([], str)), "koppen": ("site", np.array([], str))})
    src["dt_native_year"] = (("site", "year"), np.zeros((0, 1), "int32"))
    src.attrs["qc_rule"] = "x"
    src.to_zarr(str(tmp_path / "e.zarr"))
    m.build_daily_store(str(tmp_path / "e.zarr"), str(tmp_path / "o.zarr"), log=lambda *_: None)


def _disc(tmp_path, zips):
    for n in zips:
        with zipfile.ZipFile(tmp_path / n, "w") as z:
            z.writestr(f"FLX_GF-Guy_FLUXNET2015_FULLSET_HH_{n[:-4]}.csv", "x")
    none = {"glob": str(tmp_path / "none*")}
    return {"fluxnet2015": {"glob": str(tmp_path / "*.zip")}, "ameriflux_2025": none, "icos_2025": none}


def test_discover_drops_beta_archive(m, tmp_path):
    h = _disc(tmp_path, ["FLX_GF-Guy_FLUXNET2015_FULLSET_2004-2014_2-4.zip", "FLX_GF-Guy_FLUXNET2015_FULLSET_2004-2020_beta-3.zip"])
    msgs = []
    found = m.discover(h, log=msgs.append)
    assert [pathlib.Path(z).name for _, z, _ in found["GF-Guy"]] == ["FLX_GF-Guy_FLUXNET2015_FULLSET_2004-2014_2-4.zip"]
    assert len(msgs) == 1 and "beta" in msgs[0]


def test_discover_two_non_beta_archives_raise(m, tmp_path):
    h = _disc(tmp_path, ["FLX_GF-Guy_FLUXNET2015_FULLSET_2004-2014_2-4.zip", "FLX_GF-Guy_FLUXNET2015_FULLSET_2004-2020_3-1.zip"])
    with pytest.raises(ValueError, match="GF-Guy"):
        m.discover(h, log=lambda *_: None)
