"""cmip6_ensemble_bias: window, regrid, bias and z-score on a known answer."""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest

_SRC = os.path.normpath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), os.pardir, os.pardir,
    "scripts", "validate", "amip_bias", "cmip6_ensemble_bias.py"))


def _load():
    spec = importlib.util.spec_from_file_location("_cmip6_ens_test", _SRC)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_window_selection_and_coverage(tmp_path):
    xr = pytest.importorskip("xarray")
    ce = _load()
    # 1-deg synthetic CMIP6 file: Jan 2000 = 3, Jan 2001 = 7, Feb 2001 = 11.
    # Two Januaries, so a month-only (year-blind) selection gives the wrong 5.
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    vals = np.stack([np.full((lat.size, lon.size), x) for x in (3.0, 7.0, 11.0)])
    cftime = pytest.importorskip("cftime")
    time = [cftime.DatetimeNoLeap(y, m, 16) for y, m in
            ((2000, 1), (2001, 1), (2001, 2))]
    da = xr.DataArray(vals, dims=("time", "lat", "lon"),
                      coords={"time": time, "lat": lat, "lon": lon},
                      attrs={"units": "%"})
    f = tmp_path / "clt_Amon_X_amip_r1i1p1f1_gn_200001-200102.nc"
    da.to_dataset(name="clt").to_netcdf(f)
    got, _, _ = ce.window_mean([str(f)], "clt", [(2001, 1)])
    np.testing.assert_allclose(got, 7.0)
    got, _, _ = ce.window_mean([str(f)], "clt", [(2000, 1), (2001, 2)])
    np.testing.assert_allclose(got, 7.0)
    with pytest.raises(LookupError):              # month absent -> left out
        ce.window_mean([str(f)], "clt", [(2001, 3)])
    with pytest.raises(SystemExit):               # outside AMIP -> fatal
        ce.check_window([(2015, 1)])
    ce.check_window([(1979, 1), (2014, 12)])


def test_regrid_bias_and_zscore_known_answer():
    pytest.importorskip("xarray")                 # regional_bias imports it
    ce = _load()
    # model grid 5 deg; source 1 deg field constant within each 5-deg box,
    # so the area-weighted binning must return the box value exactly.
    mlat = np.arange(-87.5, 90.0, 5.0)
    mlon = np.arange(2.5, 360.0, 5.0)
    box = np.add.outer(np.arange(mlat.size), 0.1 * np.arange(mlon.size))
    src = np.repeat(np.repeat(box, 5, axis=0), 5, axis=1)
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    np.testing.assert_allclose(ce.rb.bin_to_model(src, lat, lon, mlat, mlon),
                               box, rtol=1e-12)

    ref = box
    models = np.stack([box + 1.0, box + 3.0, box + 5.0])  # biases 1, 3, 5
    lego = box + 8.0                                     # bias 8
    lego[0, 0] = np.nan                                  # masked in legoESM
    models[1, 3, 4] = np.nan                             # masked in one model
    st = ce.ensemble_stats(lego, ref, models)
    assert not st["valid"][0, 0] and not st["valid"][3, 4]
    assert st["valid"].sum() == box.size - 2
    v = st["valid"]
    np.testing.assert_allclose(st["b_mmm"][v], 3.0)
    np.testing.assert_allclose(st["spread"][v], 2.0)     # ddof=1 sd of 1,3,5
    np.testing.assert_allclose(st["z"][v], 4.0)
    assert st["z_ok"][v].all()
    # a cell where the models agree (spread 0.1 < 0.1 x median 2) is masked
    agree = models.copy()
    agree[:, 5, 6] = ref[5, 6] + np.array([3.0, 3.1, 3.2])
    sa = ce.ensemble_stats(lego, ref, agree)
    assert sa["valid"][5, 6] and not sa["z_ok"][5, 6]
    assert np.isnan(sa["z"][5, 6]) and np.isfinite(sa["z"][5, 7])
    assert np.isnan(st["z"][0, 0])
    np.testing.assert_allclose(ce.area_mean(st["b_lego"], mlat, v), 8.0)
    np.testing.assert_allclose(ce.area_rms(st["b_mod"][2], mlat, v), 5.0)
    assert ce.rank_of(4.0, [1.0, 3.0, 5.0]) == 3
    assert ce.rank_of(0.5, [1.0, 3.0, 5.0]) == 1


def test_lowest_f_member(tmp_path):
    pytest.importorskip("xarray")
    ce = _load()
    for m in ("r1i1p1f10", "r1i1p1f2", "r2i1p1f1"):
        (tmp_path / "I" / "M" / "amip" / m).mkdir(parents=True)
    assert ce.list_models(str(tmp_path)) == {"M": ("I", "r1i1p1f2")}
    # same model under a second institute, even one with no r1 member: fatal
    (tmp_path / "A" / "M" / "amip").mkdir(parents=True)
    with pytest.raises(SystemExit):
        ce.list_models(str(tmp_path))


def test_model_field_albedo_is_ratio_of_binned_fluxes(tmp_path):
    """File-backed: month selection, binning with cos weights, ratio order."""
    xr = pytest.importorskip("xarray")
    cftime = pytest.importorskip("cftime")
    ce = _load()
    lat = np.arange(-89.5, 90.0, 1.0)
    lon = np.arange(0.5, 360.0, 1.0)
    mlat = np.arange(-87.5, 90.0, 5.0)
    mlon = np.arange(2.5, 360.0, 5.0)
    # rsdt and the albedo both vary inside each 5-deg box and are correlated,
    # so the mean of ratios differs from the ratio of binned means.
    k = np.arange(lat.size) % 5
    rsdt = (100.0 + 60.0 * k)[:, None] + 10.0 * np.cos(np.deg2rad(lon))[None, :]
    alb = np.broadcast_to((0.1 + 0.1 * k)[:, None], rsdt.shape)
    time = [cftime.DatetimeNoLeap(2000, 1, 16), cftime.DatetimeNoLeap(2001, 1, 16)]
    files = {}
    for v, f in (("rsut", alb * rsdt), ("rsdt", rsdt)):
        da = xr.DataArray(np.stack([f * 0.5, f]), dims=("time", "lat", "lon"),
                          coords={"time": time, "lat": lat, "lon": lon},
                          attrs={"units": "W m-2"})
        p = tmp_path / f"{v}_Amon_M_amip_r1i1p1f1_gn_200001-200112.nc"
        da.to_dataset(name=v).to_netcdf(p)
        files[v] = [str(p)]
    got = ce.model_field("albedo", files, [(2001, 1)], mlat, mlon)
    # independent answer: cos-lat weighted 5x5 block means, then the ratio
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones_like(rsdt)

    def block(a):
        num = (a * w).reshape(36, 5, 72, 5).sum(axis=(1, 3))
        return num / w.reshape(36, 5, 72, 5).sum(axis=(1, 3))
    want = block(alb * rsdt) / block(rsdt)
    np.testing.assert_allclose(got, want, rtol=1e-10)
    assert not np.allclose(got, block(alb), rtol=1e-6)   # ratio order matters


def test_corrections_apply_to_exact_entries_only():
    pytest.importorskip("xarray")
    ce = _load()
    assert set(ce.CORRECTIONS) == {
        ("FGOALS-f3-L", "clt", "r1i1p1f1", "v20190422"),
        ("GFDL-AM4", "clt", "r1i1p1f1", "v20180807"),
        ("CIESM", "clt", "r1i1p1f1", "v20200417"),
        ("CAMS-CSM1-0", "evspsbl", "r1i1p1f1", "v20190708"),
        ("CIESM", "pr", "r1i1p1f1", "v20200417")}
    want = {"clt": 100.0, "evspsbl": -1.0, "pr": 1000.0}
    for (model, var, member, ver), entry in ce.CORRECTIONS.items():
        assert len(entry) == 3 and all(entry[1:])       # reason + evidence
        assert ce.correction(model, var, member, ver) == (want[var], entry[1])
        # any one key field changed -> no correction
        for alt in ((model + "X", var, member, ver), (model, "tas", member, ver),
                    (model, var, "r1i1p1f2", ver), (model, var, member, "v1")):
            assert ce.correction(*alt) == (1.0, None)
    # the other variables of a corrected model are untouched
    assert ce.correction("CIESM", "evspsbl", "r1i1p1f1", "v20200417") == (1.0, None)
    assert ce.correction("CAMS-CSM1-0", "pr", "r1i1p1f1", "v20190708") == (1.0, None)


def _cmor(root, run, var, label, span="197901-197901", val=1.0):
    xr = pytest.importorskip("xarray")
    d = root / run / "cmor" / "Amon"
    d.mkdir(parents=True, exist_ok=True)
    f = d / f"{var}_Amon_legoESM-1-0_amip_r1i1p1f1_{label}_{span}.nc"
    t = xr.DataArray([15.5], dims="time",
                     attrs={"units": "days since 1979-01-01",
                            "calendar": "noleap"})
    xr.Dataset({var: ("time", [val])}, coords={"time": t}).to_netcdf(f)
    return f


def test_loader_grid_labels_gn_or_gr_only(tmp_path, monkeypatch):
    ce = _load()
    monkeypatch.setattr(ce.rb, "ROOT", str(tmp_path))
    run = "exp_1/off"                              # nested run name, no symlink
    _cmor(tmp_path, run, "rsut", "gr")
    _cmor(tmp_path, run, "rsut", "grx", val=7.0)   # not gn/gr: ignored, sorts last
    _cmor(tmp_path, run, "rsut", "gn1", val=9.0)   # not gn: no mixed-grid error
    assert float(ce.rb._load_model(run, "rsut")["rsut"][0]) == 1.0
    assert ce.run_window(run) == [(1979, 1)]
    _cmor(tmp_path, run, "rsut", "gn")             # same var on both grids
    with pytest.raises(SystemExit, match="both gn and gr"):
        ce.rb._load_model(run, "rsut")
    with pytest.raises(SystemExit, match="both gn and gr"):
        ce.run_window(run)


def test_run_window_counts_gr_files(tmp_path, monkeypatch):
    ce = _load()
    monkeypatch.setattr(ce.rb, "ROOT", str(tmp_path))
    _cmor(tmp_path, "r", "rsut", "gr", "197901-197901")
    _cmor(tmp_path, "r", "rsut", "gr", "197902-197902")
    with pytest.raises(SystemExit, match="has 2 CMOR rsut files"):
        ce.run_window("r")


def test_slash_in_run_name_gives_flat_output_names(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    pytest.importorskip("cartopy")                 # figure_a draws the maps
    ce = _load()
    lat = np.arange(-87.5, 90.0, 5.0)
    lon = np.arange(2.5, 360.0, 5.0)
    ref = np.add.outer(np.arange(lat.size), 0.1 * np.arange(lon.size))
    models = np.stack([ref + 1.0, ref + 3.0, ref + 5.0])
    st = ce.ensemble_stats(ref + 8.0, ref, models)
    names = ["A", "B", "C"]
    rows = [("clt", "obs", lat, lon, names, st, ref + 8.0, ref)]
    meta = {("clt", n): ("r1i1p1f1", "gn v1", "") for n in names}
    window = [(1979, 1)]
    monkeypatch.setattr(ce, "collect", lambda run, v: (window, rows, [], meta))
    saved = []
    monkeypatch.setattr(ce, "_save", lambda fig, out: saved.append(out))
    assert ce.main(["--run", "exp_1/off", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "cmip6_rms_exp_1__off.csv").is_file()
    assert tmp_path / "cmip6_rms_rank_exp_1__off.png" in saved
    assert tmp_path / "cmip6_bias_maps_exp_1__off.png" in saved
    assert all(p.parent == tmp_path for p in saved)


# ---------------------------------------------- multi-model page cache ----
def _nc(tmp_path, name, var, time, data, lat, lon, units, plev=None):
    xr = pytest.importorskip("xarray")
    dims = ("time", "lat", "lon") if plev is None else ("time", "plev", "lat", "lon")
    coords = {"time": time, "lat": lat, "lon": lon}
    if plev is not None:
        coords["plev"] = plev
    da = xr.DataArray(data, dims=dims, coords=coords, attrs={"units": units})
    p = tmp_path / name
    da.to_dataset(name=var).to_netcdf(p)
    return str(p)


def test_read_window_keeps_window_order_and_levels(tmp_path):
    cftime = pytest.importorskip("cftime")
    ce = _load()
    lat, lon = np.array([-45.0, 45.0]), np.array([90.0, 270.0])
    plev = np.array([100000.0, 50000.0, 25000.0])
    time = [cftime.DatetimeNoLeap(1979, m, 16) for m in (1, 2, 3)]
    data = (np.arange(3)[:, None, None, None] * 10.0
            + np.arange(3)[None, :, None, None] + np.zeros((3, 3, 2, 2)))
    f = _nc(tmp_path, "ta_Amon_M_amip_r1i1p1f1_gn_197901-197903.nc", "ta", time,
            data, lat, lon, "K", plev)
    got, _, _ = ce.read_window([f], "ta", [(1979, 3), (1979, 1)], [25000.0, 100000.0])
    np.testing.assert_allclose(got[:, :, 0, 0], [[22.0, 20.0], [2.0, 0.0]])
    with pytest.raises(LookupError, match="plev 85000"):
        ce.read_window([f], "ta", [(1979, 1)], [85000.0])
    # window_mean is the mean of read_window, unchanged for a single level
    m, _, _ = ce.window_mean([f], "ta", [(1979, 1), (1979, 2)], plev=50000.0)
    np.testing.assert_allclose(m, 6.0)


def test_read_year_days_whole_model_year_and_missing_day(tmp_path):
    cftime = pytest.importorskip("cftime")
    ce = _load()
    lat, lon = np.array([-45.0, 45.0]), np.array([90.0, 270.0])
    t360 = [cftime.Datetime360Day(1980, m, d) for m in range(1, 13) for d in range(1, 31)]
    f = _nc(tmp_path, "rlut_day_M_amip_r1i1p1f1_gn_19800101-19801230.nc", "rlut",
            t360, np.ones((360, 2, 2)), lat, lon, "W m-2")
    a, dates, *_rest, cal = ce.read_year_days([f], "rlut", [1980])
    assert a.shape == (360, 2, 2) and cal == "360_day" and dates[-1] == (1980, 12, 30)
    assert ce.days_in_year(1980, "standard") == 366
    assert ce.days_in_year(1980, "noleap") == 365
    tnl = [t for t in (cftime.DatetimeNoLeap(1979, 1, 1) + __import__("datetime").timedelta(days=i)
                       for i in range(365)) if not (t.month == 7 and t.day == 4)]
    g = _nc(tmp_path, "rlut_day_N_amip_r1i1p1f1_gn_19790101-19791231.nc", "rlut",
            tnl, np.ones((364, 2, 2)), lat, lon, "W m-2")
    with pytest.raises(LookupError, match="364 daily steps"):
        ce.read_year_days([g], "rlut", [1979])


def test_covers_refuses_a_coarser_native_grid():
    ce = _load()
    mlat = np.arange(-88.75, 90.0, 2.5)
    mlon = np.arange(0.0, 360.0, 2.5)
    fine = (np.arange(-89.5, 90.0, 1.0), np.arange(0.5, 360.0, 1.0))
    t63 = (np.linspace(-87.86, 87.86, 64), np.arange(128) * 2.8125)
    assert ce.covers(*fine, mlat, mlon)
    assert not ce.covers(*t63, mlat, mlon)


def test_lat_bin_zonal_known_answer_and_nan():
    ce = _load()
    src = np.array([-3.0, -1.0, 1.0, 3.0])
    zm = np.array([[1.0, 2.0, 3.0, 4.0], [1.0, np.nan, 3.0, 4.0]])
    got = ce.lat_bin_zonal(zm, src, np.array([-2.0, 2.0]))
    w = np.cos(np.deg2rad(src))
    np.testing.assert_allclose(got[0], [(w[0] + 2 * w[1]) / (w[0] + w[1]), (3 * w[2] + 4 * w[3]) / (w[2] + w[3])])
    assert np.isnan(got[1, 0]) and np.isfinite(got[1, 1])
    assert np.isnan(ce.lat_bin_zonal(zm, src, np.array([-20.0, -16.0]))).all()


def test_fixed_set_ignores_only_the_exempt_cloud_water():
    ce = _load()
    mon, day = ce.mmm_keys()
    full = {k: "ok" for k in mon}
    st = {"A": dict(full), "B": dict(full, mon_clwvi="no Amon clwvi"),
          "C": dict(full, mon_tauu="no Amon tauu"), "D": dict(full, **{k: "x" for k in day})}
    assert ce.fixed_set(st) == ["A", "B", "D"]
    assert "mon_clivi" in mon and "zm_va" in mon and "lev_zg500" in mon


def test_bin_failure_excludes_the_model_instead_of_stopping():
    pytest.importorskip("xarray")
    ce = _load()
    mlat = np.arange(-87.5, 90.0, 5.0)
    mlon = np.arange(2.5, 360.0, 5.0)
    f = np.ones((36, 72))
    f[3, :] = np.nan                               # a whole row of cells empty
    with pytest.raises(LookupError, match="no reference data"):
        ce._bin_or_exclude(f, mlat, mlon, mlat, mlon, "M x")


def test_reference_first_year_selects_one_calendar_year(tmp_path):
    xr = pytest.importorskip("xarray")
    ce = _load()
    lat = np.arange(-87.5, 90.0, 5.0)
    lon = np.arange(2.5, 360.0, 5.0)
    time = xr.date_range("1979-01-01", periods=36, freq="MS", use_cftime=False) + np.timedelta64(14, "D")
    year = np.array([t.year for t in time.to_pydatetime()], float)
    (tmp_path / "tas").mkdir()
    xr.Dataset({"tas": (("time", "lat", "lon"), np.broadcast_to(year[:, None, None], (36, lat.size, lon.size)).copy())},
               coords={"time": time, "lat": lat, "lon": lon}).to_netcdf(tmp_path / "tas" / "tas.nc")
    one = ce.rb._ref_clim("tas", [1, 2], lat, lon, src=str(tmp_path), first_year=1980, last_year=1980)
    np.testing.assert_allclose(one, 1980.0)
    both = ce.rb._ref_clim("tas", [1], lat, lon, src=str(tmp_path), last_year=1980)   # default start 1979
    np.testing.assert_allclose(both, 1979.5)


def test_stationary_eddy_flux_known_answer_and_below_ground():
    ce = _load()
    lon = np.deg2rad(np.arange(0.0, 360.0, 10.0))
    v = 2.0 + 3.0 * np.cos(lon)
    t = 250.0 + 4.0 * np.cos(lon) + 1.0 * np.sin(lon)
    got = ce.stationary_eddy_flux(v[None], t[None])
    np.testing.assert_allclose(got, [6.0], rtol=1e-12)          # mean of 3 cos * 4 cos = 6
    vn, tn = v.copy(), t.copy()
    vn[:18] = np.nan                                            # half the circle below ground
    ok = np.isfinite(vn)
    want = np.mean((v[ok] - v[ok].mean()) * (t[ok] - t[ok].mean()))
    np.testing.assert_allclose(ce.stationary_eddy_flux(vn[None], tn[None]), [want], rtol=1e-12)
    assert np.isnan(ce.stationary_eddy_flux(np.full((1, 36), np.nan), t[None]))[0]
