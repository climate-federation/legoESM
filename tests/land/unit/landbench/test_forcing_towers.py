import io
import pathlib
import sys
import zipfile
from contextlib import nullcontext

import numpy as np
import pandas as pd
import pytest
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/data/landbench"))
import forcing_towers as ft  # noqa: E402

from legoesm import constants  # noqa: E402

N = 48 * 10
NH = 24 * 10


def era5(**kw):
    """Constant ERA5 at one tower, labels 0 .. NH; override any variable."""
    base = {"2m_temperature": 293.15, "2m_dewpoint_temperature": 283.15, "surface_pressure": 95000.0,
            "10m_u_component_of_wind": 3.0, "10m_v_component_of_wind": -4.0,
            "surface_solar_radiation_downwards": 0.0, "surface_thermal_radiation_downwards": 3600 * 300.0}
    return {k: np.asarray(kw.get(k, np.full(NH + 1, v)), float) for k, v in base.items()}


def csv(rows, step, cols="TIMESTAMP_START,TA_F_MDS,TA_F_MDS_QC,PA,WS,P"):
    t = pd.date_range("2005-01-01", periods=len(rows), freq=step).strftime("%Y%m%d%H%M")
    return io.BytesIO("\n".join([cols, *(f"{a},{b}" for a, b in zip(t, rows))]).encode())


@pytest.mark.parametrize("off", [-7.0, 0.0, 9.5])
def test_utc_offset_and_wrong_latitude(off):
    from legoesm import constants
    from legoesm.core.solar import cos_zenith_angle
    t = pd.date_range("2005-01-01", periods=48 * 365, freq="30min")
    lon = off * 15 + 4.0
    cz = cos_zenith_angle(np.deg2rad(40.0), np.deg2rad(lon), t.dayofyear.values, t.hour.values + t.minute.values / 60 + 0.25 - off)
    pot = constants.S_0 * np.maximum(np.asarray(cz), 0)
    o, mis = ft.utc_offset(pot, t, 40.0, lon)
    assert o == off and mis < 0.01
    with pytest.raises(ValueError, match="does not match lat 50"):
        ft.utc_offset(pot, t, 50.0, lon)
    hourly = np.where(t.minute == 0, (pot + np.roll(pot, -1)) / 2, np.nan)
    assert ft.utc_offset(hourly, t, 40.0, lon)[0] == off
    mixed = np.where(np.arange(len(t)) < 48 * 300, hourly, pot)  # hourly first, half-hourly later
    o, mis = ft.utc_offset(mixed, t, 40.0, lon)
    assert o == off and mis < 0.02  # hourly means at sunrise; 0.05 with the wrong interval centre


def test_nearest_cell_across_the_dateline():
    i, km = ft.nearest_cell([0.0, 10.0], [-179.95, 20.1], [0.0, 0.0, 10.0], [179.75, 0.0, 20.0])
    assert i.tolist() == [0, 2]
    np.testing.assert_allclose(km, [0.3 * 111.2, 0.1 * 111.2 * np.cos(np.deg2rad(10))], rtol=1e-3)


@pytest.mark.parametrize("off", [0.0, -5.0, 9.5])
def test_era5_steps_time_axis(off):
    """A ramp in UTC comes back at local step centres; accumulations labelled h + 1 land on the interval h .. h + 1."""
    lab, day2 = np.arange(NH + 1), slice(48, N - 48)
    utc = np.arange(N) / 2 - off
    flux = 3600.0 * (lab - 1)  # interval h .. h + 1 carries the value h
    o = ft.era5_steps(era5(**{"2m_temperature": 200 + 0.1 * lab, "surface_thermal_radiation_downwards": flux}),
                      np.arange(NH, dtype=float), off, np.full(N, np.nan), N)
    np.testing.assert_allclose(o["TA"][day2], (200 + 0.1 * (utc + 0.25) - constants.T_freeze)[day2], atol=1e-9)
    np.testing.assert_allclose(o["LW_IN"][day2], np.floor(utc)[day2])
    np.testing.assert_allclose(o["P"][day2], np.floor(utc)[day2] / 2)
    lo, hi = utc < 0, utc >= NH  # outside ERA5: the same hour of the neighbouring day
    np.testing.assert_allclose(o["LW_IN"][lo], np.floor(utc)[lo] + 24)
    np.testing.assert_allclose(o["P"][hi], (np.floor(utc)[hi] - 24) / 2)
    assert lo.sum() + hi.sum() == abs(2 * off) and all(np.isfinite(v).all() for v in o.values())
    assert o["WS"][60] == pytest.approx(5) and o["PA"][60] == pytest.approx(95)
    vpd = ft.era5_steps(era5(), np.zeros(NH), off, np.full(N, np.nan), N)["VPD"]
    np.testing.assert_allclose(vpd, 23.37 - 12.27, atol=0.1)  # e_s(20 C) - e_s(10 C), hPa


def test_shortwave_split_keeps_the_hourly_mean():
    sw = np.full(NH + 1, 3600 * 100.0)
    pot = np.tile([100.0, 300.0], N // 2)
    pot[100:102] = 0      # night in the potential radiation: hourly value unchanged
    pot[200] = np.nan     # unknown: unchanged
    o = ft.era5_steps(era5(surface_solar_radiation_downwards=sw), np.zeros(NH), 0.0, pot, N)["SW_IN"]
    assert o[:2].tolist() == [50, 150] and o[100:102].tolist() == [100, 100] and o[200:202].tolist() == [100, 100]
    np.testing.assert_allclose(o.reshape(-1, 2).mean(1), 100)
    ramp = 3600.0 * np.maximum(np.arange(NH + 1) - 1, 0)  # UTC hour h carries h W m-2
    half = ft.era5_steps(era5(surface_solar_radiation_downwards=ramp), np.zeros(NH), 9.5, np.arange(1.0, N + 1), N)["SW_IN"]
    np.testing.assert_allclose(half[21:91].reshape(-1, 2).mean(1), np.arange(1, 36))  # 10:30 + 11:00 local = 01-02 UTC


def test_met_frame_quality_range_and_hourly():
    f = ft.met_frame(csv(["10,0,95,2,1", "11,1,95,2,1", "12,0,-9999,61,-1", "13,0,30,2,101"], "30min"))
    assert f["TA"].tolist()[0] == 10 and np.isnan(f["TA"].iloc[1]) and f["TA"].iloc[2] == 12
    assert f["PA"].notna().tolist() == [True, True, False, False]
    assert f["WS"].notna().tolist() == [True, True, False, True] and f["P"].notna().tolist() == [True, True, False, False]
    assert f["LW_IN"].isna().all()
    h = ft.met_frame(csv(["10,0,95,2,3", "12,0,95,2,5"], "60min"))
    assert h["TA"].tolist() == [10, 10, 12, 12] and h["P"].tolist() == [1.5, 1.5, 2.5, 2.5]
    assert (np.diff(h.index.values) == np.timedelta64(30, "m")).all()
    f = csv(["10,0,95,2,3"] * 3, "60min").getvalue().replace(b"200501010200", b"200501010130")
    with pytest.raises(ValueError, match="regular"):
        ft.met_frame(io.BytesIO(f))


def test_correct_monthly_pooled_and_none():
    month = np.repeat([1, 2, 3], 1000)
    era = np.tile([1.0, 3.0], 1500)
    obs = np.full(3000, np.nan)
    obs[:400] = era[:400] + 5          # January: enough
    obs[1000:1200] = era[1000:1200] + 2  # February: too few -> pooled (400 x 5 + 200 x 2) / 600 = 4
    y, f = ft.correct(obs, era, month, "add")
    assert f == ft.CORRECTED
    np.testing.assert_allclose([y[0] - era[0], y[1000] - era[1000], y[2000] - era[2000]], [5, 4, 4])
    y, _ = ft.correct(np.where(month == 1, era * 2, np.nan), era, month, "ratio")
    np.testing.assert_allclose(y, era * 2)
    y, _ = ft.correct(era * (era + 1), era, month, "ratio")  # sums: (2 + 12) / (1 + 3); the mean ratio would be 3
    np.testing.assert_allclose(y, era * 3.5)
    dark = np.where(month == 1, 0.0, era)                      # January has no ERA5 light: pooled ratio, not 1
    dark[999] = 1e-9                                           # ... except one step the fit must not see
    y, f = ft.correct(np.where(month == 1, 0.0, era * 2) + np.where(np.arange(3000) == 999, np.nan, 0), dark, month, "ratio")
    np.testing.assert_allclose(y, dark * 2, rtol=1e-12)
    few = np.where(np.arange(3000) < ft.MIN_FIT - 1, 9.0, np.nan)
    assert ft.correct(few, era, month, "add")[1] == ft.RAW and np.array_equal(ft.correct(few, era, month, "add")[0], era)
    assert ft.correct(obs, era, month, None)[1] == ft.RAW
    assert ft.correct(np.full(3000, 5.0), np.zeros(3000), month, "ratio")[1] == ft.RAW  # nothing to scale
    np.testing.assert_array_equal(ft.correct(np.full(3000, -1.0), era, month, "ratio")[0], 0)  # night-time sensor offset


def test_fill_site_flags_and_values(tmp_path, monkeypatch):
    monkeypatch.setattr(ft.bt, "TIME_START", "2005-01-01 00:00")
    monkeypatch.setattr(ft.bt, "TIME_END", "2005-01-10 23:30")
    for k, v in era5().items():
        np.save(tmp_path / f"{k}.npy", v[None])
    np.save(tmp_path / "rain.npy", np.full((1, NH), 4.0))
    rows = [f"{15 if i % 2 else 17},{int(i >= 400)},95.5,-9999,{1 if i < 2 else -9999}" for i in range(N - 48)]
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("m.csv", csv(rows, "30min").getvalue())
    _, val, flag = ft.fill_site(("S", [("r", str(tmp_path / "a.zip"), "m.csv")], 0, 0.0, np.full(N, np.nan), str(tmp_path)))
    assert val["TA"][:2].tolist() == [17, 15] and (flag["TA"][:400] == ft.MEASURED).all()
    np.testing.assert_allclose(val["TA"][400:], 16, atol=1e-5)  # ERA5 20 C, measured mean 16 C -> correction -4
    assert (flag["TA"][400:] == ft.CORRECTED).all()
    np.testing.assert_allclose(val["PA"], 95.5)
    assert (flag["WS"] == ft.RAW).all() and np.allclose(val["WS"], 5)
    assert flag["P"][:3].tolist() == [0, 0, 2] and val["P"][:3].tolist() == [1, 1, 2]


def test_init_creates_an_unwritten_store_in_table_order(tmp_path, monkeypatch):
    monkeypatch.setattr(ft.bt, "TIME_START", "2005-01-01 00:00")
    monkeypatch.setattr(ft.bt, "TIME_END", "2005-01-10 23:30")
    ft.init(tmp_path / "t.zarr")
    d, s = xr.open_zarr(tmp_path / "t.zarr", consolidated=False), pd.read_csv(ft.SITES_CSV)
    assert d.site.values.tolist() == s.site.tolist() and len(s) == 453 and d.sizes["time"] == N
    assert d.coord_source.values.tolist() == s.coord_source.tolist()
    np.testing.assert_array_equal(d.utc_offset_h.values, s.utc_offset_h)
    assert all((d[v + "_flag"][:2].values == ft.UNWRITTEN).all() and np.isnan(d[v][:2].values).all() for v in ft.MET)
    with pytest.raises(FileExistsError):
        ft.init(tmp_path / "t.zarr")
    g = ft.zarr.open_group(tmp_path / "t.zarr")
    assert len(ft.site_table(g)) == 453
    g["utc_offset_h"][3] += 0.5
    with pytest.raises(ValueError, match="another version"):
        ft.site_table(g)


def test_no_potential_radiation_is_not_an_offset():
    t, pot = pd.date_range("2005-01-01", periods=480, freq="30min"), np.zeros(480)  # misfit against a zero mean: inf / NaN
    for p in (pot, np.full(480, np.nan)):
        with np.errstate(all="ignore"), pytest.warns() if np.isnan(p).all() else nullcontext(), pytest.raises(ValueError, match="does not match"):
            ft.utc_offset(p, t, 40.0, 0.0)


def test_filled_vpd_stays_below_saturation(tmp_path, monkeypatch):
    monkeypatch.setattr(ft.bt, "TIME_START", "2005-01-01 00:00")
    monkeypatch.setattr(ft.bt, "TIME_END", "2005-01-10 23:30")
    for k, v in era5().items():
        np.save(tmp_path / f"{k}.npy", v[None])
    np.save(tmp_path / "rain.npy", np.zeros((1, NH)))
    rows = [f"0,{int(i >= 400)},9,{int(i >= 400)}" for i in range(N)]  # measured: 0 C and an impossible 9 hPa (e_s = 6.1 hPa)
    with zipfile.ZipFile(tmp_path / "a.zip", "w") as z:
        z.writestr("m.csv", csv(rows, "30min", "TIMESTAMP_START,TA_F_MDS,TA_F_MDS_QC,VPD_F_MDS,VPD_F_MDS_QC").getvalue())
    _, val, flag = ft.fill_site(("S", [("r", str(tmp_path / "a.zip"), "m.csv")], 0, 0.0, np.full(N, np.nan), str(tmp_path)))
    np.testing.assert_allclose(val["VPD"][:400], 9)              # measured values are never altered
    np.testing.assert_allclose(val["VPD"][400:], 6.112, atol=0.01)
    assert (flag["VPD"][400:] == ft.CORRECTED).all()
