"""Unit tests for scripts/validate/landbench/score_grid.py on a small synthetic world."""
import hashlib
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pytest
import xarray as xr
import zarr

sys.path.insert(0, str(pathlib.Path(__file__).parents[4] / "scripts/validate/landbench"))
import score_grid as sg  # noqa: E402

DAYS = pd.date_range("2012-12-31", "2016-12-31")
TEST = pd.date_range("2015-01-01", "2016-12-31")


def patch(lat0, lon0):
    """Row-major numbers of 17 x 17 cells (4 x 4 degrees) from lat0 southward and lon0 eastward."""
    return ((round((90 - lat0) * 4) + np.arange(17))[:, None] * 1440 + round(lon0 * 4) + np.arange(17)).ravel()


# trained (north), held out, buffer, trained (south), held out with a class nobody was trained on
PATCHES = ((patch(44, 100), 0, "Dfb"), (patch(44, 110), 1, "Dfb"), (patch(44, 120), 2, "Dfb"), (patch(-40, 100), 0, "Cfb"), (patch(-40, 110), 1, "Aw"))
CELL = np.sort(np.concatenate([p for p, *_ in PATCHES]))
WHERE = [np.searchsorted(CELL, p) for p, *_ in PATCHES]
CODE, KOP = np.zeros(len(CELL), np.uint8), np.empty(len(CELL), "U3")
for _i, (_, _c, _k) in zip(WHERE, PATCHES):
    CODE[_i], KOP[_i] = _c, _k
LAT, LON = 90 - 0.25 * (CELL // 1440), 0.25 * (CELL % 1440)
# mean, annual amplitude, day-to-day scatter of the true daily fields
FIELDS = {"soil_moisture": (0.3, 0.1, 0.02), "snow_cover": (50, 30, 8), "lai": (3, 1.5, 0.5), "fpar": (0.5, 0.3, 0.1), "sif": (0.5, 0.3, 0.1),
          "sw_up": (60, 20, 6), "sw_down": (250, 0, 0), "lw_up": (380, 60, 10), "net_radiation": (80, 50, 10),
          "lst_1030": (295, 15, 3), "lst_1330": (300, 18, 3), "lst_2230": (280, 12, 3), "lst_0130": (278, 11, 3)}


def truth(v):
    mean, amp, noise = FIELDS[v]
    w = 2 * np.pi * (DAYS.dayofyear.values[:, None] - 0.5) / 365.25
    rng = np.random.default_rng(sum(map(ord, v)))
    slow = rng.standard_normal((len(DAYS) // 16 + 2, 1)).repeat(16, 0)[:len(DAYS)]  # survives the means over 8 to 16 days
    return mean * (1 + 0.1 * np.sin(np.arange(len(CELL)))) + np.where(LAT < 0, -1, 1) * -amp * np.cos(w) + noise * (slow + 0.3 * rng.standard_normal((len(DAYS), len(CELL))))


def put(path, time, cell, arrays, status=None, **coords):
    n = len(time)
    xr.Dataset(coords={"time": time, "cell_index": ("cell", cell), **coords}).to_zarr(path, consolidated=False)
    g = zarr.open_group(path)
    g.attrs["created_utc"] = "2026-01-01"
    for k, (x, attrs, fill) in arrays.items():
        a = g.create_array(k, shape=x.shape, chunks=(1, x.shape[1]), dtype=x.dtype, fill_value=fill, dimension_names=("time", "cell"), attributes=attrs)
        a[:] = x
    if status is not False:
        g.create_array("day_status", data=np.ones(n, "u1") if status is None else status, chunks=(n,), dimension_names=("time",))


def window(x, stamp, a, b):
    i = DAYS.get_indexer(stamp)
    return np.stack([x[j + a:j + b + 1].mean(0) for j in i])


def coded(x, scale, fill):
    return np.round(x / scale).astype("i2"), {"scale_factor": scale, "add_offset": 0.0}, fill


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("grid")
    t = {v: truth(v) for v in FIELDS}
    mp = pytest.MonkeyPatch()
    mp.setattr(sg, "ROOT", str(d))
    mp.setattr(sg, "DOCS", d / "docs")
    mp.setattr(sg, "pool", lambda: ThreadPoolExecutor(1))
    mp.setattr(sg.gs, "climate", lambda lat, lon: KOP)
    sg.land.cache_clear(), sg.one_degree.cache_clear()
    (d / "docs").mkdir()
    (d / "docs/splits_v2.json").write_text(json.dumps({"test_years": [2015, 2016]}))
    (d / "docs/grid_split_v1.json").write_text(json.dumps({"code_sha256": hashlib.sha256(CODE.tobytes()).hexdigest()}))
    xr.Dataset({"code": ("cell", CODE)}, coords={"cell_index": ("cell", CELL)}).to_zarr(d / "grid_split_v1.zarr")
    xr.Dataset(coords={"lat": ("cell", LAT), "lon": ("cell", LON), "cell_index": ("cell", CELL)}, attrs={"grid_shape": [721, 1440]}).to_zarr(
        d / "raw/era5_land_hourly.zarr", consolidated=False)
    day, period = DAYS[1:], pd.date_range("2013-01-13", "2016-12-20", freq="14D")
    count = np.full((len(day), len(CELL)), 25, "u2")
    put(d / "targets/soil_moisture_cci.zarr", day, CELL, {"sm": (window(t["soil_moisture"], day, -1, 0).astype("f4"), {}, np.nan)})
    for p, (a, b) in {"MOD": ("lst_1030", "lst_2230"), "MYD": ("lst_1330", "lst_0130")}.items():
        put(d / f"raw/modis_cmg/{p}11C1.zarr", day, CELL, {
            "LST_Day_CMG": coded(t[a][1:], 0.02, 0), "LST_Day_CMG_count": (count, {}, 0), "LST_Night_CMG": coded(t[b][1:], 0.02, 0), "LST_Night_CMG_count": (count, {}, 0)})
        put(d / f"raw/modis_cmg/{p}10C1.zarr", day, CELL, {"Day_CMG_Snow_Cover": (np.round(t["snow_cover"][1:]).astype("i2"), {}, 255), "Day_CMG_Snow_Cover_count": (count, {}, 0)})
    al = window(t["sw_up"], period, -8, 7) / window(t["sw_down"], period, -8, 7)
    n14 = count[:len(period)]
    put(d / "raw/modis_cmg/MCD43C3.zarr", period, CELL, {
        **{f"Albedo_{k}_shortwave": coded(al + e, 0.001, 32767) for k, e in (("WSA", 0.02), ("BSA", -0.02))}, **{f"Albedo_{k}_shortwave_count": (n14, {}, 0) for k in ("WSA", "BSA")}})
    put(d / "raw/modis_lai/MOD15A2H.zarr", period, CELL, {
        "Lai_500m": coded(window(t["lai"], period, -7, 6), 0.1, 255), "Lai_500m_count": (n14, {}, 0),
        "Fpar_500m": coded(window(t["fpar"], period, -7, 6), 0.01, 255), "Fpar_500m_count": (n14, {}, 0)})
    p8 = pd.DatetimeIndex([x for y in (2014, 2015, 2016) for x in pd.date_range(f"{y}-01-01", f"{y}-12-31", freq="8D")])
    end = pd.DatetimeIndex([*p8[1:], pd.Timestamp("2017-01-01")])
    sif = np.stack([t["sif"][DAYS.get_loc(a):DAYS.get_loc(b - pd.Timedelta(days=1)) + 1].mean(0) for a, b in zip(p8, end)]).astype("f4")
    put(d / "raw/tropomi_sif/TROPOMI_SIF_caltech.zarr", p8, CELL, {"dcSIF": (sif, {}, np.nan), "count": (np.full(sif.shape, 40, "u4"), {}, 0)}, status=False, period_end=("time", end))
    # CERES: means over the land cells of each 1-degree cell; edge cells of the 0.25-degree grid count half
    one = np.array([r * 360 + c for r in range(180) for c in range(360) if any(
        lat0 - 4 < 89.5 - r < lat0 and lon0 < c - 179.5 < lon0 + 4 for lat0, lon0 in ((44, 100), (44, 110), (44, 120), (-40, 100), (-40, 110)))])
    def coarse(x):
        out = []
        for c in one:
            la, lo = 89.5 - c // 360, c % 360 - 179.5
            w = np.maximum(0, np.minimum(LAT + 0.125, la + 0.5) - np.maximum(LAT - 0.125, la - 0.5)) * np.maximum(0, np.minimum(LON + 0.125, lo + 0.5) - np.maximum(LON - 0.125, lo - 0.5)) * np.cos(np.deg2rad(LAT))
            out.append(x @ w / w.sum())
        return np.stack(out, 1).astype("f4")
    up, lw, net = (coarse(t[v][1:]) for v in ("sw_up", "lw_up", "net_radiation"))
    put(d / "raw/ceres_syn1deg_day.zarr", day, one, {k: (x, {}, np.float32(3.4028235e38)) for k, x in zip(sg.NET, (up + 100, up, net - 100 + lw, lw))})
    g = d / "clim"
    sg.main(["fit", "--out", str(g)])
    yield d, t, g
    mp.undo()
    sg.land.cache_clear(), sg.one_degree.cache_clear()


def submit(path, fields, **attrs):
    xr.Dataset({v: (("time", "cell"), x.astype("f8"), {"units": sg.UNITS[v]}) for v, x in fields.items()}, coords={"time": TEST, "cell_index": ("cell", CELL)},
               attrs={"day": "UTC", **attrs}).to_zarr(path, consolidated=False)
    return str(path)


def last(x):
    return x[-len(TEST):].copy()


def test_perfect_model(world, tmp_path):
    d, t, clim = world
    head = sg.score(submit(tmp_path / "m.zarr", {v: last(x) for v, x in t.items()}), clim, tmp_path / "out")
    assert (head.loc[list(sg.TARGETS)] > 0.9).all().all(), head  # what is left is the rounding of the products
    assert head.loc["all", "overall"] > 0.97
    s = pd.read_csv(tmp_path / "out/summary.csv").set_index(["target", "group", "score"])
    assert s.loc[("lst_1030", "new_time", "rmse"), "50%"] < 0.01 and s.loc[("lst_1030", "new_time", "rmse"), "cells"] == 2 * 289
    assert s.loc[("sw_up", "both", "rmse"), "50%"] < 0.02 and s.loc[("sw_up", "both", "rmse"), "cells"] == 2 * 16  # buffer cells are not scored
    for v, step in (("lai", 0.1), ("fpar", 0.01), ("lst_2230", 0.02), ("snow_aqua", 1)):
        assert s.loc[(v, "new_time", "rmse"), "50%"] == pytest.approx(step / 12 ** 0.5, rel=0.1)
    assert abs(s.loc[("albedo", "new_time", "bias"), "50%"]) < 2e-3 and s.loc[("lai", "both", "anom_corr"), "50%"] > 0.95


def test_climatology_scores_zero_and_soil_moisture_ignores_an_offset(world, tmp_path):
    d, t, clim = world
    c = {v: sg.Climatology(clim, v)(TEST) for v in ("lst_1330", "lst_0130")}
    m = submit(tmp_path / "m.zarr", {**c, "soil_moisture": last(t["soil_moisture"]) + 0.1, "snow_cover": last(t["snow_cover"]) + 10})
    head = sg.score(m, clim, tmp_path / "out")
    s = pd.read_csv(tmp_path / "out/summary.csv").set_index(["target", "group", "score"])["50%"]
    assert np.allclose(head.loc[["lst_1330", "lst_0130"]], 0, atol=1e-9) and (head.loc["soil_moisture"] > 0.97).all()
    assert s["soil_moisture", "both", "bias"] == pytest.approx(0.1, abs=1e-3) and s["snow_terra", "both", "bias"] == pytest.approx(10, abs=0.1)
    assert s["snow_terra", "both", "rmse"] == pytest.approx(10, abs=0.1)
    # absent variables count as 0: one of two units of water, a quarter-weighted unit of energy
    assert head.loc["lai", "overall"] == 0 and head.loc["water", "both"] == pytest.approx((head.loc["soil_moisture", "both"] + head.loc["snow_aqua", "both"]) / 2, abs=1e-6)
    assert head.loc["all", "both"] == pytest.approx(head.loc["water", "both"] / 3, abs=1e-6)


def test_fits(world):
    d, t, clim = world
    with np.load(clim / "lst_1030.npz") as f:
        coef, own = f["coef"][0], f["own"][0]
    assert (own == (CODE == 0)).all()
    amp = np.where(LAT < 0, 15, -15)
    assert np.allclose(coef[:, 1], amp, atol=1.5)  # held-out cells too: the class fit, in the phase of their hemisphere
    north, south = (coef[(CODE == 1) & (k * LAT > 0)] for k in (1, -1))
    assert np.ptp(north, 0).max() < 1e-9 and np.ptp(south, 0).max() < 1e-9 and not np.allclose(north[0], south[0], atol=0.5)
    with np.load(clim / "sif.npz") as f:
        assert f["coef"].shape == (3, len(CELL), 5) and f["own"].all() and f["years"].tolist() == [2014, 2015, 2016]


def test_only_allowed_values_enter_a_fit(world, tmp_path, monkeypatch):
    """Held-out cells and test years may hold anything without changing the climatology; a SIF year never sees itself."""
    d, t, clim = world
    read = sg.Obs.read

    def other(self, k, full=None):
        y = read(self, k, full)
        if self.name == "sif":
            return y + 5 * (self.day[k].year == 2015)
        return np.where(np.isin(self.cells["code"], (0,)), y, 999.0) + 99 * (self.day[k].year >= 2015)
    monkeypatch.setattr(sg.Obs, "read", other)
    for v in ("lst_1030", "sw_up", "sif"):
        sg.fit(v, tmp_path)
        with np.load(clim / f"{v}.npz") as a, np.load(tmp_path / f"{v}.npz") as b:
            same = [np.allclose(x, y) for x, y in zip(a["coef"], b["coef"])]
            i = same.index(True)
            assert same == ([False, True, False] if v == "sif" else [True]) and np.allclose(a["lo"][i], b["lo"][i]) and np.allclose(a["hi"][i], b["hi"][i])


def test_pixels_status_and_limits(world):
    d, t, clim = world
    g = zarr.open_group(d / "raw/modis_cmg/MOD11C1.zarr", mode="r+")
    n = g["LST_Day_CMG_count"][3]
    try:
        g["LST_Day_CMG_count"][3] = np.where(np.arange(len(CELL)) % 2, 12, 13).astype("u2")  # of 25
        g["day_status"][5] = 2
        o = sg.Obs("lst_1030")
        assert np.isfinite(o.read(3, np.full(len(CELL), 25))).tolist() == (np.arange(len(CELL)) % 2 == 0).tolist()
        assert DAYS[1:][5] not in o.day and len(o.day) == len(DAYS) - 2
        g["day_status"][5] = 0
        with pytest.raises(ValueError, match="1 days not written"):
            sg.Obs("lst_1030")
    finally:
        g["LST_Day_CMG_count"][3], g["day_status"][5] = n, 1
    c = sg.Climatology(clim, "lst_1030")
    c.hi = c.hi * 0 + 290
    assert c(TEST[:400]).max() == 290
    o = sg.Obs("soil_moisture")
    assert o.day[o.within(2015, 2016)[0]] == pd.Timestamp("2015-01-02")  # the first file of 2015 needs a day of 2014


def test_cells_too_short_or_too_quiet_are_not_scored(world, monkeypatch, tmp_path):
    d, t, clim = world
    read = sg.Obs.read

    def gaps(self, k, full=None):
        y, day = read(self, k, full), self.day[k]
        if self.name == "snow_terra":
            y[0:3] = 0.0  # no snow in the test years ...
        else:
            y[0] = np.nan if day.year == 2016 else y[0]                 # one year only
            y[1] = y[1] if day.year == 2015 and day.dayofyear <= 59 or day == TEST[-1] else np.nan  # 60 days in two years
            y[2] = y[2] if day.year == 2015 and day.dayofyear <= 58 or day == TEST[-1] else np.nan  # 59
        return y
    m = submit(tmp_path / "m.zarr", {"snow_cover": last(t["snow_cover"]), "lst_1030": last(t["lst_1030"])})
    monkeypatch.setattr(sg.Obs, "read", gaps)
    r = sg.score_target(("lst_1030", m, clim))
    assert np.isfinite(r["skill"][:4]).tolist() == [False, True, False, True] and r["n"][1] == 60
    monkeypatch.setattr(sg.Climatology, "__call__", lambda self, days: np.broadcast_to(np.where(np.arange(len(CELL)) == 1, 0.9, 1.1), (len(days), len(CELL))))
    assert np.isfinite(sg.score_target(("snow_terra", m, clim))["skill"][:3]).tolist() == [True, False, True]  # climatology off by 1.1, 0.9 per cent


def test_submissions_that_are_refused(world, tmp_path):
    d, t, clim = world
    x = last(t["lst_1030"])
    hole = x.copy()
    hole[50, np.flatnonzero(CODE == 2)[0]] = np.nan  # in the buffer: allowed
    assert sg.score(submit(tmp_path / "ok.zarr", {"lst_1030": hole}), clim, tmp_path / "ok").loc["lst_1030", "both"] > 0.99
    hole[50, np.flatnonzero(CODE == 1)[0]] = np.nan
    with pytest.raises(ValueError, match="no model value at 1 measured cells and days, first 2015-02-20"):
        sg.score(submit(tmp_path / "hole.zarr", {"lst_1030": hole}), clim, tmp_path / "x")
    with pytest.raises(ValueError, match="day = 'UTC'"):
        sg.score(submit(tmp_path / "local.zarr", {"lst_1030": x}, day="local"), clim, tmp_path / "x")
    for name, change, match in (("celsius", lambda g: g["lst_1030"].attrs.update(units="degC"), "units 'degC'"),
                                ("order", lambda g: g["cell_index"].__setitem__(slice(None), CELL[::-1]), "another order")):
        p = submit(tmp_path / f"{name}.zarr", {"lst_1030": x})
        change(zarr.open_group(p, mode="r+"))
        with pytest.raises(ValueError, match=match):
            sg.score(p, clim, tmp_path / "x")
    g = zarr.open_group(d / "raw/modis_cmg/MOD11C1.zarr", mode="r+")
    try:
        g.attrs["created_utc"] = "2026-02-02"  # a rebuilt store
        with pytest.raises(ValueError, match="fitted for another store"):
            sg.score(tmp_path / "ok.zarr", clim, tmp_path / "x")
    finally:
        g.attrs["created_utc"] = "2026-01-01"
    assert not (tmp_path / "x").exists()


def test_weighted_quantiles():
    assert sg.quantiles(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 8.0])).tolist() == [2, 2, 2]
    assert sg.quantiles(np.array([3.0, 1.0, 2.0]), np.array([8.0, 1.0, 1.0])).tolist() == [3, 3, 3]
    assert sg.quantiles(np.arange(5.0), np.ones(5)).tolist() == [1, 2, 3]
