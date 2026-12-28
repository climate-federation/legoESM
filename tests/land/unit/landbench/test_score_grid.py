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

REAL_TARGETS = sg.TARGETS  # the test world changes one of them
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
LAND = np.where(np.arange(len(CELL)) % 7 == 3, 0.95, 1.0)  # a little water in every seventh cell
# mean, annual amplitude, day-to-day scatter of the true daily fields
FIELDS = {"soil_moisture": (0.3, 0.1, 0.02), "snow_cover": (45, 20, 5), "lai": (3.5, 1.3, 0.4), "fpar": (0.5, 0.2, 0.05), "sif": (0.5, 0.3, 0.1),
          "sw_up": (60, 20, 6), "sw_down": (250, 0, 0), "lw_up": (380, 60, 10), "net_radiation": (80, 50, 10),
          "water_storage": (3000, 100, 40), "runoff": (3, 1, 0.5), "swe": (400, 150, 40), "lst_1030": (295, 15, 3), "lst_1330": (300, 18, 3), "lst_2230": (280, 12, 3), "lst_0130": (278, 11, 3)}


def truth(v):
    mean, amp, noise = FIELDS[v]
    w = 2 * np.pi * (DAYS.dayofyear.values[:, None] - 0.5) / 365.25
    rng = np.random.default_rng(sum(map(ord, v)))
    slow = rng.standard_normal((len(DAYS) // 16 + 2, 1)).repeat(16, 0)[:len(DAYS)]  # survives the means over 8 to 16 days
    return mean * (1 + 0.1 * np.sin(np.arange(len(CELL))) - 0.1 * (LAT < 0)) + np.where(LAT < 0, -1, 1) * -amp * np.cos(w) + noise * (slow + 0.3 * rng.standard_normal((len(DAYS), len(CELL))))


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


def composite_mean(x, middle):
    """Mean over the days of the 8-day composites (starting on days 1, 9, ... 361 of the year) with their midpoint in the 14 days."""
    out = []
    for m in middle:
        use = []
        for a in DAYS[((DAYS.dayofyear - 1) % 8 == 0) & (DAYS != "2016-02-18")]:  # that one was never made
            span = [b for b in pd.date_range(a, periods=8) if b.year == a.year]
            if m - pd.Timedelta(days=7) <= a + len(span) * pd.Timedelta(hours=12) < m + pd.Timedelta(days=7):
                use += [b for b in span if b in DAYS]
        out.append(x[DAYS.get_indexer(use)].mean(0))
    return np.stack(out)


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
    mp.setattr(sg, "TARGETS", {**sg.TARGETS, "runoff": sg.TARGETS["runoff"]._replace(min_n=20)})  # two years of months here, not six
    sg.land.cache_clear(), sg.one_degree.cache_clear(), sg.listed.cache_clear()
    (d / "docs").mkdir()
    (d / "docs/splits_v2.json").write_text(json.dumps({"test_years": [2015, 2016], "late_test_years": [2013, 2014]}))
    (d / "docs/grid_split_v1.json").write_text(json.dumps({"code_sha256": hashlib.sha256(CODE.tobytes()).hexdigest()}))
    xr.Dataset({"code": ("cell", CODE)}, coords={"cell_index": ("cell", CELL)}).to_zarr(d / "grid_split_v1.zarr")
    xr.Dataset(coords={"lat": ("cell", LAT), "lon": ("cell", LON), "cell_index": ("cell", CELL)}, attrs={"grid_shape": [721, 1440]}).to_zarr(
        d / "raw/era5_land_hourly.zarr", consolidated=False)
    xr.Dataset({"land_fraction": ("cell", LAND)}, coords={"cell_index": ("cell", CELL)}).to_zarr(d / "targets/land_fraction.zarr", consolidated=False)
    day, period = DAYS[1:], pd.date_range(pd.Timestamp("2000-01-08") + 340 * pd.Timedelta(days=14), "2016-12-20", freq="14D")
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
        "Lai_500m": coded(composite_mean(t["lai"], period), 0.1, 255), "Lai_500m_count": (n14, {}, 0),
        "Fpar_500m": coded(composite_mean(t["fpar"], period), 0.01, 255), "Fpar_500m_count": (n14, {}, 0)})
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
            w = np.maximum(0, np.minimum(LAT + 0.125, la + 0.5) - np.maximum(LAT - 0.125, la - 0.5)) * np.maximum(0, np.minimum(LON + 0.125, lo + 0.5) - np.maximum(LON - 0.125, lo - 0.5)) * np.cos(np.deg2rad(LAT)) * LAND
            out.append(x @ w / w.sum())
        return np.stack(out, 1).astype("f4")
    up, lw, net = (coarse(t[v][1:]) for v in ("sw_up", "lw_up", "net_radiation"))
    put(d / "raw/ceres_syn1deg_day.zarr", day, one, {k: (x, {}, np.float32(3.4028235e38)) for k, x in zip(sg.NET, (up + 100, up, net - 100 + lw, lw))})
    # GRACE: four mascons of 8 x 8 cells in each patch, periods of 15 days
    part = np.stack([i.reshape(17, 17)[a:a + 8, b:b + 8].ravel() for i in WHERE for a in (0, 8) for b in (0, 8)])
    cos = np.cos(np.deg2rad(LAT[part]))
    a = pd.date_range("2013-01-01", "2016-12-17", freq="15D")
    tws = window(t["water_storage"], a, 0, 14)[:, part]
    tws = ((tws * cos * LAND[part]).sum(2) / (cos * LAND[part]).sum(1) - 2900).astype("f4")
    xr.Dataset({"tws": (("time", "cell"), tws), "uncertainty": (("time", "cell"), np.full_like(tws, 5) + 2 * (-1) ** np.arange(len(a))[:, None]), "land_cell": (("cell", "part"), CELL[part]),
                "weight": (("cell", "part"), cos * LAND[part] / cos.sum(1, keepdims=True)), "area": ("cell", cos.sum(1)), "lat": ("cell", LAT[part].mean(1)),
                "glacier": ("cell", np.zeros(len(part))), "period_start": ("time", a), "period_end": ("time", a + pd.Timedelta(days=15))},
               coords={"time": a + pd.Timedelta(days=7.5), "cell_index": ("cell", 100 + np.arange(len(part)))}, attrs={"created_utc": "2026-01-01"}).to_zarr(
        d / "targets/water_storage_grace.zarr", consolidated=False)
    # rivers: the same areas as basins, of which the last piece is no ERA5 land; a basin counts with all it has in a land cell; no value on three days of March (others in every second basin) and nine of June
    piece = cos * (np.arange(cos.shape[1]) < cos.shape[1] - 1)
    month, daily = day.to_period("M"), (t["runoff"][1:][:, part] * piece).sum(2) / piece.sum(1)
    valid = np.stack([~((day.month == 3) & (day.day < 4 if j % 2 else day.day > 28) | (day.month == 6) & (day.day < 10)) for j in range(len(part))], 1)
    q = pd.DataFrame(np.where(valid, daily, np.nan)).groupby(month).mean()
    q[q.index.month == 6] = np.nan
    start = q.index.to_timestamp()
    xr.Dataset({"runoff": (("time", "cell"), q.values.astype("f4")), "valid": (("day", "cell"), (valid & (day.month != 6)[:, None]).astype("u1")), "days": (("time", "cell"), pd.DataFrame(valid & (day.month != 6)[:, None]).groupby(month).sum().values.astype("i4")), "land_cell": (("cell", "part"), CELL[part]),
                "weight": (("cell", "part"), piece / cos.sum(1, keepdims=True)), "area": ("cell", 770 * cos.sum(1)), "lat": ("cell", LAT[part].mean(1)), "lon": ("cell", LON[part].mean(1)),
                "glacier": ("cell", np.zeros(len(part))), "period_start": ("time", start), "period_end": ("time", start + pd.offsets.MonthBegin())},
               coords={"time": start + pd.Timedelta(days=14), "day": day, "cell_index": ("cell", np.arange(len(part)))}, attrs={"created_utc": "2026-01-01"}).to_zarr(
        d / "targets/runoff_rivers.zarr", consolidated=False)
    # stations: two in the first cell of every patch, one in the next
    at = np.concatenate([i[[0, 0, 1]] for i in WHERE])
    for name, v, x in (("swe_snotel", "swe", t["swe"]), ("soil_moisture_stations", "sm", t["soil_moisture"] + 0.07)):
        xr.Dataset({v: (("time", "cell"), x[1:, at].astype("f4")), "land_cell": (("cell", "part"), CELL[at][:, None]), "weight": (("cell", "part"), np.ones((len(at), 1))),
                    "area": ("cell", np.arange(len(at)) + 1.0), "lat": ("cell", LAT[at])},  # areas in the store do not matter
                   coords={"time": day, "cell_index": ("cell", 300 + np.arange(len(at)))}, attrs={"created_utc": "2026-01-01"}).to_zarr(d / f"targets/{name}.zarr", consolidated=False)
    g = d / "clim"
    sg.main(["fit", "--out", str(g)])
    yield d, t, g
    mp.undo()
    sg.land.cache_clear(), sg.one_degree.cache_clear(), sg.listed.cache_clear()


def submit(path, fields, time=TEST, **attrs):
    xr.Dataset({v: (("time", "cell"), x.astype("f8"), {"units": sg.UNITS[v]}) for v, x in fields.items()}, coords={"time": time, "cell_index": ("cell", CELL)},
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
    # absent variables count as 0: one of four units of water, a quarter-weighted unit of energy
    assert head.loc["lai", "overall"] == 0 and head.loc["water", "both"] == pytest.approx(((head.loc["soil_moisture", "both"] + head.loc["soil_stations", "both"]) / 2 + 2 / 3 * head.loc["snow_aqua", "both"]) / 4, abs=1e-6)
    assert head.loc["all", "both"] == pytest.approx(head.loc["water", "both"] / 3, abs=1e-6)


def test_fits(world, tmp_path):
    d, t, clim = world
    with np.load(clim / "lst_1030.npz") as f:
        coef, own = f["coef"][0], f["own"][0]
    assert (own == (CODE == 0)).all()
    amp = np.where(LAT < 0, 15, -15)
    assert np.allclose(coef[:, 1], amp, atol=1.5)  # held-out cells too: the class fit, in the phase of their hemisphere
    north, south = (coef[(CODE == 1) & (k * LAT > 0)] for k in (1, -1))
    assert np.ptp(north, 0).max() < 1e-9 and np.ptp(south, 0).max() < 1e-9
    same, w = (CODE == 0) & (KOP == "Dfb"), np.cos(np.deg2rad(LAT)) * LAND
    assert np.allclose(north[0], np.average(coef[same], axis=0, weights=w[same]), atol=1e-6)  # every cell has every day
    flip = coef[CODE == 0] * np.where(LAT[CODE == 0] < 0, sg.SOUTH[:, None], 1).T
    assert np.allclose(south[0] * sg.SOUTH, np.average(flip, axis=0, weights=w[CODE == 0]), atol=1e-6)  # class Aw: nobody trained, all cells
    kop = sg.land()["koppen"]
    old = kop.copy()
    try:
        kop[CODE == 0] = np.where(KOP[CODE == 0] == "Cfb", "", "Dfb")
        kop[CODE == 1] = ""
        sg.fit("lst_1030", tmp_path)
        with np.load(tmp_path / "lst_1030.npz") as f:  # "" is no class: all training cells, not the southern ones
            assert np.allclose(f["coef"][0][(CODE == 1) & (LAT < 0)][0], south[0]) and np.allclose(f["coef"][0][(CODE == 1) & (LAT > 0)][0], south[0] * sg.SOUTH)
        with pytest.raises(ValueError, match="fitted for another store"):
            sg.Climatology(clim, "lst_1030")  # other climate classes than those of the fit
    finally:
        kop[:] = old
    with np.load(clim / "sif.npz") as f:
        assert f["coef"].shape == (3, len(CELL), 5) and f["own"].all() and f["years"].tolist() == [2014, 2015, 2016]


def test_only_allowed_values_enter_a_fit(world, tmp_path, monkeypatch):
    """Held-out cells and test years may hold anything without changing the climatology; a SIF year never sees itself."""
    d, t, clim = world
    read = sg.Obs.read

    def other(self, k, full):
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
        assert np.isnan(o.read(3, np.zeros(len(CELL)))).all()  # never seen in the training years
        assert DAYS[1:][5] not in o.day and len(o.day) == len(DAYS) - 2
        g["day_status"][5] = 3
        with pytest.raises(ValueError, match="status codes"):
            sg.Obs("lst_1030")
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

    def gaps(self, k, full):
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
    with pytest.raises(ValueError, match="no valid model value at 1 measured days of 1 scored cells"):
        sg.score(submit(tmp_path / "hole.zarr", {"lst_1030": hole}), clim, tmp_path / "x")
    for bad, v in ((1e200, "lst_1030"), (-1e9, "soil_moisture"), (np.inf, "lst_1030"), (-2.0, "swe")):  # would drop out of the median, or hide the scatter
        y = last(t[v])
        y[50, 7] = bad
        with pytest.raises(ValueError, match="1 values outside"):
            sg.score(submit(tmp_path / f"{v}{bad}.zarr", {v: y}), clim, tmp_path / "x")
    with pytest.raises(ValueError, match="day = 'UTC'"):
        sg.score(submit(tmp_path / "local.zarr", {"lst_1030": x}, day="local"), clim, tmp_path / "x")
    for name, change, match in (("celsius", lambda g: g["lst_1030"].attrs.update(units="degC"), "units 'degC'"),
                                ("order", lambda g: g["cell_index"].__setitem__(slice(None), CELL[::-1]), "in their order")):
        p = submit(tmp_path / f"{name}.zarr", {"lst_1030": x})
        change(zarr.open_group(p, mode="r+"))
        with pytest.raises(ValueError, match=match):
            sg.score(p, clim, tmp_path / "x")
    xr.Dataset({"lst_1030": (("time", "cell"), x[:, ::-1], {"units": "K"}), "cell_index": ("label", CELL)}, coords={"time": TEST}, attrs={"day": "UTC"}).to_zarr(
        tmp_path / "loose.zarr", consolidated=False)  # labels that do not belong to the reversed cells
    with pytest.raises(ValueError, match="along the dimension cell"):
        sg.score(tmp_path / "loose.zarr", clim, tmp_path / "x")
    g = zarr.open_group(d / "raw/modis_cmg/MOD11C1.zarr", mode="r+")
    try:
        g.attrs["created_utc"] = "2026-02-02"  # a rebuilt store
        with pytest.raises(ValueError, match="fitted for another store"):
            sg.score(tmp_path / "ok.zarr", clim, tmp_path / "x")
    finally:
        g.attrs["created_utc"] = "2026-01-01"
    assert not (tmp_path / "x").exists()


def test_packed_submission(world, tmp_path):
    d, t, clim = world
    p = tmp_path / "packed.zarr"
    ds = xr.Dataset({"lst_1030": (("time", "cell"), last(t["lst_1030"]), {"units": "K"})}, coords={"time": TEST, "cell_index": ("cell", CELL)}, attrs={"day": "UTC"})
    ds.to_zarr(p, consolidated=False, encoding={"lst_1030": {"dtype": "int16", "scale_factor": 0.01, "add_offset": 300.0, "_FillValue": -32768}})
    assert sg.score(str(p), clim, tmp_path / "out").loc["lst_1030", "both"] > 0.99


def test_days_of_a_leaf_area_value():
    first, last_day = sg.composites(pd.DatetimeIndex(["2015-01-03", "2015-01-17", "2015-01-31"]))
    assert [str(x.date()) for x in first] == ["2014-12-27", "2015-01-09", "2015-01-25"]  # composites start on 27 Dec (5 days), 1, 9, 17, 25 Jan, 2 Feb
    assert [str(x.date()) for x in last_day] == ["2015-01-08", "2015-01-24", "2015-02-09"]


def test_missing_composites_and_impossible_albedo(world, tmp_path):
    first, last_day = sg.composites(pd.DatetimeIndex(["2016-02-13", "2016-02-27"]))  # 18 February 2016 was never made
    assert [str(x.date()) for x in (*first, *last_day)] == ["2016-02-02", "2016-02-26", "2016-02-17", "2016-03-04"]
    d, t, clim = world
    for k, (up, down) in enumerate(((-0.1, -0.5), (20, 1e-9), (20, 19), (0, 0))):
        x = {v: last(t[v]) for v in ("sw_up", "sw_down")}
        x["sw_up"][:, 5], x["sw_down"][:, 5] = up, down
        with pytest.raises(ValueError, match="albedo: no valid model value at .* 1 scored cells, first cell 5"):
            sg.score_target(("albedo", submit(tmp_path / f"{k}.zarr", x), clim))


def test_no_anomalies_means_no_correlation(world, tmp_path):
    d, t, clim = world
    c, y = sg.Climatology(clim, "lst_1330")(TEST), last(t["lst_1330"])
    for k, (f, want) in enumerate(((1e-2, 1), (1e-4, 0), (0, 0))):
        r = sg.score_target(("lst_1330", submit(tmp_path / f"{k}.zarr", {"lst_1330": c + f * (y - c)}), clim))["anom_corr"]
        assert np.nanmin(r) == pytest.approx(want, abs=1e-3) and np.nanmax(r) == pytest.approx(want, abs=1e-3)


def test_one_degree_cells(world, monkeypatch):
    c = {k: v.copy() for k, v in sg.land().items()}
    at = [int((90 - la) // 1) * 360 + int(lo + 180) for la, lo in ((42.5, 101.5), (42.5, 102.5), (41.5, 101.5), (41.5, 102.5), (44.5, 101.5))]
    inside = [(abs(LAT - la) < 0.4) & (abs(LON - lo) < 0.4) for la, lo in ((42.5, 101.5), (42.5, 102.5), (41.5, 101.5), (41.5, 102.5))]
    c["land"][inside[0]], c["land"][inside[1]] = 0.8, 0.5        # 9 of 16 cell areas: 0.89 and 0.72 of the 1-degree cell is land
    c["code"][np.flatnonzero(inside[2])[0]] = 2                  # one cell of the buffer
    c["koppen"][inside[3]] = np.where(np.arange(inside[3].sum()) < 2, "Aw", "")  # the few with a class decide
    c["koppen"][(abs(LAT - 41.5) < 0.6) & (abs(LON - 102.5) < 0.6) & ~inside[3]] = ""
    monkeypatch.setattr(sg, "land", lambda: c)
    sg.one_degree.cache_clear()
    o = sg.one_degree(tuple(at))
    sg.one_degree.cache_clear()
    assert o["code"].tolist() == [255, 255, 255, 0, 255]         # the last one lies on the northern edge: an eighth of it is land
    assert o["koppen"][3] == "Aw" and np.allclose(o["w"].sum(1), 1)
    assert np.allclose(o["area"] / np.cos(np.deg2rad(o["lat"])), [0.88, 0.71, 0.99, 0.99, 0.12], atol=0.02)
    v = np.where(c["land"] == 0.5, 1.0, 0.0)
    assert (v[o["idx"][1]] * o["w"][1]).sum() == pytest.approx(9 * 0.5 / (9 * 0.5 + 7), abs=0.01)  # weighted by land, not by cells


def test_runoff(world, tmp_path):
    d, t, clim = world
    x, flood = last(t["runoff"]), last(t["runoff"])
    c = sg.listed(sg._RIVER)
    for j in range(16):  # a flood in every basin on its own days without a measurement
        bad = (TEST.month == 3) & (TEST.day < 4 if j % 2 else TEST.day > 28) | (TEST.month == 6)
        flood[np.ix_(bad, c["idx"][j][c["w"][j] > 0])] = 1000
    r = sg.score_target(("runoff", submit(tmp_path / "m.zarr", {"runoff": flood}), clim))
    g = zarr.open_group(d / "targets/runoff_rivers.zarr", mode="r+")
    assert np.array_equal(c["area"], g["area"][:]) and (g["weight"][:].sum(1) < 0.995).all()  # the whole basin counts, not its ERA5 land
    lat, lon = g["lat"][0], g["lon"][0]
    inside = ((90 - LAT) // 5 == (90 - lat) // 5) & (LON // 5 == lon // 5)
    assert c["box_area"][0] == pytest.approx((np.cos(np.deg2rad(LAT)) * LAND)[inside].sum() * (0.25 * 111.195) ** 2, rel=1e-4)  # km2
    use = np.isin(r["code"], (0, 1))
    assert use.sum() == 16 and (r["n"][use] == 22).all() and np.nanmax(r["rmse"][use]) < 1e-5 and np.allclose(r["kge"][use], 1, atol=1e-4)
    assert (r["kge_clim"][use] < 0.99).all() and np.isfinite(r["kge_clim"][use]).all()
    level = sg.score_target(("runoff", submit(tmp_path / "level.zarr", {"runoff": x + 1}), clim))
    assert np.allclose(level["rmse"][use], 1, atol=1e-4) and np.allclose(level["bias"][use], 1, atol=1e-4)  # the mean counts
    third = sg.score_target(("runoff", submit(tmp_path / "third.zarr", {"runoff": np.full_like(x, 1 / 3)}), clim))  # constant, but its monthly means differ by rounding
    o = sg.Obs("runoff")
    k = np.flatnonzero(o.day.year >= 2015)
    y = np.stack([o.read(int(i), 0) for i in k])
    assert np.allclose(third["kge"][use], 1 - np.sqrt(2 + (1 / 3 / np.nanmean(y, 0) - 1) ** 2)[use], atol=1e-6)
    with pytest.MonkeyPatch.context() as mp:  # other weights, another climatology
        mp.setattr(sg, "BOX", 10)
        sg.listed.cache_clear()
        with pytest.raises(ValueError):
            sg.Climatology(clim, "runoff")
    sg.listed.cache_clear()
    sg.Climatology(clim, "runoff")
    s = sg.summary({"runoff": level}).set_index(["score", "group"])
    assert s.loc[("kge", "both"), "50%"] < 1 and ("kge_clim", "new_time") in s.index
    monthly = sg.Obs("runoff")
    assert (monthly.last - monthly.first).days.max() == 30 and np.isnan(monthly.read(5, 0)).all()  # June
    for name, lost in (("valid", slice(None)), ("valid", (45, 3)), ("day", 45), ("days", slice(None))):  # all days, one of one basin, a date, their number
        was = g[name][:]
        g[name][lost] = 5000 if name == "day" else 0
        with pytest.raises(ValueError, match="without the days"):
            sg.Obs("runoff")
        g[name][:] = was
    sg.Obs("runoff")


def test_runoff_target():
    t = REAL_TARGETS["runoff"]
    assert (t.min_n, t.floor, t.demean) == (36, 0.05, False) and sg.HEADLINE["water"]["runoff"] == ("runoff",)


def test_kge():
    y = np.array([[1.0, 2, 3, 4, np.nan]]).T @ np.ones((1, 4))
    x = np.stack([y[:, 0], 2 * np.nan_to_num(y[:, 0], nan=99), 5 - y[:, 0], np.full(5, 2.0)], 1)
    k = sg.kge(y, x)
    assert k == pytest.approx([1, 1 - 2 ** 0.5, -1, 1 - 2.04 ** 0.5])  # doubled: spread and mean off by one each; mirrored: r = -1; constant 2: r = 0
    assert np.isnan(sg.kge(np.stack([np.ones(5), np.arange(-2.0, 3)], 1), np.ones((5, 2)))).all()
    assert sg.kge(y[:4, :1], 2.5 - 6e-7 * np.array([[-1.5, -0.5, 0.5, 1.5]]).T) == pytest.approx(1 - 5 ** 0.5, abs=1e-5)  # nearly constant, but in the wrong sense
    tenth = np.full((7, 1), 0.1)
    assert tenth.std() > 0  # by rounding
    single = np.random.default_rng(0).gamma(1, 1e3, (500, 1)).astype("f4")
    assert sg.kge(single[::-1], single) == sg.kge(single[::-1].astype(float), single.astype(float))
    assert np.isnan(sg.kge(tenth, np.arange(7.0)[:, None])) and sg.kge(np.arange(1.0, 8)[:, None], tenth) == pytest.approx(1 - (2 + (0.1 / 4 - 1) ** 2) ** 0.5)  # the measurement alone decides which cells have one


def test_basins_of_a_box_weigh_at_most_its_land():
    c = {"w": np.ones((4, 2)), "area": np.array([60.0, 60, 60, 10]), "box": np.array([0, 0, 0, 1]), "box_area": np.array([90.0, 90, 90, 50])}
    assert sg.weights(c, np.array([True, True, False, True])).tolist() == pytest.approx([45, 45, 45, 10])
    assert sg.weights(c, np.array([True, False, False, True]))[0] == 60


def test_water_storage(world, tmp_path):
    d, t, clim = world
    year = ((TEST - TEST[0]) / pd.Timedelta(days=365.25)).values[:, None]
    m = submit(tmp_path / "m.zarr", {"water_storage": last(t["water_storage"]) + 500 + 60 * year})
    r = sg.score_target(("water_storage", m, clim))
    trained, held = r["code"] == 0, r["code"] == 1
    assert trained.sum() == held.sum() == 8 and np.isfinite(r["skill"]).sum() == 16 and (r["n"][trained | held] == 48).all()
    assert r["skill_detrended"][trained | held].min() > 0.99 and np.nanmax(r["skill"]) < 0.8
    assert np.nanmedian(r["rmse"]) == pytest.approx(60 * 2 / 12 ** 0.5, rel=0.03)  # a trend of 60 mm a year over two years
    assert np.allclose(r["ceiling"], 1 - 29 ** 0.5 / r["rmse_clim"], equal_nan=True)  # rms of 3 and 7 mm
    rough = last(t["water_storage"]) + 60 * year + 30 * np.sin(np.arange(len(TEST)) / 40)[:, None]
    q = sg.score_target(("water_storage", submit(tmp_path / "r.zarr", {"water_storage": rough}), clim))
    o = sg.Obs("water_storage")
    k, day = o.within(2015, 2016), np.arange(48.0)
    j = np.flatnonzero(trained)[3]
    obs, i = o.arrays[0][:][k, j], TEST.get_indexer(o.first[k])
    model = np.array([rough[a:a + 15] @ np.bincount(o.cells["idx"][j], o.cells["w"][j], len(CELL)) for a in i]).mean(1)
    left = [v - np.polyval(np.polyfit(day, v, 1), day) for v in (model - obs, sg.Climatology(clim, "water_storage")(o.day[k])[:, j] - obs)]
    assert q["skill_detrended"][j] == pytest.approx(1 - left[0].std() / left[1].std(), abs=1e-4) and q["skill_detrended"][j] < 0.9
    head = sg.score(m, clim, tmp_path / "out")
    s = pd.read_csv(tmp_path / "out/summary.csv")
    assert set(s.score) == {"skill", "rmse", "rmse_clim", "anom_corr", "ceiling", "skill_detrended"}  # any offset is allowed, so no bias
    assert head.loc["water/storage", "both"] == pytest.approx(s[(s.score == "skill") & (s.group == "both")]["50%"].item(), abs=1e-4)
    g = zarr.open_group(d / "targets/water_storage_grace.zarr", mode="r+")
    a, b = np.flatnonzero(trained)[:2]
    k = np.flatnonzero(pd.DatetimeIndex(xr.open_zarr(d / "targets/water_storage_grace.zarr", consolidated=False).period_start.values) >= "2015")
    old = g["uncertainty"][:]
    try:
        u = np.full_like(old, 1e6)  # outside the test years it does not matter
        u[k] = 5
        u[k, a], u[k, b] = 0.999 * r["rmse_clim"][a], 1.001 * r["rmse_clim"][b]
        g["uncertainty"][:] = u
        q = sg.score_target(("water_storage", m, clim))
        assert np.isfinite(q["skill"][[a, b]]).tolist() == [True, False] and np.isfinite(q["skill"]).sum() == 15
        assert q["ceiling"][a] == pytest.approx(0.001, abs=1e-5)
    finally:
        g["uncertainty"][:] = old


def test_snow_stations(world, tmp_path):
    d, t, clim = world
    x = last(t["swe"])
    x[:, WHERE[0][1]] += 100  # one station of a trained patch reads 100 mm less than its cell
    r = sg.score_target(("swe_stations", submit(tmp_path / "m.zarr", {"swe": x}), clim))
    use = np.isin(r["code"], (0, 1))
    assert use.sum() == 12 and np.isfinite(r["skill"]).tolist() == use.tolist() and (r["n"][use] == len(TEST)).all()
    assert r["bias"][2] == pytest.approx(100, abs=1e-3) and np.allclose(np.delete(r["bias"][use], 2), 0, atol=1e-3)
    assert r["area"][:3].tolist() == [0.5, 0.5, 1] and np.delete(r["skill"][use], 2).min() > 0.999
    short = sg.Obs.read

    def gaps(self, k, full):
        y, i = short(self, k, full), self.day[k]
        y[0], y[2] = (np.nan if i > TEST[c] else v for c, v in ((728, y[0]), (729, y[2])))  # 729 and 730 days
        return y
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sg.Obs, "read", gaps)
        q = sg.score_target(("swe_stations", tmp_path / "m.zarr", clim))
        assert np.isfinite(q["skill"][:3]).tolist() == [False, True, True] and q["n"][[0, 2]].tolist() == [729, 730]
        assert q["area"][:3].tolist() == [1, 1, 1]  # the one left in the first cell has all its weight
        mp.setattr(sg.Obs, "read", short)
        o = sg.Obs("swe_stations")
        off = np.where(np.arange(15) == 0, 9.9, 10.1)  # mm by which the climatology errs
        mp.setattr(sg.Climatology, "__call__", lambda self, days: np.stack([o.read(k, None) for k in o.day.get_indexer(days)]) + off)
        assert np.isfinite(sg.score_target(("swe_stations", tmp_path / "m.zarr", clim))["skill"][:3]).tolist() == [False, True, True]


def test_soil_stations(world, tmp_path):
    d, t, clim = world
    r = sg.score_target(("soil_stations", submit(tmp_path / "m.zarr", {"soil_moisture": last(t["soil_moisture"])}), clim))
    use = np.isin(r["code"], (0, 1))
    assert np.isfinite(r["skill"]).tolist() == use.tolist() and np.nanmin(r["skill"]) > 0.999  # the level does not count
    assert np.allclose(r["bias"][use], -0.07, atol=1e-5) and r["area"][:3].tolist() == [0.5, 0.5, 1]
    off = np.where(np.arange(15) == 0, 0.0099, 0.0101) * np.where(np.arange(len(TEST)) % 2, 1, -1)[:, None]  # scatter of the climatology's error
    with pytest.MonkeyPatch.context() as mp:
        o = sg.Obs("soil_stations")
        mp.setattr(sg.Climatology, "__call__", lambda self, days: np.stack([o.read(k, None) for k in o.day.get_indexer(days)]) + off[TEST.get_indexer(days)])
        assert np.isfinite(sg.score_target(("soil_stations", tmp_path / "m.zarr", clim))["skill"][:3]).tolist() == [False, True, True]


def test_melt_day():
    t = np.arange(12)
    z = np.array([0, 50, 100, 80, 40, 30, 9, 8, 7, 6, 5, 0.0])
    assert sg.melt_day(t, z, 0.5) == 3.5 and sg.melt_day(t, z, 0.1) == 5.5
    assert np.isnan(sg.melt_day(t[:-1], z[:-1], 0.1)) and sg.melt_day(t[:-1], z[:-1], 0.5) == 3.5  # only four values follow the first low one
    i = np.array([0, 1, 2, 3, 6, 7, 8, 9, 10, 11])  # days 4 and 5 are not measured: the middle of 3 and 6
    assert sg.melt_day(t[i], z[i], 0.5) == 4.5
    inch = np.array([0, 304.8, 200, 30.48, 30.48, 30.48, 30.48, 30.48, 30.48, 0], "f4")  # a tenth of the peak, but not in float32
    assert float(inch[3]) > 0.1 * float(inch[1])
    assert sg.melt_day(np.arange(10), inch, 0.1) == sg.melt_day(np.arange(10), inch.astype(float), 0.1) == 2.5  # tower and model are read with different precision
    snowfall = np.array([0, 100, 5, 60, 60, 40, 5, 5, 5, 5, 5, 5.0])  # one low day is not the end
    assert sg.melt_day(t, snowfall, 0.5) == 4.5
    u = np.arange(20)
    for again, day in ((6, 6.5), (7, 0.5)):  # low from day 1, but 60 again on this day: four further low days are too few, five are enough
        assert sg.melt_day(u, np.where(u == 0, 100.0, np.where(u == again, 60, 5)), 0.5) == day
    assert np.isnan(sg.melt_day(t, np.full(12, 100.0), 0.5)) and np.isnan(sg.melt_day(t, 0 * z, 0.5)) and np.isnan(sg.melt_day(t, z, 0.5, 101)) and np.isfinite(sg.melt_day(t, z, 0.5, 100))


def test_melt_scores():
    """Triangular snow packs with a peak of 200 mm on 1 March, 4 mm less per day: half gone after 25 days, 90 % after 45."""
    class Station:
        day = pd.date_range("2014-01-01", "2018-12-31")

        def read(self, i, full):
            return obs[i]
    since = np.array([(d - pd.Timestamp(d.year + (d.month >= 10), 3, 1)).days for d in Station.day], float)

    def pack(peak, late):
        return np.clip(peak * np.where(since < late, 1 + (since - late) / 100, 1 - (since - late) / 50), 0, None)
    obs = np.stack([pack(200.0, 0)] * 6, 1)
    obs[:, 3] = pack(49.0, 0)  # too little snow
    gap = np.isin(Station.day.year, (2015, 2016)) & (Station.day.month == 1)
    obs[gap, 4] = np.nan  # 31 of 304 days missing in two of the four water years
    mod = np.stack([pack(100.0, 7), np.where((Station.day >= "2015-10-01") & (Station.day < "2016-10-01"), 0, pack(200.0, -4)), pack(19.0, 0), pack(49.0, 0), pack(200.0, 0), pack(200.0, 0)], 1)
    clim = np.stack([pack(200.0, 10)] * 6, 1)
    r = sg.melt_scores(Station(), lambda k: mod[k], lambda days: clim[Station.day.get_indexer(days)], np.arange(6) != 5, [2014, 2015, 2016, 2017, 2018])
    assert set(r) == {f"{n}_{s}{c}" for n in ("half_melt", "melt_out") for s in ("mae", "bias", "failed") for c in ("", "_clim")}
    for n in ("half_melt", "melt_out"):
        assert r[f"{n}_mae"][:2].tolist() == r[f"{n}_bias"][:2].tolist()[:1] + [4] == [7, 4] and r[f"{n}_bias"][1] == -4
        assert r[f"{n}_failed"][:3].tolist() == [0, 0.25, 1] and np.isnan(r[f"{n}_mae"][2])  # no snow in one of four years; a tenth of the measured peak
        assert np.isnan(r[f"{n}_failed"][3:]).all()  # too little snow, too few complete years, not in use
        assert (r[f"{n}_bias_clim"][:3] == 10).all() and (r[f"{n}_failed_clim"][:3] == 0).all()


def test_melt_dates_reach_the_summary(world, tmp_path, monkeypatch):
    """The southern stations of the test world peak in January and hold half of it in May; it has one complete water year."""
    d, t, clim = world
    monkeypatch.setattr(sg, "MIN_MELTS", 1)
    s = sg.summary({"swe_stations": sg.score_target(("swe_stations", submit(tmp_path / "m.zarr", {"swe": last(t["swe"])}), clim))}).set_index(["score", "group"])
    for g in sg.GROUPS:
        assert s.loc[("half_melt_mae", g), "50%"] == 0 and s.loc[("half_melt_failed", g), "50%"] == 0 and s.loc[("half_melt_mae_clim", g), "50%"] > 0
    assert ("melt_out_mae", "both") not in s.index


def test_a_station_without_a_score_leaves_its_share_to_the_others(world, tmp_path, monkeypatch):
    """Two stations in the first land cell; one has no melt date: the other then counts as much as the station alone in the second cell."""
    d, t, clim = world
    n = 15
    monkeypatch.setattr(sg, "melt_scores", lambda *_: {"half_melt_mae": np.where(np.arange(n) == 0, np.nan, 5.0)})
    r = sg.score_target(("swe_stations", submit(tmp_path / "m.zarr", {"swe": last(t["swe"])}), clim))
    assert r["area"][:3].tolist() == [0.5, 0.5, 1] and r["area_half_melt_mae"][1:3].tolist() == [1, 1] and "area_rmse" not in r
    r["half_melt_mae"][:] = np.where(np.arange(n) == 1, 5.0, np.where(np.arange(n) == 2, 9.0, np.nan))
    s = sg.summary({"swe_stations": r}).set_index(["score", "group"])
    assert s.loc["half_melt_mae"]["50%"].tolist() == [5.0]  # half of the weight; with 0.5 against 1 it would be 9


def test_late_test(world, tmp_path, monkeypatch):
    """The stations alone, in the late years (here 2013-2014), from a submission of those years; no headline."""
    d, t, clim = world
    days = pd.date_range("2013-01-01", "2014-12-31")
    x = {v: t[v][1:len(days) + 1] for v in ("swe", "soil_moisture", "lst_1030")}
    m = submit(tmp_path / "m.zarr", {**x, "swe": x["swe"] + 20}, time=days)
    head = sg.score(m, clim, tmp_path / "out", late=True)
    assert head.index.tolist() == ["soil_stations", "swe_stations"] and head.columns.tolist() == ["both", "new_time"] and (head.loc["soil_stations"] > 0.99).all()
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["late_test.csv", "run.json", "soil_stations.npz", "summary.csv", "swe_stations.npz"]
    assert json.loads((tmp_path / "out/run.json").read_text())["test_years"] == [2013, 2014]
    q = pd.read_csv(tmp_path / "out/summary.csv").query("target == 'swe_stations' and score == 'skill'").set_index("group")
    assert np.allclose(head.loc["swe_stations", "new_time"], q.loc["new_time", "50%"], rtol=1e-3) and abs(q.loc["new_time", "75%"] - q.loc["new_time", "50%"]) > 0.005
    r = sg.score_target(("swe_stations", m, clim, True))
    use = np.isin(r["code"], (0, 1))
    assert (r["n"][use] == 730).all() and np.allclose(r["rmse"][use], 20, atol=1e-3)
    read = sg.Obs.read

    def gaps(self, k, full):
        y, i = read(self, k, full), self.day[k]
        y[0], y[2] = (np.nan if days[c] < i < days[-1] else v for c, v in ((362, y[0]), (363, y[2])))  # 364 and 365 days, in both years
        y[1] = np.nan if i > days[364] else y[1]  # 365 days, all in 2013
        return y
    monkeypatch.setattr(sg.Obs, "read", gaps)
    q = sg.score_target(("swe_stations", m, clim, True))
    assert q["n"][:3].tolist() == [364, 365, 365] and np.isfinite(q["skill"][:3]).tolist() == [False, False, True]
    monkeypatch.undo()
    with pytest.raises(FileExistsError):  # so a late run never writes into the folder of a headline
        sg.score(m, clim, tmp_path / "out", late=True)
    with pytest.raises(ValueError, match="needs every UTC day of 2015-2016"):
        sg.score(m, clim, tmp_path / "x")
    with pytest.raises(ValueError, match="needs every UTC day of 2013-2014"):
        sg.score(submit(tmp_path / "usual.zarr", {"swe": last(t["swe"])}), clim, tmp_path / "x", late=True)
    with pytest.raises(ValueError, match="none of .'soil_moisture', 'swe'."):
        sg.score(submit(tmp_path / "other.zarr", {"lst_1030": x["lst_1030"]}, time=days), clim, tmp_path / "x", late=True)


def test_climatology_ignores_the_test_years(world, tmp_path, monkeypatch):
    """Here 2014 is the test year and 2015-2016 are the late ones: spoiled values in either change nothing in the fit."""
    monkeypatch.setattr(sg, "test_years", lambda late=False: [2015, 2016] if late else [2014])
    read, coef = sg.Obs.read, {}
    for spoiled_from in (2017, 2015, 2014, 2013):
        monkeypatch.setattr(sg.Obs, "read", lambda self, k, full: read(self, k, full) + 100 * (self.day[k].year >= spoiled_from))
        (out := tmp_path / str(spoiled_from)).mkdir()
        sg.fit("swe_stations", out)
        with np.load(out / "swe_stations.npz") as f:
            coef[spoiled_from] = f["coef"]
    assert np.array_equal(coef[2017], coef[2015]) and np.array_equal(coef[2017], coef[2014]) and not np.allclose(coef[2017], coef[2013])


def test_station_weights_in_a_class_fit(world, tmp_path, monkeypatch):
    """Stations in one cell share its weight; one without training values has no part in it, whatever it measures later."""
    d, t, clim = world
    read = sg.Obs.read
    level = np.r_[0.0, 0.0, 120.0, np.zeros(12)]
    for first, want in ((0.0, 60), (np.nan, 60)):
        def flat(self, k, full, first=first):
            y = read(self, k, full) * 0 + level
            y[0] = first if self.day[k].year < 2015 else 0.0
            return np.where(np.arange(15) < 3, y, np.nan)
        monkeypatch.setattr(sg.Obs, "read", flat)
        sg.fit("swe_stations", tmp_path)
        assert np.load(tmp_path / "swe_stations.npz")["coef"][0, 3, 0] == pytest.approx(want, abs=1e-6)
    sg.Climatology(tmp_path, "swe_stations")
    monkeypatch.setattr(sg, "weights", lambda c, use: c["area"])
    with pytest.raises(ValueError, match="fitted for another store"):
        sg.Climatology(tmp_path, "swe_stations")


def test_mascons(world):
    d, t, clim = world
    g = zarr.open_group(d / "targets/water_storage_grace.zarr", mode="r+")
    old = {k: g[k][:] for k in ("weight", "land_cell", "glacier")}
    first = np.flatnonzero(sg.listed(sg._GRACE)["code"] == 0)[:6]
    try:
        w, c, i = old["weight"].copy(), old["land_cell"].copy(), old["glacier"].copy()
        share = w.sum(1)
        w[first[0]] *= 0.79 / share[first[0]]
        w[first[1]] *= 0.81 / share[first[1]]
        i[first[2]], i[first[3]] = 0.011, 0.009
        c[first[4], 5] = CELL[CODE == 2][0]                       # one cell of the buffer
        w[first[5], 3:], c[first[5], 3:] = w[first[5], 3:] * 0, -1  # empty places, and too little land
        g["glacier"][:] = i  # changes nothing but which mascons are used
        sg.listed.cache_clear()
        with pytest.raises(ValueError, match="fitted for another store"):
            sg.Climatology(clim, "water_storage")
        g["weight"][:], g["land_cell"][:] = w, c
        sg.listed.cache_clear()
        m = sg.listed(sg._GRACE)
        assert m["code"][first].tolist() == [255, 0, 255, 0, 255, 255]
        assert np.allclose(m["w"].sum(1), 1) and np.allclose(m["area"][first[1]], 0.81 * g["area"][:][first[1]])
        v = m["w"][first[5]]
        assert (v[3:] == 0).all() and np.allclose(v[:3], w[first[5], :3] / w[first[5], :3].sum())
    finally:
        for k, x in old.items():
            g[k][:] = x
        sg.listed.cache_clear()


def test_who_gets_an_own_fit(world, monkeypatch, tmp_path):
    d, t, clim = world
    read = sg.Obs.read

    def few(self, k, full):
        y, day = read(self, k, full), self.day[k]
        if self.name == "sif":
            y[0] = np.nan if day.year == 2014 else y[0]
        else:
            y[0] = y[0] if day.year == 2013 and day.dayofyear <= 58 or day == pd.Timestamp("2014-12-31") else np.nan  # 59 days
            y[1] = y[1] if day.year == 2013 else np.nan                                                                    # one year
            y[2] = y[2] if day.year == 2013 and day.dayofyear <= 59 or day == pd.Timestamp("2014-12-31") else np.nan  # 60 days in two years
        return y
    monkeypatch.setattr(sg.Obs, "read", few)
    for v in ("lst_1030", "sif"):
        sg.fit(v, tmp_path)
    with np.load(tmp_path / "lst_1030.npz") as f:
        assert f["own"][0, :4].tolist() == [False, False, True, True] and np.array_equal(f["coef"][0, 0], f["coef"][0, 1])
        assert not np.allclose(f["coef"][0, 0], np.load(clim / "lst_1030.npz")["coef"][0, 0], atol=1e-3)
        pooled = f["coef"][0, 0]
    with np.load(tmp_path / "sif.npz") as f:  # 2015 and 2016 need values in the other two years
        assert f["own"][:, 0].tolist() == [True, False, False] and np.isnan(f["coef"][1, 0]).all()

    def none(self, k, full):
        y = few(self, k, full)
        y[1] = np.nan
        return y
    monkeypatch.setattr(sg.Obs, "read", none)
    sg.fit("lst_1030", tmp_path)
    assert not np.array_equal(np.load(tmp_path / "lst_1030.npz")["coef"][0, 0], pooled)  # cells without an own fit count in the class fit


def test_headline_weights():
    v = dict(zip(sg.TARGETS, 2.0 ** -np.arange(18)))
    rows = [(g, k, "skill", 5, 0, x * f, 0) for k, x in v.items() for g, f in (("new_time", 1), ("both", 3))]
    h = sg.headline(pd.DataFrame(rows, columns=["group", "target", "score", "cells", "25%", "50%", "75%"]))["new_time"]
    snow, rad, lst = (v["snow_terra"] + v["snow_aqua"] + v["swe_stations"]) / 3, (v["sw_up"] + v["lw_up"] + v["net_radiation"]) / 3, sum(v[k] for k in v if k.startswith("lst")) / 4
    water, energy, veg = ((v["soil_moisture"] + v["soil_stations"]) / 2 + snow + v["water_storage"] + v["runoff"]) / 4, (rad + v["albedo"] + lst) / 3, ((v["lai"] + v["fpar"]) / 2 + v["sif"]) / 2
    assert np.allclose(h[["water", "energy", "vegetation", "all"]], [water, energy, veg, (water + energy + veg) / 3])
    assert sg.headline(pd.DataFrame(rows, columns=["group", "target", "score", "cells", "25%", "50%", "75%"])).loc["all", "overall"] == pytest.approx(2 * h["all"])


def test_weighted_quantiles():
    assert sg.quantiles(np.array([3.0, 1.0, 2.0]), np.array([1.0, 1.0, 8.0])).tolist() == [2, 2, 2]
    assert sg.quantiles(np.array([3.0, 1.0, 2.0]), np.array([8.0, 1.0, 1.0])).tolist() == [3, 3, 3]
    assert sg.quantiles(np.arange(5.0), np.ones(5)).tolist() == [1, 2, 3]
    third = 1 / 3  # 1 + 3 thirds is half of 4, though its sum is a little below 2
    assert sg.quantiles(np.array([0, 0.1, 0.2, 0.3, 0.8, 0.9]), np.array([1, third, third, third, 1, 1]))[1] == 0.3
