"""LandBench river target: monthly runoff of basins in the United States and Canada, 2000-2023, without estimated days.

Only records that flag their estimated days are used (user, 2026-12-26), so both agencies are read directly:
United States  USGS NWIS daily mean discharge; kept: days with the single code A (approved), so neither e (estimated) nor P (provisional).
Canada         HYDAT; kept: days without a symbol, and D (dry); left out: E (estimated), B (ice, estimated), A (part of the day).
Rivers with ice lose most of their winter months this way.  Runs of STRAIGHT or more days on a sloping straight line are
interpolated, whatever their flag, and left out too; constant and dry spells stay.
Basins: outlines and reservoir data of Caravan 1.6 (HYSETS, CAMELS-US); MIN_KM2 to MAX_KM2; reservoirs hold at most
MAX_REGULATION % of the annual flow; the outline agrees with the area the agency states within MAX_AREA_ERROR.
Discharge is divided by the area of the outline, over which the scorer averages the model.
Store: runoff (time = month, cell = basin) [mm/day], mean over the days kept, where at least MIN_DAYS of the month's days are;
valid (day, cell): the days behind these means, so that the model is averaged over the same ones; land_cell, weight (cell, part):
ERA5 land cells of a basin and the share of the basin's area in each; area [km2]; glacier: glacier share of the basin in
legoESM's surface data; period_start, period_end (first day after the month).  Days are local days.  There is no routing: water needs days
to weeks to reach the gauge of a large basin, which a month mostly hides.
Votes of author, codex and GLM, 2026-12-26: 3:0 on every rule above but the first.

Run (Slurm; fetch needs the network): runoff_rivers.py fetch | build | check
"""
from __future__ import annotations

import argparse
import io
import pathlib
import sqlite3
import sys
import tarfile
import zipfile

import numpy as np
import pandas as pd
import shapefile
import shapely
import xarray as xr
from legoesm import constants

_HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(_HERE / "download")]
import earthdata as ed  # noqa: E402
import nwis_camels as nwis  # noqa: E402
import water_storage_grace as ws  # noqa: E402
from _common import fetch, file_entry, get_json, write_atomic, write_manifest  # noqa: E402

ROOT = "/burg/glab/projects/LandBench"
RAW = pathlib.Path(f"{ROOT}/raw")
CARAVAN = RAW / "caravan/Caravan-nc.tar.gz"
HYDAT = "https://collaboration.cmc.ec.gc.ca/cmc/hydrometrics/www/Hydat_sqlite3_20261019.zip"
SITES = "https://waterservices.usgs.gov/nwis/site/"
STORE = f"{ROOT}/targets/runoff_rivers.zarr"
DAYS = pd.date_range("2000-01-01", "2023-12-31")
SETS = ("hysets", "camels")  # a gauge in both is taken from the first
MIN_KM2, MAX_KM2 = 1000, 50000
MAX_REGULATION = 10    # % of the annual flow
MAX_AREA_ERROR = 0.10
MIN_DAYS = 0.9
STRAIGHT = 10          # days
FOOT, MILE = 0.3048, 1.609344  # m, km
SECONDS = 86400


def gauges() -> pd.DataFrame:
    """Candidates by agency number: country (US, CA), id in Caravan, gauge_lat, gauge_lon; sizes with a margin, the outline decides."""
    out = []
    for s in SETS:
        d = pd.read_csv(RAW / f"caravan_outlines/attributes/{s}/attributes_other_{s}.csv", index_col="gauge_id")
        h = pd.read_csv(RAW / f"caravan_outlines/attributes/{s}/attributes_hydroatlas_{s}.csv", index_col="gauge_id", usecols=["gauge_id", "dor_pc_pva"])
        out.append(d.join(h).assign(set=s, number=d.index.str.removeprefix(f"{s}_")))
    d = pd.concat(out).rename_axis("id").reset_index().drop_duplicates("number").set_index("number")
    d["country"] = np.where(d.index.str.fullmatch(r"\d{8,15}"), "US", "CA")
    if not d.index[d.country == "CA"].str.fullmatch(r"\d{2}[A-Z]{2}\d{3}").all():
        raise ValueError("gauge numbers of neither agency")
    return d[(d.area > 0.9 * MIN_KM2) & (d.area < 1.1 * MAX_KM2) & (d.dor_pc_pva <= 10 * MAX_REGULATION)].sort_index()  # HydroATLAS stores % x 10


def fetch_all(session=None) -> None:
    out = RAW / "caravan_outlines"
    if not (out / "done").exists():
        want = tuple(f"{k}/{s}/" for k in ("attributes", "shapefiles") for s in SETS)
        with tarfile.open(CARAVAN, "r|gz") as t:
            for m in t:
                name = m.name.split("/", 1)[-1]
                if m.isfile() and name.startswith(want) and ".." not in name:
                    (out / name).parent.mkdir(parents=True, exist_ok=True)
                    (out / name).write_bytes(t.extractfile(m).read())
        write_atomic(out / "done", f"{CARAVAN}\n")
    p = fetch(HYDAT, RAW / "hydat" / HYDAT.rsplit("/", 1)[1], session=session, validate=lambda f: zipfile.ZipFile(f).testzip())
    write_manifest(p.parent, "hydat", p.stem, [file_entry(p, HYDAT)])
    ids = gauges().query("country == 'US'").index.tolist()
    nwis.run(RAW / "nwis_rivers", ids, str(DAYS[0].date()), str(DAYS[-1].date()), session=session)
    text = [get_json(SITES, {"format": "rdb", "siteOutput": "expanded", "sites": ",".join(ids[i:i + 100])}, session=session, as_text=True) for i in range(0, len(ids), 100)]
    d = pd.concat([pd.read_csv(io.StringIO(t), sep="\t", comment="#", dtype=str).iloc[1:] for t in text])
    write_atomic(RAW / "nwis_rivers/sites.tsv", d[["site_no", "drain_area_va"]].drop_duplicates().to_csv(sep="\t", index=False))


def united_states() -> tuple[pd.DataFrame, pd.Series]:
    """(day, gauge) discharge [m3/s] of the days kept, stated area [km2]."""
    d = pd.concat([pd.read_csv(f, dtype={"site_no": str, "qualifiers": str}) for f in sorted((RAW / "nwis_rivers").glob("nwis_dv_*.csv"))])
    d = d[(d.qualifiers == "A") & d.value_cfs.notna()].drop_duplicates(["site_no", "date", "value_cfs"])
    d = d[~d.duplicated(["site_no", "date"], keep=False)]  # two methods, two values: neither
    s = pd.read_csv(RAW / "nwis_rivers/sites.tsv", sep="\t", dtype={"site_no": str}).set_index("site_no").drain_area_va
    return d.assign(date=pd.to_datetime(d.date)).pivot(index="date", columns="site_no", values="value_cfs").reindex(DAYS) * FOOT ** 3, s * MILE ** 2


def canada(ids) -> tuple[pd.DataFrame, pd.Series]:
    """As united_states(), from HYDAT."""
    p = RAW / "hydat" / HYDAT.rsplit("/", 1)[1]
    with zipfile.ZipFile(p) as z:
        (name,) = [n for n in z.namelist() if n.endswith(".sqlite3")]
        db = sqlite3.connect(":memory:")
        db.deserialize(z.read(name))
    marks = ",".join("?" * len(ids))
    f = pd.read_sql(f"SELECT * FROM DLY_FLOWS WHERE YEAR BETWEEN 2000 AND 2023 AND STATION_NUMBER IN ({marks})", db, params=list(ids))
    s = pd.read_sql(f"SELECT STATION_NUMBER, DRAINAGE_AREA_GROSS FROM STATIONS WHERE STATION_NUMBER IN ({marks})", db, params=list(ids)).set_index("STATION_NUMBER").DRAINAGE_AREA_GROSS
    parts = []
    for k in range(1, 32):
        x = f[["STATION_NUMBER", "YEAR", "MONTH", f"FLOW{k}", f"FLOW_SYMBOL{k}"]].set_axis(["gauge", "year", "month", "flow", "symbol"], axis=1).assign(day=k)
        parts.append(x[x.flow.notna() & (x.symbol.fillna("").str.strip().isin(["", "D"]))])
    d = pd.concat(parts)
    return d.assign(date=pd.to_datetime(d[["year", "month", "day"]])).pivot(index="date", columns="gauge", values="flow").reindex(DAYS), s


def straight(x) -> np.ndarray:
    """(day, gauge): inside a run of STRAIGHT or more days on a sloping straight line."""
    d = np.diff(x, axis=0)
    with np.errstate(invalid="ignore"):
        same = (np.abs(np.diff(d, axis=0)) <= 1e-4 * np.abs(x[1:-1])) & (np.abs(d[1:]) > 1e-3 * np.abs(x[1:-1]))  # day k + 1 is on the line of its neighbours
    out, n = np.zeros(x.shape, bool), STRAIGHT - 2
    run = np.lib.stride_tricks.sliding_window_view(same, n, axis=0).all(-1)
    for k in range(STRAIGHT):
        out[k:k + len(run)] |= run
    return out


def monthly(x) -> tuple[pd.DataFrame, np.ndarray]:
    """(month, basin) means of the daily values x where MIN_DAYS of the days have one; (day, basin) the days behind them."""
    month = x.index.to_period("M")
    enough = x.notna().groupby(month).mean() >= MIN_DAYS
    return x.groupby(month).mean().where(enough), x.notna().values & enough.loc[month].values


def shares(outline) -> tuple[np.ndarray, np.ndarray]:
    """ERA5 cells an outline touches and its area [km2] in each."""
    p = shapely.make_valid(shapely.geometry.shape(outline))
    x0, y0, x1, y1 = p.bounds
    i, j = np.meshgrid(np.arange(round((90 - y1) * 4) - 1, round((90 - y0) * 4) + 2), np.arange(round(x0 * 4) - 1, round(x1 * 4) + 2), indexing="ij")
    lat, lon = 90 - i.ravel() / 4, j.ravel() / 4
    a = shapely.area(shapely.intersection(p, shapely.box(lon - 0.125, lat - 0.125, lon + 0.125, lat + 0.125)))
    a *= np.cos(np.deg2rad(lat)) * (np.deg2rad(1) * constants.R_earth / 1000) ** 2
    return (i.ravel() * 1440 + j.ravel() % 1440)[a > 0], a[a > 0]


def outlines(g) -> dict:
    """Outline (GeoJSON) by agency number."""
    out = {}
    for s, x in g.groupby("set"):
        want = dict(zip(x.id, x.index))
        with shapefile.Reader(str(RAW / f"caravan_outlines/shapefiles/{s}/{s}_basin_shapes")) as r:
            for i, rec in enumerate(r.iterRecords()):
                if rec["gauge_id"] in want:
                    out[want[rec["gauge_id"]]] = r.shape(i).__geo_interface__
    return out


def build(store) -> None:
    cell, info = ed.era5_land(f"{ROOT}/raw/era5_land_hourly.zarr")
    g = gauges()
    (us, a), (ca, b) = united_states(), canada(g.index[g.country == "CA"])
    q, stated, shape = pd.concat([us, ca], axis=1), pd.concat([a, b]), outlines(g)
    rows, parts, lost = [], [], {}
    for n in g.index:
        at, km2 = shares(shape[n])
        total = km2.sum()
        why = ("no days" if n not in q else "size" if not MIN_KM2 <= total <= MAX_KM2 else "no stated area" if not stated.get(n, np.nan) > 0
               else "area differs" if abs(stated[n] / total - 1) > MAX_AREA_ERROR else "")
        if why:
            lost[why] = lost.get(why, 0) + 1
            continue
        rows.append((n, total))
        parts.append(pd.DataFrame({"land_cell": at, "weight": km2 / total})[np.isin(at, cell)])
    g = g.loc[[n for n, _ in rows]].assign(km2=[t for _, t in rows])
    x = q[g.index] * SECONDS / g.km2 / 1000  # m3/s over km2 -> mm/day
    x = x.mask(straight(x.values))
    mean, valid = monthly(x)
    keep = mean.notna().any().values
    g, mean, valid, parts = g[keep], mean.loc[:, keep], valid[:, keep], [p for p, k in zip(parts, keep) if k]
    n = max(map(len, parts))
    pad = lambda k, none: np.stack([np.r_[p[k].values, np.full(n - len(p), none)] for p in parts])  # noqa: E731
    d = pd.concat([p.assign(mascon=i, land_cell=np.searchsorted(cell, p.land_cell)) for i, p in enumerate(parts)])
    start = mean.index.to_timestamp()
    xr.Dataset({"runoff": (("time", "cell"), mean.values.astype("float32"), {"units": "mm d-1"}), "valid": (("day", "cell"), valid.astype("u1")),
                "land_cell": (("cell", "part"), pad("land_cell", -1).astype(int)), "weight": (("cell", "part"), pad("weight", 0.0)), "area": ("cell", g.km2.values, {"units": "km2"}),
                "lat": ("cell", g.gauge_lat.values), "lon": ("cell", g.gauge_lon.values), "gauge": ("cell", g.index.values.astype(str)), "country": ("cell", g.country.values.astype(str)),
                "glacier": ("cell", ws.glacier_share(d, cell).values), "period_start": ("time", start), "period_end": ("time", start + pd.offsets.MonthBegin())},
               coords={"time": start + pd.Timedelta(days=14), "day": x.index.values, "cell_index": ("cell", np.arange(len(g)))},
               attrs={"title": "LandBench river target", "source": f"USGS NWIS daily values; {HYDAT}; outlines {CARAVAN}", **info, "git_sha": ed.git_sha(), "created_utc": ed.utcnow()}
               ).chunk({"time": 288, "day": 366}).to_zarr(store, mode="w-", consolidated=False)
    print("basins", len(g), g.country.value_counts().to_dict(), "| left out", {**lost, "no complete month": int((~keep).sum())}, "| months", int(mean.notna().sum().sum()))


def check(store, n=12, seed=0) -> None:
    """Random basins against the files read line by line, and their weights against points spread over the outline."""
    g, rng = xr.open_zarr(store, consolidated=False).load(), np.random.default_rng(seed)
    names, c = g.gauge.values, gauges()
    shape = outlines(c.loc[names])
    us = [j for j in range(len(names)) if g.country.values[j] == "US"]
    pick = {names[j]: j for j in rng.choice(us, n, replace=False)}
    flow = {k: {} for k in pick}
    for f in sorted((RAW / "nwis_rivers").glob("nwis_dv_*.csv")):
        for line in open(f):
            site, day, value, code, _ = line.rstrip("\n").split(",")
            if site in pick and code == "A" and value:
                flow[site].setdefault(day, set()).add(float(value))
    for site, j in pick.items():
        days = [str(d)[:10] for d in g.day.values[g.valid.values[:, j] == 1]]
        by = {}
        for d in days:
            (v,) = flow[site][d]
            by.setdefault(d[:7], []).append(v * FOOT ** 3 * SECONDS / float(g.area[j]) / 1000)
        want = [np.mean(by[str(t)[:7]]) if str(t)[:7] in by else np.nan for t in g.time.values]
        if not np.allclose(g.runoff.values[:, j], want, rtol=1e-5, atol=1e-7, equal_nan=True):
            raise RuntimeError(f"gauge {site} differs from the files")
    for j in rng.choice(len(names), n, replace=False):
        p = shapely.make_valid(shapely.geometry.shape(shape[names[j]]))
        x0, y0, x1, y1 = p.bounds
        lat = np.rad2deg(np.arcsin(rng.uniform(np.sin(np.deg2rad(y0)), np.sin(np.deg2rad(y1)), 200000)))
        lon = rng.uniform(x0, x1, len(lat))
        k = shapely.contains_xy(p, lon, lat)
        at, count = np.unique((np.rint((90 - lat[k]) * 4) * 1440 + np.rint(lon[k] * 4) % 1440).astype(int), return_counts=True)
        got = pd.Series(g.weight.values[j], g.land_cell.values[j])
        off = (got[got > 0] - pd.Series(count / k.sum(), at).reindex(got[got > 0].index).fillna(0)).abs().max()
        if off > 0.02 or abs(k.mean() * np.deg2rad(x1 - x0) * (np.sin(np.deg2rad(y1)) - np.sin(np.deg2rad(y0))) * (constants.R_earth / 1000) ** 2 / float(g.area[j]) - 1) > 0.03:
            raise RuntimeError(f"gauge {names[j]}: weights or area differ from points in the outline (largest {off:.3f})")
    print(f"check: {n} random US gauges agree with the files, weights and areas of {n} random basins with points in the outline")


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["fetch", "build", "check"])
    p.add_argument("--store", default=STORE)
    a = p.parse_args(argv)
    fetch_all() if a.cmd == "fetch" else {"build": build, "check": check}[a.cmd](a.store)


if __name__ == "__main__":
    main()
