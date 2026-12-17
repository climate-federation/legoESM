"""MODIS CMG (0.05 deg) products from NASA Earthdata aggregated at download to the 0.25 deg ERA5 land cells: MCD43C3
shortwave albedo (biweekly sample), MOD/MYD11C1 LST (daily), MOD/MYD10C1 snow cover (daily).

One zarr store per product: dims (time, cell), cell = the ERA5 store's land cells in the ERA5 store's order, 1 time step
per chunk, zarr default codec (zstd). Per value field `F` (plan votes A1-A6, A8, 2026-12-16):
  F        int16 mean of the GOOD pixels' integer codes in the product's own scale/offset (SDS attrs copied verbatim),
           rounded half away from zero; the SDS _FillValue where no pixel is good (no gap filling);
  F_count  uint16 number of good pixels averaged.
Good pixel = the product's QC rule (PRODUCTS "good") AND value != _FillValue AND inside the SDS valid_range. Raw QC is
not kept. Pixel -> ERA5 cell by pixel CENTRE, exact ties to the north / east cell, integer index arithmetic (A4);
pixels whose cell is not an ERA5 land cell are dropped. MCD43C3 (A5): 14-day periods fixed from 2000-01-01, the
daily granule of the middle day (period start + 7) is sampled; the time coordinate is that middle day.
`day_status` (time,) uint8: 0 unwritten, 1 ok, 2 granule absent after a complete CMR search (data = fill, count 0).
Per-step provenance JSON in `<store>.provenance/`. Write order: data -> provenance -> status, then the raw granule
(in `<store>.raw/`) is deleted.
Run: modis_cmg.py run --product P [--store S] (--start D --end D | --year Y) [--keep-raw]
     modis_cmg.py parity --product P --store S --hdf F   (store vs an independent recompute from the HDF at 3 cells)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pathlib
import re

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
import zarr

import earthdata as ed
from earthdata import ERA5_SHAPE, ERA5_STORE, OK, era5_land

NY, NX = 3600, 7200
STORE_ROOT = "/burg/glab/projects/LandBench/raw/modis_cmg"
PERIOD = ("2000-01-01", "2023-12-31")


def _lst_good(q):
    """A2: mandatory QA bits 0-1 in {00, 01} and LST error bits 6-7 == 00 (<= 1 K)."""
    return ((q & 0b11) <= 1) & ((q >> 6) == 0)


_LST = {"read": ["LST_Day_CMG", "QC_Day", "LST_Night_CMG", "QC_Night"],
        "good": {"LST_Day_CMG": lambda f: _lst_good(f["QC_Day"]), "LST_Night_CMG": lambda f: _lst_good(f["QC_Night"])},
        "note": "A2: good = QC bits0-1 in {00,01} and bits6-7 == 00."}
_SNOW = {"read": ["Day_CMG_Snow_Cover", "Day_CMG_Clear_Index", "Snow_Spatial_QA"],
         "good": {"Day_CMG_Snow_Cover": lambda f: (f["Snow_Spatial_QA"] <= 1) & (f["Day_CMG_Clear_Index"] >= 80)
                  & (f["Day_CMG_Snow_Cover"] <= 100)},
         "note": "A3: good = Snow_Spatial_QA <= 1 and Day_CMG_Clear_Index >= 80 and snow 0..100."}
_ALB_GOOD = lambda f: f["Albedo_Quality"] <= 1  # noqa: E731  A1
PRODUCTS = {
    "MCD43C3": {"concept": "C2532068039-LPCLOUD", "biweekly": True,
                "read": ["Albedo_BSA_shortwave", "Albedo_WSA_shortwave", "Albedo_Quality"],
                "good": {"Albedo_BSA_shortwave": _ALB_GOOD, "Albedo_WSA_shortwave": _ALB_GOOD},
                "note": "A1: good = Albedo_Quality <= 1. A5: one daily granule per 14-day period (periods from "
                        "2000-01-01), the middle day (start + 7) = the time coordinate; each daily value is "
                        "retrieved from a 16-day window centred on that day (title AYYYYDDD)."},
    "MOD11C1": {"concept": "C2565788888-LPCLOUD", **_LST},
    "MYD11C1": {"concept": "C2565794038-LPCLOUD", **_LST},
    "MOD10C1": {"concept": "C3044686669-NSIDC_CPRD", **_SNOW},
    "MYD10C1": {"concept": "C3091262825-NSIDC_CPRD", **_SNOW},
}


def title_day(entry) -> str:
    """Nominal day from the MODIS title 'X.AYYYYDDD.061...' -> 'YYYY-MM-DD'."""
    m = re.search(r"\.A(\d{7})\.", entry["title"])
    if not m:
        raise ValueError(f"no AYYYYDDD in title {entry['title']!r}")
    return dt.datetime.strptime(m[1], "%Y%j").strftime("%Y-%m-%d")


def time_axis(product, first) -> pd.DatetimeIndex:
    """Daily first..PERIOD end; biweekly (A5): middle days PERIOD start + 7 + 14 k that are >= first."""
    if PRODUCTS[product].get("biweekly"):
        t = pd.date_range(pd.Timestamp(PERIOD[0]) + pd.Timedelta(days=7), PERIOD[1], freq="14D")
        return t[t >= pd.Timestamp(first)]
    return pd.date_range(first, PERIOD[1], freq="D")


def era5_cell_of_pixel() -> np.ndarray:
    """(NY, NX) flat ERA5 index (i * 1440 + j) of the cell holding each MODIS pixel centre (A4). Units of 0.025 deg:
    pixel row r centre is 2r + 1 south of 90 N, col c centre is 2c + 1 - NX east of 0 E; ERA5 cell (i, j) spans
    [10i - 5, 10i + 5] x [10j - 5, 10j + 5]. A centre on a cell edge goes to the north (smaller i) / east (larger j)."""
    y, x = 2 * np.arange(NY) + 1, 2 * np.arange(NX) + 1 - NX
    i = -((-(y - 5)) // 10)                # ceil((y - 5) / 10): edge y = 10i + 5 -> north cell i
    j = ((x + 5) // 10) % ERA5_SHAPE[1]    # floor((x + 5) / 10): edge x = 10j + 5 -> east cell j + 1
    return i[:, None] * ERA5_SHAPE[1] + j[None, :]


def pixel_pos(idx) -> np.ndarray:
    """Store column of every MODIS pixel (flat row * NX + col), -1 where its cell is not in idx."""
    lut = np.full(ERA5_SHAPE[0] * ERA5_SHAPE[1], -1, np.int32)
    lut[idx] = np.arange(len(idx), dtype=np.int32)
    return lut[era5_cell_of_pixel().ravel()]


def aggregate(v, good, pos, n, fill):
    """Per store cell: (int16 mean of v over good pixels, rounded half away from zero, fill where none; uint16 count)."""
    m = np.asarray(good).ravel() & (pos >= 0)
    p, x = pos[m], np.asarray(v).ravel()[m]
    cnt = np.bincount(p, minlength=n)
    s = np.bincount(p, weights=x.astype(np.float64), minlength=n).astype(np.int64)  # exact below 2**53
    return mean_count(s, cnt, fill)


def mean_count(s, cnt, fill):
    """(int16 mean s / cnt rounded half away from zero, fill where cnt == 0; uint16 cnt); raises outside int16/uint16."""
    n = len(cnt)
    k = cnt > 0
    mean = np.full(n, fill, np.int64)
    mean[k] = np.sign(s[k]) * ((2 * np.abs(s[k]) + cnt[k]) // (2 * cnt[k]))
    lim = np.iinfo(np.int16)
    if mean.min() < lim.min or mean.max() > lim.max or cnt.max(initial=0) > np.iinfo(np.uint16).max:
        raise ValueError(f"mean {mean.min()}..{mean.max()} or count {cnt.max()} outside int16 / uint16")
    return mean.astype(np.int16), cnt.astype(np.uint16)


def good_mask(fields, f, rule):
    """QC rule AND value != _FillValue AND inside valid_range (if the SDS has one)."""
    a, at = fields[f]
    g = rule({k: v[0] for k, v in fields.items()}) & (a != at["_FillValue"])
    if "valid_range" in at:
        g &= (a >= at["valid_range"][0]) & (a <= at["valid_range"][1])
    return g


def _corners(struct: str):
    m = [re.search(rf"{k}=\(([-\d.]+),([-\d.]+)\)", struct) for k in ("UpperLeftPointMtrs", "LowerRightMtrs")]
    if not all(m):
        raise ValueError("StructMetadata.0 has no grid corners")
    v = [float(x) for mm in m for x in mm.groups()]
    return [x / 1e6 if abs(x) > 360 else x for x in v]  # GCTP_GEO packed DMS (180000000.0 = 180 deg 0' 0")


def read_fields(path, fields) -> dict:
    """name -> (2-D native-endian int array, verbatim attrs) as served; raises if a field, the grid shape or the
    grid corners (-180, 90)..(180, -90) differ."""
    with netCDF4.Dataset(path) as d:
        d.set_auto_maskandscale(False)
        if _corners(d.getncattr("StructMetadata.0")) != [-180.0, 90.0, 180.0, -90.0]:
            raise ValueError(f"{path}: grid corners are not (-180, 90)..(180, -90)")
        missing = [f for f in fields if f not in d.variables]
        if missing:
            raise KeyError(f"{path}: fields absent {missing}")
        out = {}
        for f in fields:
            v = d.variables[f]
            a = np.asarray(v[:])
            if a.shape != (NY, NX):
                raise ValueError(f"{path}: {f} shape {a.shape} != {(NY, NX)}")
            out[f] = (a.astype(a.dtype.newbyteorder("=")), {k: ed.jsonable(v.getncattr(k)) for k in v.ncattrs()})
    return out


def _coords(idx):
    return {"lat": 90 - 0.25 * (idx // ERA5_SHAPE[1]), "lon": 0.25 * (idx % ERA5_SHAPE[1]), "cell_index": idx}


def _validate(path, product, idx, times):
    """Open an existing store; raises unless its product, fields, cell_index, time axis and every data / count /
    status array's shape, dtype and chunks are the requested ones."""
    good = list(PRODUCTS[product]["good"])
    return ed.validate_store(path, times, _coords(idx), {"product": product, "fields": good},
                             {**{f: "int16" for f in good}, **{f"{f}_count": "uint16" for f in good}})


def create_store(path, product, idx, times, fields, extra) -> None:
    """Empty store (fill means, zero counts, status 0) built in a temp dir and renamed into place; an existing store
    must match (product, cells, time axis, fields, source SDS dtype/attrs) or this raises."""
    path = pathlib.Path(path)
    spec = PRODUCTS[product]
    if not path.exists():
        arrays = {}
        for f in spec["good"]:
            at = fields[f][1]
            if "_FillValue" not in at:
                raise ValueError(f"{f}: SDS has no _FillValue")
            arrays[f] = ("i2", at["_FillValue"], at)
            arrays[f"{f}_count"] = ("u2", 0, {"long_name": f"good pixels averaged into {f}"})
        attrs = {"product": product, "concept_id": spec["concept"], "fields": list(spec["good"]),
                 "source_sds": ed.sds_record(fields),
                 "note": spec["note"] + " F = int16 mean of good-pixel codes (product scale/offset, rounded half "
                         "away from zero, _FillValue if F_count == 0); F_count = uint16 good pixels. Good also "
                         "needs value != _FillValue and inside valid_range.",
                 "cell_rule": "MODIS 0.05 deg pixel -> ERA5 0.25 deg cell (grid point +- 0.125 deg) holding its "
                              "centre, ties to the north/east cell; only the ERA5 store's land cells, its order",
                 "cell_index": f"ERA5 row * {ERA5_SHAPE[1]} + col, lat = 90 - 0.25 row, lon = 0.25 col", **extra}
        if ed.publish_store(path, times, _coords(idx), attrs, arrays):
            return
    ed.check_sds(_validate(path, product, idx, times), fields)  # existing (or a competing job's) store must match


def run(product, store, start, end, keep_raw=False, era5_store=ERA5_STORE, session=None) -> dict:
    """Fill time steps in [start, end] (YYYY-MM-DD) of `store`; steps with status 1 are skipped. Returns {"ok",
    "absent"} day lists."""
    spec = PRODUCTS[product]
    store = pathlib.Path(store)
    raw_dir, prov_dir = store.with_name(store.name + ".raw"), store.with_name(store.name + ".provenance")
    if pd.Timestamp(end) > pd.Timestamp(PERIOD[1]):
        raise ValueError(f"end {end} after {PERIOD[1]}")
    s = session or ed.session()  # download only; CMR is searched anonymously
    gs = ed.cmr_granules(spec["concept"], start, end, day_of=title_day)
    by = ed.by_day(gs)  # two granules for one day raise here, before any write
    idx, info = era5_land(era5_store)
    first = max(PERIOD[0], ed.collection_start(spec["concept"]))
    times = time_axis(product, first)  # expected axis from CMR, never from the store under check
    if store.exists():
        g = _validate(store, product, idx, times)
    else:
        flds = ed.read_first(by, times, start, end, label=product, raw_dir=raw_dir, session=s,
                             validate=ed.check_hdf4, read=lambda raw, day: read_fields(raw, spec["read"]))
        create_store(store, product, idx, times, flds, {**info, "collection_start": first})  # failure keeps raw
        g = zarr.open_group(store)
    n, pos = len(idx), []

    def read(raw, day):
        flds = read_fields(raw, spec["read"])
        ed.check_sds(g, flds)
        return flds

    def write(k, flds):
        if not pos:
            pos.append(pixel_pos(idx))
        for f, rule in spec["good"].items():
            mean, cnt = aggregate(flds[f][0], good_mask(flds, f, rule), pos[0], n, g[f].fill_value)
            g[f][k], g[f"{f}_count"][k] = mean, cnt

    def absent(k):
        for f in spec["good"]:
            g[f][k] = np.full(n, g[f].fill_value, np.int16)
            g[f"{f}_count"][k] = np.zeros(n, np.uint16)

    return ed.fill_steps(g, by, start, end, label=product, concept=spec["concept"], n_searched=len(gs),
                         raw_dir=raw_dir, prov_dir=prov_dir, session=s, validate=ed.check_hdf4, read=read,
                         write=write, absent=absent, keep_raw=keep_raw)


def parity(product, store, hdf) -> list[dict]:
    """Recompute mean/count at 3 store cells straight from the HDF (pixel selection by centre coordinates in
    milli-degrees, float mean rounded half away from zero) and compare with the store: first cell with count 0, first
    with the maximum count, first with a partial count (by the first field). Raises on mismatch."""
    spec = PRODUCTS[product]
    flds = read_fields(hdf, spec["read"])
    g = zarr.open_group(store, mode="r")
    t = pd.DatetimeIndex(xr.open_zarr(store, consolidated=False).time.values)
    k = t.get_loc(pd.Timestamp(title_day({"title": pathlib.Path(hdf).name})))
    if g["day_status"][k] != OK:
        raise ValueError(f"store day {t[k].date()} status {g['day_status'][k]} is not OK")
    idx = g["cell_index"][:]
    f0 = next(iter(spec["good"]))
    c0 = g[f"{f0}_count"][k]
    picks = {"empty": c0 == 0, "full": c0 == c0.max(), "partial": (c0 > 0) & (c0 < c0.max())}
    lat_m = np.rint(1000 * (90 - 0.025 - 0.05 * np.arange(NY))).astype(int)    # pixel centres, milli-degrees
    lon_m = np.rint(1000 * (-180 + 0.025 + 0.05 * np.arange(NX))).astype(int) % 360000
    rows = []
    for name, cand in picks.items():
        if not cand.any():
            raise ValueError(f"no {name} cell for parity")
        p = int(np.flatnonzero(cand)[0])
        i, j = divmod(int(idx[p]), ERA5_SHAPE[1])
        la, lo = 90000 - 250 * i, 250 * j
        r = np.flatnonzero((lat_m >= la - 125) & (lat_m < la + 125))   # tie on the north edge -> north cell
        dl = (lon_m - lo + 180000) % 360000 - 180000
        c = np.flatnonzero((dl >= -125) & (dl < 125))                  # tie on the east edge -> east cell
        for f, rule in spec["good"].items():
            a, at = flds[f]
            sub = {x: v[0][np.ix_(r, c)] for x, v in flds.items()}
            ok = rule(sub) & (sub[f] != at["_FillValue"])
            if "valid_range" in at:
                ok &= (sub[f] >= at["valid_range"][0]) & (sub[f] <= at["valid_range"][1])
            vals = sub[f][ok].astype(float)
            hc = int(ok.sum())
            hm = int(math.copysign(math.floor(abs(vals.mean()) + 0.5), vals.mean())) if hc else at["_FillValue"]
            sm, sc = int(g[f][k, p]), int(g[f"{f}_count"][k, p])
            rows.append({"cell": name, "era5_row": i, "era5_col": j, "field": f, "store_mean": sm, "hdf_mean": hm,
                         "store_count": sc, "hdf_count": hc})
            if (sm, sc) != (hm, hc):
                raise ValueError(f"parity {name} ({i},{j}) {f}: store {(sm, sc)} != hdf {(hm, hc)}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "parity"])
    p.add_argument("--product", required=True, choices=list(PRODUCTS))
    p.add_argument("--store")
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--year", type=int)
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--hdf")
    a = p.parse_args(argv)
    store = a.store or f"{STORE_ROOT}/{a.product}.zarr"
    if a.cmd == "parity":
        for r in parity(a.product, store, a.hdf):
            print(json.dumps(r))
        print("PARITY OK", flush=True)
        return
    if bool(a.year) == bool(a.start and a.end) or bool(a.start) != bool(a.end):
        p.error("run needs --year Y or both --start and --end (no full-period default)")
    s, e = (f"{a.year}-01-01", f"{a.year}-12-31") if a.year else (a.start, a.end)
    d = run(a.product, store, s, e, keep_raw=a.keep_raw)
    print(json.dumps({"product": a.product, "ok": len(d["ok"]), "absent": d["absent"]}), flush=True)


if __name__ == "__main__":
    main()
