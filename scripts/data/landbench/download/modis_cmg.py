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
import hashlib
import json
import math
import os
import pathlib
import re
import shutil
import uuid

import netCDF4
import numpy as np
import pandas as pd
import xarray as xr
import zarr

import earthdata as ed
from _common import file_entry, git_sha, utcnow, write_atomic

NY, NX = 3600, 7200
ERA5_SHAPE = (721, 1440)
MAGIC = b"\x0e\x03\x13\x01"  # HDF4
ERA5_STORE = "/burg/glab/projects/LandBench/raw/era5_land_hourly.zarr"
STORE_ROOT = "/burg/glab/projects/LandBench/raw/modis_cmg"
PERIOD = ("2000-01-01", "2023-12-31")
OK, ABSENT = 1, 2
CHECKED_ATTRS = ("_FillValue", "scale_factor", "add_offset", "valid_range")  # must be identical across granules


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


def era5_land(era5_store=ERA5_STORE):
    """The ERA5 store's land cell_index (store order) and provenance, after checking its grid registration."""
    g = zarr.open_group(era5_store, mode="r")
    if list(g.attrs["grid_shape"]) != list(ERA5_SHAPE):
        raise ValueError(f"ERA5 grid_shape {g.attrs['grid_shape']} != {ERA5_SHAPE}")
    idx = g["cell_index"][:]
    i, j = idx // ERA5_SHAPE[1], idx % ERA5_SHAPE[1]
    if not (np.allclose(g["lat"][:], 90 - 0.25 * i) and np.allclose(g["lon"][:], 0.25 * j)):
        raise ValueError("ERA5 store lat/lon are not lat = 90 - 0.25 i, lon = 0.25 j")
    info = {"era5_store": str(era5_store), "era5_lsm_rule": g.attrs.get("lsm_rule", ""),
            "era5_cell_index_sha256": hashlib.sha256(np.ascontiguousarray(idx).tobytes()).hexdigest()}
    return idx, info


def _jsonable(v):
    if isinstance(v, bytes):
        return v.decode("latin-1")
    return v.tolist() if hasattr(v, "tolist") else v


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
            out[f] = (a.astype(a.dtype.newbyteorder("=")), {k: _jsonable(v.getncattr(k)) for k in v.ncattrs()})
    return out


def _hdf4(path) -> None:
    with open(path, "rb") as f:
        if f.read(4) != MAGIC:
            raise ValueError(f"{path}: not an HDF4 file")


def _sds(fields) -> dict:
    """dtype + CHECKED_ATTRS of every SDS read (QC included): one scale/fill/dtype per field across granules."""
    return {f: {"dtype": str(a.dtype), **{k: at.get(k) for k in CHECKED_ATTRS}} for f, (a, at) in fields.items()}


def _check(g, fields) -> None:
    for f, want in g.attrs["source_sds"].items():
        got = _sds({f: fields[f]})[f]
        for k in want:
            if json.dumps(got[k]) != json.dumps(want[k]):
                raise ValueError(f"{f}: granule {k}={got[k]!r} != store {want[k]!r}")


def _validate(path, product, idx, times):
    """Open an existing store; raises unless its product, fields, cell_index, time axis and every data / count /
    status array's shape, dtype and chunks are the requested ones."""
    g = zarr.open_group(path)
    good = list(PRODUCTS[product]["good"])
    tv = g["time"]
    t = pd.DatetimeIndex(xr.decode_cf(xr.Dataset({"time": ("time", tv[:], dict(tv.attrs))})).time.values)
    if not (g.attrs.get("product") == product and g.attrs.get("fields") == good
            and np.array_equal(g["cell_index"][:], idx) and t.equals(pd.DatetimeIndex(times))):
        raise ValueError(f"existing store {path} does not match the requested product / fields / cells / time axis")
    tc, one = ((len(times), len(idx)), (1, len(idx))), ((len(times),), (1,))
    want = {**{f: (*tc, "int16") for f in good}, **{f"{f}_count": (*tc, "uint16") for f in good},
            "day_status": (*one, "uint8")}
    for name, w in want.items():
        a = g[name]
        if (a.shape, a.chunks, str(a.dtype)) != w:
            raise ValueError(f"existing store {path}: {name} shape/chunks/dtype {(a.shape, a.chunks, str(a.dtype))} != {w}")
    return g


def create_store(path, product, idx, times, fields, extra) -> None:
    """Empty store (fill means, zero counts, status 0) built in a temp dir and renamed into place; an existing store
    must match (product, cells, time axis, fields, source SDS dtype/attrs) or this raises."""
    path = pathlib.Path(path)
    spec = PRODUCTS[product]
    if path.exists():
        _check(_validate(path, product, idx, times), fields)
        return
    tmpl = xr.Dataset(coords={"time": pd.DatetimeIndex(times), "lat": ("cell", 90 - 0.25 * (idx // ERA5_SHAPE[1])),
                              "lon": ("cell", 0.25 * (idx % ERA5_SHAPE[1])), "cell_index": ("cell", idx)})
    tmpl.attrs.update({"product": product, "concept_id": spec["concept"], "fields": list(spec["good"]),
                       "source_sds": _sds(fields),
                       "note": spec["note"] + " F = int16 mean of good-pixel codes (product scale/offset, rounded half "
                               "away from zero, _FillValue if F_count == 0); F_count = uint16 good pixels. Good also "
                               "needs value != _FillValue and inside valid_range.",
                       "day_status": "0 unwritten, 1 ok, 2 granule absent after a complete CMR search (data = fill)",
                       "cell_rule": "MODIS 0.05 deg pixel -> ERA5 0.25 deg cell (grid point +- 0.125 deg) holding its "
                                    "centre, ties to the north/east cell; only the ERA5 store's land cells, its order",
                       "cell_index": f"ERA5 row * {ERA5_SHAPE[1]} + col, lat = 90 - 0.25 row, lon = 0.25 col",
                       "git_sha": git_sha(), "created_utc": utcnow(), **extra})
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmpl.to_zarr(tmp, mode="w-", consolidated=False)
    g = zarr.open_group(tmp)
    for f in spec["good"]:
        at = fields[f][1]
        if "_FillValue" not in at:
            raise ValueError(f"{f}: SDS has no _FillValue")
        g.create_array(f, shape=(len(times), len(idx)), chunks=(1, len(idx)), dtype="i2",
                       fill_value=at["_FillValue"], dimension_names=("time", "cell"), attributes=at)
        g.create_array(f"{f}_count", shape=(len(times), len(idx)), chunks=(1, len(idx)), dtype="u2", fill_value=0,
                       dimension_names=("time", "cell"), attributes={"long_name": f"good pixels averaged into {f}"})
    g.create_array("day_status", shape=(len(times),), chunks=(1,), dtype="u1", fill_value=0, dimension_names=("time",))
    try:
        os.rename(tmp, path)
    except OSError:  # a competing job published first: it must match
        shutil.rmtree(tmp, ignore_errors=True)
        create_store(path, product, idx, times, fields, extra)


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
    raw_of = lambda gr: raw_dir / ed.file_name(gr["url"])  # noqa: E731
    idx, info = era5_land(era5_store)
    first = max(PERIOD[0], ed.collection_start(spec["concept"]))
    times = time_axis(product, first)  # expected axis from CMR, never from the store under check
    if store.exists():
        g = _validate(store, product, idx, times)
    else:
        days = [d for d in times.strftime("%Y-%m-%d") if d in by]
        if not days:
            raise ValueError(f"no {product} granule on a store day in {start}..{end} to initialise {store}")
        g0 = by[days[0]]  # a store day: processed (and deleted) by the loop below
        raw = ed.fetch_granule(g0["url"], raw_of(g0), s, validate=_hdf4)
        try:
            flds = read_fields(raw, spec["read"])
        except Exception:
            raw.unlink(missing_ok=True)  # unreadable granule: never kept in the raw cache
            raise
        create_store(store, product, idx, times, flds, {**info, "collection_start": first})  # failure keeps raw
        g = zarr.open_group(store)
    n = len(idx)
    t = pd.DatetimeIndex(xr.open_zarr(store, consolidated=False).time.values)
    status, done, pos = g["day_status"], {"ok": [], "absent": []}, None
    prov_dir.mkdir(exist_ok=True)
    for k in np.flatnonzero((t >= pd.Timestamp(start)) & (t <= pd.Timestamp(end))):
        day = t[k].strftime("%Y-%m-%d")
        gr = by.get(day)
        if status[k] == OK:
            if not keep_raw:  # cleanup interrupted after commit: the committed file name, from provenance
                name = json.loads((prov_dir / f"{day}.json").read_text())["file"]
                if not name or name in (".", "..") or pathlib.PurePath(name).name != name:
                    raise ValueError(f"provenance {day}: file {name!r} is not a bare file name")
                (raw_dir / name).unlink(missing_ok=True)
            continue
        if status[k] == ABSENT:
            status[k] = 0  # being rewritten: not "absent" until committed again
        if gr is None:
            for f in spec["good"]:
                g[f][k] = np.full(n, g[f].fill_value, np.int16)
                g[f"{f}_count"][k] = np.zeros(n, np.uint16)
            write_atomic(prov_dir / f"{day}.json", json.dumps({
                "day": day, "status": "absent", "concept_id": spec["concept"], "cmr_search": [start, end],
                "cmr_granules_in_search": len(gs), "searched_utc": utcnow(), "git_sha": git_sha()}))
            status[k] = ABSENT
            done["absent"].append(day)
            print(f"ABSENT {product} {day}", flush=True)
            continue
        raw = ed.fetch_granule(gr["url"], raw_of(gr), s, validate=_hdf4)
        try:
            flds = read_fields(raw, spec["read"])
            _check(g, flds)
        except Exception:
            raw.unlink(missing_ok=True)  # unreadable / mismatching granule: never kept in the raw cache
            raise
        if pos is None:
            pos = pixel_pos(idx)
        for f, rule in spec["good"].items():
            mean, cnt = aggregate(flds[f][0], good_mask(flds, f, rule), pos, n, g[f].fill_value)
            g[f][k], g[f"{f}_count"][k] = mean, cnt
        write_atomic(prov_dir / f"{day}.json", json.dumps(file_entry(
            raw, ed.clean_url(gr["url"]), day=day, status="ok", granule_id=gr["id"], title=gr["title"], updated=gr["updated"],
            time_start=gr["time_start"], time_end=gr["time_end"])))
        status[k] = OK
        if not keep_raw:
            raw.unlink()
        done["ok"].append(day)
        print(f"OK {product} {day} {gr['title']}", flush=True)
    return done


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
