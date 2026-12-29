"""MODIS Terra MOD15A2H v061 LAI and FPAR (8-day composites, 500 m sinusoidal tiles) aggregated at download to
biweekly means on the 0.25 deg ERA5 land cells. Source: user 2026-12-17 (Terra only, whole period from 2000-02-18);
detail votes V1-V7 all (a), author + GLM + codex.

One zarr store, dims (time, cell), cell = the ERA5 store's land cells in its order, 1 time step per chunk. Per field
F in Lai_500m, Fpar_500m:
  F        int16 mean of the good pixels' integer codes in the product's own scale/offset (SDS attrs copied
           verbatim), rounded half away from zero, over every good pixel of every composite of the period; the SDS
           _FillValue where none (no gap filling);
  F_count  uint16 number of good pixels averaged.
Good pixel (V1, V2): FparLai_QC dead-detector bit 2 == 0, cloud state bits 3-4 == 00, SCF_QC bits 5-7 in {000, 001}
(main algorithm, with or without saturation); value != _FillValue and inside valid_range 0..100, so the 248-254
non-vegetated / water / snow class codes are never values.
Periods (V3): 14 days fixed from 2000-01-01; the time coordinate is the middle day (start + 7), as MCD43C3. A
composite (title AYYYYDDD = its first day; 8 days, the year's last one ends on 31 Dec) belongs to the ONE period that
holds its midpoint (first day + span / 2). Pixel -> cell (V4): pixel centre from the tile's grid corners in its
StructMetadata and the sinusoidal inverse on the sphere R = 6371007.181 m; ERA5 cell = nearest 0.25 deg grid point,
exact ties to the north / east (as modis_cmg A4); pixels off the projection or in non-land cells are dropped.
Sinusoidal pixels are equal-area, so the mean is unweighted.
One step = one period (V5): every tile of its composites is fetched into `<store>.raw/`, read and accumulated; then
data -> provenance (`<store>.provenance/<middle day>.json`: per composite its tiles as a complete CMR search returned
them (V6: no fixed tile count expected), every file) -> day_status 1 -> tiles deleted. No composite in the period:
fill, count 0, day_status 2.
A given period must have one writer at a time.
Run: modis_lai.py run (--year Y | --start D --end D) [--store S] [--keep-raw]   (periods whose middle day is in range)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import re

import netCDF4
import numpy as np
import pandas as pd
import zarr

import earthdata as ed
import modis_cmg as mc
from _common import file_entry, git_sha, utcnow, write_atomic
from earthdata import ABSENT, ERA5_SHAPE, ERA5_STORE, OK, era5_land

PRODUCT, CONCEPT = "MOD15A2H", "C2218777082-LPCLOUD"
STORE = "/burg/glab/projects/LandBench/raw/modis_lai/MOD15A2H.zarr"
PERIOD = ("2000-01-01", "2023-12-31")
FIELDS = ["Lai_500m", "Fpar_500m"]
READ = FIELDS + ["FparLai_QC"]
NPIX = 2400
R_SPHERE = 6371007.181  # m, MODIS sinusoidal sphere (ProjParams[0] is checked against it)
STEP = pd.Timedelta(days=14)


def good(f):
    """V1: dead detector bit 2 == 0, cloud bits 3-4 == 00, SCF_QC bits 5-7 in {000, 001}."""
    q = f["FparLai_QC"]
    return ((q >> 2) & 1 == 0) & ((q >> 3) & 0b11 == 0) & ((q >> 5) <= 1)


def tile_of(title) -> str:
    m = re.search(r"\.(h\d\dv\d\d)\.", title)
    if not m:
        raise ValueError(f"no hHHvVV in title {title!r}")
    return m[1]


def period_index(first_day) -> int:
    """Index (from PERIOD start) of the 14-day period holding the composite's midpoint (V3)."""
    t0 = pd.Timestamp(first_day)
    span = min(pd.Timedelta(days=8), pd.Timestamp(t0.year + 1, 1, 1) - t0)
    return int((t0 + span / 2 - pd.Timestamp(PERIOD[0])) // STEP)


def time_axis(first) -> pd.DatetimeIndex:
    """Middle days (period start + 7) of the periods ending on or after `first`, middle day <= PERIOD end."""
    t = pd.date_range(pd.Timestamp(PERIOD[0]) + pd.Timedelta(days=7), PERIOD[1], freq="14D")
    return t[t + pd.Timedelta(days=6) >= pd.Timestamp(first)]


def era5_cell(lat_deg, lon_deg) -> np.ndarray:
    """Flat ERA5 index of the nearest 0.25 deg grid point; exact ties to the north (smaller row) / east."""
    i = np.ceil((90 - lat_deg) / 0.25 - 0.5).astype(np.int64)
    j = np.floor(lon_deg / 0.25 + 0.5).astype(np.int64) % ERA5_SHAPE[1]
    return i * ERA5_SHAPE[1] + j


def tile_cells(struct: str) -> np.ndarray:
    """(NPIX, NPIX) flat ERA5 index of each pixel centre of a sinusoidal tile, -1 off the projection (|lon| > 180)."""
    def num(key):
        m = re.search(rf"{key}=\(([^)]*)\)", struct)
        if not m:
            raise ValueError(f"StructMetadata.0 has no {key}")
        return [float(x) for x in m[1].split(",")]
    if "Projection=GCTP_SNSOID" not in struct or num("ProjParams")[0] != R_SPHERE:
        raise ValueError("tile is not GCTP_SNSOID on the R = 6371007.181 m sphere")
    if not (re.search(rf"XDim={NPIX}\b", struct) and re.search(rf"YDim={NPIX}\b", struct)):
        raise ValueError(f"tile grid is not {NPIX} x {NPIX}")
    (x0, y0), (x1, y1) = num("UpperLeftPointMtrs"), num("LowerRightMtrs")
    c = np.arange(NPIX) + 0.5
    lat = (y0 - c * (y0 - y1) / NPIX) / R_SPHERE                                     # rows, radians
    lon = np.degrees((x0 + c * (x1 - x0) / NPIX)[None, :] / (R_SPHERE * np.cos(lat)[:, None]))
    cell = era5_cell(np.degrees(lat)[:, None], lon)
    return np.where(np.abs(lon) <= 180, cell, -1)


def read_tile(path):
    """(fields: name -> (native-endian array, verbatim attrs), (NPIX, NPIX) ERA5 cell of each pixel)."""
    with netCDF4.Dataset(path) as d:
        d.set_auto_maskandscale(False)
        missing = [f for f in READ if f not in d.variables]
        if missing:
            raise KeyError(f"{path}: fields absent {missing}")
        out = {}
        for f in READ:
            v = d.variables[f]
            a = np.asarray(v[:])
            if a.shape != (NPIX, NPIX):
                raise ValueError(f"{path}: {f} shape {a.shape} != {(NPIX, NPIX)}")
            out[f] = (a.astype(a.dtype.newbyteorder("=")), {k: ed.jsonable(v.getncattr(k)) for k in v.ncattrs()})
        return out, tile_cells(d.getncattr("StructMetadata.0"))


def _coords(idx):
    return {"lat": 90 - 0.25 * (idx // ERA5_SHAPE[1]), "lon": 0.25 * (idx % ERA5_SHAPE[1]), "cell_index": idx}


def _validate(path, idx, times):
    return ed.validate_store(path, times, _coords(idx), {"product": PRODUCT, "fields": FIELDS},
                             {**{f: "int16" for f in FIELDS}, **{f"{f}_count": "uint16" for f in FIELDS}})


def _require_sds_attrs(fields):
    for f in READ:
        for attr in ("_FillValue", "valid_range"):
            if attr not in fields[f][1]:
                raise ValueError(f"{f}: missing required SDS attribute {attr}")


def create_store(path, idx, times, fields, extra) -> None:
    """Empty store published by rename; an existing (or a competing job's) store must match, else raises."""
    _require_sds_attrs(fields)
    path = pathlib.Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for f in FIELDS:
            arrays[f] = ("i2", fields[f][1]["_FillValue"], fields[f][1])
            arrays[f"{f}_count"] = ("u2", 0, {"long_name": f"good pixels averaged into {f}"})
        attrs = {"product": PRODUCT, "concept_id": CONCEPT, "fields": FIELDS,
                 "source_sds": ed.sds_record({f: fields[f] for f in READ}),
                 "note": "V1: good = FparLai_QC bit2 == 0, bits3-4 == 00, bits5-7 in {000,001}; value != _FillValue "
                         "and in valid_range. V3: 14-day periods from 2000-01-01, time = middle day (start + 7); "
                         "each 8-day composite in the one period holding its midpoint. F = int16 mean of good-pixel "
                         "codes (product scale/offset, rounded half away from zero, _FillValue if F_count == 0); "
                         "F_count = uint16 good pixels.",
                 "cell_rule": "MOD15A2H 500 m sinusoidal pixel centre (R = 6371007.181 m) -> nearest ERA5 0.25 deg "
                              "grid point, ties to the north/east; only the ERA5 store's land cells, its order",
                 "cell_index": f"ERA5 row * {ERA5_SHAPE[1]} + col, lat = 90 - 0.25 row, lon = 0.25 col", **extra}
        if ed.publish_store(path, times, _coords(idx), attrs, arrays):
            return
    ed.check_sds(_validate(path, idx, times), fields)


def _remove_composite_raws(raw_dir, days):
    for day in days:
        yyyy_ddd = dt.date.fromisoformat(day).strftime("%Y%j")
        for raw in raw_dir.glob(f"{PRODUCT}.A{yyyy_ddd}.*.hdf"):
            raw.unlink(missing_ok=True)


def run(store, start, end, keep_raw=False, era5_store=ERA5_STORE, session=None) -> dict:
    """Fill the periods whose middle day is in [start, end]; status 1 periods are skipped (their leftover tiles,
    identified by file or composite day in provenance, deleted unless keep_raw). Returns {"ok", "absent"} middle-day lists."""
    store = pathlib.Path(store)
    raw_dir, prov_dir = store.with_name(store.name + ".raw"), store.with_name(store.name + ".provenance")
    if pd.Timestamp(end) > pd.Timestamp(PERIOD[1]):
        raise ValueError(f"end {end} after {PERIOD[1]}")
    first = max(PERIOD[0], ed.collection_start(CONCEPT))
    times = time_axis(first)
    ks = np.flatnonzero((times >= pd.Timestamp(start)) & (times <= pd.Timestamp(end)))
    if not len(ks):
        raise ValueError(f"no period with its middle day in {start}..{end}")
    k_of = {int((t - pd.Timestamp(PERIOD[0])) // STEP): k for k, t in enumerate(times)}
    s0 = (times[ks[0]] - pd.Timedelta(days=7 + 8)).strftime("%Y-%m-%d")  # any composite whose midpoint can fall in
    e0 = (times[ks[-1]] + pd.Timedelta(days=6)).strftime("%Y-%m-%d")
    gs = ed.cmr_granules(CONCEPT, s0, e0, day_of=mc.title_day)
    comps, seen = {}, set()
    for gr in gs:
        key = (gr["day"], tile_of(gr["title"]))
        if key in seen:
            raise ValueError(f"two granules for composite {key[0]} tile {key[1]}")
        seen.add(key)
        comps.setdefault(gr["day"], []).append(gr)
    per = {}
    for day in sorted(comps):
        p = period_index(day)
        if p not in k_of:
            raise ValueError(f"composite {day} falls in period {p}, not on the store time axis")
        per.setdefault(k_of[p], []).append(day)
    s = session or ed.session()
    idx, info = era5_land(era5_store)
    n, lut = len(idx), np.full(ERA5_SHAPE[0] * ERA5_SHAPE[1], -1, np.int32)
    lut[idx] = np.arange(n, dtype=np.int32)

    def fetch_read(gr):
        raw = ed.fetch_granule(gr["url"], raw_dir / ed.file_name(gr["url"]), s, validate=ed.check_hdf4)
        try:
            return raw, read_tile(raw)
        except Exception:
            raw.unlink(missing_ok=True)  # unreadable tile is never kept
            raise

    if store.exists():
        g = _validate(store, idx, times)
    else:
        ready = [k for k in ks if k in per]
        if not ready:
            raise ValueError(f"no composite in {start}..{end} to initialise the store")
        _, (flds, _) = fetch_read(comps[per[ready[0]][0]][0])
        create_store(store, idx, times, flds, {**info, "collection_start": first})
        g = zarr.open_group(store)
    status, done = g["day_status"], {"ok": [], "absent": []}
    prov_dir.mkdir(parents=True, exist_ok=True)
    for k in ks:
        day = times[k].strftime("%Y-%m-%d")
        if status[k] == OK:
            if not keep_raw:
                provenance = json.loads((prov_dir / f"{day}.json").read_text())
                for fe in provenance["files"]:
                    name = fe["file"]
                    if not name or name in (".", "..") or pathlib.PurePath(name).name != name:
                        raise ValueError(f"provenance {day}: file {name!r} is not a bare file name")
                    (raw_dir / name).unlink(missing_ok=True)
                _remove_composite_raws(raw_dir, (c["day"] for c in provenance["composites"]))
            continue
        if status[k] == ABSENT:
            status[k] = 0
        if k not in per:
            for f in FIELDS:
                g[f][k] = np.full(n, g[f].fill_value, np.int16)
                g[f"{f}_count"][k] = np.zeros(n, np.uint16)
            write_atomic(prov_dir / f"{day}.json", json.dumps({
                "day": day, "status": "absent", "concept_id": CONCEPT, "cmr_search": [s0, e0],
                "cmr_granules_in_search": len(gs), "searched_utc": utcnow(), "git_sha": git_sha()}))
            status[k] = ABSENT
            done["absent"].append(day)
            print(f"ABSENT {PRODUCT} {day}", flush=True)
            continue
        sums = {f: np.zeros(n, np.int64) for f in FIELDS}
        cnts = {f: np.zeros(n, np.int64) for f in FIELDS}
        files, raws = [], []
        for cday in per[k]:
            for gr in comps[cday]:
                raw, (flds, cell) = fetch_read(gr)
                _require_sds_attrs(flds)
                ed.check_sds(g, flds)
                cell = cell.ravel()
                pos = np.where(cell >= 0, lut[np.maximum(cell, 0)], -1)
                for f in FIELDS:
                    m = mc.good_mask(flds, f, good).ravel() & (pos >= 0)
                    sums[f] += np.bincount(pos[m], weights=flds[f][0].ravel()[m], minlength=n).astype(np.int64)
                    cnts[f] += np.bincount(pos[m], minlength=n)
                files.append(file_entry(raw, ed.clean_url(gr["url"]), composite=cday, tile=tile_of(gr["title"]),
                                        granule_id=gr["id"], title=gr["title"], updated=gr["updated"]))
                raws.append(raw)
        for f in FIELDS:
            g[f][k], g[f"{f}_count"][k] = mc.mean_count(sums[f], cnts[f], g[f].fill_value)
        write_atomic(prov_dir / f"{day}.json", json.dumps({
            "day": day, "status": "ok", "concept_id": CONCEPT, "cmr_search": [s0, e0],
            "composites": [{"day": c, "n_tiles": len(comps[c]), "tiles": sorted(tile_of(x["title"]) for x in comps[c])}
                           for c in per[k]],
            "files": files, "git_sha": git_sha()}))
        status[k] = OK
        if not keep_raw:
            for raw in raws:
                raw.unlink(missing_ok=True)
            _remove_composite_raws(raw_dir, per[k])
        done["ok"].append(day)
        print(f"OK {PRODUCT} {day} composites {per[k]} tiles {len(files)}", flush=True)
    return done


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run"])
    p.add_argument("--store", default=STORE)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--year", type=int)
    p.add_argument("--keep-raw", action="store_true")
    a = p.parse_args(argv)
    if bool(a.year) == bool(a.start and a.end) or bool(a.start) != bool(a.end):
        p.error("run needs --year Y or both --start and --end (no full-period default)")
    s, e = (f"{a.year}-01-01", f"{a.year}-12-31") if a.year else (a.start, a.end)
    d = run(a.store, s, e, keep_raw=a.keep_raw)
    print(json.dumps({"product": PRODUCT, "ok": len(d["ok"]), "absent": d["absent"]}), flush=True)


if __name__ == "__main__":
    main()
