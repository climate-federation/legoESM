"""MODIS CMG (0.05 deg) land-only daily stores from NASA Earthdata: MCD43C3 albedo, MOD/MYD11C1 LST, MOD/MYD10C1 snow.

One zarr store per product: dims (time, cell), one column per kept 0.05 deg cell, 1-day chunks, zarr default codec
(zstd). Values are the HDF integer codes as served (read with netCDF4 auto mask/scale OFF; no rescale, no QC masking);
every SDS attribute (scale_factor, add_offset, _FillValue, valid_range, Key, ...) is copied verbatim to the array
attrs and the array fill_value is the SDS _FillValue. `day_status` (time,) uint8: 0 unwritten, 1 ok, 2 granule absent
after a complete CMR search (data left at fill, never zero-filled). Per-day provenance JSON (granule id, title, URL,
sha256, bytes, retrieval time, git sha; or the absent-day search record) in the sibling dir `<store>.provenance/`.
Write order per day: data -> provenance -> status, then the raw granule (in `<store>.raw/`) is deleted.

Land cells (vote B3, 2026-12-14): a MODIS cell is kept if it overlaps with positive area ANY ERA5 0.25 deg cell with
land_sea_mask > 0 (the ERA5 store's cell set); ERA5 cell = grid point +- 0.125 deg (polar cells clipped at +-90),
MODIS row 0 = 90..89.95 N, col 0 = 180..179.95 W, longitudes wrapped.
Run: modis_cmg.py run --product P [--store S] (--start D --end D | --year Y) [--keep-raw]
     modis_cmg.py parity --product P --store S --hdf F   (store vs HDF at 3 cells: fill, valid, coastal)
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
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
CHECKED_ATTRS = ("_FillValue", "scale_factor", "add_offset")  # must be identical across granules
_LST = ["LST_Day_CMG", "LST_Night_CMG", "QC_Day", "QC_Night", "Day_view_time", "Night_view_time", "Day_view_angl",
        "Night_view_angl", "Percent_land_in_grid"]
_SNOW = ["Day_CMG_Snow_Cover", "Day_CMG_Clear_Index", "Day_CMG_Cloud_Obscured", "Snow_Spatial_QA"]
# Field lists: plan V2 as amended by votes B1/B2 (2026-12-14), names checked on 2003-07 granules.
PRODUCTS = {
    "MCD43C3": {"concept": "C2532068039-LPCLOUD",
                "fields": ["Albedo_BSA_shortwave", "Albedo_BSA_vis", "Albedo_BSA_nir", "Albedo_WSA_shortwave",
                           "Albedo_WSA_vis", "Albedo_WSA_nir", "Albedo_Quality", "BRDF_Albedo_Uncertainty",
                           "Percent_Snow", "Percent_Inputs", "Local_Solar_Noon"],
                "note": "Each value is retrieved from a 16-day window centred on the nominal day (title AYYYYDDD); "
                        "CMR time_start/time_end give the window."},
    "MOD11C1": {"concept": "C2565788888-LPCLOUD", "fields": _LST, "note": "QC_Day/QC_Night _FillValue 0 is also a valid QC code."},
    "MYD11C1": {"concept": "C2565794038-LPCLOUD", "fields": _LST, "note": "QC_Day/QC_Night _FillValue 0 is also a valid QC code."},
    "MOD10C1": {"concept": "C3044686669-NSIDC_CPRD", "fields": _SNOW, "note": "Special codes (see each array's Key) kept."},
    "MYD10C1": {"concept": "C3091262825-NSIDC_CPRD", "fields": _SNOW, "note": "Special codes (see each array's Key) kept."},
}


def title_day(entry) -> str:
    """Nominal day from the MODIS title 'X.AYYYYDDD.061...' -> 'YYYY-MM-DD'."""
    m = re.search(r"\.A(\d{7})\.", entry["title"])
    if not m:
        raise ValueError(f"no AYYYYDDD in title {entry['title']!r}")
    return dt.datetime.strptime(m[1], "%Y%j").strftime("%Y-%m-%d")


def _overlap(k, a):
    """For fine cells k (index units of the coarse grid scaled by 10: fine cell k covers [a*k, a*k + a] tenths) the
    lowest and highest coarse cell n whose [10n - 5, 10n + 5] overlaps with positive length."""
    lo = (a * k - 5) // 10 + 1            # smallest n with 10n + 5 > a k
    hi = -((-(a * k + a + 5)) // 10) - 1  # largest n with 10n - 5 < a k + a
    return lo, hi


def modis_land_index(era5_land: np.ndarray) -> np.ndarray:
    """Flat (row * NX + col) MODIS CMG cells overlapping with positive area any True cell of era5_land (721, 1440;
    row i at lat 90 - 0.25 i, col j at lon 0.25 j, each +- 0.125 deg). One MODIS cell = 0.2 ERA5 cells, i.e. 2
    tenths: MODIS row r covers ERA5 rows [0.2 r, 0.2 r + 0.2]; col c covers ERA5 lon index [0.2 c - 720, ... + 0.2]."""
    E = np.asarray(era5_land, bool)
    if E.shape != ERA5_SHAPE:
        raise ValueError(f"ERA5 land shape {E.shape} != {ERA5_SHAPE}")
    lo, hi = _overlap(np.arange(NY), 2)
    lo, hi = np.clip(lo, 0, ERA5_SHAPE[0] - 1), np.clip(hi, 0, ERA5_SHAPE[0] - 1)  # polar ERA5 rows are half cells
    R = E[lo] | E[hi]
    lo, hi = _overlap(np.arange(NX) - 3600, 2)  # lon -180 = ERA5 index -720 = 3600 MODIS cols west of 0
    M = R[:, lo % ERA5_SHAPE[1]] | R[:, hi % ERA5_SHAPE[1]]
    return np.flatnonzero(M.ravel())


def era5_land(era5_store=ERA5_STORE):
    """(721, 1440) bool land grid from the ERA5 store's cell set, after checking its grid registration."""
    g = zarr.open_group(era5_store, mode="r")
    if list(g.attrs["grid_shape"]) != list(ERA5_SHAPE):
        raise ValueError(f"ERA5 grid_shape {g.attrs['grid_shape']} != {ERA5_SHAPE}")
    idx = g["cell_index"][:]
    i, j = idx // ERA5_SHAPE[1], idx % ERA5_SHAPE[1]
    if not (np.allclose(g["lat"][:], 90 - 0.25 * i) and np.allclose(g["lon"][:], 0.25 * j)):
        raise ValueError("ERA5 store lat/lon are not lat = 90 - 0.25 i, lon = 0.25 j")
    E = np.zeros(ERA5_SHAPE, bool)
    E.ravel()[idx] = True
    info = {"era5_store": str(era5_store), "era5_lsm_rule": g.attrs.get("lsm_rule", ""),
            "era5_cell_index_sha256": hashlib.sha256(np.ascontiguousarray(idx).tobytes()).hexdigest()}
    return E, info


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


def _check(g, fields) -> None:
    """Granule dtype and CHECKED_ATTRS must equal the store's (one scale/fill per field)."""
    for f, (a, at) in fields.items():
        if np.dtype(g[f].dtype) != a.dtype:
            raise ValueError(f"{f}: granule dtype {a.dtype} != store {g[f].dtype}")
        for k in CHECKED_ATTRS:
            if json.dumps(at.get(k)) != json.dumps(g[f].attrs.get(k)):
                raise ValueError(f"{f}: granule {k}={at.get(k)!r} != store {g[f].attrs.get(k)!r}")


def create_store(path, product, idx, times, fields, extra) -> None:
    """Empty store (fill data, status 0) built in a temp dir and renamed into place; an existing store must match
    (cells, time axis, fields, dtypes, CHECKED_ATTRS) or this raises."""
    path = pathlib.Path(path)
    if path.exists():
        g = zarr.open_group(path)
        t = pd.DatetimeIndex(xr.open_zarr(path, consolidated=False).time.values)
        if not (np.array_equal(g["cell_index"][:], idx) and t.equals(pd.DatetimeIndex(times))
                and g.attrs["fields"] == list(fields)):
            raise ValueError(f"existing store {path} does not match the requested layout")
        _check(g, fields)
        return
    r, c = idx // NX, idx % NX
    tmpl = xr.Dataset(coords={"time": pd.DatetimeIndex(times), "lat": ("cell", 89.975 - 0.05 * r),
                              "lon": ("cell", -179.975 + 0.05 * c), "cell_index": ("cell", idx)})
    tmpl.attrs.update({"product": product, "concept_id": PRODUCTS[product]["concept"], "fields": list(fields),
                       "note": PRODUCTS[product]["note"] + " Values are HDF codes as served; attrs copied from the SDS.",
                       "day_status": "0 unwritten, 1 ok, 2 granule absent after a complete CMR search (data = fill)",
                       "land_rule": "MODIS 0.05 deg cell overlapping with positive area any ERA5 0.25 deg cell "
                                    "(grid point +- 0.125 deg) of the ERA5 store's land cell set",
                       "cell_index": f"row * {NX} + col, row 0 = 90..89.95 N, col 0 = 180..179.95 W",
                       "git_sha": git_sha(), "created_utc": utcnow(), **extra})
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmpl.to_zarr(tmp, mode="w-", consolidated=False)
    g = zarr.open_group(tmp)
    for f, (a, at) in fields.items():
        if "_FillValue" not in at:
            raise ValueError(f"{f}: SDS has no _FillValue")
        g.create_array(f, shape=(len(times), len(idx)), chunks=(1, len(idx)), dtype=a.dtype,
                       fill_value=at["_FillValue"], dimension_names=("time", "cell"), attributes=at)
    g.create_array("day_status", shape=(len(times),), chunks=(1,), dtype="u1", fill_value=0, dimension_names=("time",))
    try:
        os.rename(tmp, path)
    except OSError:  # a competing job published first: it must match
        shutil.rmtree(tmp, ignore_errors=True)
        create_store(path, product, idx, times, fields, extra)


def run(product, store, start, end, keep_raw=False, era5_store=ERA5_STORE, session=None) -> dict:
    """Fill days [start, end] (YYYY-MM-DD) of `store`; days with status 1 are skipped. Returns {"ok", "absent"} day lists."""
    spec = PRODUCTS[product]
    store = pathlib.Path(store)
    raw_dir, prov_dir = store.with_name(store.name + ".raw"), store.with_name(store.name + ".provenance")
    s = session or ed.session()
    gs = ed.cmr_granules(spec["concept"], start, end, session=s, day_of=title_day)
    by = ed.by_day(gs)  # two granules for one day raise here, before any write
    if not store.exists():
        if not by:
            raise ValueError(f"no {product} granule in {start}..{end} to initialise {store}")
        E, info = era5_land(era5_store)
        g0 = by[min(by)]
        raw = ed.fetch_granule(g0["url"], raw_dir / g0["url"].rsplit("/", 1)[-1], s, validate=_hdf4)
        first = max(PERIOD[0], ed.collection_start(spec["concept"], session=s))
        create_store(store, product, modis_land_index(E), pd.date_range(first, PERIOD[1], freq="D"),
                     read_fields(raw, spec["fields"]), {**info, "collection_start": first})
    g = zarr.open_group(store)
    idx = g["cell_index"][:]
    t = pd.DatetimeIndex(xr.open_zarr(store, consolidated=False).time.values)
    pos = t.get_indexer(pd.date_range(max(pd.Timestamp(start), t[0]), end, freq="D"))  # clip to the product start
    if (pos < 0).any():
        raise ValueError(f"{start}..{end} outside the store time axis {t[0].date()}..{t[-1].date()}")
    status, done = g["day_status"], {"ok": [], "absent": []}
    prov_dir.mkdir(exist_ok=True)
    for k in pos:
        if status[k] == OK:
            continue
        day = t[k].strftime("%Y-%m-%d")
        gr = by.get(day)
        if gr is None:
            for f in spec["fields"]:
                g[f][k] = np.full(len(idx), g[f].fill_value, g[f].dtype)
            write_atomic(prov_dir / f"{day}.json", json.dumps({
                "day": day, "status": "absent", "concept_id": spec["concept"], "cmr_search": [start, end],
                "cmr_granules_in_search": len(gs), "searched_utc": utcnow(), "git_sha": git_sha()}))
            status[k] = ABSENT
            done["absent"].append(day)
            print(f"ABSENT {product} {day}", flush=True)
            continue
        raw = ed.fetch_granule(gr["url"], raw_dir / gr["url"].rsplit("/", 1)[-1], s, validate=_hdf4)
        flds = read_fields(raw, spec["fields"])
        _check(g, flds)
        for f, (a, _) in flds.items():
            g[f][k] = a.ravel()[idx]
        write_atomic(prov_dir / f"{day}.json", json.dumps(file_entry(
            raw, gr["url"], day=day, status="ok", granule_id=gr["id"], title=gr["title"], updated=gr["updated"],
            time_start=gr["time_start"], time_end=gr["time_end"])))
        status[k] = OK
        if not keep_raw:
            raw.unlink()
        done["ok"].append(day)
        print(f"OK {product} {day} {gr['title']}", flush=True)
    return done


def parity(product, store, hdf) -> list[dict]:
    """Compare every field of the store with the HDF at 3 distinct cells of the granule's day: first cell where the
    first field is fill, first where it is inside its valid_range (if any), first coastal (an east/west neighbour not
    kept) cell inside valid_range. Raises on mismatch."""
    fields = read_fields(hdf, PRODUCTS[product]["fields"])
    g = zarr.open_group(store, mode="r")
    t = pd.DatetimeIndex(xr.open_zarr(store, consolidated=False).time.values)
    k = t.get_loc(pd.Timestamp(title_day({"title": pathlib.Path(hdf).name})))
    if g["day_status"][k] != OK:
        raise ValueError(f"store day {t[k].date()} status {g['day_status'][k]} is not OK")
    idx = g["cell_index"][:]
    f0, (a0, at0) = next(iter(fields.items()))
    v0 = a0.ravel()[idx]
    fill = v0 == at0["_FillValue"]
    lo, hi = at0.get("valid_range", [v0.min(), v0.max()])
    good = ~fill & (v0 >= lo) & (v0 <= hi)
    kept = np.zeros(NY * NX, bool)
    kept[idx] = True
    col = idx % NX
    coast = ~kept[np.where(col == 0, idx + NX - 1, idx - 1)] | ~kept[np.where(col == NX - 1, idx - NX + 1, idx + 1)]
    picks = {"fill": np.flatnonzero(fill), "valid": np.flatnonzero(good & ~coast), "coastal": np.flatnonzero(good & coast)}
    rows = []
    for name, cand in picks.items():
        if not len(cand):
            raise ValueError(f"no {name} cell for parity")
        p = int(cand[0])
        r, c = divmod(int(idx[p]), NX)
        for f, (a, _) in fields.items():
            sv, hv = g[f][k, p], a[r, c]
            rows.append({"cell": name, "row": r, "col": c, "field": f, "store": int(sv), "hdf": int(hv)})
            if sv != hv:
                raise ValueError(f"parity {name} ({r},{c}) {f}: store {sv} != hdf {hv}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "parity"])
    p.add_argument("--product", required=True, choices=list(PRODUCTS))
    p.add_argument("--store")
    p.add_argument("--start", default=PERIOD[0])
    p.add_argument("--end", default=PERIOD[1])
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
    s, e = (f"{a.year}-01-01", f"{a.year}-12-31") if a.year else (a.start, a.end)
    d = run(a.product, store, s, e, keep_raw=a.keep_raw)
    print(json.dumps({"product": a.product, "ok": len(d["ok"]), "absent": d["absent"]}), flush=True)


if __name__ == "__main__":
    main()
