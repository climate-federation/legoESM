"""CERES SYN1deg-Day (CER_SYN1deg-Day_Terra-Aqua-NOAA20, Edition4B) daily SURFACE fluxes at native 1 deg over land.

One zarr store, dims (time, cell), 1 day per chunk, zarr default codec (zstd). Fields adj_{all,clr}_{sw,lw}_{up,dn}
(adjusted all-sky / clear-sky shortwave and longwave, up and down; plan vote C1: clr only) at the level whose label
in the `level` variable's comment is "Surface" (looked up, never a fixed position). Values are float32 as served
(auto mask/scale OFF; fill and valid_range attrs copied verbatim, nothing masked). One granule = one day
(00:00..23:59:59.999, no time dimension; checked on 2003-07-01). Cells (plan A7 = V1 CERES rule): a 1 deg cell is
kept if it overlaps with positive area any ERA5 0.25 deg land cell (grid point +- 0.125 deg, polar rows clipped);
cell_index = row * 360 + col, row 0 = 90..89 N, col 0 = 180..179 W, ascending. day_status / provenance / raw cache
/ write order: earthdata.fill_steps (shared with modis_cmg).
Run: ceres_syn1deg.py run [--store S] (--start D --end D | --year Y) [--keep-raw]
     ceres_syn1deg.py parity --store S --hdf F   (store vs the HDF at 3 cells, by coordinates)
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re

import netCDF4
import numpy as np
import pandas as pd
import zarr

import earthdata as ed
from earthdata import ERA5_SHAPE, ERA5_STORE, OK, era5_land

CONCEPT = "C3880454279-LARC_CLOUD"  # CER_SYN1deg-Day_Terra-Aqua-NOAA20 Edition4B (CMR, 2026-12-16)
STORE = "/burg/glab/projects/LandBench/raw/ceres_syn1deg_day.zarr"
PERIOD = ("2000-01-01", "2023-12-31")
NLAT, NLON = 180, 360
FIELDS = [f"adj_{sky}_{band}_{d}" for sky in ("all", "clr") for band in ("sw", "lw") for d in ("up", "dn")]


def land_cells(era5_idx) -> np.ndarray:
    """A7: flat row * 360 + col of the 1 deg cells overlapping with positive area any ERA5 cell in era5_idx. Units of
    0.125 deg: 1 deg row r spans [8r, 8r + 8] south of 90 N and ERA5 row i spans [2i - 1, 2i + 1] (clipped at the
    poles, which keeps the overlap) -> overlap iff 4r <= i <= 4r + 4; 1 deg col c spans [8c - 1440, 8c - 1432] east
    of 0 E and ERA5 col j spans [2j - 1, 2j + 1] -> j in 4c - 720 .. 4c - 716 (mod 1440)."""
    E = np.zeros(ERA5_SHAPE, bool)
    E.ravel()[era5_idx] = True
    R = np.logical_or.reduce([E[4 * np.arange(NLAT) + d] for d in range(5)])  # 4 * 179 + 4 = 720: in range
    c = np.arange(NLON)
    M = np.logical_or.reduce([R[:, (4 * c - 720 + d) % ERA5_SHAPE[1]] for d in range(5)])
    return np.flatnonzero(M.ravel())


def surface_index(d) -> int:
    """Position of the level labelled "Surface" in the `level` variable's comment ('1 = TOA (30 km), ...,
    6 = Surface'); raises if absent or not exactly one."""
    m = re.findall(r"(\d+)\s*=\s*Surface\b", d["level"].getncattr("comment"))
    pos = np.flatnonzero(np.asarray(d["level"][:]) == int(m[0])) if len(m) == 1 else []
    if len(pos) != 1:
        raise ValueError(f"no unique Surface level in level comment {d['level'].getncattr('comment')!r}")
    return int(pos[0])


def coverage(d) -> dict:
    """RANGEBEGINNING/ENDING DATE/TIME from the granule's coremetadata (ECS ODL)."""
    md, out = d.getncattr("coremetadata"), {}
    for k in ("RANGEBEGINNINGDATE", "RANGEBEGINNINGTIME", "RANGEENDINGDATE", "RANGEENDINGTIME"):
        m = re.findall(rf"OBJECT\s*=\s*{k}\s+NUM_VAL\s*=\s*1\s+VALUE\s*=\s*\"([^\"]*)\"", md)
        if len(m) != 1:
            raise ValueError(f"coremetadata: {len(m)} {k} values")
        out[k] = m[0]
    return out


def read_fields(path, day=None) -> dict:
    """name -> ((180, 360) native-endian float32 at the Surface level, verbatim attrs); raises if a field, its dims,
    its dtype (float32 required) or the 1 deg grid (lat 89.5..-89.5, lon -179.5..179.5) differ, or (day given) the
    granule's own coverage is not that UTC day (begin exactly day 00:00:00[.000...], end day 23:59:59[.ddd...])."""
    with netCDF4.Dataset(path) as d:
        d.set_auto_maskandscale(False)
        if day is not None:
            c = coverage(d)
            if not (c["RANGEBEGINNINGDATE"] == c["RANGEENDINGDATE"] == day
                    and re.fullmatch(r"00:00:00(?:\.0+)?", c["RANGEBEGINNINGTIME"])
                    and re.fullmatch(r"23:59:59(?:\.[0-9]+)?", c["RANGEENDINGTIME"])):
                raise ValueError(f"{path}: granule covers {c}, not the UTC day {day}")
        if not (np.array_equal(d["latitude"][:], 89.5 - np.arange(NLAT))
                and np.array_equal(d["longitude"][:], -179.5 + np.arange(NLON))):
            raise ValueError(f"{path}: grid is not lat 89.5..-89.5, lon -179.5..179.5 at 1 deg")
        missing = [f for f in FIELDS if f not in d.variables]
        if missing:
            raise KeyError(f"{path}: fields absent {missing}")
        li, out = surface_index(d), {}
        for f in FIELDS:
            v = d[f]
            if v.dimensions != ("level", "latitude", "longitude"):
                raise ValueError(f"{path}: {f} dims {v.dimensions}")
            a = np.asarray(v[li])
            if a.dtype.newbyteorder("=") != np.float32:
                raise ValueError(f"{path}: {f} dtype {a.dtype} is not float32")
            out[f] = (a.astype(a.dtype.newbyteorder("=")), {k: ed.jsonable(v.getncattr(k)) for k in v.ncattrs()})
    return out


def _times(first):
    return pd.date_range(first, PERIOD[1], freq="D")


def run(store, start, end, keep_raw=False, era5_store=ERA5_STORE, session=None) -> dict:
    """Fill days [start, end] (YYYY-MM-DD) of `store`; status 1 days are skipped. Returns {"ok", "absent"}."""
    store = pathlib.Path(store)
    raw_dir, prov_dir = store.with_name(store.name + ".raw"), store.with_name(store.name + ".provenance")
    if pd.Timestamp(end) > pd.Timestamp(PERIOD[1]):
        raise ValueError(f"end {end} after {PERIOD[1]}")
    s = session or ed.session()  # download only; CMR is searched anonymously
    gs = ed.cmr_granules(CONCEPT, start, end)  # day = time_start date (one granule = one UTC day)
    by = ed.by_day(gs)
    era5_idx, info = era5_land(era5_store)
    cells = land_cells(era5_idx)
    coords = {"lat": 89.5 - cells // NLON, "lon": -179.5 + cells % NLON, "cell_index": cells}
    first = max(PERIOD[0], ed.collection_start(CONCEPT))
    times = _times(first)
    key = {"product": "CER_SYN1deg-Day_Terra-Aqua-NOAA20_Edition4B", "fields": FIELDS}
    dtypes = {f: "float32" for f in FIELDS}
    if not store.exists():
        flds = ed.read_first(by, times, start, end, label="CERES", raw_dir=raw_dir, session=s,
                             validate=ed.check_hdf4, read=read_fields)
        arrays = {f: ("f4", at["_FillValue"], at) for f, (a, at) in flds.items()}
        attrs = {**key, "concept_id": CONCEPT, "source_sds": ed.sds_record(flds), "collection_start": first, **info,
                 "level": "each field is the level labelled 'Surface' in the granule's level comment",
                 "note": "float32 as served (auto mask/scale off, nothing masked); one granule = one UTC day.",
                 "cell_rule": "1 deg cell kept if it overlaps with positive area any ERA5 0.25 deg cell (grid point "
                              "+- 0.125 deg, polar rows clipped) of the ERA5 store's land cell set (plan A7)",
                 "cell_index": "row * 360 + col, row 0 = 90..89 N (lat 89.5), col 0 = 180..179 W (lon -179.5); "
                               "cells in ascending cell_index"}
        ed.publish_store(store, times, coords, attrs, arrays)  # False: a competing job's store, validated below
    g = ed.validate_store(store, times, coords, key, dtypes)  # every granule is checked against source_sds in read

    def read(raw, day):
        flds = read_fields(raw, day)
        ed.check_sds(g, flds)
        return flds

    def write(k, flds):
        for f, (a, _) in flds.items():
            g[f][k] = a.ravel()[cells]

    def absent(k):
        for f in FIELDS:
            g[f][k] = np.full(len(cells), g[f].fill_value, np.float32)

    return ed.fill_steps(g, by, start, end, label="CERES", concept=CONCEPT, n_searched=len(gs), raw_dir=raw_dir,
                         prov_dir=prov_dir, session=s, validate=ed.check_hdf4, read=read, write=write, absent=absent,
                         keep_raw=keep_raw)


def parity(store, hdf, day) -> list[dict]:
    """Store vs the HDF at 3 cells (first, middle, last kept cell), located in the HDF by their lat/lon values;
    every field compared bitwise. Raises on mismatch."""
    g = zarr.open_group(store, mode="r")
    k = ed.store_times(g).get_loc(pd.Timestamp(day))
    if g["day_status"][k] != OK:
        raise ValueError(f"store day {day} status {g['day_status'][k]} is not OK")
    lat, lon = g["lat"][:], g["lon"][:]
    rows = []
    with netCDF4.Dataset(hdf) as d:
        d.set_auto_maskandscale(False)
        li = surface_index(d)
        hl, hn = np.asarray(d["latitude"][:]), np.asarray(d["longitude"][:])
        for p in (0, len(lat) // 2, len(lat) - 1):
            r, c = int(np.flatnonzero(hl == lat[p])[0]), int(np.flatnonzero(hn == lon[p])[0])
            for f in FIELDS:
                sv, hv = g[f][k, p], np.asarray(d[f][li, r, c])
                rows.append({"cell": int(g["cell_index"][p]), "lat": float(lat[p]), "lon": float(lon[p]), "field": f,
                             "store": float(sv), "hdf": float(hv)})
                if sv.tobytes() != hv.astype(sv.dtype).tobytes():
                    raise ValueError(f"parity ({lat[p]}, {lon[p]}) {f}: store {sv} != hdf {hv}")
    return rows


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "parity"])
    p.add_argument("--store", default=STORE)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--year", type=int)
    p.add_argument("--keep-raw", action="store_true")
    p.add_argument("--hdf")
    p.add_argument("--day")
    a = p.parse_args(argv)
    if a.cmd == "parity":
        for r in parity(a.store, a.hdf, a.day):
            print(json.dumps(r))
        print("PARITY OK", flush=True)
        return
    if bool(a.year) == bool(a.start and a.end) or bool(a.start) != bool(a.end):
        p.error("run needs --year Y or both --start and --end (no full-period default)")
    s, e = (f"{a.year}-01-01", f"{a.year}-12-31") if a.year else (a.start, a.end)
    d = run(a.store, s, e, keep_raw=a.keep_raw)
    print(json.dumps({"product": "CERES", "ok": len(d["ok"]), "absent": d["absent"]}), flush=True)


if __name__ == "__main__":
    main()
