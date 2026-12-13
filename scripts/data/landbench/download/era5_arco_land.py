"""ERA5 hourly land-only store from the public ARCO-ERA5 Zarr (no account).

Store dims (time, cell), int16 CF-packed (see PACK): one column per ERA5 0.25 deg cell with land_sea_mask > 0 (ice sheets and
fractional coastal cells included), values are ARCO fields (ARCO units:
K, Pa, m/s, J m-2 per hour, m per hour; no unit conversion).
`hour_status` (time,) uint8: 0 not written, 1 ok, 2 missing in ARCO (data left NaN, never zero-filled).
Run: era5_arco_land.py {init,fill,audit} --store PATH --start ISO --end ISO [--year Y] [--threads N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import xarray as xr
import zarr

from legoesm import constants  # run with PYTHONPATH=packages/*/:src (see the sbatch)

ARCO_URL = "https://storage.googleapis.com/gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
VARS = ["2m_temperature", "2m_dewpoint_temperature", "surface_pressure", "10m_u_component_of_wind",
        "10m_v_component_of_wind", "surface_solar_radiation_downwards",
        "surface_thermal_radiation_downwards", "total_precipitation"]
# CF packing int16: value = code * scale_factor + add_offset; _FillValue -32768 only for missing hours.
# Table VOTED (author + codex + GLM, 2026-12-13). ssrd/strd are J m-2 and tp is m per hour.
FILL = -32768
CODE_MAX = 32767
PACK = {
    "2m_temperature": (0.01, constants.T_freeze), "2m_dewpoint_temperature": (0.01, constants.T_freeze),
    "surface_pressure": (2.0, 77500.0), "10m_u_component_of_wind": (0.005, 0.0),
    "10m_v_component_of_wind": (0.005, 0.0), "surface_solar_radiation_downwards": (360.0, 1.17e7),
    "surface_thermal_radiation_downwards": (360.0, 1.17e7), "total_precipitation": (5e-6, 0.1638)}
assert constants.T_freeze == 273.15
LSM_TIME = "2000-01-01T00"
START, END = "2000-01-01T00", "2023-12-31T23"
RETRIES = 4
OK, MISSING = 1, 2
TIME_CHUNK = 24  # divides every year length (8760, 8784) so per-year jobs write disjoint chunks


class MissingHour(Exception):
    pass


def land_index(lsm: np.ndarray) -> np.ndarray:
    """Flat (C-order lat, lon) indices of cells with land_sea_mask > 0."""
    return np.flatnonzero(np.nan_to_num(np.asarray(lsm), nan=0.0).ravel() > 0)


def _read(ds, v, t) -> np.ndarray:
    return np.asarray(ds[v].sel(time=t).values).ravel()


def extract_hour(ds, t, vars, idx) -> dict[str, np.ndarray]:
    """Land-cell values of every var at hour t; MissingHour if the hour is absent, unreadable or all-NaN."""
    if t not in ds.indexes["time"]:
        raise MissingHour(f"{t} not on the time axis")
    out = {}
    for v in vars:
        for k in range(RETRIES):
            try:
                a = _read(ds, v, t)
                break
            except Exception as e:  # network / decode error: retry, then record as missing
                if k == RETRIES - 1:
                    raise MissingHour(f"{v} {t}: {e!r}") from e
                time.sleep(2 ** k)
        a = a[idx].astype(np.float32, copy=False)
        if np.isnan(a).all():
            raise MissingHour(f"{v} {t}: all NaN over land cells")
        out[v] = a
    return out


def pack(v, a) -> np.ndarray:
    """float -> int16 code, np.rint (round half to even). Raises (never clips) if any value is NaN or its
    code is outside [-32767, 32767], so a value can never land on the fill code."""
    sc, off = PACK[v]
    c = np.rint((np.asarray(a, np.float64) - off) / sc)
    if not (np.abs(c) <= CODE_MAX).all():  # also catches NaN
        bad = a[~(np.abs(c) <= CODE_MAX)]
        raise ValueError(f"{v}: {bad.size} values outside the int16 pack range or NaN, e.g. {bad[:3]}")
    return c.astype(np.int16)


def unpack(v, code) -> np.ndarray:
    sc, off = PACK[v]
    return np.asarray(code, np.float64) * sc + off


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=pathlib.Path(__file__).parent,
                                       text=True).strip()
    except Exception:
        return "unknown"


def create_store(path, ds, vars, idx, times, source) -> None:
    """Create the empty store (NaN data, status 0); re-calling with identical layout is a no-op."""
    path = pathlib.Path(path)
    times = pd.DatetimeIndex(times)
    nlon = ds.sizes["longitude"]
    lat = ds.latitude.values[idx // nlon]
    lon = ds.longitude.values[idx % nlon]
    if path.exists():
        st = xr.open_zarr(path, consolidated=False)
        same = (list(st[vars[0]].dims) == ["time", "cell"] and st.sizes["time"] == len(times)
                and st.time.values[0] == times[0].to_datetime64()
                and np.array_equal(st.cell_index.values, idx) and all(v in st for v in vars))
        if not same:
            raise ValueError(f"existing store {path} does not match requested layout")
        return
    import dask.array as da
    shape, chunks = (len(times), len(idx)), (TIME_CHUNK, len(idx))
    tmpl = xr.Dataset(
        {v: (("time", "cell"), da.full(shape, np.nan, dtype=np.float32, chunks=chunks),
             {"units": ds[v].attrs.get("units", ""), "long_name": ds[v].attrs.get("long_name", "")})
         for v in vars},
        coords={"time": times, "lat": ("cell", lat), "lon": ("cell", lon), "cell_index": ("cell", idx)})
    tmpl.attrs.update({
        "source": source, "lsm_rule": f"land_sea_mask at {LSM_TIME} > 0", "git_sha": _git_sha(),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "grid_shape": [ds.sizes["latitude"], nlon],
        "note": "ARCO units, int16 CF-packed; tp in m and ssrd/strd in J m-2 (per-hour increments, not converted); "
                "hour_status 0=unwritten 1=ok 2=missing in ARCO (data NaN)"})
    enc = {v: {"chunks": chunks, "dtype": "int16", "scale_factor": PACK[v][0], "add_offset": PACK[v][1],
              "_FillValue": FILL} for v in vars}
    tmpl.to_zarr(path, mode="w-", compute=False, consolidated=False, encoding=enc)
    zarr.open_group(path).create_array("hour_status", shape=(len(times),), chunks=(TIME_CHUNK,),
                                       dtype="u1", fill_value=0, dimension_names=("time",))


def _blocks(times: pd.DatetimeIndex, block: str):
    for _, g in pd.Series(np.arange(len(times)), index=times).groupby(times.to_period(block)):
        yield g.values[0], g.values[-1] + 1


def fill_range(path, ds, vars, idx, start, end, threads=16, block="M") -> int:
    """Fill [start, end] (inclusive hours) in monthly blocks; fully finished blocks are skipped.
    Returns the number of hours processed in this call."""
    g = zarr.open_group(path)
    t_store = xr.open_zarr(path, consolidated=False).indexes["time"]
    want = pd.date_range(start, end, freq="h")
    pos = t_store.get_indexer(want)
    if (pos < 0).any():
        raise ValueError("requested hours outside the store time axis")
    status, done = g["hour_status"], 0
    for a, b in _blocks(want, block):
        lo, hi = pos[a], pos[b - 1] + 1
        if (status[lo:hi] != 0).all():
            continue
        buf = {v: np.full((hi - lo, len(idx)), FILL, np.int16) for v in vars}
        st = np.zeros(hi - lo, np.uint8)

        def one(i):
            try:
                r = extract_hour(ds, t_store[lo + i].to_datetime64(), vars, idx)
                for v in vars:
                    buf[v][i] = pack(v, r[v])  # ValueError (out of range / NaN) is fatal for the job
                st[i] = OK
            except MissingHour as e:
                st[i] = MISSING
                print(f"MISSING {t_store[lo + i]} {e}", flush=True)

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(hi - lo)))
        for v in vars:  # data first, status last: a crash leaves the block redoable
            g[v][lo:hi] = buf[v]
        status[lo:hi] = st
        done += hi - lo
        print(f"block {t_store[lo]} .. {t_store[hi - 1]} done, missing {(st == MISSING).sum()}", flush=True)
    return done


def audit(path) -> list[str]:
    """List missing hours into root attr `missing_hours`; raise if any hour is still unwritten."""
    g = zarr.open_group(path)
    s = g["hour_status"][:]
    if (s == 0).any():
        raise RuntimeError(f"{int((s == 0).sum())} unwritten hours")
    t = xr.open_zarr(path, consolidated=False).indexes["time"]
    miss = [x.strftime("%Y-%m-%dT%H:%M") for x in t[s == MISSING]]
    g.attrs["missing_hours"] = miss
    return miss


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["init", "fill", "audit"])
    p.add_argument("--store", required=True)
    p.add_argument("--start", default=START)
    p.add_argument("--end", default=END)
    p.add_argument("--year", type=int)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--url", default=ARCO_URL)
    a = p.parse_args(argv)
    if a.cmd == "audit":
        miss = audit(a.store)
        print(json.dumps({"n_missing": len(miss), "missing_hours": miss[:50]}))
        return
    ds = xr.open_zarr(a.url, consolidated=True, chunks=None)
    idx = land_index(ds.land_sea_mask.sel(time=LSM_TIME).values)
    print(f"{len(idx)} land cells", flush=True)
    if a.cmd == "init":
        create_store(a.store, ds, VARS, idx, pd.date_range(a.start, a.end, freq="h"), source=a.url)
    else:
        s, e = (f"{a.year}-01-01T00", f"{a.year}-12-31T23") if a.year else (a.start, a.end)
        t0 = time.time()
        n = fill_range(a.store, ds, VARS, idx, s, e, threads=a.threads)
        print(f"filled {n} hours in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
