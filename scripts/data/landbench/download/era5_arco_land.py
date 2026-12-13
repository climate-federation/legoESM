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
import hashlib
import json
import pathlib
import shutil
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
LSM_TIME = "2000-01-01T00"
START, END = "2000-01-01T00", "2023-12-31T23"
RETRIES = 6
BACKOFF_CAP_S = 60
DIMS = ("time", "latitude", "longitude")
OK, MISSING = 1, 2
TIME_CHUNK = 24  # divides every year length (8760, 8784) so per-year jobs write disjoint chunks


class MissingHour(Exception):
    pass


def land_index(lsm: np.ndarray) -> np.ndarray:
    """Flat (C-order lat, lon) indices of cells with land_sea_mask > 0."""
    return np.flatnonzero(np.nan_to_num(np.asarray(lsm), nan=0.0).ravel() > 0)


def _read(ds, v, t) -> np.ndarray:
    return np.asarray(ds[v].sel(time=t).values).ravel()


def _backoff(k: int) -> float:
    return min(2 ** k, BACKOFF_CAP_S)


def extract_hour(ds, t, vars, idx) -> dict[str, np.ndarray]:
    """Land-cell float32 values of every var at hour t.
    MissingHour only if t is not on the ARCO time axis or a var is all-NaN over land (absent chunk).
    Read/decode errors are retried RETRIES times, then raised (never recorded as a gap)."""
    if t not in ds.indexes["time"]:
        raise MissingHour(f"{t} not on the time axis")
    out = {}
    for v in vars:
        if v not in ds.data_vars:
            raise KeyError(f"variable {v!r} not in the source dataset")
        for k in range(RETRIES):
            try:
                a = _read(ds, v, t)
                break
            except Exception:
                if k == RETRIES - 1:
                    raise
                time.sleep(_backoff(k))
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


def _blocks(times: pd.DatetimeIndex, block: str):
    for _, g in pd.Series(np.arange(len(times)), index=times).groupby(times.to_period(block)):
        yield g.values[0], g.values[-1] + 1


def canonical_fingerprint(zmeta: dict) -> str:
    """sha256 of the ARCO .zmetadata JSON without the root .zattrs (its last_updated changes on every
    rolling update); detects any change of array shapes/dtypes/chunking/attrs."""
    md = {k: v for k, v in zmeta["metadata"].items() if k != ".zattrs"}
    return hashlib.sha256(json.dumps(md, sort_keys=True).encode()).hexdigest()


def arco_fingerprint(url: str) -> tuple[str, str]:
    """(canonical fingerprint, raw sha256 of the .zmetadata bytes)."""
    import fsspec
    raw = fsspec.open(url.rstrip("/") + "/.zmetadata").open().read()
    return canonical_fingerprint(json.loads(raw)), hashlib.sha256(raw).hexdigest()


def create_store(path, ds, vars, idx, times, source, fingerprint, raw_fingerprint="") -> None:
    """Create the empty store (NaN data, status 0) in a temp dir and rename it into place, so an
    interrupted init leaves no store; re-calling with an identical layout is a no-op."""
    path = pathlib.Path(path)
    times = pd.DatetimeIndex(times)
    if times[0] != times[0].normalize():
        raise ValueError(f"store start {times[0]} is not at 00 UTC (day-aligned time chunks required)")
    nlon = ds.sizes["longitude"]
    lat = ds.latitude.values[idx // nlon]
    lon = ds.longitude.values[idx % nlon]
    if path.exists():
        st = xr.open_zarr(path, consolidated=False)
        same = (list(st[vars[0]].dims) == ["time", "cell"] and st.sizes["time"] == len(times)
                and st.time.values[0] == times[0].to_datetime64()
                and np.array_equal(st.cell_index.values, idx) and all(v in st for v in vars)
                and "hour_status" in st)
        if not same:
            raise ValueError(f"existing store {path} does not match requested layout")
        return
    shape, chunks = (len(times), len(idx)), (TIME_CHUNK, len(idx))
    tmpl = xr.Dataset(coords={"time": times, "lat": ("cell", lat), "lon": ("cell", lon),
                              "cell_index": ("cell", idx)})
    tmpl.attrs.update({
        "source": source, "zmetadata_sha256": fingerprint, "zmetadata_raw_sha256": raw_fingerprint,
        "lsm_rule": f"land_sea_mask at {LSM_TIME} > 0", "git_sha": _git_sha(),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "grid_shape": [ds.sizes["latitude"], nlon],
        "note": "ARCO units, int16 CF-packed; tp in m and ssrd/strd in J m-2 (per-hour increments, not converted); "
                "hour_status 0=unwritten 1=ok 2=missing in ARCO (data NaN)"})
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmpl.to_zarr(tmp, mode="w-", consolidated=False)
    g = zarr.open_group(tmp)
    for v in vars:  # array-level fill_value = FILL: an absent chunk decodes to NaN, never to the offset
        g.create_array(v, shape=shape, chunks=chunks, dtype="int16", fill_value=FILL,
                       dimension_names=("time", "cell"),
                       attributes={"units": ds[v].attrs.get("units", ""), "long_name": ds[v].attrs.get("long_name", ""),
                                   "scale_factor": PACK[v][0], "add_offset": PACK[v][1], "_FillValue": FILL})
    g.create_array("hour_status", shape=(len(times),), chunks=(TIME_CHUNK,),
                   dtype="u1", fill_value=0, dimension_names=("time",))
    tmp.rename(path)


def _verify_identity(path, ds, vars, idx, source, fingerprint) -> None:
    g = zarr.open_group(path)
    a = g.attrs
    if a["source"] != source:
        raise ValueError(f"source {source!r} != store source {a['source']!r}")
    if a["zmetadata_sha256"] != fingerprint:
        raise ValueError(f"ARCO fingerprint {fingerprint} != store fingerprint {a['zmetadata_sha256']}")
    if not np.array_equal(g["cell_index"][:], idx):
        raise ValueError("land cell set differs from the store's cell_index")
    for v in list(vars) + ["land_sea_mask"]:
        if tuple(ds[v].dims) != DIMS:
            raise ValueError(f"{v} dims {ds[v].dims} != {DIMS}")


def fill_range(path, ds, vars, idx, start, end, source, fingerprint, threads=16, block="M") -> int:
    """Fill [start, end] (inclusive hours) in monthly blocks; fully finished blocks are skipped.
    The range must be TIME_CHUNK-aligned in the store (disjoint chunks across concurrent jobs).
    Read failures propagate (block stays status 0 and is redone on rerun).
    Returns the number of hours processed in this call."""
    _verify_identity(path, ds, vars, idx, source, fingerprint)
    g = zarr.open_group(path)
    t_store = xr.open_zarr(path, consolidated=False).indexes["time"]
    want = pd.date_range(start, end, freq="h")
    pos = t_store.get_indexer(want)
    if (pos < 0).any():
        raise ValueError("requested hours outside the store time axis")
    if pos[0] % TIME_CHUNK or not (((pos[-1] + 1) % TIME_CHUNK == 0) or pos[-1] + 1 == len(t_store)):
        raise ValueError(f"range {start}..{end} is not aligned to {TIME_CHUNK}-hour store chunks")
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
            except MissingHour as e:
                st[i] = MISSING
                print(f"MISSING {t_store[lo + i]} {e}", flush=True)
                return
            for v in vars:
                buf[v][i] = pack(v, r[v])  # ValueError (out of range / NaN) is fatal for the job
            st[i] = OK

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(hi - lo)))
        for v in vars:  # data first, status last: a crash leaves the block redoable
            g[v][lo:hi] = buf[v]
        status[lo:hi] = st
        done += hi - lo
        print(f"block {t_store[lo]} .. {t_store[hi - 1]} done, missing {(st == MISSING).sum()}", flush=True)
    return done


def audit(path) -> list[str]:
    """Raise if any hour is unwritten or an OK hour's chunk object is absent on disk (an absent chunk
    would silently read back as fill); else list missing hours into root attr `missing_hours`."""
    path = pathlib.Path(path)
    g = zarr.open_group(path)
    s = g["hour_status"][:]
    if (s == 0).any():
        raise RuntimeError(f"{int((s == 0).sum())} unwritten hours")
    gone = []
    for v in (k for k in g.array_keys() if k in PACK):
        enc = g[v].metadata.chunk_key_encoding
        for ti in range(-(-len(s) // TIME_CHUNK)):
            if (s[ti * TIME_CHUNK:(ti + 1) * TIME_CHUNK] == OK).any() and not \
                    (path / v / enc.encode_chunk_key((ti, 0))).exists():
                gone.append(f"{v}[{ti}]")
    if gone:
        raise RuntimeError(f"{len(gone)} data chunk objects absent for OK hours, e.g. {gone[:5]}")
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
    fp, raw_fp = arco_fingerprint(a.url)
    if a.cmd == "init":
        create_store(a.store, ds, VARS, idx, pd.date_range(a.start, a.end, freq="h"), source=a.url,
                     fingerprint=fp, raw_fingerprint=raw_fp)
    else:
        s, e = (f"{a.year}-01-01T00", f"{a.year}-12-31T23") if a.year else (a.start, a.end)
        t0 = time.time()
        n = fill_range(a.store, ds, VARS, idx, s, e, source=a.url, fingerprint=fp, threads=a.threads)
        print(f"filled {n} hours in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
