"""ERA5 hourly land-only store from the public ARCO-ERA5 Zarr (no account).

Store dims (time, cell), int16 CF-packed (see PACK): one column per ERA5 0.25 deg cell with land_sea_mask > 0 (ice sheets and
fractional coastal cells included), values are ARCO fields (ARCO units:
K, Pa, m/s, J m-2 per hour, m per hour; no unit conversion).
`hour_status` (time,) uint8: 0 not written, 1 ok, 2 missing in ARCO (data left NaN, never zero-filled).
Finite values outside a variable's pack range are stored as FILL (NaN) inside an OK hour and recorded in the
sibling directory `<store>.out_of_range/<chunk first hour>.json` (one file per 24 h store chunk; outside the store so
zarr never sees it); audit validates them and consolidates them into root attr `out_of_range_values`.
Run: era5_arco_land.py {init,fill,audit} --store PATH --start ISO --end ISO [--year Y] [--threads N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
import uuid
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


def volatile_root_attrs(zmeta: dict) -> dict:
    """Root .zattrs entries excluded from the fingerprint: `last_updated` and `valid_time_*`."""
    return {k: v for k, v in zmeta["metadata"].get(".zattrs", {}).items()
            if k == "last_updated" or k.startswith("valid_time_")}


def canonical_fingerprint(zmeta: dict, lat, lon) -> str:
    """sha256 of the ARCO store identity: root .zattrs minus `last_updated` and `valid_time_*` (change on ARCO refreshes; root only), every array's .zarray/.zattrs
    with the length of the `time` dimension removed (ARCO appends hours), and the actual latitude and
    longitude coordinate values. Detects any change of dtype/chunking/packing attrs/grid."""
    md = zmeta["metadata"]
    out = {}
    for k, v in md.items():
        if k == ".zattrs":
            v = {a: b for a, b in v.items() if a not in volatile_root_attrs(zmeta)}
        elif k.endswith("/.zarray"):
            dims = md.get(k[:-len(".zarray")] + ".zattrs", {}).get("_ARRAY_DIMENSIONS", [])
            if dims and dims[0] == "time":
                v = {**v, "shape": [None] + list(v["shape"][1:])}
                if len(dims) == 1:  # the time axis itself: its chunking is its length
                    v.pop("chunks", None)
        out[k] = v
    out["__latitude__"] = hashlib.sha256(np.asarray(lat, np.float64).tobytes()).hexdigest()
    out["__longitude__"] = hashlib.sha256(np.asarray(lon, np.float64).tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(out, sort_keys=True).encode()).hexdigest()


def arco_fingerprint(url: str, ds) -> tuple[str, str, dict]:
    """(canonical fingerprint, raw sha256 of the .zmetadata bytes, volatile root attrs); the last two
    are provenance only."""
    import fsspec
    raw = fsspec.open(url.rstrip("/") + "/.zmetadata").open().read()
    z = json.loads(raw)
    return (canonical_fingerprint(z, ds.latitude.values, ds.longitude.values),
            hashlib.sha256(raw).hexdigest(), volatile_root_attrs(z))


def _staging(path) -> pathlib.Path:
    path = pathlib.Path(path)
    return path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")


def _layout_ok(path, vars, idx, times, source, fingerprint) -> bool:
    st = xr.open_zarr(path, consolidated=False)
    if st.attrs.get("source") != source:
        raise ValueError(f"existing store {path} has source {st.attrs.get('source')!r}, requested {source!r}")
    if st.attrs.get("zmetadata_sha256") != fingerprint:
        raise ValueError(f"existing store {path} has a different ARCO fingerprint; re-init into a new path")
    return (list(st[vars[0]].dims) == ["time", "cell"] and st.sizes["time"] == len(times)
            and st.time.values[0] == times[0].to_datetime64()
            and np.array_equal(st.cell_index.values, idx) and all(v in st for v in vars)
            and "hour_status" in st)


def oor_dir(path) -> pathlib.Path:
    """Sibling directory holding the out-of-range records of store `path`."""
    path = pathlib.Path(path)
    return path.with_name(path.name + ".out_of_range")


def create_store(path, ds, vars, idx, times, source, fingerprint, raw_fingerprint="", volatile=None) -> None:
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
        if not _layout_ok(path, vars, idx, times, source, fingerprint):
            raise ValueError(f"existing store {path} does not match requested layout")
        return
    if oor_dir(path).exists():
        raise ValueError(f"{oor_dir(path)} exists without its store; remove it (stale out-of-range records)")
    shape, chunks = (len(times), len(idx)), (TIME_CHUNK, len(idx))
    tmpl = xr.Dataset(coords={"time": times, "lat": ("cell", lat), "lon": ("cell", lon),
                              "cell_index": ("cell", idx)})
    tmpl.attrs.update({
        "source": source, "variables": list(vars), "zmetadata_sha256": fingerprint, "zmetadata_raw_sha256": raw_fingerprint,
        "arco_volatile_attrs": json.dumps(volatile or {}),
        "lsm_rule": f"land_sea_mask at {LSM_TIME} > 0", "git_sha": _git_sha(),
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "grid_shape": [ds.sizes["latitude"], nlon],
        "note": "ARCO units, int16 CF-packed; tp in m and ssrd/strd in J m-2 (per-hour increments, not converted); "
                "hour_status 0=unwritten 1=ok 2=missing in ARCO (data NaN)"})
    tmp = _staging(path)
    tmpl.to_zarr(tmp, mode="w-", consolidated=False)
    g = zarr.open_group(tmp)
    for v in vars:  # array-level fill_value = FILL: an absent chunk decodes to NaN, never to the offset
        g.create_array(v, shape=shape, chunks=chunks, dtype="int16", fill_value=FILL,
                       dimension_names=("time", "cell"),
                       attributes={"units": ds[v].attrs.get("units", ""), "long_name": ds[v].attrs.get("long_name", ""),
                                   "scale_factor": PACK[v][0], "add_offset": PACK[v][1], "_FillValue": FILL})
    g.create_array("hour_status", shape=(len(times),), chunks=(TIME_CHUNK,),
                   dtype="u1", fill_value=0, dimension_names=("time",))
    try:
        os.rename(tmp, path)  # fails if a competing init already published a (non-empty) store
    except OSError:
        shutil.rmtree(tmp, ignore_errors=True)
        if not (path.exists() and _layout_ok(path, vars, idx, times, source, fingerprint)):
            raise


def _verify_identity(path, ds, vars, idx, source, fingerprint) -> None:
    g = zarr.open_group(path)
    a = g.attrs
    if a["source"] != source:
        raise ValueError(f"source {source!r} != store source {a['source']!r}")
    if a["zmetadata_sha256"] != fingerprint:
        raise ValueError(f"ARCO fingerprint {fingerprint} != store fingerprint {a['zmetadata_sha256']}")
    if not np.array_equal(g["cell_index"][:], idx):
        raise ValueError("land cell set differs from the store's cell_index")
    nlon = ds.sizes["longitude"]
    if not np.array_equal(g["lat"][:], ds.latitude.values[idx // nlon].astype(g["lat"].dtype)):
        raise ValueError("ARCO latitude values differ from the store's lat coordinate")
    if not np.array_equal(g["lon"][:], ds.longitude.values[idx % nlon].astype(g["lon"].dtype)):
        raise ValueError("ARCO longitude values differ from the store's lon coordinate")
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
    if list(vars) != list(g.attrs["variables"]):  # record files are per chunk for ALL variables
        raise ValueError(f"vars {list(vars)} != store variables {list(g.attrs['variables'])}")
    blocks = [(pos[a], pos[b - 1] + 1) for a, b in _blocks(want, block)]
    if any(lo % TIME_CHUNK for lo, _ in blocks):
        raise ValueError(f"block {block!r} starts inside a {TIME_CHUNK}-hour store chunk")
    status, done = g["hour_status"], 0
    for lo, hi in blocks:
        if (status[lo:hi] != 0).all():
            continue
        buf = {v: np.full((hi - lo, len(idx)), FILL, np.int16) for v in vars}
        st = np.zeros(hi - lo, np.uint8)
        oor = {}  # store chunk -> [{"hour", "var", "cell", "value"}] per finite value outside the pack range (stored as FILL)

        def one(i):
            try:
                r = extract_hour(ds, t_store[lo + i].to_datetime64(), vars, idx)
            except MissingHour as e:
                st[i] = MISSING
                print(f"MISSING {t_store[lo + i]} {e}", flush=True)
                return
            for v in vars:
                sc, off = PACK[v]
                bad = np.isfinite(r[v]) & ~(np.abs(np.rint((r[v].astype(np.float64) - off) / sc)) <= CODE_MAX)
                buf[v][i] = pack(v, np.where(bad, off, r[v]))  # ValueError (NaN / inf) is fatal for the job
                buf[v][i][bad] = FILL
                oor.setdefault((lo + i) // TIME_CHUNK, []).extend({"hour": t_store[lo + i].strftime("%Y-%m-%dT%H:%M"), "var": v, "cell": int(c),
                            "value": float(r[v][c])} for c in np.flatnonzero(bad))
            st[i] = OK

        with ThreadPoolExecutor(threads) as ex:
            list(ex.map(one, range(hi - lo)))
        for v in vars:  # data first, then out-of-range sidecar, status last: a crash leaves the block redoable
            g[v][lo:hi] = buf[v]
        for c0 in range(lo, hi, TIME_CHUNK):  # one record file per store chunk (lo is chunk-aligned)
            side, recs = oor_dir(path) / f"{t_store[c0].strftime('%Y-%m-%dT%H')}.json", oor.get(c0 // TIME_CHUNK)
            if recs:
                side.parent.mkdir(exist_ok=True)
                tmp = _staging(side)
                tmp.write_text(json.dumps(sorted(recs, key=lambda x: (x["hour"], x["var"], x["cell"]))))
                os.replace(tmp, side)
            else:
                side.unlink(missing_ok=True)  # stale record from an earlier attempt at this chunk
        status[lo:hi] = st
        done += hi - lo
        print(f"block {t_store[lo]} .. {t_store[hi - 1]} done, missing {(st == MISSING).sum()}, "
              f"out_of_range {sum(map(len, oor.values()))}", flush=True)
    return done


def audit(path, vars=None) -> list[str]:
    """Deep check, reads every data chunk once. Raise if: an hour is unwritten; a variable (store attr
    `variables`, or `vars`) is absent; a chunk is unreadable/absent; an OK hour holds the FILL code
    (absent chunks read back as FILL) other than at an out-of-range record (files in `<store>.out_of_range/`); a
    record is invalid (undeclared variable, cell not an int in [0, ncell), hour off the time axis or not OK, duplicate)
    or its position does not hold FILL (checked for every record, also outside `vars`); a MISSING hour holds data. Else write attrs `missing_hours`, `out_of_range_values`."""
    t0 = time.time()
    g = zarr.open_group(path)
    s = g["hour_status"][:]
    if (s == 0).any():
        raise RuntimeError(f"{int((s == 0).sum())} unwritten hours")
    names = list(vars if vars is not None else g.attrs["variables"])
    absent = [v for v in names if v not in g]
    if absent:
        raise RuntimeError(f"missing variable arrays: {absent}")
    t = xr.open_zarr(path, consolidated=False).indexes["time"]
    oor = [x for f in sorted(oor_dir(path).glob("*.json")) for x in json.loads(f.read_text())]
    declared, ncell, seen, allowed = set(g.attrs["variables"]), g["cell_index"].shape[0], set(), {}
    for x in oor:
        if x["var"] not in declared:
            raise RuntimeError(f"out-of-range record {x}: undeclared variable")
        if type(x["cell"]) is not int or not 0 <= x["cell"] < ncell:
            raise RuntimeError(f"out-of-range record {x}: cell not an int in [0, {ncell})")
        h = t.get_indexer(pd.to_datetime([x["hour"]]))[0]
        if h < 0:
            raise RuntimeError(f"out-of-range record {x}: hour outside the store time axis")
        if s[h] != OK:
            raise RuntimeError(f"out-of-range record {x}: hour status {s[h]} is not OK")
        k = (h, x["var"], x["cell"])
        if k in seen:
            raise RuntimeError(f"out-of-range record {x}: duplicate")
        seen.add(k)
        if g[x["var"]][h, x["cell"]] != FILL:
            raise RuntimeError(f"out-of-range record {x} does not hold FILL in the store")
        allowed.setdefault((x["var"], h // TIME_CHUNK), []).append((h, x["cell"]))
    oor.sort(key=lambda x: (x["hour"], x["var"], x["cell"]))
    for v in names:
        for ti in range(-(-len(s) // TIME_CHUNK)):
            lo, hi = ti * TIME_CHUNK, min((ti + 1) * TIME_CHUNK, len(s))
            try:
                a = g[v][lo:hi]
            except Exception as e:
                raise RuntimeError(f"{v} chunk {ti} unreadable: {e!r}") from e
            is_fill = (a == FILL).reshape(hi - lo, -1)
            for h, c in allowed.get((v, ti), ()):
                is_fill[h - lo, c] = False
            if is_fill[s[lo:hi] == OK].any():
                raise RuntimeError(f"{v} chunk {ti}: FILL code inside an OK hour (absent or damaged chunk)")
            if not is_fill[s[lo:hi] == MISSING].all():
                raise RuntimeError(f"{v} chunk {ti}: data inside a MISSING hour")
    miss = [x.strftime("%Y-%m-%dT%H:%M") for x in t[s == MISSING]]
    g.attrs["missing_hours"] = miss
    g.attrs["out_of_range_values"] = oor
    print(f"audit read {len(names)} vars x {len(s)} h in {time.time() - t0:.0f} s, "
          f"out_of_range {len(oor)}", flush=True)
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
        miss = audit(a.store, VARS)
        print(json.dumps({"n_missing": len(miss), "missing_hours": miss[:50]}))
        return
    ds = xr.open_zarr(a.url, consolidated=True, chunks=None)
    idx = land_index(ds.land_sea_mask.sel(time=LSM_TIME).values)
    print(f"{len(idx)} land cells", flush=True)
    fp, raw_fp, vol = arco_fingerprint(a.url, ds)
    if a.cmd == "init":
        create_store(a.store, ds, VARS, idx, pd.date_range(a.start, a.end, freq="h"), source=a.url,
                     fingerprint=fp, raw_fingerprint=raw_fp, volatile=vol)
    else:
        sa = zarr.open_group(a.store).attrs
        old_vol = json.loads(sa.get("arco_volatile_attrs", "{}"))
        if old_vol != vol:
            print(f"NOTE ARCO root attrs changed since init: {old_vol} -> {vol}", flush=True)
        stored_raw = sa.get("zmetadata_raw_sha256")
        if stored_raw != raw_fp:
            print(f"NOTE raw .zmetadata sha256 {raw_fp} differs from the store's {stored_raw} "
                  "(provenance only; canonical fingerprint matched or fill would refuse)", flush=True)
        s, e = (f"{a.year}-01-01T00", f"{a.year}-12-31T23") if a.year else (a.start, a.end)
        t0 = time.time()
        n = fill_range(a.store, ds, VARS, idx, s, e, source=a.url, fingerprint=fp, threads=a.threads)
        print(f"filled {n} hours in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
