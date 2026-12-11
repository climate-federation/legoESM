"""Inventory what LandBench's existing holdings actually contain (years, dt, grid, variables).

Opens only the first and last file of each product (plus the second file when the first
holds a single time step, to get dt). Zip: CSV header + first/last data rows, streamed.
Writes docs/landbench/holdings_manifest.json. Run via scripts/cluster/landbench/audit_holdings.sbatch.
"""

from __future__ import annotations

import csv
import datetime
import glob
import io
import json
import os
import re
import sys
import zipfile

import numpy as np
import xarray as xr

_TIME_NAMES = ("time", "Time", "valid_time", "date")
_LAT_NAMES = ("lat", "latitude", "Latitude", "y")
_TS_FMT = {12: "%Y%m%d%H%M", 8: "%Y%m%d", 6: "%Y%m"}
_ZIP_MEMBER_PREF = ("FULLSET_HH", "_HH_", "FULLSET", "")


def _fmt_time(t) -> str:
    t = np.datetime64(t, "m")
    return str(t.astype("datetime64[D]")) if t == t.astype("datetime64[D]") else str(t)


def _fmt_dt(seconds: float) -> str:
    s = int(round(seconds))
    if 28 * 86400 <= s <= 31 * 86400:
        return "1M"
    if s in (365 * 86400, 366 * 86400):
        return "1Y"
    for unit, n in (("D", 86400), ("h", 3600), ("min", 60)):
        if s % n == 0:
            return f"{s // n}{unit}"
    return f"{s}s"


def _span(times) -> tuple:
    """(first, last, dt_seconds or None) of a time array."""
    t = np.asarray(times).astype("datetime64[s]")
    dt = float((t[1] - t[0]) / np.timedelta64(1, "s")) if t.size > 1 else None
    return t.min(), t.max(), dt


def _open_nc(path):
    if path.endswith(".zarr"):
        return xr.open_zarr(path)
    return xr.open_dataset(path)


def _nc_info(path):
    with _open_nc(path) as ds:
        tname = next((n for n in _TIME_NAMES if n in ds.coords or n in ds.variables), None)
        t = _span(ds[tname].values) if tname else (None, None, None)
        lname = next((n for n in _LAT_NAMES if n in ds.coords), None)
        res = None
        if lname is not None and ds[lname].size > 1:
            res = round(float(abs(np.median(np.diff(ds[lname].values)))), 6)  # median: coords may be irregular
        return list(ds.data_vars), t, res


def _csv_info(f):
    """f: text file object. Returns (header, (first, last, dt)). Streams; keeps only 2 rows + last."""
    rd = csv.reader(f)
    header = next(rd)
    col = header.index("TIMESTAMP_START") if "TIMESTAMP_START" in header else (header.index("TIMESTAMP") if "TIMESTAMP" in header else 0)
    first = second = last = None
    for row in rd:
        if not row:
            continue
        if first is None:
            first = row[col]
        elif second is None:
            second = row[col]
        last = row[col]
    if first is None:
        return header, (None, None, None)
    fmt = _TS_FMT.get(len(first))
    if fmt is None:
        return header, (None, None, None)
    def to(s):
        return np.datetime64(datetime.datetime.strptime(s, fmt), "s")

    t0, t1 = to(first), to(last)
    dt = float((to(second) - t0) / np.timedelta64(1, "s")) if second else None
    return header, (t0, t1, dt)


def _zip_info(path):
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:
            return [], (None, None, None), None
        member = next(n for p in _ZIP_MEMBER_PREF for n in names if p in n)
        with zf.open(member) as raw:
            header, t = _csv_info(io.TextIOWrapper(raw, encoding="utf-8"))
        return header, t, member


def _file_info(path):
    """-> (variables, (first, last, dt), grid_res, member_name_or_None)."""
    if path.endswith((".nc", ".zarr")):
        v, t, r = _nc_info(path)
        return v, t, r, None
    if path.endswith(".zip"):
        v, t, m = _zip_info(path)
        return v, t, None, m
    if path.endswith(".csv"):
        with open(path, newline="") as f:
            v, t = _csv_info(f)
        return v, t, None, None
    return [], (None, None, None), None, None  # unsupported format (tif, gz): only counted


def audit_one(product: str, glob_pattern: str) -> dict:
    files = sorted(glob.glob(glob_pattern, recursive=True))
    if not files:
        return {"n_files": 0}
    infos = [_file_info(files[0])]
    if len(files) > 1:
        infos.append(_file_info(files[-1]))
        if infos[0][1][2] is None:  # single time step in first file: need second file for dt
            infos.append(_file_info(files[1]))
    starts = [i[1][0] for i in infos if i[1][0] is not None]
    ends = [i[1][1] for i in infos if i[1][1] is not None]
    dts = [i[1][2] for i in infos if i[1][2] is not None]
    if len(files) > 1 and infos[0][1][2] is None and infos[0][1][0] is not None and len(infos) == 3:
        d = float((infos[2][1][0] - infos[0][1][0]) / np.timedelta64(1, "s"))  # spacing between consecutive files
        dts = [d] if d > 0 else dts
    names = [os.path.basename(f) for f in files] + [i[3] for i in infos if i[3]]
    variables = infos[0][0]
    ver = re.search(r"v\d+(?:\.\d+)*[a-z]?|20\d{6}", " ".join(names[:1]) + " " + files[0])
    return {
        "n_files": len(files),
        "variables": [str(v) for v in variables],
        "time_start": _fmt_time(min(starts)) if starts else None,
        "time_end": _fmt_time(max(ends)) if ends else None,
        "dt": _fmt_dt(dts[0]) if dts else None,
        "grid_res": next((i[2] for i in infos if i[2] is not None), None),
        "version_hint": ver.group(0) if ver else None,
        "gapfill_hint": any(re.search("gapfill", n, re.I) for n in names)
        or any("_F_MDS" in str(v) for v in variables),
    }


def main(out="docs/landbench/holdings_manifest.json"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from holdings import HOLDINGS

    manifest = {}
    for name, h in HOLDINGS.items():
        try:
            r = audit_one(name, h["glob"])
        except Exception as e:  # one broken product must not stop the inventory
            r = {"n_files": len(glob.glob(h["glob"])), "error": f"{type(e).__name__}: {e}"}
        manifest[name] = {**h, **r}
        print(name, {k: v for k, v in r.items() if k != "variables"}, flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(manifest, f, indent=1, sort_keys=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
