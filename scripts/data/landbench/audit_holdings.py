"""Inventory what LandBench's existing holdings actually contain (years, dt, grid, variables).

Opens only the first and last file of each product (plus the second file when the first
holds a single time step, to get dt). Zip: CSV header + first/last data rows, streamed.
A single-zip product (many members) is scanned member by member (headers + first/last
row only) for a product-wide span; multi-zip products stay first/last-zip ("sample").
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
import socket
import subprocess
import sys
import zipfile

import numpy as np
import xarray as xr

_TIME_NAMES = ("time", "Time", "valid_time", "date")
_LAT_NAMES = ("lat", "latitude", "Latitude", "y")
_TS_FMT = {12: "%Y%m%d%H%M", 8: "%Y%m%d", 6: "%Y%m", 4: "%Y"}
_NOT_TOWER = re.compile(r"ERA5|ERAI|AUXMETEO|AUXNEE|BIF")  # reanalysis/aux members are not tower obs
_CCI_VARIANTS = ("COMBINED", "ACTIVE", "PASSIVE", "GAPFILLED")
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
        return list(ds.data_vars), t, res, " ".join(str(v) for v in ds.attrs.values())


def _csv_info(f):
    """f: text file object. Returns (header, (first, last, dt)). Streams lines; keeps 2 rows + last."""
    header = next(csv.reader([f.readline()]))
    col = header.index("TIMESTAMP_START") if "TIMESTAMP_START" in header else (header.index("TIMESTAMP") if "TIMESTAMP" in header else 0)
    first = second = last = None
    for line in f:
        if len(line) < 2:
            continue
        v = line.split(",")[col]
        if first is None:
            first = v
        elif second is None:
            second = v
        last = v
    fmt = _TS_FMT.get(len(first or ""))
    if fmt is None:
        return header, (None, None, None)

    def to(s):
        return np.datetime64(datetime.datetime.strptime(s, fmt), "s")

    t0, t1 = to(first), to(last)
    dt = float((to(second) - t0) / np.timedelta64(1, "s")) if second else None
    return header, (t0, t1, dt)


def _zip_info(path, scan_all):
    """-> (header, (first, last, dt), member, n_members, n_scanned).

    scan_all: scan every tower CSV member for the product-wide span (dt/header from the
    preferred member); else only the preferred member (a sample).
    """
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.endswith(".csv")]
        if not names:  # e.g. netCDF members: take the span from dates in member names
            d = sorted(re.findall(r"\d{4}-\d{2}-\d{2}", " ".join(zf.namelist())))
            t = (np.datetime64(d[0], "s"), np.datetime64(d[-1], "s"), None) if d else (None, None, None)
            return [], t, None, len(zf.namelist()), 0
        tower = [n for n in names if not _NOT_TOWER.search(n)] or names
        member = next((n for p in _ZIP_MEMBER_PREF for n in tower if p in n), tower[0])
        scan = tower if scan_all else [member]
        starts, ends, header, dt = [], [], [], None
        for n in [member] + [m for m in scan if m != member]:
            with zf.open(n) as raw:
                h, (t0, t1, d) = _csv_info(io.TextIOWrapper(raw, encoding="utf-8"))
            if n == member:
                header, dt = h, d
            if t0 is not None:
                starts.append(t0)
                ends.append(t1)
        t = (min(starts), max(ends), dt) if starts else (None, None, dt)
        return header, t, member, len(names), len(scan)


def _file_info(path, scan_all=False):
    """-> dict(variables, t=(first,last,dt), res, member, n_members, n_scanned, attrs)."""
    r = dict(variables=[], t=(None, None, None), res=None, member=None, n_members=None, n_scanned=None, attrs="")
    if path.endswith((".nc", ".zarr")):
        r["variables"], r["t"], r["res"], r["attrs"] = _nc_info(path)
    elif path.endswith(".zip"):
        r["variables"], r["t"], r["member"], r["n_members"], r["n_scanned"] = _zip_info(path, scan_all)
    elif path.endswith(".csv"):
        with open(path) as f:
            r["variables"], r["t"] = _csv_info(f)
    return r  # other formats (tif, gz, parquet): only counted


def audit_one(product: str, glob_pattern: str) -> dict:
    files = sorted(glob.glob(glob_pattern, recursive=True))
    if not files:
        return {"n_files": 0}
    scan_all = len(files) == 1  # single zip with many members: product-wide span
    opened = [files[0]] + ([files[-1]] if len(files) > 1 else [])
    infos = [_file_info(f, scan_all) for f in opened]
    if len(files) > 1 and infos[0]["t"][2] is None:  # single time step in first file: need second file for dt
        opened.append(files[1])
        infos.append(_file_info(files[1]))
    starts = [i["t"][0] for i in infos if i["t"][0] is not None]
    ends = [i["t"][1] for i in infos if i["t"][1] is not None]
    dts = [i["t"][2] for i in infos if i["t"][2] is not None]
    if infos[0]["t"][2] is None and infos[0]["t"][0] is not None and len(infos) == 3:
        d = float((infos[2]["t"][0] - infos[0]["t"][0]) / np.timedelta64(1, "s"))  # spacing between consecutive files
        dts = [d] if d > 0 else dts
    names = [os.path.basename(f) for f in files] + [i["member"] for i in infos if i["member"]]
    variables = infos[0]["variables"]
    ver = re.search(r"v\d+(?:\.\d+)*[a-z]?|20\d{6}", os.path.basename(files[0]) + " " + files[0])
    hint = ver.group(0) if ver else None
    if product.startswith("esacci"):  # ESA CCI SM: COMBINED / ACTIVE / PASSIVE / GAPFILLED
        text = " ".join(names + [i["attrs"] for i in infos]).upper()
        found = [v for v in _CCI_VARIANTS if v in text]
        hint = "+".join(found) if found else "variant_unknown"
    n_members = infos[0]["n_members"]
    gapfill = (any(re.search("gapfill", n, re.I) or "_L6_" in n for n in names)  # OzFlux L6 = gap-filled product
               or any("_F_MDS" in str(v) for v in variables))
    return {
        "n_files": len(files),
        "files_opened": opened,
        "variables": [str(v) for v in variables],
        "time_start": _fmt_time(min(starts)) if starts else None,
        "time_end": _fmt_time(max(ends)) if ends else None,
        "dt": _fmt_dt(dts[0]) if dts else None,
        "grid_res": next((i["res"] for i in infos if i["res"] is not None), None),
        "version_hint": hint,
        "gapfill_hint": gapfill,
        "gapfill_status": "known_filled" if gapfill else "unknown",  # "unknown" = not verified, NOT "measured only"
        **({"n_members": n_members, "n_members_scanned": infos[0]["n_scanned"]} if n_members is not None else {}),
        "span_scope": "all_members" if scan_all and n_members else ("first_last_file" if len(files) > 1 else "single_file"),
    }


def _meta():
    here = os.path.dirname(os.path.abspath(__file__))
    sha = subprocess.run(["git", "-C", here, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    return {"git_sha": sha, "argv": sys.argv,
            "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "host": socket.gethostname()}


def main(out="docs/landbench/holdings_manifest.json"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from holdings import HOLDINGS

    manifest = {"_meta": _meta()}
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
