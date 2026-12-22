"""Ungridded TROPOMI SIF 740 nm (Koehler & Frankenberg), CaltechDATA record 8hm1f-w5492 (DOI 10.22002/D1.1347,
CC0), streamed and aggregated at download to 8-day means on the 0.25 deg ERA5 land cells. LandBench test-only
target, 2018-2020 (user 2026-12-21). Raw archives are never stored.

Votes 2026-12-22 (Claude / GLM / codex): T1 both dcSIF and sif (c/c/c); T2 cloud_fraction <= 0.15 (a/a/b);
T3 sza <= 70 (b/b/c); T4 sounding centre -> modis_lai.era5_cell (a/a/a); T5 MODIS 8-day DOY bins (user 2026-12-21
"8-day"); T6 by sounding TIME in [2018-01-01, 2021-01-01) UTC (a/a/a); T7 equal weight, min count 1, count stored
(a/a/a); T8 negative SIF kept (a/a/a); T9 per-file partial sums saved atomically, a rerun re-streams the archive and
skips finished files (a/a/a); T10 streamed byte count + record MD5 verified before publishing (a/a/a).

Sounding accepted: dcSIF, sif, cloud_fraction, sza, lat, lon all non-fill and finite; cloud_fraction <= 0.15;
sza <= 70; |lat| <= 90, |lon| <= 180; TIME in the window; its cell an ERA5 land cell (store order).
Periods: per year, starts at DOY 001, 009, ..., 361; half-open; the last one ends on 1 Jan of the next year.
Store (one zarr, dims (time, cell), time = period start, period_end = exclusive end):
  dcSIF, sif          float32 equal-weight mean of accepted soundings, NaN where count == 0
  count               uint32 accepted soundings
Thresholds compare in the source's float32 (cloud_fraction 0.15 stored as float32 is kept).
Archives may nest monthly tar.gz members one level deep (2018-2019 archive) or hold daily .nc files directly (2020);
every .nc member is read; directories are skipped; any other member raises; a tar must end in zero padding only (Python
stops silently on a bad header past the first member). Each of 2018-2020 must be covered by exactly one archive.
Layout: <store>.partials/<recipe>/<archive>/<sha256(member path)[:32]>.npz (per-file sums + the member's MD5; reused on a rerun only if
the re-streamed member's MD5 matches), <store>.partials/<recipe>/<archive>.verified.json; <recipe> hashes the archive
checksums, ERA5 cell order and screening, so partials from other inputs are never reused.
Run: tropomi_sif_caltech.py [--store S] [--probe]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import shutil
import sys
import tarfile
import time
import uuid
import zlib

import netCDF4
import numpy as np
import pandas as pd
import requests
import urllib3
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import _common  # noqa: E402
from _common import RETRIES, USER_AGENT, FetchError, get_json, git_sha, utcnow, write_atomic  # noqa: E402
from earthdata import ERA5_SHAPE, ERA5_STORE, era5_land  # noqa: E402
from modis_lai import era5_cell  # noqa: E402

API = "https://data.caltech.edu/api/records/8hm1f-w5492"
STORE = "/burg/glab/projects/LandBench/raw/tropomi_sif/TROPOMI_SIF_caltech.zarr"
WINDOW = ("2018-01-01", "2021-01-01")  # T6, half-open, UTC
CLOUD_MAX = 0.15  # T2
SZA_MAX_DEG = 70.0  # T3
FIELDS = ("dcSIF", "sif")  # T1
READ = FIELDS + ("cloud_fraction", "sza", "lat", "lon", "TIME")
TIME_UNITS = "UTC, seconds since 1970-01-01 00:00:00"
GZIP_MAGIC = b"\x1f\x8b"


def archive_years(key: str) -> set[int]:
    m = re.search(r"_(\d{4})(?:-(\d{4}))?\.tar\.gz$", key)
    return set(range(int(m[1]), int(m[2] or m[1]) + 1)) if m else set()


def select(entries: dict, years) -> list[dict]:
    return [e for k, e in sorted(entries.items()) if archive_years(k) & set(years)]


def periods(window=WINDOW) -> tuple[pd.DatetimeIndex, pd.DatetimeIndex]:
    """(start, exclusive end) of every MODIS 8-day period in the window (T5)."""
    y0, y1 = pd.Timestamp(window[0]).year, pd.Timestamp(window[1]).year
    s = [pd.Timestamp(y, 1, 1) + pd.Timedelta(days=d) for y in range(y0, y1) for d in range(0, 366, 8)
         if (pd.Timestamp(y, 1, 1) + pd.Timedelta(days=d)).year == y]
    s = pd.DatetimeIndex(s)
    e = pd.DatetimeIndex([min(a + pd.Timedelta(days=8), pd.Timestamp(a.year + 1, 1, 1)) for a in s])
    keep = (s >= pd.Timestamp(window[0])) & (e <= pd.Timestamp(window[1]))
    return s[keep], e[keep]


def land_lookup(idx) -> np.ndarray:
    """Flat ERA5 index -> position in the land-cell order, -1 elsewhere."""
    lut = np.full(ERA5_SHAPE[0] * ERA5_SHAPE[1], -1, np.int64)
    lut[idx] = np.arange(len(idx))
    return lut


def read_nc(buf: bytes, name: str) -> dict:
    with netCDF4.Dataset(name, memory=buf) as d:
        missing = [v for v in READ if v not in d.variables]
        if missing:
            raise KeyError(f"{name}: variables absent {missing}")
        if d["TIME"].units != TIME_UNITS:
            raise ValueError(f"{name}: TIME units {d['TIME'].units!r} != {TIME_UNITS!r}")
        return {v: np.ma.filled(d[v][:].astype("f8"), np.nan) for v in READ}


def aggregate(f: dict, lut, starts) -> dict:
    """Per-file sums over (period, land cell) of accepted soundings (T2-T8)."""
    t = f["TIME"]  # float seconds since 1970 UTC; compared as seconds (pandas refuses sub-us ns -> us casts)
    epoch, sec = pd.Timestamp("1970-01-01"), pd.Timedelta(seconds=1)
    w0, w1 = ((pd.Timestamp(w) - epoch) / sec for w in WINDOW)
    ok = np.all([np.isfinite(f[v]) for v in READ], axis=0)
    ok &= (f["cloud_fraction"] <= float(np.float32(CLOUD_MAX))) & (f["sza"] <= float(np.float32(SZA_MAX_DEG)))
    ok &= (np.abs(f["lat"]) <= 90) & (np.abs(f["lon"]) <= 180)
    ok &= (t >= w0) & (t < w1)
    pos = np.full(len(ok), -1, np.int64)
    pos[ok] = lut[era5_cell(f["lat"][ok], f["lon"][ok])]
    ok &= pos >= 0
    per = np.searchsorted(np.asarray((starts - epoch) / sec), t[ok], side="right") - 1
    key = per.astype(np.int64) * len(lut) + pos[ok]
    u, inv = np.unique(key, return_inverse=True)
    out = {"period": u // len(lut), "cell": u % len(lut), "count": np.bincount(inv).astype(np.uint32)}
    for v in FIELDS:
        out[v] = np.bincount(inv, weights=f[v][ok], minlength=len(u))
    return out


def partial_name(member: str) -> str:
    """Collision-free file name for a member's partial (member paths may contain '/')."""
    return hashlib.sha256(member.encode("utf-8", errors="surrogateescape")).hexdigest()[:32] + ".npz"


def save_atomic_npz(path: pathlib.Path, arrays: dict) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{uuid.uuid4().hex[:8]}.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


class _Hashing:
    """File-like wrapper counting and MD5-hashing every byte read from the HTTP stream."""
    def __init__(self, raw):
        self.raw, self.md5, self.n = raw, hashlib.md5(), 0

    def read(self, k=-1):
        b = self.raw.read(k)
        self.md5.update(b)
        self.n += len(b)
        return b


def _walk(tf, on_nc, depth=0, prefix=""):
    for m in tf:
        if m.isdir():
            continue
        f = tf.extractfile(m) if m.isfile() else None
        if f is not None and m.name.endswith(".nc"):
            on_nc(prefix + m.name, f.read())
        elif f is not None and m.name.endswith((".tar.gz", ".tgz", ".tar")) and depth == 0:
            _walk(tarfile.open(fileobj=f, mode="r|*"), on_nc, depth + 1, f"{m.name}/")
        else:
            raise ValueError(f"unexpected archive member {m.name!r}")
    # ponytail: catches a bad header followed by data; a bad header followed only by zeros still passes
    while rest := tf.fileobj.read(1 << 20):
        if rest.count(0) != len(rest):
            raise ValueError(f"tar ended early at offset {tf.offset}: non-zero bytes after its end")


def stream_archive(entry, pdir: pathlib.Path, lut, starts, session) -> None:
    """T9/T10: stream one archive, write a partial per .nc not yet done, then verify byte count + MD5."""
    adir = pdir / entry["key"]
    done = pdir / f"{entry['key']}.verified.json"
    if done.exists():
        return
    adir.mkdir(parents=True, exist_ok=True)
    md5 = entry["checksum"].partition(":")[2]
    r = session.get(entry["links"]["content"], stream=True, timeout=120,
                    headers={"User-Agent": USER_AGENT, "Accept-Encoding": "identity"})
    if r.status_code != 200:
        raise FetchError(f"{entry['key']}: HTTP {r.status_code}")
    src = _Hashing(r.raw)
    names = []

    def on_nc(name, buf):
        if name in names:
            raise ValueError(f"{entry['key']}: duplicate member {name}")
        names.append(name)
        p, h = adir / partial_name(name), hashlib.md5(buf).hexdigest()
        if not p.exists() or str(np.load(p)["src_md5"]) != h:
            save_atomic_npz(p, {**aggregate(read_nc(buf, name), lut, starts), "src_md5": h})

    _walk(tarfile.open(fileobj=src, mode="r|gz"), on_nc)
    while src.read(1 << 20):  # gzip trailer
        pass
    if src.n != entry["size"] or src.md5.hexdigest() != md5:
        shutil.rmtree(adir)
        raise FetchError(f"{entry['key']}: streamed {src.n} B md5 {src.md5.hexdigest()} != record "
                         f"{entry['size']} B md5 {md5}; its partials deleted")
    write_atomic(done, json.dumps({"key": entry["key"], "bytes": src.n, "md5": md5, "members": names,
                                   "verified_utc": utcnow()}, indent=1))


TRANSIENT = (ConnectionError, TimeoutError, EOFError, zlib.error, tarfile.ReadError, requests.RequestException,
             urllib3.exceptions.HTTPError, FetchError)


def stream_with_retry(entry, pdir, lut, starts, session, sleep=time.sleep) -> None:
    """Re-stream after a dropped or corrupt transfer (finished members' partials are reused), RETRIES attempts."""
    for k in range(RETRIES):
        try:
            return stream_archive(entry, pdir, lut, starts, session)
        except TRANSIENT as err:
            if k == RETRIES - 1:
                raise
            print(f"{entry['key']}: attempt {k + 1} failed ({err!r}); retrying", flush=True)
            sleep(_common._backoff(k))


def publish(store: pathlib.Path, pdir: pathlib.Path, entries, idx, info, starts, ends, version) -> None:
    n = len(idx)
    count = np.zeros((len(starts), n), np.uint32)
    sums = {v: np.zeros((len(starts), n)) for v in FIELDS}
    for e in entries:
        for name in json.loads((pdir / f"{e['key']}.verified.json").read_text())["members"]:
            z = np.load(pdir / e["key"] / partial_name(name))
            np.add.at(count, (z["period"], z["cell"]), z["count"])
            for v in FIELDS:
                np.add.at(sums[v], (z["period"], z["cell"]), z[v])
    with np.errstate(invalid="ignore", divide="ignore"):
        data = {v: (("time", "cell"), (sums[v] / count).astype(np.float32),
                    {"units": "mW/m^2/sr/nm", "long_name": f"8-day mean of accepted {v} soundings"}) for v in FIELDS}
    data["count"] = (("time", "cell"), count, {"long_name": "accepted soundings averaged"})
    ds = xr.Dataset(data, coords={"time": starts, "period_end": ("time", ends),
                                  "lat": ("cell", 90 - 0.25 * (idx // ERA5_SHAPE[1])),
                                  "lon": ("cell", 0.25 * (idx % ERA5_SHAPE[1])), "cell_index": ("cell", idx)})
    ds.attrs.update({"product": "TROPOMI SIF 740 nm ungridded (Koehler & Frankenberg)", "doi": "10.22002/D1.1347",
                     "record": "8hm1f-w5492", "record_version": version, "license": "CC0",
                     "archives": json.dumps({e["key"]: e["checksum"] for e in entries}),
                     "screening": f"finite {list(READ)}; cloud_fraction <= float32({CLOUD_MAX}); sza <= float32({SZA_MAX_DEG}); "
                                  f"TIME in [{WINDOW[0]}, {WINDOW[1]}) UTC; negatives kept",
                     "periods": "MODIS 8-day DOY 001, 009, ..., 361 per year; time = start, period_end exclusive",
                     "cell_rule": "sounding centre -> nearest ERA5 0.25 deg grid point, ties north/east "
                                  "(modis_lai.era5_cell); only the ERA5 store's land cells, its order",
                     "role": "LandBench test-only target", "git_sha": git_sha(), "created_utc": utcnow(), **info})
    enc = {v: {"chunks": (1, n)} for v in (*FIELDS, "count")}
    tmp = store.with_name(f"{store.name}.tmp.{uuid.uuid4().hex[:8]}")
    try:
        ds.to_zarr(tmp, mode="w-", consolidated=False, encoding=enc)
        os.rename(tmp, store)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run(store=STORE, era5_store=ERA5_STORE, session=None, do_probe=False) -> int:
    store, session = pathlib.Path(store), session or requests.Session()
    rec = get_json(API, session=session)
    years = range(pd.Timestamp(WINDOW[0]).year, pd.Timestamp(WINDOW[1]).year)
    entries = select(rec["files"]["entries"], years)
    if do_probe:
        for e in entries:
            with session.get(e["links"]["content"], timeout=60, stream=True, headers={
                    "Range": "bytes=0-1023", "Accept-Encoding": "identity", "User-Agent": USER_AGENT}) as r:
                print(e["key"], e["size"], r.status_code, r.status_code == 206 and r.raw.read(2) == GZIP_MAGIC)
        return 0
    cover = [sum(y in archive_years(e["key"]) for e in entries) for y in years]
    if cover != [1] * len(years):
        raise SystemExit(f"archives {[e['key'] for e in entries]} cover years {list(years)} {cover} times, not once")
    if store.exists():
        raise SystemExit(f"{store} exists; delete it to rebuild")
    idx, info = era5_land(era5_store)
    lut = land_lookup(idx)
    starts, ends = periods()
    recipe = hashlib.sha256(json.dumps({"archives": {e["key"]: e["checksum"] for e in entries},
                                        "era5": info["era5_cell_index_sha256"], "window": WINDOW, "cloud": CLOUD_MAX,
                                        "sza": SZA_MAX_DEG, "fields": FIELDS}, sort_keys=True).encode()).hexdigest()[:16]
    pdir = store.with_name(f"{store.name}.partials") / recipe
    for e in entries:
        stream_with_retry(e, pdir, lut, starts, session)
    publish(store, pdir, entries, idx, info, starts, ends, rec["metadata"].get("version"))
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--store", default=STORE)
    a.add_argument("--probe", action="store_true")
    x = a.parse_args()
    sys.exit(run(x.store, do_probe=x.probe))
