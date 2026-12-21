"""Shared NASA Earthdata helpers for LandBench: complete CMR granule search (anonymous) and authenticated
granule download. CMR is searched with an anonymous session (no netrc, no env). The download session reads the
Earthdata login from ~/.netrc only (mode 0600 required; the NETRC env var is ignored) and sends it only on
requests to https://urs.earthdata.nasa.gov (a data host redirects there for login); it is never printed or stored.
Also the (time, cell) zarr store machinery shared by the gridded Earthdata products (modis_cmg, ceres_syn1deg):
ERA5 land cell set, store create / validate, and the per-day fill loop (status, provenance, write order, raw cache).
Imported by the sibling download scripts."""
from __future__ import annotations

import errno
import hashlib
import json
import netrc
import os
import pathlib
import re
import shutil
import stat
import time
import uuid
from contextlib import nullcontext
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
import requests
import xarray as xr
import zarr

import _common
from _common import RETRIES, FetchError, fetch, file_entry, get_json, git_sha, utcnow, write_atomic

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
CMR_COLLECTIONS = "https://cmr.earthdata.nasa.gov/search/collections.json"
PAGE_SIZE = 2000
DATA_REL = "http://esipfed.org/ns/fedsearch/1.1/data#"
URS = "urs.earthdata.nasa.gov"


class _URSSession(requests.Session):
    """Session that attaches the Earthdata login only to https://urs.earthdata.nasa.gov requests (on redirects;
    every other request carries no Authorization header)."""

    def __init__(self, auth):
        super().__init__()
        self.trust_env = False  # no NETRC / proxies / .netrc lookups by requests itself
        self._urs_auth = auth

    def rebuild_auth(self, prepared_request, response):
        prepared_request.headers.pop("Authorization", None)
        u = urlsplit(prepared_request.url)
        if u.scheme == "https" and u.hostname == URS:
            prepared_request.prepare_auth(self._urs_auth)


def session() -> requests.Session:
    """Download session with the URS login from ~/.netrc; raises unless the file is mode 0600, parses, and has an
    explicit `machine urs.earthdata.nasa.gov` entry (the `default` entry is not used) with non-empty login and
    password. Parser messages (which can quote file content) are never passed on."""
    path = pathlib.Path.home() / ".netrc"
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise PermissionError("~/.netrc must be mode 0600")
    try:
        a = netrc.netrc(str(path)).hosts.get(URS)
    except netrc.NetrcParseError:
        raise ValueError("~/.netrc could not be parsed") from None
    if not a or not a[0] or not a[2]:
        raise KeyError(f"~/.netrc has no machine {URS} entry with a login and a password")
    return _URSSession((a[0], a[2]))


def cmr_session() -> requests.Session:
    s = requests.Session()
    s.trust_env = False  # anonymous: never netrc
    return s


def clean_url(url: str) -> str:
    """url without query string / fragment (signed links, OAuth codes)."""
    return urlsplit(url)._replace(query="", fragment="").geturl()


def file_name(url: str) -> str:
    """Last path segment of the unsigned URL."""
    return pathlib.PurePosixPath(urlsplit(url).path).name


def redact(text: str) -> str:
    """Drop query strings (signed redirect URLs, OAuth codes) from a message."""
    return re.sub(r"\?\S*", "?<redacted>", str(text))  # up to whitespace: quotes inside a query do not stop it


def collection_start(concept_id, session=None) -> str:
    """First day (YYYY-MM-DD) of a CMR collection's temporal extent."""
    e = get_json(CMR_COLLECTIONS, {"concept_id": concept_id}, session=session or cmr_session())["feed"]["entry"]
    if len(e) != 1:
        raise FetchError(f"CMR collection {concept_id}: {len(e)} entries")
    return e[0]["time_start"][:10]


def _data_url(entry) -> str:
    """The one https data link of a granule; links ending .met (ECS metadata sidecar, e.g. CERES) are ignored."""
    urls = [x["href"] for x in entry.get("links", []) if x.get("rel") == DATA_REL and not x.get("inherited")
            and x["href"].startswith("https://") and not urlsplit(x["href"]).path.endswith(".met")]
    if len(urls) != 1:
        raise FetchError(f"granule {entry.get('title')}: {len(urls)} https data links {[clean_url(u) for u in urls]}")
    return urls[0]


def _search_once(concept_id, start, end, kw):
    """One complete CMR-Search-After paged search -> (entries, None), or (None, reason) on any incompleteness."""
    entries, hits, after, seen = [], None, None, set()
    while hits is None or len(entries) < hits:
        h = requests.structures.CaseInsensitiveDict()
        feed = get_json(CMR_GRANULES, {"collection_concept_id": concept_id, "page_size": PAGE_SIZE,
                                       "temporal": f"{start}T00:00:00Z,{end}T23:59:59Z", "sort_key": "start_date"},
                        headers_out=h, headers={"CMR-Search-After": after} if after else None, **kw)["feed"]["entry"]
        try:
            n = int(h["CMR-Hits"])
        except (KeyError, ValueError):
            return None, f"CMR-Hits header {h.get('CMR-Hits')!r}"
        if hits is not None and n != hits:
            return None, f"CMR-Hits changed {hits} -> {n}"
        hits = n
        if not feed and len(entries) < hits:
            return None, f"empty page after {len(entries)} of {hits} hits"
        entries += feed
        after = h.get("CMR-Search-After")
        if after and after in seen:
            return None, "repeated CMR-Search-After token"
        seen.add(after)
        if len(entries) < hits and not after:
            return None, f"no CMR-Search-After after {len(entries)} of {hits} hits"
    ids = {e["id"] for e in entries}
    if len(entries) != hits or len(ids) != hits:
        return None, f"{len(entries)} records, {len(ids)} unique granule ids != {hits} hits"
    return entries, None


def cmr_granules(concept_id, start, end, session=None, sleep=None, day_of=None, restarts=RETRIES) -> list[dict]:
    """All granules of a collection whose temporal range intersects days [start, end] (YYYY-MM-DD), every page
    read (CMR-Search-After paging). Any incompleteness (changed or missing CMR-Hits, a repeated search-after token,
    an empty page or no token before CMR-Hits records, unique granule ids != CMR-Hits) restarts the search, up to
    `restarts` searches, then FetchError; a partial list is never returned. Returns dicts (title, url, size_mb, day,
    id, updated, time_start, time_end), day = day_of(entry) if given (e.g. the nominal day in a MODIS title;
    MCD43C3 time_start is the start of its 16-day window, not the nominal day) else the date of time_start; days
    outside [start, end] are dropped. A granule is found only if its temporal range intersects [start, end]."""
    kw = {"session": session or cmr_session()} | ({"sleep": sleep} if sleep else {})
    for _ in range(restarts):
        entries, why = _search_once(concept_id, start, end, kw)
        if entries is not None:
            break
    else:
        raise FetchError(f"CMR {concept_id}: no complete search in {restarts} attempts ({why})")
    out = {}
    for e in entries:
        day = day_of(e) if day_of else e["time_start"][:10]
        if start <= day <= end:
            out[e["id"]] = {"title": e["title"], "url": _data_url(e), "size_mb": float(e.get("granule_size", "nan")),
                            "day": day, "id": e["id"], "updated": e.get("updated"),
                            "time_start": e["time_start"], "time_end": e.get("time_end")}
    return sorted(out.values(), key=lambda g: (g["day"], g["title"]))


def by_day(granules) -> dict[str, dict]:
    """day -> granule; two distinct granules on one day raise (titles, ids, and a production timestamp: the 13-digit
    title field ("produced"), else the CMR record's update time ("cmr updated", e.g. CERES: the granules.json entry
    carries no production time))."""
    def prod(g):
        m = re.search(r"\.(\d{13})(?:\.|$)", g["title"])
        return f"produced {m[1]}" if m else f"cmr updated {g.get('updated')}"
    out = {}
    for g in granules:
        if g["day"] in out:
            o = out[g["day"]]
            raise ValueError(f"two granules for {g['day']}: {o['title']} ({o['id']}, {prod(o)}) and "
                             f"{g['title']} ({g['id']}, {prod(g)})")
        out[g["day"]] = g
    return out


def fetch_granule(url, dest, session, validate=None, **kw):
    """Download with fresh sessions on HTTP 400/401/403 and redact query strings from errors.

    Retry sessions are local to this granule. The caller retains ownership of the initial session.
    """
    try:
        return _fetch_granule(url, dest, session, validate, **kw)
    except Exception as e:
        raise FetchError(redact(f"{type(e).__name__}: {e}")) from None


def _fetch_granule(url, dest, initial_session, validate, **kw):
    sleep = kw.get("sleep") or time.sleep
    for attempt in range(1, RETRIES + 1):
        with nullcontext(initial_session) if attempt == 1 else session() as current_session:
            try:
                return fetch(url, dest, session=current_session, validate=validate, **kw)
            except FetchError as e:
                # _common.fetch reports an immediate HTTP failure as "<url>: HTTP <status>".
                status = str(e).removeprefix(f"{url}: HTTP ")
                if status not in {"400", "401", "403"}:
                    raise
                if attempt == RETRIES:
                    raise FetchError(f"{e} after {attempt} attempts") from None
        sleep(_common._backoff(attempt - 1))


# ----------------------------------------------------------------------------- (time, cell) stores
ERA5_SHAPE = (721, 1440)
ERA5_STORE = "/burg/glab/projects/LandBench/raw/era5_land_hourly.zarr"
HDF4_MAGIC = b"\x0e\x03\x13\x01"
OK, ABSENT = 1, 2
CHECKED_ATTRS = ("_FillValue", "scale_factor", "add_offset", "valid_range")  # must be identical across granules
DAY_STATUS_NOTE = "0 unwritten, 1 ok, 2 granule absent after a complete CMR search (data = fill)"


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


def check_hdf4(path) -> None:
    with open(path, "rb") as f:
        if f.read(4) != HDF4_MAGIC:
            raise ValueError(f"{path}: not an HDF4 file")


def jsonable(v):
    if isinstance(v, bytes):
        return v.decode("latin-1")
    return v.tolist() if hasattr(v, "tolist") else v


def sds_record(fields) -> dict:
    """name -> dtype + CHECKED_ATTRS of every field read ((array, attrs) pairs): one fill/scale/dtype per field."""
    return {f: {"dtype": str(a.dtype), **{k: at.get(k) for k in CHECKED_ATTRS}} for f, (a, at) in fields.items()}


def check_sds(g, fields) -> None:
    """Granule fields must match the store's recorded source_sds."""
    for f, want in g.attrs["source_sds"].items():
        got = sds_record({f: fields[f]})[f]
        for k in want:
            if json.dumps(got[k]) != json.dumps(want[k]):
                raise ValueError(f"{f}: granule {k}={got[k]!r} != store {want[k]!r}")


def store_times(g) -> pd.DatetimeIndex:
    tv = g["time"]
    return pd.DatetimeIndex(xr.decode_cf(xr.Dataset({"time": ("time", tv[:], dict(tv.attrs))})).time.values)


def validate_store(path, times, coords: dict, key_attrs: dict, dtypes: dict):
    """Open an existing store (r+, never created here); raises unless key_attrs, every per-cell coordinate (coords:
    name -> expected array, incl. cell_index, lat, lon), the time axis and every (time, cell) array in dtypes plus
    day_status have the requested shape, 1-step chunks and dtype."""
    g = zarr.open_group(path, mode="r+")
    cells = coords["cell_index"]
    if not (all(g.attrs.get(k) == v for k, v in key_attrs.items())
            and all(np.array_equal(g[k][:], v) for k, v in coords.items())
            and store_times(g).equals(pd.DatetimeIndex(times))):
        raise ValueError(f"existing store {path} does not match the requested product / fields / cells / time axis")
    tc, one = ((len(times), len(cells)), (1, len(cells))), ((len(times),), (1,))
    want = {**{f: (*tc, str(np.dtype(d))) for f, d in dtypes.items()}, "day_status": (*one, "uint8")}
    for name, w in want.items():
        a = g[name]
        if (a.shape, a.chunks, str(a.dtype)) != w:
            raise ValueError(f"existing store {path}: {name} shape/chunks/dtype {(a.shape, a.chunks, str(a.dtype))} != {w}")
    return g


def publish_store(path, times, coords: dict, attrs: dict, arrays: dict) -> bool:
    """Build an empty (time, cell) store (coords: name -> per-cell array; arrays: name -> (dtype, fill, attrs);
    1 time step per chunk; day_status 0) in a temp dir and rename it to path. False if the rename failed because
    another job published path first (rename errno ENOTEMPTY / EEXIST); any other failure re-raises (the temp dir is
    removed either way)."""
    path = pathlib.Path(path)
    n = len(next(iter(coords.values())))
    tmpl = xr.Dataset(coords={"time": pd.DatetimeIndex(times), **{k: ("cell", v) for k, v in coords.items()}})
    tmpl.attrs.update({**attrs, "day_status": DAY_STATUS_NOTE, "git_sha": git_sha(), "created_utc": utcnow()})
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    try:
        tmpl.to_zarr(tmp, mode="w-", consolidated=False)
        g = zarr.open_group(tmp)
        for name, (dtype, fill, at) in arrays.items():
            g.create_array(name, shape=(len(times), n), chunks=(1, n), dtype=dtype, fill_value=fill,
                           dimension_names=("time", "cell"), attributes=at)
        g.create_array("day_status", shape=(len(times),), chunks=(1,), dtype="u1", fill_value=0,
                       dimension_names=("time",))
        try:
            os.rename(tmp, path)
        except OSError as e:
            if e.errno in (errno.ENOTEMPTY, errno.EEXIST):
                return False  # another job published path first (temp removed below)
            raise
        return True
    finally:  # any outcome but success: the temp store never survives
        shutil.rmtree(tmp, ignore_errors=True)


def read_first(by, times, start, end, *, label, raw_dir, session, validate, read):
    """Fetch and read (read(raw, day)) the first granule on a store day, to initialise a store; an unreadable one is
    evicted (the fill loop later reuses the cached file for that day)."""
    days = [d for d in pd.DatetimeIndex(times).strftime("%Y-%m-%d") if d in by]
    if not days:
        raise ValueError(f"no {label} granule on a store day in {start}..{end} to initialise the store")
    gr = by[days[0]]
    raw = fetch_granule(gr["url"], raw_dir / file_name(gr["url"]), session, validate=validate)
    try:
        return read(raw, days[0])
    except Exception:
        raw.unlink(missing_ok=True)
        raise


def fill_steps(g, by, start, end, *, label, concept, n_searched, raw_dir, prov_dir, session, validate, read, write,
               absent, keep_raw=False) -> dict:
    """Fill the time steps of store group g inside [start, end]. Status 1 steps are skipped (their leftover raw file,
    named in their provenance, is deleted unless keep_raw); a status 2 step is set to 0 before it is rewritten.
    No granule for the day: absent(k) writes fill, provenance records the search, status 2. Else: fetch (validate)
    -> data = read(raw, day) (a failure evicts the raw file) -> write(k, data) (a failure keeps it) -> provenance ->
    status 1 -> raw deleted unless keep_raw. Returns {"ok", "absent"} day lists."""
    t = store_times(g)
    status, done = g["day_status"], {"ok": [], "absent": []}
    prov_dir.mkdir(parents=True, exist_ok=True)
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
            absent(k)
            write_atomic(prov_dir / f"{day}.json", json.dumps({
                "day": day, "status": "absent", "concept_id": concept, "cmr_search": [start, end],
                "cmr_granules_in_search": n_searched, "searched_utc": utcnow(), "git_sha": git_sha()}))
            status[k] = ABSENT
            done["absent"].append(day)
            print(f"ABSENT {label} {day}", flush=True)
            continue
        raw = fetch_granule(gr["url"], raw_dir / file_name(gr["url"]), session, validate=validate)
        try:
            data = read(raw, day)
        except Exception:
            raw.unlink(missing_ok=True)  # unreadable / mismatching granule: never kept in the raw cache
            raise
        write(k, data)
        write_atomic(prov_dir / f"{day}.json", json.dumps(file_entry(
            raw, clean_url(gr["url"]), day=day, status="ok", granule_id=gr["id"], title=gr["title"],
            updated=gr["updated"], time_start=gr["time_start"], time_end=gr["time_end"])))
        status[k] = OK
        if not keep_raw:
            raw.unlink()
        done["ok"].append(day)
        print(f"OK {label} {day} {gr['title']}", flush=True)
    return done
