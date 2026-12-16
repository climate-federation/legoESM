"""Shared NASA Earthdata helpers for LandBench: complete CMR granule search (anonymous) and authenticated
granule download. CMR is searched with an anonymous session (no netrc, no env). The download session reads the
Earthdata login from ~/.netrc only (mode 0600 required; the NETRC env var is ignored) and sends it only on
requests to https://urs.earthdata.nasa.gov (a data host redirects there for login); it is never printed or stored.
Imported by the sibling download scripts."""
from __future__ import annotations

import netrc
import pathlib
import re
import stat
from urllib.parse import urlsplit

import requests

from _common import RETRIES, FetchError, fetch, get_json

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
    """Download session with the URS login from ~/.netrc; raises unless the file is mode 0600 and has the URS entry."""
    path = pathlib.Path.home() / ".netrc"
    if stat.S_IMODE(path.stat().st_mode) != 0o600:
        raise PermissionError("~/.netrc must be mode 0600")
    a = netrc.netrc(str(path)).authenticators(URS)
    if not a:
        raise KeyError(f"~/.netrc has no machine {URS}")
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
    return re.sub(r"\?[^\s'\"]*", "?<redacted>", str(text))


def collection_start(concept_id, session=None) -> str:
    """First day (YYYY-MM-DD) of a CMR collection's temporal extent."""
    e = get_json(CMR_COLLECTIONS, {"concept_id": concept_id}, session=session or cmr_session())["feed"]["entry"]
    if len(e) != 1:
        raise FetchError(f"CMR collection {concept_id}: {len(e)} entries")
    return e[0]["time_start"][:10]


def _data_url(entry) -> str:
    urls = [x["href"] for x in entry.get("links", []) if x.get("rel") == DATA_REL and not x.get("inherited")
            and x["href"].startswith("https://")]
    if len(urls) != 1:
        raise FetchError(redact(f"granule {entry.get('title')}: {len(urls)} https data links {urls}"))
    return urls[0]


def cmr_granules(concept_id, start, end, session=None, sleep=None, day_of=None, restarts=RETRIES) -> list[dict]:
    """All granules of a collection whose temporal range intersects days [start, end] (YYYY-MM-DD), every page
    read (CMR-Search-After paging). A CMR-Hits total that changes between pages or a repeated search-after token
    restarts the search (up to `restarts` times, then FetchError); raises unless the entries equal CMR-Hits. Repeated search records of one
    granule id are collapsed. Returns dicts (title, url, size_mb, day, id, updated, time_start, time_end), day =
    day_of(entry) if given (e.g. the nominal day in a MODIS title; MCD43C3 time_start is the start of its 16-day
    window, not the nominal day) else the date of time_start; days outside [start, end] are dropped. A granule is
    found only if its temporal range intersects [start, end]."""
    kw = {"session": session or cmr_session()} | ({"sleep": sleep} if sleep else {})
    for _ in range(restarts):
        entries, hits, after, seen, why = [], None, None, set(), None
        while hits is None or len(entries) < hits:
            h = requests.structures.CaseInsensitiveDict()
            feed = get_json(CMR_GRANULES, {"collection_concept_id": concept_id, "page_size": PAGE_SIZE,
                                           "temporal": f"{start}T00:00:00Z,{end}T23:59:59Z", "sort_key": "start_date"},
                            headers_out=h, headers={"CMR-Search-After": after} if after else None, **kw)["feed"]["entry"]
            n = int(h["CMR-Hits"])
            if hits is not None and n != hits:
                why = f"CMR-Hits changed {hits} -> {n}"
                break
            hits = n
            if not feed and len(entries) < hits:
                raise FetchError(f"CMR {concept_id}: empty page after {len(entries)} of {hits} hits")
            entries += feed
            after = h.get("CMR-Search-After")
            if len(entries) < hits and not after:
                raise FetchError(f"CMR {concept_id}: no CMR-Search-After after {len(entries)} of {hits} hits")
            if len(entries) < hits and after in seen:
                why = "repeated CMR-Search-After token"
                break
            seen.add(after)
        if why is None:
            break
    else:
        raise FetchError(f"CMR {concept_id}: no complete search in {restarts} attempts ({why})")
    if len(entries) != hits:
        raise FetchError(f"CMR {concept_id}: {len(entries)} entries != {hits} hits")
    out = {}
    for e in entries:
        day = day_of(e) if day_of else e["time_start"][:10]
        if start <= day <= end:
            out[e["id"]] = {"title": e["title"], "url": _data_url(e), "size_mb": float(e.get("granule_size", "nan")),
                            "day": day, "id": e["id"], "updated": e.get("updated"),
                            "time_start": e["time_start"], "time_end": e.get("time_end")}
    return sorted(out.values(), key=lambda g: (g["day"], g["title"]))


def by_day(granules) -> dict[str, dict]:
    """day -> granule; two distinct granules on one day raise (titles, ids, production timestamps = the 13-digit
    title field, '-' if none)."""
    def prod(t):
        m = re.search(r"\.(\d{13})(?:\.|$)", t)
        return m[1] if m else "-"
    out = {}
    for g in granules:
        if g["day"] in out:
            o = out[g["day"]]
            raise ValueError(f"two granules for {g['day']}: {o['title']} ({o['id']}, produced {prod(o['title'])}) and "
                             f"{g['title']} ({g['id']}, produced {prod(g['title'])})")
        out[g["day"]] = g
    return out


def fetch_granule(url, dest, session, validate=None, **kw):
    """_common.fetch with an Earthdata session; any error becomes a FetchError redacted of query strings."""
    try:
        return fetch(url, dest, session=session, validate=validate, **kw)
    except Exception as e:
        raise FetchError(redact(f"{type(e).__name__}: {e}")) from None
