"""Shared NASA Earthdata helpers for LandBench: complete CMR granule search (anonymous) and authenticated
granule download. The Earthdata login is read by requests from ~/.netrc only (a Session with trust_env
re-applies netrc auth for urs.earthdata.nasa.gov when a data host redirects there); it is never passed,
printed or stored here. Imported by the sibling download scripts."""
from __future__ import annotations

import re

import requests

from _common import FetchError, fetch, get_json

CMR_GRANULES = "https://cmr.earthdata.nasa.gov/search/granules.json"
CMR_COLLECTIONS = "https://cmr.earthdata.nasa.gov/search/collections.json"
PAGE_SIZE = 2000
DATA_REL = "http://esipfed.org/ns/fedsearch/1.1/data#"


def session() -> requests.Session:
    s = requests.Session()
    s.trust_env = True  # netrc auth for urs.earthdata.nasa.gov, also on redirects (requests rebuild_auth)
    return s


def redact(text: str) -> str:
    """Drop query strings (signed redirect URLs, OAuth codes) from a message."""
    return re.sub(r"\?[^\s'\"]*", "?<redacted>", str(text))


def collection_start(concept_id, session=None) -> str:
    """First day (YYYY-MM-DD) of a CMR collection's temporal extent."""
    e = get_json(CMR_COLLECTIONS, {"concept_id": concept_id}, session=session)["feed"]["entry"]
    if len(e) != 1:
        raise FetchError(f"CMR collection {concept_id}: {len(e)} entries")
    return e[0]["time_start"][:10]


def _data_url(entry) -> str:
    urls = [x["href"] for x in entry.get("links", []) if x.get("rel") == DATA_REL and not x.get("inherited")
            and x["href"].startswith("https://")]
    if len(urls) != 1:
        raise FetchError(f"granule {entry.get('title')}: {len(urls)} https data links {urls}")
    return urls[0]


def cmr_granules(concept_id, start, end, session=None, sleep=None, day_of=None) -> list[dict]:
    """All granules of a collection whose temporal range intersects days [start, end] (YYYY-MM-DD), every page
    read (CMR-Search-After paging); raises FetchError unless the number of entries equals CMR-Hits. Repeated search records of one
    granule id are collapsed. Returns dicts (title, url, size_mb, day, id, updated, time_start, time_end), day =
    day_of(entry) if given (e.g. the nominal day in a MODIS title; MCD43C3 time_start is the start of its 16-day
    window, not the nominal day) else the date of time_start; days outside [start, end] are dropped. A granule is
    found only if its temporal range intersects [start, end]."""
    kw = {"session": session} | ({"sleep": sleep} if sleep else {})
    entries, hits, after = [], None, None
    while hits is None or len(entries) < hits:
        h = requests.structures.CaseInsensitiveDict()
        feed = get_json(CMR_GRANULES, {"collection_concept_id": concept_id, "page_size": PAGE_SIZE,
                                       "temporal": f"{start}T00:00:00Z,{end}T23:59:59Z", "sort_key": "start_date"},
                        headers_out=h, headers={"CMR-Search-After": after} if after else None, **kw)["feed"]["entry"]
        hits = int(h["CMR-Hits"])
        if not feed and len(entries) < hits:
            raise FetchError(f"CMR {concept_id}: empty page after {len(entries)} of {hits} hits")
        entries += feed
        after = h.get("CMR-Search-After")
        if len(entries) < hits and not after:
            raise FetchError(f"CMR {concept_id}: no CMR-Search-After after {len(entries)} of {hits} hits")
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
    """day -> granule; two distinct granules on one day raise (titles, ids, update times listed)."""
    out = {}
    for g in granules:
        if g["day"] in out:
            o = out[g["day"]]
            raise ValueError(f"two granules for {g['day']}: {o['title']} ({o['id']}, {o['updated']}) and "
                             f"{g['title']} ({g['id']}, {g['updated']})")
        out[g["day"]] = g
    return out


def fetch_granule(url, dest, session, validate=None, **kw):
    """_common.fetch with an Earthdata session; any error message is redacted of query strings."""
    try:
        return fetch(url, dest, session=session, validate=validate, **kw)
    except FetchError as e:
        raise FetchError(redact(e)) from None
