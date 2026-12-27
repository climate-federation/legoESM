"""Caravan v1.6 (Zenodo record 15529786, DOI 10.5281/zenodo.15529786): Caravan-nc.tar.gz + Caravan-code.zip.
--source grdc_caravan: GRDC-Caravan extension (Zenodo 15349031, CC-BY-4.0), default file GRDC_Caravan_extension_nc.zip only.
File sizes and md5 come from the Zenodo API and are verified by fetch; sha256 is recorded in the manifest.
Run: caravan.py --out DIR [--source caravan|grdc_caravan] [--only FILENAME ...]"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import FetchError, fetch, file_entry, get_json, read_manifest_rows, write_manifest  # noqa: E402

SOURCES = {"caravan": ("15529786", None), "grdc_caravan": ("15349031", ["GRDC_Caravan_extension_nc.zip"])}


def run(out, only=None, session=None, source="caravan") -> int:
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}; expected one of {sorted(SOURCES)}")
    record, default_only = SOURCES[source]
    only = only or default_only
    out = pathlib.Path(out)
    rec = get_json(f"https://zenodo.org/api/records/{record}", session=session)
    prev = read_manifest_rows(out)
    files = []
    absent = sorted(set(only or ()) - {f["key"] for f in rec["files"]})
    if absent:
        raise FetchError(f"record {record} has no file(s) {absent}; has {[f['key'] for f in rec['files']]}")
    for f in rec["files"]:
        if only and f["key"] not in only:
            continue
        algo, _, md5 = f["checksum"].partition(":")
        if algo != "md5":
            raise ValueError(f"unexpected Zenodo checksum {f['checksum']!r}")
        url = f["links"]["self"]
        p = fetch(url, out / f["key"], expect_bytes=f["size"], md5=md5, session=session)
        files.append(file_entry(p, url, prev.get(p.name), zenodo_md5=md5))
    write_manifest(out, source, f"v{rec['metadata']['version']}", files, doi=rec["doi"], record=record)
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--only", nargs="*")
    a.add_argument("--source", default="caravan", choices=sorted(SOURCES))
    x = a.parse_args()
    sys.exit(run(x.out, x.only, source=x.source))
