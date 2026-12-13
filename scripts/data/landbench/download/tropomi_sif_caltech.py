"""Ungridded TROPOMI SIF 740 nm (Koehler), CaltechDATA record 8hm1f-w5492 (DOI 10.22002/D1.1347, CC0).
The record holds 4 tar.gz archives (2018-2019, 2020, 2021, 2022; NO 2023), 181.6 GB total as of 2026-12-13.
--probe only Range-reads the first bytes of each selected archive (gzip magic + size check), downloads nothing.
Run: tropomi_sif_caltech.py --out DIR [--years Y ...] [--probe] [--allow-large]"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

import requests

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import USER_AGENT, FetchError, fetch, file_entry, get_json, read_manifest_rows, write_manifest  # noqa: E402

API = "https://data.caltech.edu/api/records/8hm1f-w5492"
GZIP_MAGIC = b"\x1f\x8b"


def archive_years(key: str) -> set[int]:
    m = re.search(r"_(\d{4})(?:-(\d{4}))?\.tar\.gz$", key)
    return set(range(int(m[1]), int(m[2] or m[1]) + 1)) if m else set()


def select(entries: dict, years) -> list[dict]:
    return [e for k, e in sorted(entries.items()) if not years or archive_years(k) & set(years)]


def probe(e, session) -> dict:
    r = session.get(e["links"]["content"], headers={"Range": "bytes=0-1023", "Accept-Encoding": "identity",
                                                    "User-Agent": USER_AGENT}, timeout=60)
    ok = r.status_code in (200, 206) and r.content[:2] == GZIP_MAGIC
    if not ok:
        raise FetchError(f"{e['key']}: probe HTTP {r.status_code}, first bytes {r.content[:4]!r}")
    return {"key": e["key"], "size": e["size"], "gzip_magic": True, "status": r.status_code}


def run(out, years=None, do_probe=False, allow_large=False, session=None) -> int:
    out = pathlib.Path(out)
    session = session or requests.Session()
    rec = get_json(API, session=session)
    sel = select(rec["files"]["entries"], years)
    if do_probe:
        for e in sel:
            print(probe(e, session))
        return 0
    total = sum(e["size"] for e in sel)
    if total > 60e9 and not allow_large:
        raise SystemExit(f"selection is {total / 1e9:.1f} GB; pass --allow-large to download")
    prev = read_manifest_rows(out)
    files = []
    for e in sel:
        md5 = e["checksum"].partition(":")[2]
        p = fetch(e["links"]["content"], out / e["key"], expect_bytes=e["size"], md5=md5, session=session)
        files.append(file_entry(p, e["links"]["content"], prev.get(p.name), caltech_md5=md5))
    write_manifest(out, "tropomi_sif_caltech", f"v{rec['metadata'].get('version')}", files,
                   doi="10.22002/D1.1347", record="8hm1f-w5492", license="CC0", years_in_record="2018-2022")
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--years", type=int, nargs="*")
    a.add_argument("--probe", action="store_true")
    a.add_argument("--allow-large", action="store_true")
    x = a.parse_args()
    sys.exit(run(x.out, x.years, x.probe, x.allow_large))
