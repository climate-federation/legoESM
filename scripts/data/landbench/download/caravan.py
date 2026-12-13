"""Caravan v1.6 (Zenodo record 15529786, DOI 10.5281/zenodo.15529786): Caravan-nc.tar.gz + Caravan-code.zip.
File sizes and md5 come from the Zenodo API and are verified by fetch; sha256 is recorded in the manifest.
Run: caravan.py --out DIR [--only FILENAME ...]"""
from __future__ import annotations

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import fetch, file_entry, get_json, read_manifest_rows, write_manifest  # noqa: E402

RECORD = "15529786"
API = f"https://zenodo.org/api/records/{RECORD}"


def run(out, only=None, session=None) -> int:
    out = pathlib.Path(out)
    rec = get_json(API, session=session)
    prev = read_manifest_rows(out)
    files = []
    for f in rec["files"]:
        if only and f["key"] not in only:
            continue
        algo, _, md5 = f["checksum"].partition(":")
        if algo != "md5":
            raise ValueError(f"unexpected Zenodo checksum {f['checksum']!r}")
        url = f["links"]["self"]
        p = fetch(url, out / f["key"], expect_bytes=f["size"], md5=md5, session=session)
        files.append(file_entry(p, url, prev.get(p.name), zenodo_md5=md5))
    write_manifest(out, "caravan", f"v{rec['metadata']['version']}", files, doi=rec["doi"], record=RECORD)
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--only", nargs="*")
    x = a.parse_args()
    sys.exit(run(x.out, x.only))
