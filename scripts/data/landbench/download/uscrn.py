"""USCRN daily01 (NOAA NCEI, anonymous HTTPS, public domain): one text file per station-year, 2000..2023, every
column as served (incl. SOIL_MOISTURE_{5,10,20,50,100}_DAILY in m3/m3, -99/-9999 missing sentinels, no conversion,
no gap-filling) plus HEADERS.txt and README.txt. The per-year directory index gives each file's size (verified by fetch).
Output: <out>/<year>/CRND0103-<year>-<ST>_<name>.txt, <out>/HEADERS.txt, README.txt, manifest.json.
Run: uscrn.py --out DIR [--start-year 2000] [--end-year 2023] [--limit N]   (--limit = files per year, smoke test)"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import FetchError, fetch, file_entry, read_manifest_rows, write_manifest  # noqa: E402

BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01"
START, END = 2000, 2023
_ROW = re.compile(r'<a href="(CRND0103-\d{4}-[^"/]+\.txt)">.*?<td align="right">\s*(\d+)\s*</td>', re.S)


def parse_index(html: str) -> list[tuple[str, int]]:
    return [(m[1], int(m[2])) for m in _ROW.finditer(html)]


def run(out, start=START, end=END, limit=None, session=None) -> int:
    out = pathlib.Path(out)
    prev = read_manifest_rows(out)
    files = []
    for name in ("HEADERS.txt", "README.txt"):
        files.append(file_entry(p := fetch(f"{BASE}/{name}", out / name, session=session), f"{BASE}/{name}", prev.get(p.name)))
    for year in range(start, end + 1):
        idx = out / f"_index_{year}.html"
        idx.unlink(missing_ok=True)  # listing is always re-read; kept afterwards as provenance of what was requested
        fetch(f"{BASE}/{year}/", idx, session=session)
        rows = parse_index(idx.read_text())
        if not rows:
            raise FetchError(f"{BASE}/{year}/: no CRND0103 files in directory index")
        for name, size in rows[:limit]:
            url = f"{BASE}/{year}/{name}"
            p = fetch(url, out / str(year) / name, expect_bytes=size, session=session)
            files.append(file_entry(p, url, prev.get(f"{year}/{name}"), year=year))
            files[-1]["file"] = f"{year}/{name}"
    write_manifest(out, "uscrn", "daily01 (live directory listing)", files, start_year=start, end_year=end,
                   note="files as served; -99/-9999 sentinels and flags untouched; soil moisture m3/m3")
    return 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--start-year", type=int, default=START)
    a.add_argument("--end-year", type=int, default=END)
    a.add_argument("--limit", type=int)
    x = a.parse_args()
    sys.exit(run(x.out, x.start_year, x.end_year, x.limit))
