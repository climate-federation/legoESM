"""USCRN daily01 (NOAA NCEI, anonymous HTTPS, public domain): one text file per station-year, 2000..2023, every
column as served (incl. SOIL_MOISTURE_{5,10,20,50,100}_DAILY in m3/m3, -99/-9999 missing sentinels, no conversion,
no gap-filling) plus HEADERS.txt and README.txt. The per-year directory index gives each file's size (verified by fetch).
Years before the first with files (network starts ~2001) are listed as years_without_files in the manifest;
a missing/empty year after that is an error.
Output: <out>/<year>/CRND0103-<year>-<ST>_<name>.txt, <out>/HEADERS.txt, README.txt, manifest.json.
Run: uscrn.py --out DIR [--start-year 2000] [--end-year 2023] [--limit N]   (--limit = files per year, smoke test)"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import FetchError, fetch, file_entry, get_json, read_manifest_rows, write_manifest  # noqa: E402

BASE = "https://www.ncei.noaa.gov/pub/data/uscrn/products/daily01"
START, END = 2000, 2023
_DATA = re.compile(r"CRND0103-\d{4}-[^/]+\.txt")


def parse_index(html: str) -> list[tuple[str, int]]:
    """(name, bytes) per data row of an Apache index; each row parsed alone. A data link without a numeric size
    cell, a row with several links, or a listing without its closing </table> (truncated) raises FetchError."""
    if "</table>" not in html:
        raise FetchError("directory index truncated (no closing </table>)")
    out = []
    for row in re.findall(r"<tr>(.*?)</tr>", html, re.S):
        links = re.findall(r'<a href="([^"]*)"', row)
        data = [l for l in links if _DATA.fullmatch(l)]
        if not data:
            continue
        cells = re.findall(r"<td[^>]*>(.*?)</td>", row, re.S)
        if len(links) != 1 or len(cells) < 3 or not cells[2].strip().isdigit():
            raise FetchError(f"unparseable index row for {data[0]}: {row.strip()[:200]!r}")
        out.append((data[0], int(cells[2].strip())))
    n_links = len(re.findall(r'<a href="CRND0103-\d{4}-[^/"]+\.txt"', html))
    if n_links != len(out):  # e.g. a data row missing its </tr>
        raise FetchError(f"directory index: {n_links} data links but {len(out)} parsed rows")
    return out


def run(out, start=START, end=END, limit=None, session=None) -> int:
    out = pathlib.Path(out)
    prev = read_manifest_rows(out)
    files, no_files, files_seen = [], [], False
    for name in ("HEADERS.txt", "README.txt"):
        files.append(file_entry(p := fetch(f"{BASE}/{name}", out / name, session=session), f"{BASE}/{name}", prev.get(p.name)))
    for year in range(start, end + 1):
        try:  # index has no Content-Length, hence text GET
            rows = parse_index(get_json(f"{BASE}/{year}/", session=session, as_text=True))
        except FetchError as e:
            if "HTTP 404" not in str(e):
                raise
            rows = []
        if not rows:
            if files_seen:
                raise FetchError(f"{BASE}/{year}/: no CRND0103 files after earlier years had some")
            no_files.append(year)  # network not yet running (starts ~2001); only allowed before the first year with files
            continue
        files_seen = True
        for name, size in rows[:limit]:
            url = f"{BASE}/{year}/{name}"
            p = fetch(url, out / str(year) / name, expect_bytes=size, session=session)
            files.append(file_entry(p, url, prev.get(f"{year}/{name}"), year=year))
            files[-1]["file"] = f"{year}/{name}"
    if not files_seen:
        raise FetchError(f"{BASE}: no CRND0103 files in any year {start}-{end}")
    write_manifest(out, "uscrn", "daily01 (live directory listing)", files, start_year=start, end_year=end, years_without_files=no_files,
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
