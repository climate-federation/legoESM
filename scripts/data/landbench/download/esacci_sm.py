"""ESA CCI Soil Moisture COMBINED v09.2 daily L3S files (CEDA, anonymous HTTPS), 2000-2023.
COMBINED is the un-gap-filled product (voted). <=4 concurrent connections to the one host.
Every file (new or existing) must pass validate_nc, else it is deleted and refetched.
Run: esacci_sm.py --out DIR [--start-year 2000 --end-year 2023] [--limit N]; exits 1 listing any failed day."""
from __future__ import annotations

import argparse
import datetime as dt
import pathlib
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from _common import MAX_CONN_PER_HOST, FetchError, fetch, file_entry, read_manifest_rows, write_manifest  # noqa: E402

BASE = "https://dap.ceda.ac.uk/neodc/esacci/soil_moisture/data/daily_files/COMBINED/v09.2"
VERSION = "COMBINED v09.2"


HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
SM_SHAPE = (1, 720, 1440)


_NC_LOCK = threading.Lock()  # HDF5 is not thread-safe: concurrent opens in run()'s pool segfault


def validate_nc(path) -> None:
    """No server checksum exists: file must start with the HDF5 signature and open as netCDF with `sm` of shape
    (1, 720, 1440) (header read only). Raises otherwise."""
    import xarray as xr
    with open(path, "rb") as f:
        if f.read(8) != HDF5_MAGIC:
            raise ValueError(f"{path}: not HDF5/netCDF4")
    with _NC_LOCK, xr.open_dataset(path) as ds:
        if tuple(ds["sm"].shape) != SM_SHAPE:
            raise ValueError(f"{path}: sm shape {ds['sm'].shape} != {SM_SHAPE}")


def day_url(d: dt.date) -> str:
    return f"{BASE}/{d:%Y}/ESACCI-SOILMOISTURE-L3S-SSMV-COMBINED-{d:%Y%m%d}000000-fv09.2.nc"


def days(y0: int, y1: int):
    d = dt.date(y0, 1, 1)
    while d <= dt.date(y1, 12, 31):
        yield d
        d += dt.timedelta(days=1)


def run(out, y0=2000, y1=2023, limit=None, threads=MAX_CONN_PER_HOST, session=None) -> int:
    out = pathlib.Path(out)
    todo = list(days(y0, y1))[:limit]
    prev = read_manifest_rows(out)

    def one(d):
        url = day_url(d)
        try:
            p = fetch(url, out / str(d.year) / url.rsplit("/", 1)[1], validate=validate_nc, session=session)
            return p, url, None
        except FetchError as e:
            return None, url, str(e)

    with ThreadPoolExecutor(min(threads, MAX_CONN_PER_HOST)) as ex:
        res = list(ex.map(one, todo))
    files = [file_entry(p, u, prev.get(p.name)) for p, u, e in res if p]
    failed = [{"url": u, "error": e} for p, u, e in res if not p]
    write_manifest(out, "esacci_sm", VERSION, files, doi="10.5285/ESACCI-SOILMOISTURE (ESA CCI SM v09.2)",
                   period=[y0, y1], n_expected=len(todo), failed=failed)
    for f in failed:
        print("FAILED", f["url"], f["error"], file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", required=True)
    a.add_argument("--start-year", type=int, default=2000)
    a.add_argument("--end-year", type=int, default=2023)
    a.add_argument("--limit", type=int)
    a.add_argument("--threads", type=int, default=MAX_CONN_PER_HOST)
    x = a.parse_args()
    sys.exit(run(x.out, x.start_year, x.end_year, x.limit, x.threads))
