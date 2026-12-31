"""Daily ORAS5 at all 75 depths, coarsened to the 1-degree lat-lon ocean grid (ocean WB data).

Source: CMEMS ``cmems_mod_glo_phy-all_my_0.25deg_P1D-m``, the ORAS5 member (``*_oras``), 0.25 deg.
One call = one month: eight ``copernicusmarine subset`` requests (one per variable, all depths)
into a transient raw directory, then one ``.npy`` per day on the model's tracer grid, then the raw
month is deleted and a ``DONE`` marker is written once every day file of the month validates.

Horizontal remap: first-order conservative, NaN-aware
(``legoesm.grids.regridding.conservative_regrid_latlon``: source-cell-area-weighted mean over
the overlapping 0.25 deg cells, renormalised over the finite ones, NaN where none) onto the
model's cell centres: lat -89.5..89.5 (S->N), lon 0..359.  The earlier S2S block remap averaged
the four source points in [c - 0.5, c + 0.5) of each centre c, i.e. it placed each value 0.125
deg west and south of the cell it was stored at; ``meta.json`` ``remap`` tells the two apart
and the trainer refuses the old one.

Day file: float32 (304, 180, 360) = thetao, so, uo, vo at 75 levels (variable axis slowest), then
zos, mlotst, siconc, sithick.  NaN on land.  Velocities stay cell-centre means; C-grid faces are
the loader's job.  ``meta.json`` in the store records depths, grid and channel names.

Run with the repo's python (legoesm + xarray); ``--client`` is the ``copernicusmarine`` CLI:
    python download_oras5_cmems_l75.py MONTH_INDEX --out DIR --raw DIR --client PATH
MONTH_INDEX counts months from 1993-01.
"""
import argparse
import calendar
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from legoesm.grids.regridding import conservative_regrid_latlon
from legoesm.training.oras5_ocean import REMAP

DATASET = "cmems_mod_glo_phy-all_my_0.25deg_P1D-m"
MEMBER = "oras"
VARS_3D = ("thetao", "so", "uo", "vo")
VARS_2D = ("zos", "mlotst", "siconc", "sithick")
NLEV, NLAT, NLON = 75, 180, 360
NCHAN = len(VARS_3D) * NLEV + len(VARS_2D)
LAT0, LON0 = -89.5, 0.0                  # model tracer centres: row 0 = 89.5S, col 0 = 0E


def channel_names(depths):
    return [f"{v}_{z:.4f}" for v in VARS_3D for z in depths] + list(VARS_2D)


def month_span(index):
    y, m = 1993 + index // 12, index % 12 + 1
    return f"{y}-{m:02d}-01", f"{y}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"


def fetch(var, start, end, raw, client):
    out = raw / f"{var}.nc"
    if not out.exists():
        cmd = [client, "subset", "-i", DATASET, "-t", start, "-T", end, "-v", f"{var}_{MEMBER}",
               "-o", str(raw), "-f", f"{var}_part.nc", "--overwrite"]   # no -z: all depths
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        (raw / f"{var}_part.nc").rename(out)
    return out


LAT_C = LAT0 + np.arange(NLAT, dtype=np.float64)
LON_C = LON0 + np.arange(NLON, dtype=np.float64)


def remap(x, src_lat, src_lon):
    """``(..., lat, lon)`` native -> ``(..., 180, 360)`` on the model centres (conservative)."""
    x = np.asarray(x, np.float64)
    flat = np.moveaxis(x.reshape(-1, *x.shape[-2:]), 0, -1)          # (lat, lon, L)
    out = conservative_regrid_latlon(flat, src_lat, src_lon, LAT_C, LON_C)
    return np.moveaxis(out, -1, 0).reshape(*x.shape[:-2], NLAT, NLON)


def day_stack(ds3, ds2, it, src_lat, src_lon):
    """One day of the raw month -> (304, 180, 360) float32 on the model grid."""
    out = []
    for v in VARS_3D:
        x = ds3[v][f"{v}_{MEMBER}"].isel(time=it).transpose("depth", "latitude", "longitude").values
        assert x.shape[0] == NLEV, (v, x.shape)
        out.append(remap(x, src_lat, src_lon))
    for v in VARS_2D:
        x = ds2[v][f"{v}_{MEMBER}"].isel(time=it)
        x = x.isel(depth=0) if "depth" in x.dims else x
        out.append(remap(x.transpose("latitude", "longitude").values, src_lat, src_lon)[None])
    a = np.concatenate(out, 0).astype(np.float32)
    assert a.shape == (NCHAN, NLAT, NLON), a.shape
    return a


def done_ok(path):
    try:
        a = np.load(path, mmap_mode="r")
    except (OSError, ValueError):
        return False
    return (a.shape == (NCHAN, NLAT, NLON) and a.dtype == np.float32
            and bool(np.isfinite(a[0]).any()))          # an all-NaN day is not done


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("month", type=int)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--raw", required=True, type=Path)
    p.add_argument("--client", default="copernicusmarine")
    a = p.parse_args(argv)

    import pandas as pd
    import xarray as xr
    def git(*args):
        r = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(Path(__file__).parent), *args],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"git {' '.join(args)} failed: {r.stderr.strip()}")
        return r.stdout.strip()
    sha, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain"))
    built_by = {"git_sha": sha, "git_dirty": dirty, "script": "scripts/data/download_oras5_cmems_l75.py",
                "argv": list(sys.argv[1:] if argv is None else argv), "dataset": DATASET, "member": MEMBER}
    start, end = month_span(a.month)
    days = pd.date_range(start, end, freq="D")
    a.out.mkdir(parents=True, exist_ok=True)
    marker = a.out / "done" / f"{start[:7]}.DONE"
    meta = a.out / "meta.json"
    if meta.exists():
        if json.loads(meta.read_text()).get("remap") != REMAP:
            raise SystemExit(f"{a.out} was built with another remap; use a new --out")
    elif any(a.out.glob("*.npy")):
        raise SystemExit(f"{a.out} holds day files but no meta.json; use a new --out")
    if marker.exists():
        if (a.out / "meta.json").exists() and all(
                done_ok(a.out / f"{t.date()}.npy") for t in days):
            print(f"{start[:7]} already done", flush=True)
            return
        marker.unlink()                      # a day file went missing/bad: rebuild the month
    raw = a.raw / start[:7]
    raw.mkdir(parents=True, exist_ok=True)
    ds3 = {v: xr.open_dataset(fetch(v, start, end, raw, a.client)) for v in VARS_3D}
    ds2 = {v: xr.open_dataset(fetch(v, start, end, raw, a.client)) for v in VARS_2D}
    d0 = ds3["thetao"]
    depths = [float(z) for z in d0.depth.values]
    if not meta.exists():
        tmp = meta.with_name(f"meta.{os.getpid()}.tmp")   # array tasks race here
        tmp.write_text(json.dumps({
            "source": DATASET, "member": MEMBER, "depths_m": depths,
            "lat_centres": [LAT0 + j for j in range(NLAT)],
            "lon_centres": [LON0 + i for i in range(NLON)],
            "channels": channel_names(depths), "dtype": "float32", "land": "NaN",
            "remap": REMAP, "built_by": built_by}, indent=1))
        tmp.replace(meta)
    elif json.loads(meta.read_text())["depths_m"] != depths:
        raise SystemExit(f"{start[:7]}: depth axis differs from {meta}")
    for v, d in {**ds3, **ds2}.items():
        if not (np.array_equal(d.latitude.values, d0.latitude.values)
                and np.array_equal(d.longitude.values, d0.longitude.values)):
            raise SystemExit(f"{start[:7]}: {v} horizontal axes differ from thetao")
        if v in VARS_3D and not np.array_equal(d.depth.values, d0.depth.values):
            raise SystemExit(f"{start[:7]}: {v} depth axis differs from thetao")
    src_lat = d0.latitude.values.astype(np.float64)
    src_lon = d0.longitude.values.astype(np.float64)
    stamps = {v: pd.to_datetime(d.time.values).normalize() for v, d in {**ds3, **ds2}.items()}
    for t in days:
        dst = a.out / f"{t.date()}.npy"
        if done_ok(dst):
            continue
        its = {v: np.flatnonzero(s == t) for v, s in stamps.items()}
        missing = [v for v, i in its.items() if len(i) != 1]
        if missing:
            raise SystemExit(f"{t.date()}: not exactly one record for {missing}")
        it = int(its["thetao"][0])
        if any(int(i[0]) != it for i in its.values()):
            raise SystemExit(f"{t.date()}: variables disagree on the time index")
        tmp = dst.with_name(dst.name + ".tmp")
        with open(tmp, "wb") as fh:          # np.save appends .npy to a bare name
            np.save(fh, day_stack(ds3, ds2, it, src_lat, src_lon))
        tmp.replace(dst)
        print(f"{t.date()} ok", flush=True)
    bad = [str(t.date()) for t in days if not done_ok(a.out / f"{t.date()}.npy")]
    if bad:
        raise SystemExit(f"{start[:7]}: invalid day files {bad}")
    for d in (*ds3.values(), *ds2.values()):
        d.close()
    shutil.rmtree(raw)
    marker.parent.mkdir(exist_ok=True)
    marker.write_text("\n".join(str(t.date()) for t in days) + "\n")
    print(f"ORAS5_L75_DONE {start[:7]}", flush=True)


if __name__ == "__main__":
    main()
