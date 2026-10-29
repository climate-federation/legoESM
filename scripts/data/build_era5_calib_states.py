#!/usr/bin/env python
"""Batch of hourly ERA5 snapshots for the AMIP parameter calibration windows.

For each start date (00 UTC) writes the hourly ERA5 analysis at the start
(the model initial condition) and at every window end, one Zarr store per
time, through ``prep_levante_era5_ic.build_era5_ic_zarr(hour=...)`` (the same
regrid / variable set as the production IC, hourly instead of daily mean).
The window ends are measured from ``start + prefix`` because the
differentiable window starts after an eager prefix of the run loop
(``export_mpas_step(prefix_steps=...)``).  The conversion to the MPAS mesh
needs the model's mesh, levels and terrain and is done (and cached as npz next
to these stores) by ``scripts/run/train_amip_params_era5.py``.

Layout: ``<out>/<YYYY-MM-DD>/era5_<YYYYmmddHH>.zarr``.
"""
from __future__ import annotations

import argparse
import datetime as dt
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def _prep():
    spec = importlib.util.spec_from_file_location(
        "prep_levante_era5_ic", REPO / "scripts" / "data" / "prep_levante_era5_ic.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def snapshot_times(date: str, prefix_hours: float, windows_hours) -> list[dt.datetime]:
    """Start time and every window end (``start + prefix + window``), sorted;
    each must fall on a whole UTC hour (ERA5 is hourly, no interpolation)."""
    t0 = dt.datetime.fromisoformat(date)
    times = {t0}
    for w in windows_hours:
        h = prefix_hours + float(w)
        if h != int(h):
            raise ValueError(f"window end {h} h after {date} is not a whole hour")
        times.add(t0 + dt.timedelta(hours=int(h)))
    return sorted(times)


def zarr_path(out: Path, date: str, t: dt.datetime) -> Path:
    return Path(out) / date / f"era5_{t:%Y%m%d%H}.zarr"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dates", nargs="+", required=True,
                    help="start dates YYYY-MM-DD (00 UTC)")
    ap.add_argument("--prefix-hours", type=float, required=True,
                    help="eager prefix before the differentiable window [h]")
    ap.add_argument("--windows-hours", type=float, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    prep = _prep()
    for d in a.dates:
        for t in snapshot_times(d, a.prefix_hours, a.windows_hours):
            p = zarr_path(Path(a.out), d, t)
            if p.exists() and not a.overwrite:
                print(f"exists: {p}", flush=True)
                continue
            p.parent.mkdir(parents=True, exist_ok=True)
            prep.build_era5_ic_zarr(t.year, t.month, t.day, p, hour=t.hour)
            print(f"wrote: {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
