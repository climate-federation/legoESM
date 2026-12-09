#!/usr/bin/env python
"""Linear versus log-linear Gaussian fill of ERA5 surface pressure.

``prep_levante_era5_ic.py --grid gaussian`` fills each reduced-Gaussian row
of the Levante pool to 1280 longitudes with CDO.  A LINEAR along-row fill of
surface pressure does not match the linearly filled surface height: for an
isothermal layer ln(p_s) is linear in height, so the matching fill is linear
in ln(p_s).  At every filled point this prints

    D_lin = filled - (linear fill of the raw row)
    D     = filled - exp(linear fill of ln raw row)

D is the departure from the log-linear fill, not a hydrostatic residual: it
is also (slightly) non-zero between raw points of equal height and different
pressure.  The steep subsets select points between raw neighbours of very different
height; they do not prove the height difference causes the departure there.
The area-weighted mean p_s of the raw rows and of each fill is printed too.

as max and RMS in hPa: over all reduced rows, Greenland, the Antarctic
margin, and their steep subsets (bracketing raw neighbours differ in surface
height by more than ``_STEEP_M``).  Raw values come from ``cdo outputtab``.
Two fills are scored: the plain linear one (reference) and the command the
prep script runs for p_s.

    python scripts/validate/era5_pool_fill_check.py --year 2020 --month 1 \\
        --day 1 --hour 0 --workdir /scratch/.../fill_check
"""
from __future__ import annotations

import argparse
import importlib.util
import subprocess
from pathlib import Path

import numpy as np
import xarray as xr

from legoesm import constants

_PREP = Path(__file__).resolve().parents[1] / "data" / "prep_levante_era5_ic.py"
_spec = importlib.util.spec_from_file_location("prep_levante_era5_ic", _PREP)
prep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prep)

_STEEP_M = 500.0
# label -> does the fill go through ln(p_s)
_FILLS = {"linear (reference)": False, "prep script p_s": True}
# name -> (lat_min, lat_max, lon_min, lon_max) in degrees, lon in 0..360
_REGIONS = {
    "all reduced rows": (-90.0, 90.0, 0.0, 360.0),
    "Greenland": (60.0, 84.0, 287.0, 350.0),  # const-ok: longitudes in degrees east
    "Antarctic margin": (-80.0, -65.0, 0.0, 360.0),
}


def row_fill_diffs(lon_raw, val_raw, z_raw, lon_reg, filled):
    """One reduced row -> (D_lin, D, dz, is_filled) at the regular longitudes.

    ``dz`` is |height difference| [same unit as ``z_raw``] of the two raw
    points bracketing each regular longitude; ``is_filled`` is False where a
    regular longitude coincides with a raw one.
    """
    order = np.argsort(lon_raw)
    lon_raw, val_raw, z_raw = lon_raw[order], val_raw[order], z_raw[order]
    lin = np.interp(lon_reg, lon_raw, val_raw, period=360.0)
    loglin = np.exp(np.interp(lon_reg, lon_raw, np.log(val_raw), period=360.0))
    n = lon_raw.size
    left = np.searchsorted(lon_raw, np.mod(lon_reg, 360.0), side="right") - 1
    dz = np.abs(z_raw[(left + 1) % n] - z_raw[left % n])
    is_filled = np.min(np.abs(np.mod(lon_reg, 360.0)[:, None] - lon_raw[None, :]),
                       axis=1) > 1e-6
    return filled - lin, filled - loglin, dz, is_filled


def region_mask(lat, lon, box):
    """Points inside ``box`` = (lat_min, lat_max, lon_min, lon_max), lon in 0..360."""
    la0, la1, lo0, lo1 = box
    lon = np.mod(lon, 360.0)
    return (lat >= la0) & (lat <= la1) & (lon >= lo0) & (lon <= lo1)


def row_weighted_mean(lat_rows, row_means):
    """Gaussian-quadrature mean over the sphere of per-row means; the rows
    must be the complete set of Gaussian latitudes (any order)."""
    lat_rows = np.asarray(lat_rows, dtype=np.float64)
    nodes, weights = np.polynomial.legendre.leggauss(lat_rows.size)
    order = np.argsort(lat_rows)
    if not np.abs(lat_rows[order] - np.rad2deg(np.arcsin(nodes))).max() <= 1e-3:
        raise ValueError("rows are not the full set of Gaussian latitudes")
    return float(np.sum(weights * np.asarray(row_means)[order]) / 2.0)


def read_raw(src: Path, timestep: int):
    """Raw reduced-grid points of one step as (lon, lat, value) arrays."""
    cmd = [prep.CDO, "-s", "outputtab,lon,lat,value", f"-seltimestep,{timestep}", str(src)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"CDO failed for {src}:\n{res.stderr}")
    tab = np.loadtxt(res.stdout.splitlines(), comments="#")
    if tab.ndim != 2 or tab.shape[1] != 3:
        raise ValueError(f"unexpected outputtab shape {tab.shape} for {src}")
    return tab[:, 0], tab[:, 1], tab[:, 2]


def collect(lon_r, lat_r, ps_r, z_r, lon_reg, lat_reg, filled):
    """All reduced rows -> flat arrays (lat, lon, D_lin, D, dz_m) at filled points."""
    out = []
    for lat in np.unique(lat_r):
        sel = lat_r == lat
        j = int(np.argmin(np.abs(lat_reg - lat)))
        if abs(lat_reg[j] - lat) > 1e-3:
            raise ValueError(f"raw row {lat} has no regular row (nearest {lat_reg[j]})")
        # outputtab prints rounded longitudes; a Gaussian row is evenly spaced from 0
        order = np.argsort(lon_r[sel])
        lon_row = np.arange(order.size) * 360.0 / order.size
        if np.abs(lon_r[sel][order] - lon_row).max() > 0.01:
            raise ValueError(f"row {lat} is not evenly spaced from 0 degrees")
        d_lin, d, dz, ok = row_fill_diffs(lon_row, ps_r[sel][order], z_r[sel][order],
                                          lon_reg, filled[j])
        out.append(np.stack([np.full(ok.sum(), lat), lon_reg[ok], d_lin[ok], d[ok],
                             dz[ok] / constants.g]))
    if not out:
        raise ValueError("no reduced rows found")
    return np.concatenate(out, axis=1)


def report(label, pts):
    lat, lon, d_lin, d, dz = pts
    print(f"== {label}: {lat.size} filled points")
    for name, limits in _REGIONS.items():
        box = region_mask(lat, lon, limits)
        for sub, m in ((name, box), (f"{name}, steep > {_STEEP_M:.0f} m", box & (dz > _STEEP_M))):
            if not m.any():
                print(f"  {sub}: no points")
                continue
            i = int(np.argmax(np.abs(d[m])))
            print(f"  {sub}: n={int(m.sum())} "
                  f"max|D|={np.abs(d[m]).max() / 100:.4f} hPa "
                  f"(lat {lat[m][i]:.2f} lon {lon[m][i]:.2f} dz {dz[m][i]:.0f} m) "
                  f"RMS(D)={np.sqrt(np.mean(d[m] ** 2)) / 100:.4f} hPa "
                  f"max|D_lin|={np.abs(d_lin[m]).max() / 100:.4f} hPa")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, required=True)
    ap.add_argument("--month", type=int, required=True)
    ap.add_argument("--day", type=int, required=True)
    ap.add_argument("--hour", type=int, required=True)
    ap.add_argument("--workdir", required=True)
    args = ap.parse_args(argv)
    if not 0 <= args.hour <= 23:
        raise SystemExit(f"--hour must be 0..23, got {args.hour}")
    import pandas as pd
    when = pd.Timestamp(year=args.year, month=args.month, day=args.day, hour=args.hour)
    work = Path(args.workdir)
    work.mkdir(parents=True, exist_ok=True)

    src_ps = prep._grib_path(134, args.year, args.month, kind="sf", day=args.day)
    src_z = prep._grib_path(129, args.year, args.month, kind="inv")
    lon_r, lat_r, ps_r = read_raw(src_ps, args.hour + 1)
    lon_z, lat_z, z_r = read_raw(src_z, 1)
    if not (np.array_equal(lon_r, lon_z) and np.array_equal(lat_r, lat_z)):
        raise ValueError("surface pressure and surface geopotential are on different points")
    rows = np.unique(lat_r)
    raw_mean = row_weighted_mean(rows, np.array([ps_r[lat_r == la].mean() for la in rows]))
    print(f"raw points {ps_r.size}, rows {rows.size}, "
          f"p_s {ps_r.min() / 100:.2f}..{ps_r.max() / 100:.2f} hPa, "
          f"area-weighted mean {raw_mean / 100:.4f} hPa")

    for label, log_fill in _FILLS.items():
        dst = work / f"ps_log{int(log_fill)}.nc"
        prep._cdo_to_nc4(src_ps, dst, day_index=args.hour + 1, grid="gaussian",
                         log_fill=log_fill)
        ds = xr.open_dataset(dst)
        prep._check_time(ds, when, src_ps)
        name = [v for v in ds.data_vars if ds[v].ndim >= 2][0]
        filled = np.asarray(ds[name].values, dtype=np.float64).squeeze()
        pts = collect(lon_r, lat_r, ps_r, z_r, ds.lon.values.astype(np.float64),
                      ds.lat.values.astype(np.float64), filled)
        report(label, pts)
        mean = row_weighted_mean(ds.lat.values.astype(np.float64), filled.mean(axis=1))
        print(f"  area-weighted mean p_s {mean / 100:.4f} hPa "
              f"(fill - raw {(mean - raw_mean) / 100:+.4f} hPa)")


if __name__ == "__main__":
    main()
