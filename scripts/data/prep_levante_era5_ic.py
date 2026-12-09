#!/usr/bin/env python
"""Prepare ERA5 initial-condition Zarr store from Levante pool data.

Reads ERA5 GRIB files from /pool/data/ERA5/E5/ (Levante), regrids to a
regular 1-degree lat-lon grid via CDO, converts units, and writes a
single-snapshot Zarr store compatible with ``load_era5_ic`` in
``legoesm.training.era5_to_state``.

Required variables (CDO ECMWF parameter codes):
  Pressure levels (pl/an/1D/):
    130 temperature     → temperature       [K]
    131 u-wind          → u_component_of_wind [m/s]
    132 v-wind          → v_component_of_wind [m/s]
    133 specific hum.   → specific_humidity  [kg/kg]
  Surface (sf/an/1D/):
    134 surface press.  → surface_pressure   [Pa]
    235 skin temp.      → skin_temperature   [K]
  Surface invariant (sf/an/IV/):
    129 geopotential    → geopotential_at_surface [m²/s²]

Usage::

    python scripts/prep_levante_era5_ic.py \
        --year 1979 --month 1 --day 1 \
        --out /scratch/b/b309178/era5_ic_1979-01-01.zarr

Hourly analysis at native resolution (``--hour`` reads the daily ``1H`` files,
one step per hour; ``--grid gaussian`` keeps the pool's N320 latitudes and only
fills each reduced row to the full 1280 longitudes)::

    python scripts/data/prep_levante_era5_ic.py \
        --year 2020 --month 1 --day 1 --hour 0 --grid gaussian \
        --out /scratch/.../era5_2020-01-01T00.zarr
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger(__name__)

ERA5_ROOT = Path("/pool/data/ERA5/E5")
CDO = "/sw/spack-levante/cdo-2.2.2-4z4icb/bin/cdo"

# ECMWF parameter code → (subdir, WB2-compatible variable name)
_PL_VARS = {
    130: "temperature",
    131: "u_component_of_wind",
    132: "v_component_of_wind",
    133: "specific_humidity",
}
_SF_VARS = {
    134: "surface_pressure",
    235: "skin_temperature",
}
_INV_VAR = 129  # surface geopotential (invariant)
_PL_GEOPOTENTIAL = 129  # geopotential on pressure levels (opt-in, not an IC field)

# --grid choice -> CDO horizontal operator
_GRID_OPS = {
    "r360x180_nn": "-remapnn,r360x180",   # 1 degree, nearest neighbour
    "gaussian": "-setgridtype,regular",   # reduced N320 -> regular F320 (640 x 1280)
}


def _grib_path(code: int, year: int, month: int, kind: str = "pl",
               day: int | None = None) -> Path:
    """Return path to an ERA5 GRIB file: the monthly file of daily means, or
    (``day`` given) the daily file of hourly analyses.

    kind : "pl" = pressure level, "sf" = surface, "inv" = invariant surface
    """
    ym = f"{year:04d}-{month:02d}"
    if kind == "inv":
        return ERA5_ROOT / "sf" / "an" / "IV" / str(code) / f"E5sf00_IV_INVARIANT_{code}.grb"
    subdir = "pl" if kind == "pl" else "sf"
    prefix = "E5pl00" if kind == "pl" else "E5sf00"
    if day is not None:
        return (ERA5_ROOT / subdir / "an" / "1H" / str(code)
                / f"{prefix}_1H_{ym}-{day:02d}_{code}.grb")
    return ERA5_ROOT / subdir / "an" / "1D" / str(code) / f"{prefix}_1D_{ym}_{code}.grb"


def _cdo_command(src: Path, dst: Path, timestep: int, grid: str = "r360x180_nn",
                 log_fill: bool = False) -> list[str]:
    """CDO call: pick one time step (applied first), then the horizontal operator.

    ``log_fill`` applies the operator to the logarithm of the field (in double
    precision) and exponentiates the result.
    """
    if grid not in _GRID_OPS:
        raise ValueError(f"unknown grid {grid!r}; choose one of {sorted(_GRID_OPS)}")
    ops = ["-b", "F64", "-f", "nc4", "-exp", _GRID_OPS[grid], "-ln"] if log_fill else [
        "-f", "nc4", _GRID_OPS[grid]]
    return [CDO, *ops, f"-seltimestep,{timestep}", str(src), str(dst)]


def _check_time(ds: xr.Dataset, target, path: Path) -> None:
    """Raise unless the converted file holds exactly the requested time."""
    import pandas as pd
    times = pd.DatetimeIndex(np.atleast_1d(ds["time"].values))
    if len(times) != 1 or times[0] != pd.Timestamp(target):
        raise ValueError(
            f"{path}: expected the single time {pd.Timestamp(target)}, got {list(times)}")


def _cdo_to_nc4(src: Path, dst: Path, day_index: int = 1,
                grid: str = "r360x180_nn", log_fill: bool = False) -> None:
    """Run CDO to extract one time step and put it on ``grid``.

    The default uses r360x180 (180 lat × 360 lon, no poles) so the point count
    matches the Gaussian proxy expected by era5_to_cubedsphere_carry:
      n_max = 360 // 2 - 1 = 179  →  n_lat = 180, n_lon = 360 (linear dealiasing)
      src_flat_size = 180 * 360 = 64800
    """
    cmd = _cdo_command(src, dst, day_index, grid, log_fill)
    log.info(f"  CDO: {src.name} → {dst.name}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"CDO failed for {src}:\n{result.stderr}")


def _open_and_rename(path: Path, varname: str) -> xr.Dataset:
    """Open CDO-produced NetCDF, rename var code to WB2 name, fix pressure units."""
    ds = xr.open_dataset(str(path), engine="netcdf4")

    # CDO names pressure-level variables as 'var<code>'
    raw = [v for v in ds.data_vars if v.startswith("var")]
    if len(raw) == 1:
        ds = ds.rename({raw[0]: varname})
    elif varname not in ds.data_vars:
        raise ValueError(f"Cannot find variable in {path}: {list(ds.data_vars)}")

    # Rename plev → level and convert Pa → hPa
    if "plev" in ds.dims:
        plev_Pa = ds["plev"].values
        plev_hPa = (plev_Pa / 100.0).astype(np.float32)
        ds = ds.rename({"plev": "level"})
        ds = ds.assign_coords(level=("level", plev_hPa))
        ds["level"].attrs["units"] = "hPa"

    # CDO names surface fields 'plev_bnds' sometimes – drop if present
    drop = [c for c in ds.coords if c not in ("time", "lat", "lon", "level")]
    ds = ds.drop_vars(drop, errors="ignore")

    return ds


def build_era5_ic_zarr(
    year: int,
    month: int,
    day: int,
    out_path: str | Path,
    *,
    hour: int | None = None,
    grid: str = "r360x180_nn",
    with_geopotential: bool = False,
) -> Path:
    """Build a single-snapshot ERA5 Zarr store for use as AMIP initial conditions.

    Parameters
    ----------
    year, month, day : int
        Date of initial conditions.
    out_path : str or Path
        Output Zarr store path.
    hour : int, optional
        ``None`` (default) = the daily mean from the monthly ``1D`` files.
        0..23 = the hourly analysis at that UTC hour from the daily ``1H``
        files; the converted time is checked and a mismatch raises.
    grid : str
        Key of ``_GRID_OPS``.
    with_geopotential : bool
        Also store geopotential on pressure levels (``geopotential``).

    One writer per output path: an existing store is replaced by rename and
    survives a failed build, but two concurrent builds of the same path are
    not supported.

    Returns
    -------
    Path to the written Zarr store.
    """
    import pandas as pd
    out_path = Path(out_path)
    if grid not in _GRID_OPS:
        raise ValueError(f"unknown grid {grid!r}; choose one of {sorted(_GRID_OPS)}")
    hourly = hour is not None
    if hourly and not 0 <= hour <= 23:
        raise ValueError(f"hour must be 0..23, got {hour}")
    file_day = day if hourly else None
    timestep = hour + 1 if hourly else day
    t0 = pd.Timestamp(year=year, month=month, day=day, hour=hour or 0)
    pl_vars = dict(_PL_VARS)
    if with_geopotential:
        pl_vars[_PL_GEOPOTENTIAL] = "geopotential"

    with tempfile.TemporaryDirectory(prefix="era5ic_", dir=out_path.parent) as tmpdir:
        tmp = Path(tmpdir)

        datasets: list[xr.Dataset] = []

        # --- Pressure-level variables ---
        for code, varname in pl_vars.items():
            src = _grib_path(code, year, month, kind="pl", day=file_day)
            if not src.exists():
                raise FileNotFoundError(f"ERA5 GRIB not found: {src}")
            # the invariant surface geopotential below is also code 129
            dst = tmp / (f"pl{code}.nc" if code == _PL_GEOPOTENTIAL else f"var{code}.nc")
            _cdo_to_nc4(src, dst, day_index=timestep, grid=grid)
            ds = _open_and_rename(dst, varname)
            if hourly:
                _check_time(ds, t0, src)
            # Keep only (time, level, lat, lon) — drop extras
            keep_dims = {"time", "level", "lat", "lon"}
            drop_coords = [c for c in ds.coords if c not in keep_dims]
            ds = ds.drop_vars(drop_coords, errors="ignore")
            # Drop time dim — we want a single snapshot
            ds = ds.isel(time=0, drop=True)
            datasets.append(ds[[varname]])

        # --- Surface variables ---
        for code, varname in _SF_VARS.items():
            src = _grib_path(code, year, month, kind="sf", day=file_day)
            if not src.exists():
                raise FileNotFoundError(f"ERA5 GRIB not found: {src}")
            dst = tmp / f"var{code}.nc"
            # The Gaussian fill interpolates along each reduced row.  Surface
            # height is filled linearly, so p_s is filled linearly in ln(p_s):
            # a linear fill is up to 4.5 hPa above the log-linear one between
            # raw points (era5_pool_fill_check.py, 2020-01-01 00 UTC).  KNOWN
            # DIFFERENCE: the log-linear fill's global mean p_s is 0.0064 hPa
            # (6.5e-6) below the raw rows'; the linear fill's is +0.0002 hPa.
            log_fill = grid == "gaussian" and varname == "surface_pressure"
            _cdo_to_nc4(src, dst, day_index=timestep, grid=grid, log_fill=log_fill)
            ds = _open_and_rename(dst, varname)
            if hourly:
                _check_time(ds, t0, src)
            drop_coords = [c for c in ds.coords if c not in {"lat", "lon"}]
            ds = ds.drop_vars(drop_coords, errors="ignore")
            # Squeeze out time, level dims if present
            for dim in ("time", "level", "plev"):
                if dim in ds.dims:
                    ds = ds.isel({dim: 0}, drop=True)
            datasets.append(ds[[varname]])

        # --- Surface geopotential (invariant) ---
        src_inv = _grib_path(_INV_VAR, year, month, kind="inv")
        if not src_inv.exists():
            raise FileNotFoundError(f"ERA5 surface geopotential not found: {src_inv}")
        dst_inv = tmp / f"var{_INV_VAR}.nc"
        # Invariant file: extract first (only) time step
        _cdo_to_nc4(src_inv, dst_inv, day_index=1, grid=grid)
        ds_inv = _open_and_rename(dst_inv, "geopotential_at_surface")
        drop_coords = [c for c in ds_inv.coords if c not in {"lat", "lon"}]
        ds_inv = ds_inv.drop_vars(drop_coords, errors="ignore")
        for dim in ("time", "level", "plev"):
            if dim in ds_inv.dims:
                ds_inv = ds_inv.isel({dim: 0}, drop=True)
        datasets.append(ds_inv[["geopotential_at_surface"]])

        # --- Merge and add a dummy time coordinate ---
        # exact: fields on different coordinates must raise, not be NaN-padded
        merged = xr.merge(datasets, join="exact")
        merged = merged.expand_dims("time").assign_coords(
            time=("time", [np.datetime64(t0)])
        )

        # Ensure lat/lon are float32 and in expected ranges
        if "lat" in merged.coords:
            lat = merged.lat.values.astype(np.float32)
            lon = merged.lon.values.astype(np.float32)
            # Shift lon from 0..359 → -180..179 if needed
            # (era5_to_state._open_era5_zarr handles both conventions)
            merged = merged.assign_coords(lat=lat, lon=lon)

        # write next to the target and swap, so a failed read or write leaves
        # an existing store untouched
        log.info(f"Writing Zarr to {out_path} …")
        staged = tmp / "staged.zarr"
        merged.to_zarr(str(staged), mode="w")
        if out_path.exists():
            if out_path.is_symlink() or not out_path.is_dir():
                raise NotADirectoryError(
                    f"{out_path} exists and is not a plain Zarr directory")
            # Two renames, no delete in between.  The old store waits in its
            # own directory beside the target (not in tmp, which is cleaned up)
            # and is removed only after the new one is in place; if the swap
            # and the restore both fail it stays there.
            import shutil
            log.info(f"Replacing existing Zarr at {out_path}")
            aside = Path(tempfile.mkdtemp(prefix=out_path.name + ".previous.",
                                          dir=out_path.parent))
            os.replace(out_path, aside / out_path.name)
            try:
                os.replace(staged, out_path)
            except BaseException:
                os.replace(aside / out_path.name, out_path)
                os.rmdir(aside)
                raise
            shutil.rmtree(aside)
        else:
            os.replace(staged, out_path)
        log.info(f"Done. Variables: {list(merged.data_vars)}")
        log.info(f"  Pressure levels (hPa): {list(merged.level.values[:5])} … {list(merged.level.values[-3:])}")
        log.info(f"  Grid: {merged.lat.size} lat × {merged.lon.size} lon")

    return out_path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--year", type=int, default=1979)
    parser.add_argument("--month", type=int, default=1)
    parser.add_argument("--day", type=int, default=1,
                        help="Day-of-month (CDO time step index within the monthly file)")
    parser.add_argument("--out", type=str,
                        default="/scratch/b/b309178/era5_ic_1979-01-01.zarr",
                        help="Output Zarr store path")
    parser.add_argument("--hour", type=int, default=None,
                        help="UTC hour 0..23: read the hourly analysis (1H files) "
                             "instead of the daily mean")
    parser.add_argument("--grid", choices=sorted(_GRID_OPS), default="r360x180_nn",
                        help="horizontal grid of the store")
    parser.add_argument("--with-geopotential", action="store_true",
                        help="also store geopotential on pressure levels")
    args = parser.parse_args(argv)

    out = build_era5_ic_zarr(args.year, args.month, args.day, args.out,
                             hour=args.hour, grid=args.grid,
                             with_geopotential=args.with_geopotential)
    print(f"ERA5 IC Zarr written to: {out}")


if __name__ == "__main__":
    main()
