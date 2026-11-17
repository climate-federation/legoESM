#!/usr/bin/env python
"""Build the prescribed-land boundary file from ERA5 monthly means (Levante pool).

Writes a 12-month climatology (``--years``) of skin temperature ``ts`` [K], sensible
heat ``hfss`` and latent heat ``hfls`` [W m-2, POSITIVE UPWARD, the model's land-flux
convention] on a regular 1-degree lat-lon grid, with a mid-month ``time`` axis in
days of a 365-day year, for ``run_amip.py --land-prescribed-flux-file``.

``--transient`` writes every month of ``--years`` instead (global attribute
``time_axis = "transient"``), bracketed by December of the year before and January
of the year after so the whole range is covered by linear interpolation.  The time
axis is days since the first year's 1 January on the model's 365-day (noleap) clock,
each month stamped at its noleap mid-month day; ERA5's monthly means of real
(Gregorian) months are used as they are, so 29 February only enters through the
February mean.

ERA5 sources (DKRZ /pool/data/ERA5/E5, GRIB, N320 reduced Gaussian):
  sf/an/1M/235  skt   monthly mean of analyses [K]
  sf/an/1M/243  fal   forecast albedo, monthly mean of analyses [-] (snow/ice aware)
  sf/fc/1M/146  sshf  monthly mean of DAILY forecast accumulations [J m-2 per 24 h],
  sf/fc/1M/147  slhf  ECMWF sign: positive DOWNWARD (checked 2026-11-06: Jan 1979 global
                      mean slhf -6.89e6 J m-2 -> -79.7 W m-2 downward = 80 W m-2 up).
Conversion: W m-2 upward = -(J m-2 per day) / 86400.
"""
from __future__ import annotations

import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import xarray as xr

ERA5 = Path("/pool/data/ERA5/E5/sf")
CDO = "/sw/spack-levante/cdo-2.2.2-4z4icb/bin/cdo"
SEC_PER_DAY = 86400.0
NOLEAP_MID_MONTH = np.array([15.5, 45.0, 74.5, 105.0, 135.5, 166.0, 196.5, 227.5, 258.0,
                             288.5, 319.0, 349.5])  # day of a 365-day year, mid-month


def _era5_file(kind: str, code: int, year: int) -> Path:
    prefix = "E5sf00" if kind == "an" else "E5sf12"
    return ERA5 / kind / "1M" / str(code) / f"{prefix}_1M_{year}_{code}.grb"


def transient_time_axis(y0: int, y1: int) -> np.ndarray:
    """Mid-month days since ``y0-01-01`` (365-day clock) for December ``y0-1``
    through January ``y1+1``."""
    full = np.concatenate([(y - y0) * 365.0 + NOLEAP_MID_MONTH for y in range(y0 - 1, y1 + 2)])
    return full[11:-11]


def upward_wm2(daily_accumulation_j_m2: np.ndarray) -> np.ndarray:
    """ERA5 daily forecast accumulation [J m-2, positive downward] -> W m-2 upward."""
    return -np.asarray(daily_accumulation_j_m2, dtype=np.float64) / SEC_PER_DAY


def build_dataset(ts, hfss, hfls, albedo, lat, lon, years: str, transient: bool) -> xr.Dataset:
    """Assemble the boundary file from regridded monthly fields (fluxes already upward)."""
    y0, y1 = (int(v) for v in years.split("-"))
    if transient:
        time = transient_time_axis(y0, y1)
        time_attrs = {"units": f"days since {y0:04d}-01-01", "calendar": "noleap",
                      "long_name": "mid-month day on the 365-day model clock"}
        what = "monthly mean"
    else:
        time = NOLEAP_MID_MONTH
        time_attrs = {"units": "days since 0001-01-01", "calendar": "noleap",
                      "long_name": "mid-month day of a 365-day climatological year"}
        what = "climatological month mean"
    for name, f in (("ts", ts), ("hfss", hfss), ("hfls", hfls), ("albedo", albedo)):
        if f.shape[0] != time.size:
            raise ValueError(f"{name}: expected {time.size} monthly records, got {f.shape[0]}")
    attrs = {"source": "ERA5 monthly means, DKRZ /pool/data/ERA5/E5 (skt 235 an; sshf 146, slhf 147 fc)",
             "years": years, "sign_convention": "fluxes positive upward (model land convention); ERA5 sign flipped",
             "built_by": "scripts/data/build_era5_prescribed_land.py"}
    if transient:
        attrs["time_axis"] = "transient"
    return xr.Dataset(
        {"ts": (("time", "lat", "lon"), ts, {"units": "K", "long_name": f"ERA5 skin temperature, {what}"}),
         "hfss": (("time", "lat", "lon"), hfss, {"units": "W m-2", "positive": "up", "long_name": "ERA5 surface sensible heat flux"}),
         "hfls": (("time", "lat", "lon"), hfls, {"units": "W m-2", "positive": "up", "long_name": "ERA5 surface latent heat flux"}),
         "albedo": (("time", "lat", "lon"), albedo, {"units": "1", "long_name": f"ERA5 forecast albedo (fal), {what}"})},
        coords={"time": ("time", time, time_attrs), "lat": lat, "lon": lon}, attrs=attrs)


def _ymonmean(kind: str, code: int, years: range, grid: str, out: Path, transient: bool = False) -> None:
    """cdo: concatenate the yearly monthly-mean files, regrid; climatological month
    mean, or (``transient``) every month from December before to January after."""
    srcs = [str(_era5_file(kind, code, y)) for y in years]
    for s in srcs:
        if not Path(s).exists():
            raise FileNotFoundError(s)
    cat = out.with_suffix(".cat.grb")
    subprocess.run([CDO, "-s", "cat", *srcs, str(cat)], check=True)
    if transient:
        n = 12 * len(years)
        subprocess.run([CDO, "-s", "-f", "nc4", f"-seltimestep,12/{n - 11}", f"-remapnn,{grid}", str(cat), str(out)],
                       check=True)
    else:
        subprocess.run([CDO, "-s", "-f", "nc4", "-ymonmean", f"-remapnn,{grid}", str(cat), str(out)],
                       check=True)
    cat.unlink()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", default="1979-1998")
    ap.add_argument("--grid", default="r360x180", help="cdo target grid (default 1 deg; nearest-neighbour from the N320 reduced Gaussian grid, as prep_levante_era5_ic.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--transient", action="store_true",
                    help="write every month of --years (dated axis) instead of the 12-month climatology")
    a = ap.parse_args()
    y0, y1 = (int(v) for v in a.years.split("-"))
    years = range(y0 - 1, y1 + 2) if a.transient else range(y0, y1 + 1)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _ymonmean("an", 235, years, a.grid, td / "skt.nc", a.transient)
        _ymonmean("an", 243, years, a.grid, td / "fal.nc", a.transient)
        _ymonmean("fc", 146, years, a.grid, td / "sshf.nc", a.transient)
        _ymonmean("fc", 147, years, a.grid, td / "slhf.nc", a.transient)
        skt = xr.open_dataset(td / "skt.nc")
        fal = xr.open_dataset(td / "fal.nc")
        v_fal = [v for v in fal.data_vars if fal[v].ndim == 3][0]
        albedo = fal[v_fal].values.astype(np.float64)
        sshf = xr.open_dataset(td / "sshf.nc")
        slhf = xr.open_dataset(td / "slhf.nc")
        v_skt = [v for v in skt.data_vars if skt[v].ndim == 3][0]
        v_sh = [v for v in sshf.data_vars if sshf[v].ndim == 3][0]
        v_lh = [v for v in slhf.data_vars if slhf[v].ndim == 3][0]
        ts = skt[v_skt].values.astype(np.float64)
        hfss = upward_wm2(sshf[v_sh].values)
        hfls = upward_wm2(slhf[v_lh].values)
        lat = skt["lat"].values
        lon = skt["lon"].values
    j = 1 if a.transient else 0   # first January record
    w = np.cos(np.deg2rad(lat))[:, None]
    gm = lambda f: float((f * w).sum() / (w * np.ones_like(f)).sum())  # noqa: E731
    print(f"global means Jan: ts={gm(ts[j]):.2f} K hfss={gm(hfss[j]):.1f} hfls={gm(hfls[j]):.1f} W/m2 (up) albedo={gm(albedo[j]):.3f}")
    if not (12.0 < gm(hfss[j]) < 25.0 and 60.0 < gm(hfls[j]) < 100.0 and 280.0 < gm(ts[j]) < 292.0
            and 0.12 < gm(albedo[j]) < 0.25):
        raise ValueError("global means outside the plausible range; check units/sign")
    ds = build_dataset(ts, hfss, hfls, albedo, lat, lon, a.years, a.transient)
    ds.to_netcdf(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
