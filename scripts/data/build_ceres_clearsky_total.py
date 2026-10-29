#!/usr/bin/env python3
"""Build obs4MIPs-style CERES-EBAF clear-sky TOTAL-REGION monthly files.

The obs4MIPs ``rlutcs`` / ``rsutcs`` files in the ClimateEval input pool are
CERES-EBAF's clear-sky fluxes "for cloud-free areas of region"
(``toa_*_clr_c_mon``; measured identical, 2026-10-29).  The legoESM scoring
tools compare the model's clear-sky diagnostic (clouds removed from the whole
column everywhere) against EBAF's clear-sky "total region"
(``toa_*_clr_t_mon``) instead -- the user's decision of 2026-10-29.

The output takes EVERYTHING but the data from the pool obs4MIPs file
(``template``): grid, lat/lon bounds, time axis and bounds, and the variable's
``valid_min`` / ``valid_max`` / units / standard_name, so the only difference
a downstream reader sees is the flux itself.  Raw months are matched to the
template months by (year, month); a template month absent from the raw file,
or a grid that differs, is FATAL.

Usage:
  build_ceres_clearsky_total.py --raw RAW.nc --out-dir DIR \
      --template-lw POOL/rlutcs/obs4MIPs_...nc --template-sw POOL/rsutcs/...nc
Writes DIR/rlutcs/rlutcs_total_<span>.nc and DIR/rsutcs/rsutcs_total_<span>.nc.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import pathlib

import numpy as np
import xarray as xr

DOI = "10.5067/TERRA-AQUA-NOAA20/CERES/EBAF_L3B004.2.1"
# output variable -> (raw EBAF variable, long_name)
TOTAL = {
    "rlutcs": ("toa_lw_clr_t_mon",
               "TOA Outgoing Clear-Sky Longwave Radiation, clear-sky "
               "total-region (toa_lw_clr_t_mon), CERES-EBAF Ed4.2.1"),
    "rsutcs": ("toa_sw_clr_t_mon",
               "TOA Outgoing Clear-Sky Shortwave Radiation, clear-sky "
               "total-region (toa_sw_clr_t_mon), CERES-EBAF Ed4.2.1"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build(raw_path, template_path, raw_var, out_var, long_name, out_path,
          raw_sha256=None):
    """Write ``raw_var`` of ``raw_path`` on ``template_path``'s axes as
    ``out_var``; returns the written dataset."""
    raw = xr.open_dataset(raw_path)
    tpl = xr.open_dataset(template_path)
    if raw_var not in raw:
        raise SystemExit(f"FATAL: {raw_path} has no {raw_var!r}")
    if out_var not in tpl:
        raise SystemExit(f"FATAL: {template_path} has no {out_var!r}")
    for ax in ("lat", "lon"):
        a, b = np.asarray(raw[ax], float), np.asarray(tpl[ax], float)
        if a.shape != b.shape or np.abs(a - b).max() > 1e-6:
            raise SystemExit(f"FATAL: {ax} of {raw_path} differs from template")
    src = raw[raw_var].transpose("time", "lat", "lon")
    rkey = {(t.year, t.month): i for i, t in enumerate(src.indexes["time"])}
    idx = []
    for t in tpl.indexes["time"]:
        if (t.year, t.month) not in rkey:
            raise SystemExit(f"FATAL: {raw_path} has no month {t.year}-{t.month:02d}")
        idx.append(rkey[(t.year, t.month)])
    data = np.asarray(src.isel(time=idx).values, dtype=np.float32)
    if not np.isfinite(data).all():
        raise SystemExit(f"FATAL: {raw_var} has {int((~np.isfinite(data)).sum())} "
                         "missing values on the template months")
    out = tpl.copy()
    out[out_var] = (tpl[out_var].dims, data, dict(tpl[out_var].attrs))
    out[out_var].attrs.update(
        long_name=long_name,
        comment=f"CERES-EBAF Ed4.2.1 {raw_var} (clear-sky total-region) on "
                f"the obs4MIPs {out_var} grid and time axis")
    out[out_var].encoding = {k: v for k, v in tpl[out_var].encoding.items()
                             if k in ("dtype", "_FillValue")}
    out.attrs = {
        "title": f"CERES-EBAF Ed4.2.1 {out_var}: clear-sky total-region "
                 f"({raw_var})",
        "clearsky_reference": f"clear-sky total-region ({raw_var}), "
                              "CERES-EBAF Ed4.2.1",
        "variable_mapping": f"{out_var} = {raw_var}",
        "doi": DOI,
        "source_file": str(raw_path),
        "source_sha256": raw_sha256 or "not computed",
        "axes_template": str(template_path),
        "history": f"{datetime.datetime.now(datetime.UTC):%Y-%m-%dT%H:%M:%SZ} "
                   "scripts/data/build_ceres_clearsky_total.py",
        "Conventions": "CF-1.7",
    }
    out_path = pathlib.Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(out_path)
    return out


def span(template_path):
    t = xr.open_dataset(template_path).indexes["time"]
    return f"{t[0].year}{t[0].month:02d}-{t[-1].year}{t[-1].month:02d}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--raw", required=True)
    ap.add_argument("--template-lw", required=True)
    ap.add_argument("--template-sw", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    digest = sha256(a.raw)
    print(f"raw sha256 {digest}")
    for var, tpl in (("rlutcs", a.template_lw), ("rsutcs", a.template_sw)):
        raw_var, long_name = TOTAL[var]
        p = pathlib.Path(a.out_dir) / var / f"{var}_total_{span(tpl)}.nc"
        build(a.raw, tpl, raw_var, var, long_name, p, raw_sha256=digest)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
