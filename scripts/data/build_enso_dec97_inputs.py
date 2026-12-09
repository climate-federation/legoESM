"""Inputs for the Dec-1997 vs climatological-December fixed-SST AMIP pair.

sst  OUT_DIR             one-record SST/SIC NetCDFs (held constant by the AMIP
                         loader's single-record path).  December MONTHLY MEAN
                         recovered from the PCMDI mid-month bcs values as
                         (bcs_Nov + 6 bcs_Dec + bcs_Jan)/8 (vote 3-0).
                         dec1997 SST = that mean for Dec 1997; clim SST = mean
                         over Dec 1991..2000.  SIC = the clim value in BOTH
                         arms (vote 3-0: only SST differs).
gproxy SRC.zarr BASE.zarr OUT.zarr   lat-linear interp of a WB2 721-row IC onto
                         BASE's 720 Gaussian rows (the recipe that reproduces
                         the 1979 gproxy store to fp32 roundoff).
cmp  A.zarr B.zarr       max |A-B| per variable (instrument check).
"""
import sys

import numpy as np
import xarray as xr

DATA = "/burg-archive/glab/users/ac5006/legoESM/data/amip/"
SST = DATA + "tosbcs_input4MIPs_PCMDI-AMIP-1-1-9_gn_187001-202212.nc"
SIC = DATA + "siconcbcs_PCMDI-AMIP-1-1-9_gn_187001-202212_clip.nc"
CLIM_YEARS = range(1991, 2001)


def dec_mean(da, year):
    t = da["time"].dt
    pick = lambda y, m: da.isel(time=int(np.flatnonzero((t.year == y) & (t.month == m))[0]))
    return (pick(year, 11) + 6.0 * pick(year, 12) + pick(year + 1, 1)) / 8.0


def write_one(field, var, template, out):
    ds = xr.Dataset({var: field.expand_dims(time=[0.0]).astype(np.float32)})
    ds[var].attrs = template[var].attrs
    ds["time"].attrs = {"units": "days since 1997-12-16 12:00:00", "calendar": "noleap"}
    ds.attrs["note"] = "build_enso_dec97_inputs.py: December monthly mean from bcs (Nov+6Dec+Jan)/8"
    ds.to_netcdf(out)
    print(out, var, float(field.min()), float(field.max()), float(field.mean()))


def main_sst(out):
    s = xr.open_dataset(SST, use_cftime=True)
    c = xr.open_dataset(SIC, use_cftime=True)
    sst97 = dec_mean(s["tosbcs"], 1997).drop_vars("time")
    sstc = sum(dec_mean(s["tosbcs"], y).drop_vars("time") for y in CLIM_YEARS) / len(CLIM_YEARS)
    sicc = sum(dec_mean(c["siconcbcs"], y).drop_vars("time") for y in CLIM_YEARS) / len(CLIM_YEARS)
    write_one(sst97, "tosbcs", s, f"{out}/sst_dec1997.nc")
    write_one(sstc, "tosbcs", s, f"{out}/sst_decclim9100.nc")
    write_one(sicc, "siconcbcs", c, f"{out}/sic_decclim9100.nc")
    lat, lon = s["lat"], s["lon"]
    box = (abs(lat) <= 5) & (lon >= 190) & (lon <= 240)
    w = np.cos(np.deg2rad(lat))
    d = (sst97 - sstc).where(box)
    print("Nino3.4 SST anomaly (area-weighted) K:", float(d.weighted(w).mean()))


def main_gproxy(src, base, out):
    a = xr.open_zarr(src).rename({"latitude": "lat", "longitude": "lon"}).load()
    assert a.sizes["time"] == 1, "one IC instant per store"
    b = xr.open_zarr(base)
    o = a.sortby("lat").interp(lat=b["lat"].values, method="linear")
    assert np.allclose(o["lon"].values, b["lon"].values)
    for v in o.variables:
        o[v].encoding = {}
    o.attrs["gproxy_recipe"] = f"lat-linear {src} onto {base} lats"
    o.to_zarr(out, mode="w", consolidated=True)
    print("gproxy ->", out, dict(o.sizes))


def main_cmp(pa, pb):
    a, b = xr.open_zarr(pa), xr.open_zarr(pb)
    assert set(a.data_vars) == set(b.data_vars), (set(a.data_vars) ^ set(b.data_vars))
    for v in sorted(a.data_vars):
        x, y = a[v].values, b[v].values
        assert x.shape == y.shape and np.array_equal(np.isnan(x), np.isnan(y)), v
        f = np.isfinite(y)
        print(v, float(np.max(np.abs(x[f] - y[f]))), float(np.max(np.abs(y[f]))))
    print("levels", a["level"].values.tolist() == b["level"].values.tolist(), a["time"].values, b["time"].values)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"sst": main_sst, "gproxy": main_gproxy, "cmp": main_cmp}[cmd](*rest)
