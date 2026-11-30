"""Stage ERA5 stl1-4 + lsm at one instant from ARCO-ERA5 in the layout
scripts/data/regrid_land_ic.py --era5-soil-t reads (cdo varNNN names, one
time step, dims (time, lat, lon), degrees).  One-off staging for the duo C24
land IC (fix_1010 duo stream).  usage: fetch_era5_stl.py <out_dir> <iso_time>
"""
import pathlib
import sys

import numpy as np
import xarray as xr

ARCO = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
# ARCO name -> (cdo name = GRIB param id, output file)
VARS = {"soil_temperature_level_1": ("var139", "stl1.nc"),
        "soil_temperature_level_2": ("var170", "stl2.nc"),
        "soil_temperature_level_3": ("var183", "stl3.nc"),
        "soil_temperature_level_4": ("var236", "stl4.nc"),
        "land_sea_mask": ("var172", "lsm.nc")}


def main(out, when, ds=None):
    out = pathlib.Path(out)
    when = np.datetime64(when)
    out.mkdir(parents=True, exist_ok=True)
    if ds is None:
        ds = xr.open_zarr(ARCO, storage_options={"token": "anon"}, chunks=None)
    print("store:", ARCO)
    for arco, (cdo, fname) in VARS.items():
        a = ds[arco].sel(time=[when])                      # exact instant; KeyError if absent
        assert a.dims == ("time", "latitude", "longitude"), a.dims
        a = a.load().rename({"latitude": "lat", "longitude": "lon"})
        v = np.asarray(a.values)
        assert np.all(np.isfinite(v)), arco
        a.name = cdo
        a.attrs = {"long_name": arco, "source": ARCO}
        a.to_dataset().to_netcdf(out / fname)
        print(f"{fname}: {cdo} <- {arco} {str(a.time.values[0])} shape {v.shape} "
              f"min {v.min():.4g} max {v.max():.4g} mean {v.mean():.4g}")
    print("FETCH_OK")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
