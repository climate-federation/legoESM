"""CLM surface file (the 17-type form ``--clm-surfdata-path`` reads) with the soil of an original CAM6/CLM5 run.

Sand, clay and organic matter of the ten soil levels, soil colour, glacier share, height variation and depth to
bedrock come unchanged from the run's own surface file (``--surfdata``, 0.9 x 1.25 degrees, 78 plant types).  The shares and
leaves of the 17 plant types are those of ``--plants`` (``build_cam6_plants_surfdata.py``, same grid: the run's
plants of 1979, C3 crops in type 15 and C4 crops in type 16), scaled to the part of the land that carries soil.

    python build_cam6_soil_surfdata.py --surfdata surfdata_0.9x1.25_hist_78pfts.nc --plants PLANTS.nc --out OUT.nc
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

SOIL = ("LATIXY", "LONGXY", "PCT_SAND", "PCT_CLAY", "ORGANIC", "SOIL_COLOR", "PCT_GLACIER", "PCT_LAKE", "STD_ELEV", "zbedrock")
N_NATURAL = 15


def with_plants(surfdata, plants):
    """The soil fields of ``surfdata`` with the cover and leaves of ``plants`` (both ``xarray.Dataset``)."""
    lat, lon = surfdata["LATIXY"].values[:, 0], surfdata["LONGXY"].values[0]
    if not (plants.sizes["lat"] == lat.size and plants.sizes["lon"] == lon.size
            and np.allclose(plants["lat"], lat, atol=1e-3)
            and np.allclose(np.mod(plants["lon"], 360.0), np.mod(lon, 360.0), atol=1e-3)):
        raise ValueError("--plants is not on the grid of --surfdata")
    if plants.sizes["year"] != 1:
        raise ValueError(f"--plants must hold one year of cover, has {plants.sizes['year']}")
    cover = np.nan_to_num(plants["pft_frac"].values[0].astype(np.float64))
    total = cover.sum(axis=0)
    share = np.where(total > 0.0, cover / np.where(total > 0.0, total, 1.0), 0.0)
    share[0] = np.where(total > 0.0, share[0], 1.0)                       # no plants known: bare ground
    soil = (surfdata["PCT_NATVEG"] + surfdata["PCT_CROP"]).values        # [% of the land]
    out = surfdata[[name for name in SOIL if name in surfdata]].copy()
    grid = surfdata["PCT_NATVEG"].dims
    for part, part_share, types, axis in (
            ("PCT_NATVEG", "PCT_NAT_PFT", share[:N_NATURAL], "natpft"), ("PCT_CROP", "PCT_CFT", share[N_NATURAL:], "cft")):
        of_soil = types.sum(axis=0)
        within = 100.0 * types / np.where(of_soil > 0.0, of_soil, 1.0)
        within[0] = np.where(of_soil > 0.0, within[0], 100.0)
        out[part] = (grid, soil * of_soil)
        out[part_share] = ((axis, *grid), within)
    leaves = np.nan_to_num(plants["monthly_lai"].values.astype(np.float64))
    out["MONTHLY_LAI"] = (("time", "lsmpft", *grid), leaves)
    out.attrs = {"title": "CLM surface file: soil of an original CAM6/CLM5 run, its plants of 1979 as 17 types"}
    return out


def main(argv=None):
    import xarray as xr
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("--surfdata", "--plants", "--out"):
        p.add_argument(flag, required=True)
    a = p.parse_args(argv)
    with xr.open_dataset(a.surfdata, decode_times=False) as s, xr.open_dataset(a.plants, decode_times=False) as v:
        out = with_plants(s, v).load()
    out.attrs["source"] = f"soil {a.surfdata}; plants {a.plants}"
    out.to_netcdf(a.out)
    print(f"wrote {a.out}: natural {float(out['PCT_NATVEG'].mean()):.2f} %, crops {float(out['PCT_CROP'].mean()):.2f} % (grid mean)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
