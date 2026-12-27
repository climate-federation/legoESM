"""ERA5 land fraction (land_sea_mask, 0 .. 1) of the LandBench land cells, from the source of the ERA5 store.

The land cells are those with any land at all, so averages over larger cells need the fraction as a weight.
Run (needs the network): land_fraction.py [--out STORE.zarr]
"""
from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import xarray as xr

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent / "download"))
import earthdata as ed  # noqa: E402
import era5_arco_land as el  # noqa: E402

STORE = "/burg/glab/projects/LandBench/targets/land_fraction.zarr"


def build(lsm, cell, out, **attrs) -> None:
    """lsm: (721, 1440) land fraction; cell: the store's cell_index, which must be exactly the cells with land."""
    lsm = np.asarray(lsm, np.float32)
    if lsm.shape != ed.ERA5_SHAPE or not np.array_equal(el.land_index(lsm), cell) or np.nanmax(lsm) > 1:
        raise ValueError("this land_sea_mask does not give the land cells of the ERA5 store")
    xr.Dataset({"land_fraction": ("cell", lsm.ravel()[cell], {"units": "1"})}, coords={"cell_index": ("cell", cell)},
               attrs={**attrs, "git_sha": ed.git_sha(), "created_utc": ed.utcnow()}).to_zarr(out, mode="w-", consolidated=False)


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=STORE)
    a = p.parse_args(argv)
    cell, info = ed.era5_land()
    url = xr.open_zarr(info["era5_store"], consolidated=False).attrs["source"]
    build(xr.open_zarr(url, consolidated=True, chunks=None).land_sea_mask.sel(time=el.LSM_TIME).values, cell, a.out, source=url, time=el.LSM_TIME)
    f = xr.open_zarr(a.out, consolidated=False).land_fraction.values
    print("cells", len(f), "| land fraction 5/25/50 %:", np.percentile(f, [5, 25, 50]), "| below 0.5:", (f < 0.5).mean())


if __name__ == "__main__":
    main()
