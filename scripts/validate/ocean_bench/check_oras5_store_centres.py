"""Where do the ORAS5 store's 1-degree values sit relative to the model's cell centres?

Uses the native 0.25-degree ORAS5 file of one day (the trainer's wall mask) and the stored
1-degree day built from it.  Prints, for the old S2S block remap and for the conservative remap
(``legoesm.grids.regridding.conservative_regrid_latlon``):
  * the area-weighted centroid offset of the source cells each destination cell averages
    (lat, lon) from the model centre -- what the remap actually places at each centre;
  * the max |stored - remap| of surface thetao (which remap the store was built with).

    python check_oras5_store_centres.py NATIVE_NC STORE [--s2s S2S_CHECKOUT]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from legoesm.grids.regridding import conservative_regrid_latlon

NLAT, NLON = 180, 360


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("native", type=Path)
    p.add_argument("store", type=Path)
    p.add_argument("--s2s", type=Path, default=Path("/work/bd1083/b309178/diffESM/S2S_model"))
    a = p.parse_args(argv)
    meta = json.loads((a.store / "meta.json").read_text())
    tlat, tlon = np.asarray(meta["lat_centres"]), np.asarray(meta["lon_centres"])
    nat = xr.open_dataset(a.native)["thetao_oras"].isel(time=0, depth=0)
    slat, slon = nat.latitude.values.astype(np.float64), nat.longitude.values.astype(np.float64)
    sst = nat.transpose("latitude", "longitude").values.astype(np.float64)
    day = str(np.datetime_as_string(nat.time.values, "D"))
    stored = np.asarray(np.load(a.store / f"{day}.npy", mmap_mode="r")[0], np.float64)
    print(f"store {a.store} remap: {meta.get('remap')}")
    print(f"model centres: lat {tlat[:2]}..{tlat[-1]}, lon {tlon[:2]}..{tlon[-1]}")

    # centroid of what each destination cell averages, as an offset from its centre: remap the
    # source latitude and the source longitude's unit vector with the same remap
    lat2, lon2 = np.meshgrid(slat, np.deg2rad(slon), indexing="ij")
    coords = np.stack([lat2, np.cos(lon2), np.sin(lon2)], -1)        # (lat, lon, 3)

    def offsets(r):                                                  # r: (lat, lon, 3) remapped
        d_lon = (np.rad2deg(np.arctan2(r[..., 2], r[..., 1])) - tlon[None, :] + 180.0) % 360.0
        return r[..., 0] - tlat[:, None], d_lon - 180.0

    rows = {}
    if (a.s2s / "s2s" / "cmems.py").exists():
        sys.path.insert(0, str(a.s2s))
        from s2s.cmems import _block_index, _remap
        idx, w = _block_index(slat, slon, NLAT, NLON, float(tlat[0]), float(tlon[0]))
        r = np.moveaxis(_remap(np.moveaxis(coords, -1, 0), idx, w, NLAT, NLON), 0, -1)
        rows["S2S block"] = (*offsets(r), _remap(sst, idx, w, NLAT, NLON))
    r = conservative_regrid_latlon(coords, slat, slon, tlat, tlon)
    rows["conservative"] = (*offsets(r), conservative_regrid_latlon(sst, slat, slon, tlat, tlon))
    band = (np.abs(tlat) < 79.0)[:, None] & np.ones((1, NLON), bool)   # rows fully inside source
    for name, (d_lat, d_lon, f) in rows.items():
        both = np.isfinite(f) & np.isfinite(stored)
        print(f"{name:13s} geometric centroid offset (|lat|<79, all source cells): lat mean "
              f"{np.nanmean(d_lat[band]):+.4f} max|.| {np.nanmax(np.abs(d_lat[band])):.4f} deg, lon "
              f"mean {np.nanmean(d_lon[band]):+.4f} max|.| {np.nanmax(np.abs(d_lon[band])):.4f} deg"
              f" | stored-vs-remap SST max "
              f"{np.abs(f - stored)[both].max():.3g} K over {int(both.sum())} cells, "
              f"NaN mismatch {int((np.isfinite(f) != np.isfinite(stored)).sum())} "
              f"(remap finite / stored NaN {int((np.isfinite(f) & ~np.isfinite(stored)).sum())})")
    for j, i in ((125, 355), (88, 118)):
        print(f"cell (lat {tlat[j]}, lon {tlon[i]}): stored {stored[j, i]:.4f}  "
              + "  ".join(f"{n} {r[2][j, i]:.4f}" for n, r in rows.items()))


if __name__ == "__main__":
    main()
