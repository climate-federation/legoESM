"""Build the CAM6 ridge table for ``gravity_wave_drag: cam6_ridge``.

Reads CAM's own topography file (f09:
``fv_0.9x1.25_nc3000_Nsw042_Nrs008_Co060_Fi001_ZR_sgh30_24km_GRNL_c170103.nc``,
CESM inputdata ``atm/cam/topo``) and writes, on the file's FV grid, the five
per-ridge numbers the scheme needs (``legoesm.grids.topography
.CAM6_RIDGE_FIELDS``): MXDIS [m], ANGLL [deg], ANIXY, HWDTH [km] and the area
fraction ``HWDTH*CLNGT/GBXAR`` with GBXAR converted from rad^2 to km^2 as CAM
does (gw_drag.F90:633).  A ``<out>.manifest.json`` records the source md5 and
the npz sha256; ``load_cam6_ridges`` refuses a file that does not match it.

    python scripts/data/build_cam6_ridges.py --topo <CAM topo nc> --out <npz>
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np

# CAM shr_const_rearth [m]: GBXAR is the FV dataset's geometry, so the
# conversion uses CAM's radius, not the model's (vote 2026-11-25).
CAM_REARTH_M = 6.37122e6  # const-ok: CAM shr_const_rearth for the CAM file's box area
ANGLL_MISSING = -9000.0   # the file's angle where a box has no ridge


def build(topo_path: str) -> dict:
    import netCDF4

    with netCDF4.Dataset(topo_path) as d:
        get = lambda k: np.asarray(d[k][:], dtype=np.float64)
        lat, lon, gbxar = get("lat"), get("lon"), get("GBXAR")
        mxdis, angll, anixy, hwdth, clngt = (
            get(k) for k in ("MXDIS", "ANGLL", "ANIXY", "HWDTH", "CLNGT"))
    for name, a in (("MXDIS", mxdis), ("HWDTH", hwdth), ("CLNGT", clngt),
                    ("ANIXY", anixy), ("ANGLL", angll), ("GBXAR", gbxar)):
        if not np.all(np.isfinite(a)):
            raise ValueError(f"{name}: non-finite values")
    for name, a in (("MXDIS", mxdis), ("HWDTH", hwdth), ("CLNGT", clngt), ("ANIXY", anixy)):
        if a.min() < 0.0:
            raise ValueError(f"{name}: negative values (min {a.min()})")
    if gbxar.min() <= 0.0:
        raise ValueError(f"GBXAR: non-positive values (min {gbxar.min()})")
    if np.any((angll == ANGLL_MISSING) & (mxdis > 0.0)):
        raise ValueError("ANGLL is missing where MXDIS > 0")
    gbxar_km2 = gbxar * (CAM_REARTH_M / 1000.0) ** 2
    area_frac = hwdth * clngt / gbxar_km2[None]
    # (nrdg, lat, lon) x 5 -> (lat, lon, nrdg, 5)
    ridges = np.moveaxis(np.stack([mxdis, angll, anixy, hwdth, area_frac], axis=-1), 0, 2)
    return {"lat": lat, "lon": lon, "ridges": ridges}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--topo", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if not a.out.endswith(".npz"):
        raise SystemExit("--out must end in .npz (np.savez would append it)")
    np.savez(a.out, **build(a.topo))
    sha = lambda p, h: h(open(p, "rb").read()).hexdigest()
    manifest = {"source": a.topo, "source_md5": sha(a.topo, hashlib.md5),
                "npz_sha256": sha(a.out, hashlib.sha256),
                "fields": ["mxdis", "angll", "anixy", "hwdth", "area_frac"],
                "cam_rearth_m": CAM_REARTH_M}
    with open(f"{a.out}.manifest.json", "w") as fh:
        json.dump(manifest, fh, indent=1)
    print("RIDGES_OK", a.out, manifest["npz_sha256"])


if __name__ == "__main__":
    main()
