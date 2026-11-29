"""Low-oxygen volumes and inventories from the yearly files of a run (no model import needed).

    python check_omz.py full4            # every jaxglobal_cesm2_1deg_full4_<year>.npz, then the restart
    python check_omz.py full3 --restart  # the restart file only

Prints, per file: volume of water with O2 below 5, 20 and 60 mmol m-3 [1e15 m3], mean O2 of the whole
domain and of 200-1000 m, and the inventories of nitrate and oxygen. A steady growth of the 5 and
20 mmol m-3 volumes is what drives excess denitrification.
"""
import glob
import os
import re
import sys

import numpy as np

OUT = os.environ.get("JAX_OFFLINE_OUT", "/work/bb1596/b384036/b384036/jax_marbl/jax_offline/output")
R = 6.371e6


def volumes(lat, lon, zw, wet, kbot):
    dlat = np.deg2rad(abs(lat[1] - lat[0])); dlon = np.deg2rad(abs(lon[1] - lon[0]))
    area = (R * R * dlat * dlon * np.cos(np.deg2rad(lat)))[:, None] * np.ones((1, lon.size))
    nz = zw.size - 1
    wet3 = (np.arange(nz)[:, None, None] <= kbot[None]) & wet[None].astype(bool)
    return np.diff(zw)[:, None, None] * area[None] * wet3, wet3


def line(label, o2, no3, vol, zc):
    v = lambda thr: float(vol[o2 < thr].sum()) / 1e15
    mid = (zc >= 200) & (zc <= 1000)
    mean = lambda a, sel: float((a[sel] * vol[sel]).sum() / vol[sel].sum())
    print(f"{label:>10s}  {v(5):8.3f} {v(20):8.2f} {v(60):8.2f}   {mean(o2, slice(None)):7.1f} {mean(o2, mid):7.1f}"
          f"   {float((no3 * vol).sum()) / 1e18:8.4f} {float((o2 * vol).sum()) / 1e18:8.3f}", flush=True)


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "full4"
    files = [] if "--restart" in sys.argv else sorted(glob.glob(os.path.join(OUT, f"jaxglobal_cesm2_1deg_{tag}_[0-9][0-9][0-9][0-9].npz")))
    print(f"run {tag}: {len(files)} yearly files in {OUT}")
    print("      year   V(O2<5)  V(O2<20) V(O2<60)   O2 mean 200-1000m   NO3 inv   O2 inv")
    print("            [1e15 m3]                    [mmol m-3]          [1e15 mol]")
    geo = None
    for f in files:
        d = np.load(f)
        if geo is None:
            geo = (d["lat"], d["lon"], d["zw"], d["zc"], d["wet"], d["kbot"])
            vol, wet3 = volumes(geo[0], geo[1], geo[2], geo[4], geo[5])
        line(re.search(r"_(\d{4})\.npz$", f).group(1), d["O2_3d"], d["NO3_3d"], vol, geo[3])
    if geo is None:
        print("no yearly files: the grid is taken from a yearly file, so run this after the first production year")
    else:
        print("(volumes of the model domain, 74S-64N; the yearly state is the last time step of each year)")


if __name__ == "__main__":
    main()
