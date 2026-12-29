"""Start fields for the tripole check: ORAS5 temperature and salinity as a WOA-like file, ERA5 stress (mean of five days) on its 1-degree grid."""
import json, sys
import numpy as np, xarray as xr
W, OUT = "/work/bb1596/b309178/diffESM/ocean_wb", "/work/bb1596/b381103/diffESM/oceanbench_retrain/nemomean/"
a = np.load(W + "/oras5_l75_cons/2010-01-01.npy"); m = json.load(open(W + "/oras5_l75_cons/meta.json")); lat, lon, dep = (np.asarray(m[k], float) for k in ("lat_centres", "lon_centres", "depths_m"))
for k, v, name in ((0, "t_an", "t"), (1, "s_an", "s")):
    f = a[75 * k:75 * (k + 1)][None]; xr.Dataset({v: (("time", "depth", "lat", "lon"), f)}, coords=dict(time=[0.], depth=dep, lat=lat, lon=lon)).to_netcdf(OUT + name + ".nc"); print(v, f.shape, "range", np.nanmin(f), np.nanmax(f), "wet share", np.isfinite(f[0, 0]).mean())
C = ("u10", "v10", "t2m", "d2m", "msl", "sp", "ssrd", "strd", "tp", "sf", "sshf", "slhf", "ssr", "str", "ewss", "nsss", "e")
e = np.mean([np.load(f"{W}/era5_daily/2010-01-0{d}.npy")[[C.index("ewss"), C.index("nsss"), 0]] for d in range(1, 6)], 0).astype(float)
wet = np.isfinite(a[0]); print("stress Pa: mean |east| over sea", np.abs(e[0][wet]).mean(), "largest", np.abs(e[:2]).max(), "| wind at 50S", e[2][40].mean(), "stress at 50S", e[0][40].mean())
np.savez(OUT + "stress.npz", lat=lat, lon=lon, tau_e=e[0], tau_n=e[1])
