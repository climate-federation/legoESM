"""orig.py: the 10-day means of the global test against the original CLM5's own surface under the same weather (SHFLX, LHFLX, TREFHT, TS of the CAM6 run that gave the weather)."""
import glob, os, sys  # noqa: E401
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); exec(open(D + "/look.py").read().split("for w in (")[0])  # noqa: E702
FO = "/scratch/b/b381103/landyear_forc/"; z = np.load(FO + "cells.npz"); point = dict(zip(z["cell"].tolist(), z["point"].tolist())); START = np.cumsum([0, 31, 28, 31, 30, 31, 30]); W = {"jan": (30, 40), "jul": (181, 191)}  # noqa: E702
for w, (a, b) in W.items():
    X = {k: load(k, w) for k in ("A", "B", "Bc", "Cc", "Kc") if len(glob.glob(f"{D}/out/cells/{k}.{w}.p*.npz")) == 16}
    pt = np.array([point[int(c)] for c in X["A"]["cell"]]); ref = {}  # noqa: E702
    for v in ("SHFLX", "LHFLX", "TREFHT", "TS"):
        h, big = [], []
        for d in range(a, b):
            m = int(np.searchsorted(START, d, side="right") - 1); f = np.load(f"{FO}1979-{m + 1:02d}/{v}.npy", mmap_mode="r"); f = f[24 * (d - START[m]):24 * (d - START[m] + 1)][:, pt].astype(float); h.append(f.mean(0)); big.append(np.ptp(f, 0))  # noqa: E702
        ref[v] = np.mean(h, 0); ref[v + " range"] = np.mean(big, 0)  # noqa: E702
    deep = np.mean([x["swe"].mean(0) for x in X.values()], 0); lat = np.degrees(X["A"]["lat"]); snow = np.mean([x["swe"].mean(0) for x in X.values()], 0) > 5  # noqa: E702
    for name, q in (("all", lat > -999), ("snow north of 45 N", snow & (lat > 45)), ("snow of 5 to 50 kg/m2", snow & (deep <= 50)), ("snow of 50 to 200 kg/m2", (deep > 50) & (deep <= 200)), ("snow above 200 kg/m2", deep > 200), ("no snow", ~snow)):
        print(f"\n{w}, {name}, {q.sum()} cells: original H {ref['SHFLX'][q].mean():.1f} LE {ref['LHFLX'][q].mean():.1f} W/m2 T2m {ref['TREFHT'][q].mean():.2f} surface {ref['TS'][q].mean():.2f} K, its daily range {ref['TS range'][q].mean():.2f} K; ours minus the original, mean (rms over the cells)")
        if not q.any(): continue  # noqa: E701
        for k, x in X.items():
            i = np.argsort(x["cell"])[np.argsort(np.argsort(X["A"]["cell"]))]; assert (x["cell"][i] == X["A"]["cell"]).all()  # noqa: E702
            print(f"  {k:3s} " + "  ".join(f"{n} {np.nanmean((x[o].mean(0)[i] - ref[v])[q]):+.2f} ({np.sqrt(np.nanmean((x[o].mean(0)[i] - ref[v])[q]**2)):.2f})" for n, o, v in (("H", "h", "SHFLX"), ("LE", "le", "LHFLX"), ("T2m", "T_2m", "TREFHT"), ("surface", "skin", "TS"))) + "  daily range of the surface (hourly means) {:+.2f} ({:.2f})".format(*(lambda e: (e.mean(), np.sqrt((e**2).mean())))((np.ptp(x["skin"][:, i].astype(float).reshape(10, 24, 2, -1).mean(2), 1).mean(0) - ref["TS range"])[q])))
