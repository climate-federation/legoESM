"""Breaks in the ORAS5 store: day-to-day rms change of temperature near 100 m, every day 1999-2022, and which forecast windows cross one."""
import json, os
from concurrent.futures import ThreadPoolExecutor
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
S = "/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"; r = np.load("untrained_2019-07-06/ens_2019-07-06_m00.npz"); K = int(r["k100"]); w = np.cos(np.deg2rad(r["lat"]))[:, None] * np.ones(360)
t = np.arange(np.datetime64("1999-01-01"), np.datetime64("2023-01-01"))
def one(d):
    p = [f"{S}/{x}.npy" for x in (d - 1, d)]
    if not all(map(os.path.exists, p)): return np.nan
    a, b = (np.asarray(np.load(q, mmap_mode="r")[K], float) for q in p); x = b - a
    return np.sqrt(np.nansum(x ** 2 * w) / np.sum(w * np.isfinite(x)))
with ThreadPoolExecutor(32) as ex: c = np.array(list(ex.map(one, t)))
med = np.nanmedian(c); hi, lo = np.where(c > 2 * med)[0], np.where(c < .5 * med)[0]
print("days", len(t), "missing pairs", int(np.isnan(c).sum()), "median %.3f K" % med, "99.5 %% quantile %.3f K" % np.nanquantile(c, .995))
print("jumps > 2 x median:", [(str(t[i]), round(c[i], 3)) for i in hi]); print("near repeats < 0.5 x median:", [(str(t[i]), round(c[i], 3)) for i in lo])
P = json.load(open("/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274/before/energy_eval.json"))["protocol"]["dates"]; print(len(P), "held-out dates")
for n, D in (("held-out", P), ("training", ["1999-09-27", "2005-10-06", "2008-11-26", "2014-03-27"])):
    for d in D:
        q = [str(t[i]) for i in np.r_[hi, lo] if np.datetime64(d) < t[i] <= np.datetime64(d) + 10]
        if q: print(n, "window crosses:", d, q)
fig, ax = plt.subplots(figsize=(12, 4), layout="constrained"); ax.plot(t, c, color="#0072B2", lw=.6)
ax.plot(t[hi], c[hi], "v", color="#D55E00", ms=8); [ax.annotate(str(t[i]), (t[i], c[i]), xytext=(6, 0), textcoords="offset points", fontsize=8, va="center") for i in hi]
ax.set(ylabel="day-to-day rms change [K]", title="ORAS5 temperature near 100 m: change from one day to the next, 1999-2022"); ax.set_ylim(0); ax.grid(alpha=.3); fig.savefig("seams.png", dpi=110); print("SEAMS_DONE")
