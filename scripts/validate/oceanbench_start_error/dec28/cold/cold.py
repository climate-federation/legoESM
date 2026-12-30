"""Search every saved OceanBench field of 30 Dec for impossibly cold (or hot) water; ORAS5 at the same cells is the reference.
Window means are over 10 days: a cell cooled to -15 C within a day and staying there shows here; a short spike shows only through the variance."""
import glob, os
import numpy as np
R = "/scratch/b/b381103/ob_weight"; dates = ["1999-09-27", "2005-10-06", "2008-11-26", "2014-03-27"]
T = {d: np.load(f"{R}/trained_{d}/target.npz") for d in dates}
t = {d: T[d]["mean_T"] for d in dates}; wet = {d: T[d]["w_T"] > 0 for d in dates}; z = T[dates[0]]["z_full"]; lat = T[dates[0]]["lat"]
for d in dates: print("ORAS5", d, "wet cells", wet[d].sum(), "min %.2f max %.2f" % (t[d][wet[d]].min(), t[d][wet[d]].max()))
print("lat range", lat.min(), lat.max(), "| arm, date, T min, ORAS5 there, lat, lon index, depth | cells < -3 C, cells > 5 K colder than ORAS5, max daily std | min over all nonzero cells incl. unscored")
for f in sorted(glob.glob(f"{R}/*/stat.npz")):
    n = os.path.basename(os.path.dirname(f)); d = n[-10:]; q = np.load(f); m = q["mean_T"]; v = q["var_T"]; w = wet[d]
    a = np.where(w, m, 1e9); j, i, k = np.unravel_index(a.argmin(), a.shape); e = np.where(w, m - t[d], 0)
    print(f"{n:62s} {a.min():7.2f} {t[d][j,i,k]:7.2f} {lat[j]:6.1f} {i:4d} {abs(z[k]):7.0f} m | {(a < -3).sum():4d} {(e < -5).sum():5d} {np.sqrt(np.max(np.where(w, v, 0))):6.2f} | {m.min():7.2f}")
S = "/work/bb1596/b381103/diffESM/oceanbench_retrain/dec28/snap"; out = {}
for f in sorted(glob.glob(f"{S}/*_20*/ens_*_m00.npz")):
    arm = os.path.basename(os.path.dirname(f))[:-11]; q = np.load(f)
    for name, w in (("T0", "wet0"), ("T100", "wet100")):
        x = q[name][:, q[w] > 0]; out.setdefault((arm, name), []).append((x.min(), x.max(), (x < -3).sum()))
for k, x in out.items(): x = np.array(x); print("daily", k, "forecasts", len(x), "min %.2f max %.2f cells<-3C %d" % (x[:, 0].min(), x[:, 1].max(), x[:, 2].sum()))
