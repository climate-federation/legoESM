"""Error against forecast day, one-year runs: the model, "nothing changes", start + usual seasonal change, usual field (README.txt)."""
import json
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; H = "/work/bb1596/b381103/diffESM/oceanbench_retrain/dec27"; STORE = "/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"; D = lambda n: np.timedelta64(int(n), "D")
L = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 60, 75, 90, 120, 150, 180, 240, 300, 365]; V = ("T0", "T100", "S0", "u0", "v0", "eta"); Y = range(1993, 2010); cw = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None]; cf = np.cos(np.deg2rad(np.linspace(-90, 90, 181)))[:, None]
k = int(np.load(f"{H}/old_2010-01-01/ens_2010-01-01_m00.npz")["k100"]); n_lev = np.load(f"{STORE}/2010-01-01.npy", mmap_mode="r").shape[0]; C_ = json.load(open(f"{STORE}/meta.json"))["channels"]; assert n_lev == len(C_) and [C_[i].split("_")[0] for i in (0, k, 75, 150, 225, 300)] == ["thetao", "thetao", "so", "uo", "vo", "zos"], C_[300]


def day(d):                                            # ORAS5 on the model's points; NaN where it has no data
    a = np.load(f"{STORE}/{d}.npy", mmap_mode="r"); T, Tk, S, u, v, e = (np.asarray(a[i], float) for i in (0, k, 75, 150, 225, 300)); uf = .5 * (np.roll(u, 1, 1) + u); return {"T0": T, "T100": Tk, "S0": S, "u0": np.concatenate([uf, uf[:, :1]], 1), "v0": np.concatenate([v[:1] * np.nan, .5 * (v[:-1] + v[1:]), v[:1] * np.nan]), "eta": e}


def usual(d):                                          # mean of 1993-2009 for this calendar day and the days 5 before and after
    x = [day(np.datetime64(f"{y}-{str(d)[5:]}") + D(o)) for y in Y for o in (-5, 0, 5)]; return {q: np.mean([z[q] for z in x], 0) for q in V}


out = {}
with ThreadPoolExecutor(16) as ex:
    for s in ("2010-01-01", "2010-07-01"):
        z = np.load(f"{H}/old_{s}/ens_{s}_m00.npz"); d0 = np.datetime64(s); model = {q: z[q] for q in V}; assert len(model["T0"]) == 365
        O = dict(zip([0] + L, ex.map(lambda n: day(d0 + D(n)), [0] + L))); C = dict(zip([0] + L, ex.map(lambda n: usual(d0 + D(n)), [0] + L))); mask = {"T0": z["wet0"], "T100": z["wet100"], "S0": z["wet0"], "u0": z["um0"], "v0": z["vm0"], "eta": z["wet0"]}; out[s] = {}
        for q in V:
            ok = (mask[q] > 0) & np.isfinite(sum(O[n][q] + C[n][q] for n in O)); w = (cf if q == "v0" else cw) * ok
            if q == "u0": w[:, -1] = 0                  # the seam edge is stored twice
            m0 = (lambda x: x - (w * np.where(ok, x, 0)).sum() / w.sum()) if q == "eta" else (lambda x: x); err = lambda x, n: float((w * np.abs(np.where(ok, m0(x) - m0(O[n][q]), 0))).sum() / w.sum())
            out[s][q] = {"model": [err(model[q][n - 1].astype(float), n) for n in L], "nothing changes": [err(O[0][q], n) for n in L], "start + usual change": [err(O[0][q] + C[n][q] - C[0][q], n) for n in L], "usual field": [err(C[n][q], n) for n in L]}
            r = out[s][q]; cross = lambda ref: next((n for i, n in enumerate(L) if all(r["model"][j] < r[ref][j] for j in range(i, len(L)))), None); first = lambda ref: next((n for i, n in enumerate(L) if r["model"][i] < r[ref][i]), None)
            print(s, q, "| model better than \"nothing changes\" first on day", first("nothing changes"), "and on every later listed day from", cross("nothing changes"), "| than start + usual change: first", first("start + usual change"), "on every later listed day from", cross("start + usual change"), "| errors on days 1, 6, 30, 90, 180, 365:", {n: [round(r[n][L.index(i)], 4) for i in (1, 6, 30, 90, 180, 365)] for n in r}, flush=True)
json.dump(dict(leads=L, error=out), open(f"{P}/lead.json", "w"))
N = {"T0": ("surface temperature", "K", 1), "T100": ("temperature at 97 m", "K", 1), "S0": ("surface salinity", "g/kg", 1), "cur": ("surface currents (mean of both components)", "cm/s", 100), "eta": ("sea level (global mean removed)", "cm", 100)}; col = {"model": "#009E73", "nothing changes": "#000000", "start + usual change": "#0072B2", "usual field": "#E69F00"}
fig, ax = plt.subplots(2, 3, figsize=(17, 9), layout="constrained"); a = ax.ravel()
for x, (q, (t, u, f)) in zip(a, N.items()):
    for n, c in col.items():
        g = [f * np.mean([out[s][p][n] for p in (("u0", "v0") if q == "cur" else (q,))], 0) for s in out]; x.plot(L, np.mean(g, 0), color=c, lw=2.5, ls="--" if n != "model" else "-", label=n)
        for y in g: x.plot(L, y, color=c, lw=.8, alpha=.6)
    x.set_xscale("log"); x.set_xticks([1, 3, 6, 10, 30, 90, 180, 365], ["1", "3", "6", "10", "30", "90", "180", "365"]); x.minorticks_off(); x.set_ylim(0); x.set_title(t); x.set_xlabel("forecast day"); x.set_ylabel(f"mean absolute error ({u})"); x.grid(alpha=.3)
a[5].axis("off"); a[5].legend(*a[0].get_legend_handles_labels(), loc="center", frameon=False, fontsize=13, title="thick: mean of two starts (1 Jan, 1 Jul 2010)\nthin: each start", title_fontsize=12); fig.suptitle("Error against forecast day: one-year runs of the new model (26 Dec parameters) against ORAS5"); fig.savefig(f"{P}/lead.png", dpi=100); print("LEAD_DONE")
