"""One-year runs: 26 Dec training, its parameters in the 27 Dec model and in the new one, and the new training.  Rule in prereg.txt."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from pathlib import Path
import multiprocessing
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
N = Path(__file__).parent; H = N.parent; STORE = Path("/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"); lat = -89.5 + np.arange(180); S = (("2010-01-01", (30, 60), "30-60° N"), ("2010-07-01", (-60, -30), "30-60° S"))
ARMS = [("26 Dec training", lambda s: H / f"year/final_{s}_m0_d365", "#000000"), ("27 Dec model, 26 Dec parameters", lambda s: H / f"dec27/old_{s}", "#E69F00"), ("new model, 26 Dec parameters", lambda s: H / f"persist27/year_nemo/{s}", "#0072B2"), ("new training", lambda s: N / f"new_{s}", "#009E73")]
ke = lambda u, v: .5 * ((.5 * (u[..., :-1] + u[..., 1:])) ** 2 + (.5 * (v[..., :-1, :] + v[..., 1:, :])) ** 2)


def start(q):
    s, (l, h), band = q; z0 = np.load(next(ARMS[0][1](s).glob("ens_*.npz"))); k = int(z0["k100"]); wet = np.stack([z0["wet0"] > 0, (z0["wet0"] > 0) & (z0["wet100"] > 0)]); um, vm = z0["um0"] > 0, z0["vm0"] > 0; out = {}
    def oras(d):
        a = np.load(STORE / f"{np.datetime64(s) + d}.npy", mmap_mode="r"); u, v = (np.nan_to_num(np.asarray(a[i], float)) for i in (150, 225)); uf = .5 * (np.roll(u, 1, 1) + u)
        return np.asarray(a[[0, k]], float), ke(np.concatenate([uf, uf[:, :1]], 1) * um, np.concatenate([v[:1] * 0, .5 * (v[:-1] + v[1:]), v[:1] * 0]) * vm)
    with ThreadPoolExecutor(16) as ex: O, K = (np.stack(x) for x in zip(*ex.map(oras, range(1, 366))))
    O = O.swapaxes(0, 1); ok = wet & np.isfinite(O).all(1); cw = np.cos(np.deg2rad(lat))[:, None] * ok[0]   # ok[0] surface, ok[1] 97 m
    wb = np.cos(np.deg2rad(lat))[:, None] * ok * ((lat > l) & (lat < h))[:, None]; wb /= wb.sum((1, 2), keepdims=True); wg = cw / cw.sum(); wt = cw * ((np.abs(lat) > 10) & (np.abs(lat) < 30))[:, None]; wt /= wt.sum()
    for n, p, _ in ARMS:
        f = list(p(s).glob("ens_*.npz"))
        if not f: continue
        z = np.load(f[0]); L = min(365, len(z["T0"])); E = np.where(ok[:, None], np.stack([z["T0"][:L], z["T100"][:L]]).astype(float) - O[:, :L], 0); u, v = z["u0"][:L].astype(float), z["v0"][:L].astype(float); q, o = (ke(u, v) * wt).sum((1, 2)), (K * wt).sum((1, 2))
        out[n] = dict(L=L, line=((E[0] * wb[0]).sum((1, 2)), (E[1] * wb[1]).sum((1, 2)), (E[0] * wg).sum((1, 2))), pk=max(np.abs(u).max(), np.abs(v).max()), kr=[q[i:j].mean() / o[i:j].mean() for i, j in ((29, 59), (210, 240), (335, 365)) if L >= j],
                      fin=L == 365 and all(np.isfinite(z[x][:L][:, ok[int(x == "T100")]]).all() for x in ("T0", "S0", "T100", "eta")))
    return s, out


with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as ex: R = dict(ex.map(start, S))
fig, ax = plt.subplots(2, 3, figsize=(18, 9), layout="constrained", sharey="col"); BAD = {}
for r, (s, _, band) in enumerate(S):
    c0 = R[s][ARMS[0][0]]["line"][2][215:245].mean()
    for n, _, c in ARMS:
        if n not in R[s]: print(f"{s} {n}: NO OUTPUT"); BAD.setdefault(n, []).append(f"{s}: no output"); continue
        x = R[s][n]; sfc, deep, glob = x["line"]; m = (sfc[215:245].mean(), deep[260:290].mean(), glob[215:245].mean()) if x["L"] == 365 else (np.nan,) * 3
        for a, y in zip(ax[r], x["line"]): a.plot(np.arange(1, x["L"] + 1), y, color=c, lw=2, label=n)
        q = {"365 d finite": x["fin"], "speed": x["pk"] < 3, "surface": abs(m[0]) <= 1, "97 m": abs(m[1]) <= 1, "global": abs(m[2]) <= abs(c0), "kinetic energy": len(x["kr"]) == 3 and .5 <= min(x["kr"]) and max(x["kr"]) <= 1.5}; BAD.setdefault(n, []).extend(f"{s}: {k}" for k, b in q.items() if not b)
        print(f"{s} {n}: {x['L']} days, finite {x['fin']}, top speed {x['pk']:.2f} m/s, 10-30 deg kinetic energy / ORAS5 " + " ".join(f"{v:.2f}" for v in x["kr"]) + f"; {band} surface days 216-245 {m[0]:+.2f} K, 97 m days 261-290 {m[1]:+.2f} K, global surface days 216-245 {m[2]:+.2f} K, last day {glob[-1]:+.2f} K")
    for a, t in zip(ax[r], (f"{band}, surface", f"{band}, 97 m", "global ocean, surface")): a.axhline(0, color="0.55", lw=1.5); a.grid(alpha=.3); a.set(title=f"start {s}: {t}", xlabel="day of run", ylabel="model minus ORAS5 [K]")
for n, b in BAD.items(): print(f"YEAR RULE {n}: " + ("PASS" if not b else "FAIL " + ", ".join(b)))
fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4, frameon=False, fontsize=11); fig.suptitle("One-year OceanBench runs against ORAS5 (1 member each, 365 days)"); fig.savefig(N / "year.png", dpi=100); print("YEAR_DONE")
