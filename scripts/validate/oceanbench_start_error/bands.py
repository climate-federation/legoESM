"""Are the currents near the equator better or only bounded?  Surface currents of the one-year runs (two starts, days 1-365) and the saved held-out forecasts (4 dates, all levels), present setup against the new one."""
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing, os
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = Path(__file__).parent; H = P.parent; NAME = os.environ.get("NAME", "nemo"); STORE = Path("/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"); lat = -89.5 + np.arange(180); lon = .5 + np.arange(360)
RUN = {"present setup": lambda s: H / f"dec27/old_{s}", "new setup": lambda s: P / f"year_{NAME}/{s}"}; COL = {"ORAS5": "#000000", "present setup": "#D55E00", "new setup": "#0072B2"}; BANDS = {"0-5": (0, 5), "5-10": (5, 10), "10-30": (10, 30), "30-60": (30, 60)}
cen = lambda u, v: np.stack([.5 * (u[..., :-1] + u[..., 1:]), .5 * (v[..., :-1, :] + v[..., 1:, :])])


def start(s):
    z0 = np.load(next(RUN["present setup"](s).glob("ens_*.npz"))); um, vm, wet = z0["um0"] > 0, z0["vm0"] > 0, z0["wet0"] > 0
    def oras(d):
        a = np.load(STORE / f"{np.datetime64(s) + d}.npy", mmap_mode="r"); u, v = (np.nan_to_num(np.asarray(a[i], float)) for i in (150, 225)); f = .5 * (np.roll(u, 1, 1) + u)
        return cen(np.concatenate([f, f[:, :1]], 1) * um, np.concatenate([v[:1] * 0, .5 * (v[:-1] + v[1:]), v[:1] * 0]) * vm)
    with ThreadPoolExecutor(16) as ex: O = np.stack(list(ex.map(oras, range(1, 366))), 1)      # (u, v), day, lat, lon
    D = {"ORAS5": O} | {n: cen(z["u0"][:365].astype(float), z["v0"][:365].astype(float)) for n, f in RUN.items() for z in [np.load(next(f(s).glob("ens_*.npz")))]}
    still = np.abs(O - O[:, :1]).sum(0); w = np.cos(np.deg2rad(lat))[:, None] * wet; pac = w * ((lon > 160) & (lon < 260)); out = {}
    for n, x in D.items():
        assert x.shape == O.shape and np.isfinite(x[..., wet]).all(), (n, x.shape)
        out[n] = dict(u=(x[0].mean(0) * pac).sum(1) / np.maximum(pac.sum(1), 1e-9), ke=((x ** 2).sum(0).mean(0) / 2 * w).sum(1), err=(np.abs(x - O).sum(0).mean(0) * w).sum(1), mean=(np.abs(x.mean(1) - O.mean(1)).sum(0) * w).sum(1), fast=np.abs(x[:, :, np.abs(lat) < 5]).max())
    return s, out, w.sum(1)


with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("fork")) as ex: R = list(ex.map(start, ("2010-01-01", "2010-07-01")))
for s, out, w in R:
    for b, (lo, hi) in BANDS.items():
        m = (np.abs(lat) >= lo) & (np.abs(lat) < hi); q = lambda n, k: out[n][k][m].sum() / w[m].sum()
        print(f"year from {s}, {b} deg: kinetic energy / ORAS5", {n: round(q(n, "ke") / q("ORAS5", "ke"), 2) for n in RUN}, "| daily error |du|+|dv| cm/s", {n: round(100 * q(n, "err"), 2) for n in RUN}, "| error of the yearly mean", {n: round(100 * q(n, "mean"), 2) for n in RUN})
    print(f"year from {s}: largest daily surface component within 5 deg", {n: round(float(out[n]["fast"]), 2) for n in out})
F = sorted(p.name for p in (P / "full_weak").glob("fields_*.npz")); e = {}
for f in F:
    old, new = np.load(P / "model_oldparams_s8" / f), np.load(P / "full_weak" / f)
    for k in ("u", "v"):
        w = new[f"w_{k}"].astype(float); y = np.linspace(-90, 90, 181) if k == "v" else lat
        for d in (1, 3, 6):
            assert np.array_equal(old[f"oras{d}_{k}"], new[f"oras{d}_{k}"])
            for n, x in (("nothing changes", new[f"start_{k}"]), ("present setup", old[f"model{d}_{k}"]), ("new setup", new[f"model{d}_{k}"])):
                q = np.abs(x.astype(float) - new[f"oras{d}_{k}"]) * w
                for b, (lo, hi) in BANDS.items(): m = (np.abs(y) >= lo) & (np.abs(y) < hi); e[n, d, b] = e.get((n, d, b), 0) + 100 * q[m].sum() / w[m].sum() / len(F)
for b in BANDS: print(f"forecast, {len(F)} dates, all levels, {b} deg, error |du|+|dv| cm/s on days 1, 3, 6:", {n: [round(e[n, d, b], 2) for d in (1, 3, 6)] for n in ("nothing changes", "present setup", "new setup")})
fig, ax = plt.subplots(1, 3, figsize=(17, 5.2), layout="constrained")
for n, c in COL.items(): ax[0].plot(lat, 100 * np.mean([o[n]["u"] for _, o, _ in R], 0), color=c, lw=2.6, label=n)
ax[0].axhline(0, color="0.6", lw=1); ax[0].set(xlim=(-20, 20), xlabel="latitude [°N]", ylabel="eastward surface current [cm/s]", title="Mean over one year, Pacific 160°E-100°W"); ax[0].legend(frameon=False)
for i, n in enumerate(RUN):
    v = [np.mean([o[n]["ke"][m].sum() / o["ORAS5"]["ke"][m].sum() for _, o, _ in R]) for lo, hi in BANDS.values() for m in [(np.abs(lat) >= lo) & (np.abs(lat) < hi)]]; [ax[1].text(q.get_x() + q.get_width() / 2, h + .01, f"{h:.2f}", ha="center", fontsize=9) for q, h in zip(ax[1].bar(np.arange(4) + .4 * (i - .5), v, .37, color=COL[n], label=n), v)]
ax[1].axhline(1, color="k", lw=1.6); ax[1].set_xticks(range(4), [f"{b}°" for b in BANDS]); ax[1].set(xlabel="latitude band, both hemispheres", ylabel="kinetic energy / ORAS5 (line at 1)", title="Surface kinetic energy over one year")
for i, n in enumerate(("nothing changes", "present setup", "new setup")):
    v = [e[n, 6, b] for b in BANDS]; [ax[2].text(q.get_x() + q.get_width() / 2, h + .05, f"{h:.1f}", ha="center", fontsize=9) for q, h in zip(ax[2].bar(np.arange(4) + .27 * (i - 1), v, .25, color=COL.get(n, "0.6"), label=n), v)]
ax[2].set_xticks(range(4), [f"{b}°" for b in BANDS]); ax[2].set(xlabel="latitude band, both hemispheres", ylabel="error of the current, |Δu| + |Δv| [cm/s]", title=f"Day-6 forecast error, all depths, {len(F)} held-out dates"); ax[2].legend(frameon=False)
[a.spines[["top", "right"]].set_visible(False) for a in ax]; fig.suptitle("OceanBench currents by latitude: one-year runs from 2010-01-01 and 2010-07-01 (left, middle) and forecasts (right)"); fig.savefig(P / "bands.png", dpi=110); print("BANDS_DONE")
