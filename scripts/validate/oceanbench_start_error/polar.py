"""Error of the scored forecasts by latitude: does the polar filter (cutoff 60 deg) show? Reads model_oldparams_s8/ (README.txt)."""
import glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; std = json.load(open(f"{P}/start_0/start.json"))["spread"]; F = sorted(glob.glob(f"{P}/model_oldparams_s8/fields_*.npz")); edges = np.arange(-80, 81, 5); K = ("T", "S", "u", "v", "eta"); tot = {}
for f in F:
    z = np.load(f)
    for k in K:
        w = z[f"w_{k}"].astype(float); w = w[..., None] if w.ndim == 2 else w; lat = np.linspace(-90, 90, 181) if k == "v" else np.linspace(-89.5, 89.5, 180); g = lambda n: np.atleast_3d(z[n].astype(float)) if z[n].ndim == 2 else z[n].astype(float)
        for d in (1, 6):
            o = g(f"oras{d}_{k}"); m, s = g(f"model{d}_{k}"), g(f"start_{k}")
            if k == "eta": m, s, o = (q - (w * q).sum() / w.sum() for q in (m, s, o))
            for n, e in (("model", np.abs(m - o)), ("still", np.abs(s - o))):
                b = np.array([(w * e)[(lat >= a) & (lat < a + 5)].sum() for a in edges[:-1]]) / w.sum() / std[k]; tot[k, d, n] = tot.get((k, d, n), 0) + b / len(F)
            b = np.array([w[(lat >= a) & (lat < a + 5)].sum() for a in edges[:-1]]) / w.sum(); tot[k, d, "weight"] = b
six = lambda d, n: sum(tot[k, d, n] for k in K) / 5; far = np.abs(edges[:-1] + 2.5) > 60
for d in (1, 6): x = six(d, "model") - six(d, "still"); print(f"day {d}: extra error over nothing changes {x.sum():.4f}, poleward of 60 deg {x[far].sum():.4f} = {100 * x[far].sum() / x.sum():.0f} % on {100 * np.mean([tot[k, d, 'weight'][far].sum() for k in K]):.0f} % of the weight; by variable", {k: f"{100 * (tot[k, d, 'model'] - tot[k, d, 'still'])[far].sum() / (tot[k, d, 'model'] - tot[k, d, 'still']).sum():.0f} %" for k in K})
for a, i in zip(edges[:-1], range(len(edges) - 1)): print(f"{a:4d} to {a + 5:4d}", {k: (round(float(tot[k, 1, 'model'][i] / max(tot[k, 1, 'weight'][i], 1e-9)), 3), round(float(tot[k, 1, 'still'][i] / max(tot[k, 1, 'weight'][i], 1e-9)), 3)) for k in K})
z = np.load(F[0]); w = z["w_u"].astype(float); E = {}                                                           # zonal spectra of u: how much of the start's small scales is left after a day
for name, (a, b) in {"40-59 S": (31, 50), "61-75 S": (15, 29), "40-59 N": (130, 149), "61-75 N": (151, 165)}.items():
    p = {n: sum((np.abs(np.fft.rfft((z[n][j, :360] * (w[j, :360] > 0)).astype(float), axis=0)) ** 2 * w[j, :360].mean(0)).sum(-1) for j in range(a, b)) for n in ("start_u", "model1_u", "oras1_u")}; c = lambda q, lo, hi: q[lo:hi].sum(); print(name, "energy of u left after a day, model / ORAS5, wavelengths of >36, 36-12, 12-6, 6-3, 3-2 cells:", [f"{c(p['model1_u'], lo, hi) / c(p['start_u'], lo, hi):.2f} / {c(p['oras1_u'], lo, hi) / c(p['start_u'], lo, hi):.2f}" for lo, hi in ((1, 10), (10, 30), (30, 60), (60, 120), (120, 181))])
fig, ax = plt.subplots(1, 2, figsize=(14, 5), layout="constrained"); c = edges[:-1] + 2.5
for x, d in zip(ax, (1, 6)):
    x.bar(c, 100 * (six(d, "model") - six(d, "still")) / (six(d, "model") - six(d, "still")).sum(), 4.4, color="#D55E00", label="share of the extra error"); x.step(c, 100 * np.mean([tot[k, d, "weight"] for k in K], 0), where="mid", color="k", lw=2, label="share of the scored volume"); [x.axvline(q, color="#0072B2", ls="--", lw=1.5) for q in (-60, 60)]; x.set(xlabel="latitude", ylabel="%", title=f"Forecast day {d}, mean of {len(F)} start dates"); x.legend(frameon=False)
ax[0].text(61, ax[0].get_ylim()[1] * .8, "filter\nstarts", color="#0072B2"); fig.suptitle("Where the model loses against \"nothing changes\""); fig.savefig(f"{P}/polar.png", dpi=110); print("POLAR_DONE")
