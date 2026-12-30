"""Where the surface temperature error sits: under sea ice, below the freezing point, or in open water. Rule: ice_prereg.txt."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = json.load(open("/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274/final/energy_eval.json"))["protocol"]["dates"]
STORE = "/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"; A = ("untrained", "start", "trained", "hand"); K = 6; nd = len(P); assert nd == 32
freeze = lambda s: -0.0575 * s + 1.710523e-3 * np.maximum(s, 0) ** 1.5 - 2.154996e-4 * s ** 2   # UNESCO 1983, surface
Z = ("all", "open", "ice"); R = np.zeros((4, nd, 2, 3)); SQ = np.zeros((4, nd, 2, 3)); below = np.zeros((4, nd)); area = np.zeros(nd); extra = np.zeros((4, 180))
for j, d in enumerate(P):
    o = np.load(f"{STORE}/{np.datetime64(d) + K}.npy", mmap_mode="r"); T = np.asarray(o[0], float); c = np.nan_to_num(np.asarray(o[302], float)); assert 0 <= c.min() and .5 < c.max() <= 1.001, (c.min(), c.max())
    for i, a in enumerate(A):
        z = np.load(f"{a}_{d}/ens_{d}_m00.npz"); w = np.cos(np.deg2rad(z["lat"]))[:, None] * ((z["wet0"] > 0) & np.isfinite(T)); m, s = (z[q][K - 1].astype(float) for q in ("T0", "S0")); f = freeze(s); area[j] = w[c > .15].sum() / w.sum(); below[i, j] = 100 * w[m < f - .05].sum() / w.sum()
        for l, x in enumerate((m, np.maximum(m, f))):
            e = np.nan_to_num(x - T) ** 2 * w
            if l == 0: extra[i] += e.sum(1) / w.sum() / nd
            for q, k in enumerate((w >= 0, c <= .15, c > .15)): SQ[i, j, l, q] = e[k].sum() / w.sum(); R[i, j, l, q] = np.sqrt(e[k].sum() / w[k].sum())
lat = z["lat"]; old = np.load("surf.npz"); assert list(old["dates"]) == list(P) and np.allclose(R[:3, :, 0, 0], old["R"][:, :, K - 1, 0], rtol=1e-6); print("CONTROL reproduces surf.npz for untrained, start, trained")
print("ice area %.1f %% of the ocean; water more than 0.05 K below freezing, %% of the ocean:" % (100 * area.mean()), dict(zip(A, below.mean(1).round(2))))
rng = np.random.default_rng(0); I = rng.integers(0, nd, (10000, nd)); V = {}
for i, l in ((2, 0), (2, 1), (3, 2), (3, 0)):
    for f in (0, 1):
        for q, n in enumerate(Z):
            x, y = R[i, :, f, q], R[l, :, f, q]; p = 100 * (x[I].mean(1) / y[I].mean(1) - 1); V[i, l, f, n] = 100 * (x.mean() / y.mean() - 1), *np.quantile(p, (.025, .975))
            print(f"{A[i]:8s} against {A[l]:9s} {'floored' if f else 'as run '} {n:4s} RMS {y.mean():.4f} -> {x.mean():.4f}: %+.2f %% [%+.2f, %+.2f]" % V[i, l, f, n], "lower on", int((x < y).sum()))
    dS = SQ[i].mean(0) - SQ[l].mean(0); print("   change of the squared error [1e-3 K^2]: all %+.2f, open %+.2f (%.0f %%), ice %+.2f (%.0f %%); with floor %+.2f (floor removes %.0f %%)" % (1e3 * dS[0, 0], 1e3 * dS[0, 1], 100 * dS[0, 1] / dS[0, 0], 1e3 * dS[0, 2], 100 * dS[0, 2] / dS[0, 0], 1e3 * dS[1, 0], 100 * (1 - dS[1, 0] / dS[0, 0])))
dS = SQ[2].mean(0) - SQ[0].mean(0); so = dS[0, 1] / dS[0, 0]; hold = V[2, 0, 0, "open"][0] < .5 * V[2, 0, 0, "all"][0] and dS[1, 0] <= .5 * dS[0, 0]
print("RULE missing ice is the main cause of the harm:", "HOLDS" if hold else "REFUTED" if so >= .75 else "MIXED"); np.savez("ice.npz", R=R, SQ=SQ, below=below, area=area, dates=np.array(P))
C = dict(untrained="#0072B2", start="#E69F00", trained="#009E73", hand="#D55E00"); N = dict(untrained="untrained", start="start of training", trained="trained", hand="hand-set")
fig, ax = plt.subplots(1, 3, figsize=(19, 6), layout="constrained")
for i, a in enumerate(A):
    v = [R[i, :, 0, 0].mean(), R[i, :, 0, 1].mean(), R[i, :, 0, 2].mean(), R[i, :, 1, 0].mean()]; b = ax[0].bar(np.arange(4) + .2 * (i - 1.5), v, .19, color=C[a], label=N[a]); ax[0].bar_label(b, fmt="%.2f", fontsize=8)
    ax[1].plot(1e3 * extra[i], lat, color=C[a], lw=2, label=N[a])
ax[0].set_xticks(range(4), ["all water", "open water", "under sea ice", "all water, model held\nat freezing (scoring only)"]); ax[0].set(title="Surface temperature error on day 6", ylabel="RMS error [K]"); ax[1].set(title="Contribution of each latitude row to the squared error", xlabel="squared error [1e-3 K²]", ylabel="latitude [°]"); b = ax[2].bar([N[a] for a in A], below.mean(1), color=[C[a] for a in A]); ax[2].bar_label(b, fmt="%.1f %%"); ax[2].set(title="Ocean surface colder than its freezing point", ylabel="share of the ocean area [%]")
for p in ax[:2]: p.legend(); p.grid(alpha=.3)
fig.suptitle("OceanBench, 32 unseen dates 2018-2022, one forecast each, against ORAS5; the model has no sea-ice formation"); fig.savefig("ice.png", dpi=90); print("ICE_DONE")
