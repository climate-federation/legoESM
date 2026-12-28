"""Model error / error of "nothing changes" after smoothing both over n x n cells: is small scale the reason the model loses? 4 dates, saved fields."""
import glob
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; files = sorted(glob.glob(f"{P}/model_oldparams_s8/fields_*.npz")); assert len(files) == 4
V = {"T": "temperature", "S": "salinity", "u": "eastward current", "v": "northward current", "eta": "sea level"}; W, D = (1, 3, 5, 9), (1, 3, 6)


def box(a, r):
    """Sum over (2r+1)^2 cells of (lat, lon, lev), periodic in longitude."""
    if r == 0: return a
    a = np.pad(np.pad(a, ((r, r), (0, 0), (0, 0))), ((0, 0), (r, r), (0, 0)), mode="wrap"); s = 2 * r + 1
    c = np.pad(a.cumsum(0).cumsum(1), ((1, 0), (1, 0), (0, 0))); return c[s:, s:] - c[:-s, s:] - c[s:, :-s] + c[:-s, :-s]


# self-test: constant stays constant, a single cell spreads over n x n cells, also across the date line
z = np.zeros((20, 30, 1)); z[10, 0] = 9.; b = box(z, 1) / 9; assert np.allclose(box(np.ones((20, 30, 1)), 1)[1:-1], 9) and np.isclose(b.sum(), 9) and (b[9:12, [29, 0, 1]] == 1).all()
E = np.zeros((2, len(V), len(D), len(W), len(files)))
for n, f in enumerate(files):
    q = {k: v.astype(np.float64) for k, v in np.load(f).items()}
    for i, k in enumerate(V):
        cut = lambda a: (a[:, :360] if a.ndim == 3 else a[..., None]); w = cut(q[f"w_{k}"])
        for j, d in enumerate(D):
            o = cut(q[f"oras{d}_{k}"])
            for m, x in enumerate((f"model{d}_{k}", f"start_{k}")):
                e = np.where(w > 0, cut(q[x]) - o, 0.)
                if k == "eta": e = np.where(w > 0, e - (w * e).sum() / w.sum(), 0.)
                for l, c in enumerate(W):
                    r = c // 2; hb = box(w, r); s = np.divide(box(w * e, r), hb, out=np.zeros_like(e), where=(hb > 0) & (w > 0)); E[m, i, j, l, n] = (w * np.abs(s)).sum() / w.sum()
R = E.mean(-1)[0] / E.mean(-1)[1]
for i, (k, name) in enumerate(V.items()):
    for j, d in enumerate(D): print(f"{name:18s} day {d}: model / nothing changes at", " ".join(f"{c} cells {R[i, j, l]:.2f}" for l, c in enumerate(W)), "| model lower on", [int((E[0, i, j, l] < E[1, i, j, l]).sum()) for l in range(len(W))], "of 4")
fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True, layout="constrained")
for j, (a, d) in enumerate(zip(ax, D)):
    for i, (n, c) in enumerate(zip(V.values(), ("#D55E00", "#E69F00", "#0072B2", "#56B4E9", "#009E73"))): a.plot(range(len(W)), R[i, j], color=c, marker="o", lw=2, label=n)
    a.axhline(1, color="k", ls="--"); a.set_xticks(range(len(W)), [f"{c}°" for c in W]); a.set_title(f"forecast day {d}"); a.set_xlabel("both sides smoothed over"); a.grid(alpha=.3)
ax[0].set_ylabel('error of the model / error of "nothing changes"'); ax[0].set_ylim(0); ax[0].legend(frameon=False, loc="lower right"); ax[0].text(-.1, .93, "below the line:\nthe model is better", ha="left", va="top")
fig.suptitle("Does the model win on the scales a 1-degree model can hold? Four held-out dates, all 75 levels by volume, against ORAS5"); fig.savefig(f"{P}/scale.png", dpi=110); print("SCALE_DONE")
