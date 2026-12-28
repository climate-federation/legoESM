"""Where the current error of the first days sits: by depth, by latitude, depth-mean flow against the rest. 4 held-out dates, fields saved by mae.py (STRIDE 8)."""
import glob, json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; R = f"{P}/model_oldparams_s8"
files = sorted(glob.glob(f"{R}/fields_*.npz")); assert files, R; TAG = "" if len(files) == 4 else f"_{len(files)}date"
rows = {r["date"]: r["mae"] for r in json.load(open(f"{P}/model_oldparams/mae.json"))["rows"]}
dz = np.loadtxt(f"{R}/dz.txt"); zi = np.r_[0, np.cumsum(dz)]; z = .5 * (zi[1:] + zi[:-1])
LAY = ((0, 50), (50, 200), (200, 1000), (1000, 3000), (3000, 9999)); BAND = ((0, 10), (10, 30), (30, 60), (60, 90)); D = (1, 3, 6)
acc, maps, worst = {}, {}, 0.
for f in files:
    q = {k: v.astype(np.float64) for k, v in np.load(f).items()}; date = f[-14:-4]
    for c in ("u", "v"):
        w = q[f"w_{c}"]; n = w.shape[0]; lat = np.abs(np.linspace(-89.5, 89.5, 180) if n == 180 else np.linspace(-90, 90, 181))[:, None, None]
        for d in D:
            o = q[f"oras{d}_{c}"]
            for m, x in (("model", q[f"model{d}_{c}"]), ("nothing changes", q[f"start_{c}"])):
                e = np.where(w > 0, x - o, 0.); tot = (w * np.abs(e)).sum()
                if m == "model" and d == 6: worst = max(worst, abs(tot / w.sum() / rows[date][5][c] - 1))   # weights saved for day 6
                H = w.sum(-1, keepdims=True); eb = np.divide((w * e).sum(-1, keepdims=True), H, out=np.zeros_like(H), where=H > 0)
                xb, ob = (np.divide((w * np.where(w > 0, t, 0.)).sum(-1, keepdims=True), H, out=np.zeros_like(H), where=H > 0) for t in (x, o))
                g = lambda t: float((w * t).sum())
                a = acc.setdefault((c, d, m), {}); add = lambda k, v: a.setdefault(k, []).append(v)
                add("mae", tot / w.sum()); add("depth-mean share of squared error", g(eb ** 2 * np.ones_like(e)) / g(e ** 2))
                add("mae of the depth-mean flow", float((H * np.abs(eb)).sum() / H.sum())); add("mae of the rest", g(np.abs(e - eb * (w > 0))) / w.sum())
                add("energy / ORAS5", g(np.where(w > 0, x, 0) ** 2) / g(np.where(w > 0, o, 0) ** 2)); add("energy of the depth-mean flow / ORAS5", float((H * xb ** 2).sum() / (H * ob ** 2).sum()))
                add("prof", np.divide((w * np.abs(e)).sum((0, 1)), w.sum((0, 1)), out=np.full(z.size, np.nan), where=w.sum((0, 1)) > 0))
                add("layers", [(w * np.abs(e))[..., (z >= a0) & (z < a1)].sum() / tot for a0, a1 in LAY]); add("bands", [(w * np.abs(e) * ((lat >= a0) & (lat < a1 + (a1 == 90)))).sum() / tot for a0, a1 in BAND])
                add("band mae", [(w * np.abs(e) * ((lat >= a0) & (lat < a1 + (a1 == 90)))).sum() / (w * ((lat >= a0) & (lat < a1 + (a1 == 90)))).sum() for a0, a1 in BAND])
                if m == "model" and d in (1, 6): maps.setdefault((c, d), []).append(np.where(H[..., 0] > 0, eb[..., 0], np.nan))
print(f"CONTROL error of day 6 from the saved fields against mae.json: {worst:.1e}", "PASS" if worst < 1e-5 else "FAIL")
for (c, d, m), a in acc.items():
    print(f"{c} day {d} {m:16s}", " | ".join(f"{k} {np.mean(v) * (100 if 'mae' in k else 1):.3f}" for k, v in a.items() if np.ndim(v[0]) == 0), "| layers", np.round(np.mean(a["layers"], 0), 2), "| bands", np.round(np.mean(a["bands"], 0), 2), "| cm/s per band", np.round(100 * np.mean(a["band mae"], 0), 2))
for (c, d), v in maps.items():   # a pattern that is the same on all four dates is systematic
    v = np.array(v); print(f"depth-mean {c} error day {d}: rms of the 4-date mean / rms of one date = {np.sqrt(np.nanmean(v.mean(0) ** 2) / np.nanmean(v ** 2)):.2f} ({len(v) ** -.5:.2f} if unrelated, 1 if always the same)")
C = {"model": "#009E73", "nothing changes": "#000000"}; LS = {1: ":", 3: "--", 6: "-"}
fig = plt.figure(figsize=(15, 8), layout="constrained"); G = fig.add_gridspec(2, 3)
for i, (c, t) in enumerate((("u", "eastward"), ("v", "northward"))):
    ax = fig.add_subplot(G[i, 0])
    for d in D:
        for m in C: ax.plot(100 * np.mean(acc[c, d, m]["prof"], 0), z, color=C[m], ls=LS[d], lw=2, label=f"{m}, day {d}")
    ax.set_yscale("symlog", linthresh=100); ax.set_ylim(5500, 0); ax.set_xlim(0); ax.grid(alpha=.3); ax.set_xlabel("mean absolute error (cm/s)"); ax.set_ylabel("depth (m)"); ax.set_title(f"{t} current"); ax.legend(frameon=False, fontsize=8)
    for j, d in enumerate((1, 6)):
        ax = fig.add_subplot(G[i, j + 1]); a = 100 * np.mean(maps[c, d], 0); im = ax.imshow(a, origin="lower", extent=(0, 360, -90, 90), cmap="PuOr_r", vmin=-4, vmax=4, aspect="auto"); ax.set_facecolor("0.8"); ax.set_title(f"{t}, depth-mean flow: model minus ORAS5, day {d}"); ax.set_xlabel("longitude (°E)"); ax.set_ylabel("latitude (°)")
fig.colorbar(im, ax=fig.axes[-1], label="cm/s", shrink=.8); fig.suptitle("Where the current error of the first days sits (mean of these held-out dates: " + ", ".join(f[-14:-4] for f in files) + ")"); fig.savefig(f"{P}/where{TAG}.png", dpi=110); print("WHERE_DONE")
