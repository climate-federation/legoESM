"""H4c: do the model's depth-varying currents after a day exceed ORAS5's by the factor that averaging twice predicts? Open-ocean squares, frictionless and scored run (README.txt)."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; N, late = 24, (16, 24, 32, 48)          # squares of 24 cells; mean of 8, 12, 16 and 24 h to damp free waves
w = np.load(f"{P}/model_oldparams_s8/fields_2018-01-05.npz"); W = {c: w[f"w_{c}"].astype(float) for c in "uv"}; lat = np.linspace(-89.5, 89.5, 180); LEV = (24, 32, 40)                    # about 100, 300 and 900 m
zc = np.cumsum(np.loadtxt(f"{P}/decay/dz.txt")); shear = lambda x, c: x - np.divide((W[c] * x).sum(-1), W[c].sum(-1), out=np.zeros(x.shape[:2]), where=W[c].sum(-1) > 0)[..., None]
start = {c: shear(np.where(W[c] > 0, w[f"start_{c}"], 0.).astype(float), c)[:180, :360] for c in "uv"}; T, out = np.hanning(N)[:, None] * np.hanning(N)[None], {}
sq = [(j, i) for j in range(20, 160 - N, N // 2) if 20 <= abs(lat[j + N // 2]) <= 60 for i in range(0, 360 - N, N // 2) if all((W[c][j:j + N, i:i + N, LEV[-1]] > 0).all() for c in "uv")]; k = np.fft.fftfreq(N); KY, KX = np.meshgrid(k, k, indexing="ij"); py, px = np.pi * np.abs(KY), np.pi * np.abs(KX)
cot = lambda p: np.where(p > 0, p / np.tan(np.where(p > 0, p, 1.)), 1.); R = {"u": cot(py) * np.cos(px) ** 2, "v": cot(px) * np.cos(py) ** 2}; tot = np.hypot(KX, KY); bins = [(1 / 14, 1 / 10), (1 / 10, 1 / 8), (1 / 8, 1 / 6.5), (1 / 6.5, 1 / 5.5), (1 / 5.5, 1 / 4.5), (1 / 4.5, 1 / 3.5)]
for name, f in (("no lateral friction", "no_lateral_friction_at_all"), ("as scored", "as_scored")):
    z = np.load(f"{P}/floor_etopo/{f}_2018-01-05.npz"); m = {c: shear(np.mean([z[f"{c}{n}"].astype(float) for n in late], 0), c)[:180, :360] for c in "uv"}; num, den, pw, pr = (np.zeros(len(bins)) for _ in range(4)); en = np.zeros(len(bins))
    for c in "uv":
        for j, i in sq:
            for l in LEV:
                a, b = (np.fft.fft2(T * (q[j:j + N, i:i + N, l] - q[j:j + N, i:i + N, l].mean())) for q in (m[c], start[c]))
                for g, (lo, hi) in enumerate(bins):
                    s = (tot >= lo) & (tot < hi) & (R[c] > .05); e = np.abs(b[s]) ** 2; num[g] += (a[s] * np.conj(b[s])).real.sum(); den[g] += e.sum(); pw[g] += (np.abs(a[s]) ** 2).sum(); pr[g] += (e / R[c][s]).sum(); en[g] += (e / R[c][s] ** 2).sum()
    out[name] = dict(cells=[round(2 / (lo + hi), 1) for lo, hi in bins], size=np.sqrt(pw / den).tolist(), along_start=(num / den).tolist(), predicted_along=(pr / den).tolist(), predicted_size=np.sqrt(en / den).tolist()); print(name, len(sq), "squares", {q: np.round(v, 2).tolist() for q, v in out[name].items()})
o = out["no lateral friction"]; use = [g for g, c in enumerate(o["cells"]) if 6 <= c <= 12]; r = [o["along_start"][g] / o["predicted_along"][g] for g in use]
print("RULE H4c frictionless currents follow the predicted factor between 6 and 12 cells:", "YES" if all(.7 <= x <= 1.3 for x in r) and all(np.diff([o["along_start"][g] for g in use]) > 0) else "NO", "measured / predicted", [round(x, 2) for x in r])
fig, ax = plt.subplots(figsize=(8, 5), layout="constrained")
for name, c in (("no lateral friction", "#D55E00"), ("as scored", "#009E73")): ax.plot(out[name]["cells"], out[name]["along_start"], color=c, lw=2, marker="o", label=f"model, {name}")
ax.plot(o["cells"], o["predicted_along"], color="#0072B2", lw=2, ls="--", marker="s", label="predicted if only the double averaging is undone"); ax.axhline(1, color="k", lw=1); ax.invert_xaxis(); ax.set_xlabel("wave length (1-degree cells)"); ax.set_ylabel("current in the direction of ORAS5's, ORAS5 = 1"); ax.set_title(f"Depth-varying currents, mean of hours 8-24, 2018-01-05\n{len(sq)} open-ocean squares, 20-60 deg, 100-600 m"); ax.legend(frameon=False); ax.grid(alpha=.3); fig.savefig(f"{P}/spectrum.png", dpi=110); json.dump(out, open(f"{P}/spectrum.json", "w")); print("SPECTRUM_DONE")
