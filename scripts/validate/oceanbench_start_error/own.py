"""H7: do ORAS5's averaged density and sea level give ORAS5's currents on the model's grid? (README.txt; needs start_0/starts.npz, start_8/starts.npz)"""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; ns = {}; exec(compile(open(f"{P}/split.py").read().split("class Flow")[0], "split_head", "exec"), ns); std, zc = ns["std"], ns["zc"]
lat = {"u": np.linspace(-89.5, 89.5, 180)[:, None, None], "v": np.linspace(-90, 90, 181)[:, None, None]}; res, prof = {}, {}
for j, d in ((0, "2018-01-05"), (8, "2019-05-17")):
    if not os.path.exists(f"{P}/start_{j}/starts.npz"): print(d, "no file yet"); continue
    s, w = np.load(f"{P}/start_{j}/starts.npz"), np.load(f"{P}/model_oldparams_s8/fields_{d}.npz"); W = {c: w[f"w_{c}"].astype(float) for c in "uv"}; H = {c: W[c].sum(-1) for c in "uv"}; get = lambda z, f: {c: np.where(W[c] > 0, z[f.format(c)], 0.).astype(float) for c in "uv"}
    dm = lambda x: {c: np.divide((W[c] * x[c]).sum(-1), H[c], out=np.zeros(H[c].shape), where=H[c] > 0)[..., None] * (W[c] > 0) for c in "uv"}; dv = lambda x: {c: x[c] - dm(x)[c] for c in "uv"}
    o = get(w, "oras1_{}"); F = {"nothing changes": get(w, "start_{}"), "model, day 1": get(w, "model1_{}"), "model's own balance": get(s, "own_{}"), "balanced start": get(s, "balanced_{}"), "sharpened start": get(s, "sharp_{}")}; print(d, "CONTROL start here and there, largest difference (m/s)", max(float(np.abs(np.where(W[c] > 0, s[f"old_{c}"] - w[f"start_{c}"], 0)).max()) for c in "uv"))
    def E(x, y, lo, hi, a=0, b=9999): return sum((q := W[c] * ((abs(lat[c]) >= lo) & (abs(lat[c]) < hi)) * ((zc > a) & (zc <= b))).ravel() @ ((x[c] - y[c]) ** 2).ravel() / q.sum() / std[c] ** 2 for c in "uv") / 2
    res[d] = {n: {f"{lo}-{hi} deg": [round(float(E(m(x), m(o), lo, hi)), 4) for m in (dm, dv)] for lo, hi in ((10, 25), (25, 65), (65, 90))} for n, x in F.items()}; z0 = {c: 0 * o[c] for c in "uv"}; ov = dv(o)
    for n, x in F.items():
        y = dv(x); r = sum((q := W[c] * ((abs(lat[c]) >= 25) & (abs(lat[c]) < 65))).ravel() @ (y[c] * ov[c]).ravel() / std[c] ** 2 for c in "uv") / sum((q := W[c] * ((abs(lat[c]) >= 25) & (abs(lat[c]) < 65))).ravel() @ (ov[c] ** 2).ravel() / std[c] ** 2 for c in "uv")
        print(d, n, "squared error [depth-mean, depth-varying]", res[d][n], "| 25-65 deg depth-varying: part along ORAS5's", round(float(r), 3), "size", round(float(np.sqrt(E(y, z0, 25, 65) / E(ov, z0, 25, 65))), 3), "| by depth 0-100, 100-1000, below", [round(float(E(y, ov, 25, 65, a, b)), 4) for a, b in ((0, 100), (100, 1000), (1000, 9999))], flush=True)
        prof[d, n] = [float(np.sqrt(E(y, ov, 25, 65, a, b))) for a, b in zip((0, 50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000), (50, 100, 200, 400, 700, 1000, 1500, 2000, 3000, 4000, 9999))]
if len(res) == 2:
    r = [q["model's own balance"]["25-65 deg"][1] / q["model, day 1"]["25-65 deg"][1] for q in res.values()]; print("RULE H7 the 1-degree pressure force of ORAS5's averaged density does not give ORAS5's currents:", "YES" if min(r) >= .6 else "NO" if max(r) < .3 else "PARTLY", [round(x, 2) for x in r])
    N = ("nothing changes", "model, day 1", "model's own balance"); C = ("#000000", "#009E73", "#0072B2"); fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
    for i, (n, c) in enumerate(zip(N, C)):
        for k, m in enumerate(("depth-mean flow", "depth-varying flow")): v = [q[n]["25-65 deg"][k] for q in res.values()]; ax[0].bar(k + .27 * (i - 1), np.mean(v), .25, color=c, label=n if k == 0 else None); ax[0].plot([k + .27 * (i - 1)] * 2, v, ".", color="#D55E00", ms=8)
        ax[1].plot(np.mean([prof[d, n] for d in res], 0), range(11), color=c, lw=2, marker="o", label=n)
    ax[0].set_xticks((0, 1), ("depth-mean flow", "depth-varying flow")); ax[0].set_ylabel("squared error against ORAS5, day 1 (spread = 1)"); ax[0].set_title("Currents between 25 and 65 deg (dots: single dates)"); ax[0].legend(frameon=False); ax[0].grid(alpha=.3, axis="y"); ax[1].set_yticks(range(11), ("0-50", "50-100", "100-200", "200-400", "400-700", "700-1000", "1000-1500", "1500-2000", "2000-3000", "3000-4000", "below 4000")); ax[1].invert_yaxis(); ax[1].set_ylabel("depth (m)"); ax[1].set_xlabel("rms error of the depth-varying currents (spread = 1)"); ax[1].set_title("By depth"); ax[1].set_xlim(0); ax[1].grid(alpha=.3); fig.suptitle("Do ORAS5's averaged density and sea level give ORAS5's currents in the model? Starts " + " and ".join(res)); fig.savefig(f"{P}/own.png", dpi=110)
json.dump(res, open(f"{P}/own.json", "w")); print("OWN_DONE")
