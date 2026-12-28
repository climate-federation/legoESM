"""Additive (squared) budget of the first day's current error, 2018-01-05: depth-mean / depth-varying, friction, free waves, region (README.txt)."""
import json
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; ns = {}; exec(compile(open(f"{P}/split.py").read().split("class Flow")[0], "split_head", "exec"), ns); std, zc = ns["std"], ns["zc"]
w = np.load(f"{P}/model_oldparams_s8/fields_2018-01-05.npz"); W = {c: w[f"w_{c}"].astype(float) for c in "uv"}; get = lambda z, k: {c: np.where(W[c] > 0, z[f"{k[0]}{c}{k[1]}"], 0.).astype(float) for c in "uv"}
s, o = get(w, ("start_", "")), get(w, ("oras1_", "")); H = {c: W[c].sum(-1) for c in "uv"}; mean = lambda x, c: np.divide((W[c] * x).sum(-1), H[c], out=np.zeros(H[c].shape), where=H[c] > 0)[..., None] * (W[c] > 0)
lat = {"u": np.linspace(-89.5, 89.5, 180)[:, None], "v": np.linspace(-90, 90, 181)[:, None]}; cu = np.cos(np.deg2rad(np.linspace(-89.5, 89.5, 180)))[:, None]; h = w["w_T"].astype(float).sum(-1) / cu
st = {"u": np.concatenate([np.abs(h - np.roll(h, 1, 1)) / np.maximum(np.maximum(h, np.roll(h, 1, 1)), 1.), np.zeros((180, 1))], 1), "v": np.concatenate([np.zeros((1, 360)), np.abs(h[1:] - h[:-1]) / np.maximum(np.maximum(h[1:], h[:-1]), 1.), np.zeros((1, 360))])}
wide = lambda a: np.maximum.reduce([np.roll(np.roll(a, i, 1), j, 0) for i in (-1, 0, 1) for j in (-1, 0, 1)])                                                     # steepest step within one cell
R = {}
for c in "uv": q = wide(st[c]) > .1; e = abs(lat[c]) <= 10; R[c] = {"within 10 deg of the equator": np.broadcast_to(e, H[c].shape), "steep floor (step above 10 % within a cell)": q & ~e, "elsewhere": ~q & ~e}
E2 = lambda d: sum((W[c] * d[c] ** 2).sum() / W[c].sum() / std[c] ** 2 for c in "uv") / 2; L1 = lambda d: sum((W[c] * np.abs(d[c])).sum() / W[c].sum() / std[c] for c in "uv") / 2
F = {n: np.load(f"{P}/floor_etopo/{f}_2018-01-05.npz") for n, f in (("as scored", "as_scored"), ("no lateral friction", "no_lateral_friction_at_all"))}; states = {"nothing changes": s}
for n, z in F.items():
    states[n] = get(z, ("", 48)); states[n + ", mean of hours 8-24"] = {c: np.where(W[c] > 0, np.mean([z[f"{c}{k}"].astype(float) for k in (16, 24, 32, 48)], 0), 0.) for c in "uv"}
out = {}
for n, x in states.items():
    d = {c: x[c] - o[c] for c in "uv"}; m = {c: mean(d[c], c) for c in "uv"}; v = {c: d[c] - m[c] for c in "uv"}; q = out[n] = {"error as scored (absolute)": L1(d), "squared": E2(d), "depth-mean": E2(m), "depth-varying": E2(v)}
    for r in R["u"]: q[r] = [E2({c: y[c] * R[c][r][..., None] for c in "uv"}) for y in (m, v)]
    for a, b in ((0, 100), (100, 1000), (1000, 7000)): q[f"depth-varying, {a}-{b} m"] = E2({c: v[c] * ((zc > a) & (zc <= b)) for c in "uv"})
    print(n, {k: np.round(y, 4).tolist() for k, y in q.items()})
print("share of the volume by region", {r: round(float(sum((H[c] * R[c][r]).sum() / H[c].sum() for c in "uv") / 2), 2) for r in R["u"]}, "| energy of ORAS5's start, depth-mean and varying", round(E2({c: mean(s[c], c) for c in "uv"}), 3), round(E2({c: s[c] - mean(s[c], c) for c in "uv"}), 3), "| no current at all: error", round(L1({c: -o[c] for c in "uv"}), 4), "squared", round(E2({c: -o[c] for c in "uv"}), 3))
json.dump(out, open(f"{P}/budget.json", "w")); print("BUDGET_DONE")
