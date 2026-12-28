"""Are the currents averaged twice on the way to the model's cell edges, and does that matter? (H4a, H4b in README.txt; saved fields only)"""
import json
import numpy as np
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; STORE = "/work/bb1596/b309178/diffESM/ocean_wb/oras5_l75_cons"
ns = {}; exec(compile(open(f"{P}/split.py").read().split("mean = lambda x, w")[0], "split_head", "exec"), ns); Flow, std = ns["Flow"], ns["std"]
lat = np.linspace(-89.5, 89.5, 180); cu = np.cos(np.deg2rad(lat))[:, None, None]
day = lambda d: {c: np.moveaxis(np.load(f"{STORE}/{d}.npy", mmap_mode="r")[k:k + 75].astype(float), 0, -1) for c, k in (("u", 150), ("v", 225))}      # ORAS5's cell means
c2f = {"u": lambda x: np.concatenate([.5 * (x[:, -1:] + x[:, :1]), .5 * (x[:, :-1] + x[:, 1:]), .5 * (x[:, -1:] + x[:, :1])], 1), "v": lambda x: np.concatenate([x[:1], .5 * (x[:-1] + x[1:]), x[-1:]], 0)}
f2c = {"u": lambda x: .5 * (x[:, :-1] + x[:, 1:]), "v": lambda x: .5 * (x[:-1] + x[1:])}; res = {}
for d in ("2018-01-05", "2019-05-17", "2020-12-29", "2022-01-02"):
    z = np.load(f"{P}/model_oldparams_s8/fields_{d}.npz"); w = {c: z[f"w_{c}"].astype(float) for c in "uv"}; s = {c: np.where(w[c] > 0, z[f"start_{c}"], 0.).astype(float) for c in "uv"}; s["u"][:, -1] = s["u"][:, 0]          # the seam edge is stored twice, scored once
    open4 = (w["u"][:, :-1] > 0) & (np.concatenate([w["u"][:, 1:-1], w["u"][:, :1]], 1) > 0) & (w["v"][:-1] > 0) & (w["v"][1:] > 0); vol = z["w_T"].astype(float) * open4                 # cells with four open edges
    cur = lambda e: .5 * sum(float((vol * np.abs(e[c])).sum() / vol.sum()) / std[c] for c in "uv"); q = res[d] = {}
    d0 = np.datetime64(d); x0 = {c: np.nan_to_num(v) for c, v in day(d0).items()}; ctrl = max(float(np.abs(np.where(open4, f2c[c](c2f[c](x0[c])) - f2c[c](s[c]), 0)).max()) for c in "uv")
    both = {"u": open4 & np.roll(open4, 1, 1), "v": open4[1:] & open4[:-1]}; we = {"u": np.concatenate([w["u"][:, :-1] * both["u"], 0 * w["u"][:, :1]], 1), "v": np.concatenate([0 * w["v"][:1], w["v"][1:-1] * both["v"], 0 * w["v"][:1]], 0)}     # edges between two such cells: common support
    for n in (1, 3, 6):
        o = {c: np.nan_to_num(v) for c, v in day(d0 + n).items()}; m = {c: z[f"model{n}_{c}"].astype(float) for c in "uv"}; of = {c: z[f"oras{n}_{c}"].astype(float) for c in "uv"}
        face = lambda a, b: .5 * sum(float((w[c] * np.abs(a[c] - b[c])).sum() / w[c].sum()) / std[c] for c in "uv")
        E = {"edges, model": face(m, of), "edges, nothing changes": face(s, of), "centres, model": cur({c: f2c[c](m[c]) - o[c] for c in "uv"}), "centres, nothing changes": cur({c: x0[c] - o[c] for c in "uv"}),
             "edges of these cells, model": .5 * sum(float((we[c] * np.abs(m[c] - of[c])).sum() / we[c].sum()) / std[c] for c in "uv"), "edges of these cells, nothing changes": .5 * sum(float((we[c] * np.abs(s[c] - of[c])).sum() / we[c].sum()) / std[c] for c in "uv"),
             "centres, start state of the model unchanged": cur({c: f2c[c](s[c]) - o[c] for c in "uv"}), "centres, ORAS5 averaged twice more": cur({c: f2c[c](c2f[c](o[c])) - o[c] for c in "uv"})}
        E["gap edges"], E["gap centres"] = E["edges of these cells, model"] - E["edges of these cells, nothing changes"], E["centres, model"] - E["centres, nothing changes"]; q[n] = E
        print(d, f"day {n}:", {k: round(v, 4) for k, v in E.items()}, f"| gap falls by {100 * (1 - E['gap centres'] / E['gap edges']):.0f} %", flush=True)
    F = Flow(w["u"], w["v"]); f = {c: s[c].copy() for c in "uv"}; q["imbalance"] = [F.imbalance(f["u"], f["v"])]; q["changed"] = [0.]; q["misfit at centres"] = [cur({c: f2c[c](f[c]) - x0[c] for c in "uv"})]
    for r in range(5):
        for c in "uv": f[c] += c2f[c](np.where(open4, x0[c] - f2c[c](f[c]), 0.)) * (w[c] > 0)
        f["u"][:, -1] = f["u"][:, 0]
        q["imbalance"].append(F.imbalance(f["u"], f["v"])); q["changed"].append(.5 * sum(float((w[c] * np.abs(f[c] - s[c])).sum() / w[c].sum()) / std[c] for c in "uv")); q["misfit at centres"].append(cur({c: f2c[c](f[c]) - x0[c] for c in "uv"}))
    en = [.5 * sum(float((w[c] * g[c] ** 2).sum() / (w[c] * s[c] ** 2).sum()) for c in "uv") for g in (f,)]
    print(d, "CONTROL start = ORAS5's cell means averaged to the edges, largest difference (m/s):", f"{ctrl:.1e}", "PASS" if ctrl < 1e-6 else "FAIL", "| sharpened start, rounds 0-5: imbalance (m/day)", np.round(q["imbalance"], 1).tolist(), "moved from the start (units)", np.round(q["changed"], 4).tolist(), "misfit at the centres", np.round(q["misfit at centres"], 4).tolist(), "energy after 5 rounds", np.round(en, 2).tolist(), f"| cells with four open edges hold {100 * vol.sum() / z['w_T'].astype(float).sum():.0f} % of the volume", flush=True)
g = [1 - q[1]["gap centres"] / q[1]["gap edges"] for q in res.values()]; h = [q["imbalance"][3] / q["imbalance"][0] for q in res.values()]
print("RULE H4a averaging twice matters for the comparison (day 1):", "YES" if min(g) >= .25 else "NO" if max(g) < .10 else "A LITTLE", [f"{100 * x:.0f} %" for x in g]); print("RULE H4b the sharpened start has at most half of the imbalance:", "YES" if max(h) <= .5 else "NO", [round(x, 2) for x in h])
json.dump(res, open(f"{P}/centre.json", "w")); print("CENTRE_DONE")
