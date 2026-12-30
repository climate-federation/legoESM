"""Candidate loss weightings on the saved window fields, through the trainer's own loss functions. Questions and rule: prereg.txt."""
import json, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
R = "/scratch/b/b381103/ob_weight"; T = "/work/bb1596/b381103/diffESM/oceanbench_retrain/abd92b3274/train"
DATES = json.load(open(f"{T}/run_meta.json"))["dates"]; STD = json.load(open(f"{T}/run_meta.json"))["normalizers"]; F = ("T", "S", "u", "v", "eta"); OUT = "score2.json" if len(sys.argv) > 1 else "score.json"
ARMS = list(dict.fromkeys(l.split()[0] for l in open(sys.argv[1] if len(sys.argv) > 1 else "list.txt")))


def one(job):
    d, e_lev = job
    import jax; jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    from legoesm.training import oras5_ocean as O
    t = np.load(f"{R}/trained_{d}/target.npz"); w = {f: t[f"w_{f}"] for f in F}; tm, tv = ({f: jnp.asarray(t[f"{p}_{f}"], float) for f in F} for p in ("mean", "var"))
    top = np.abs(t["z_full"]) < 50.0
    def half_top(x):   # half the column weight to the top 50 m, half to the whole column as now
        a, b = x * top, x; s = lambda y: np.maximum(y.sum(-1, keepdims=True), 1e-30); return a / s(a) * .5 * b.sum(-1, keepdims=True) + .5 * b
    zero = lambda keep, lev: {f: (w[f] if f == "eta" else w[f] * (lev if f == keep else 0)) for f in F}
    lev0 = np.arange(75) == 0; out = {}
    ref = np.load(f"{R}/start_{d}/stat.npz")
    if e_lev is None:   # first pass: error of the start arm per field and level
        r = {f: ((ref[f"mean_{f}"] - t[f"mean_{f}"]) ** 2 * w[f]) for f in F}
        return {f: (r[f].sum((0, 1)), w[f].sum((0, 1))) for f in F}
    for a in ARMS:
        z = np.load(f"{R}/{a}_{d}/stat.npz"); m, v = ({f: jnp.asarray(z[f"{p}_{f}"], float) for f in F} for p in ("mean", "var"))
        E = lambda ww, std, x=m, y=tm, dm=True: float(O.energy_loss([x, x], y, {k: jnp.asarray(q) for k, q in ww.items()}, std, demean_eta=dm))
        ht = {f: (w[f] if f == "eta" else half_top(w[f])) for f in F}; s2 = {f: STD[f] ** 2 for f in F}
        no_eta = {f: 1e30 if f == "eta" else STD[f] for f in F}   # sea level keeps its column weight in the function; a huge divisor takes it out of the distance
        r = dict(mean=E(w, STD), var=E(w, s2, v, tv, False), spec=float(O.spectra_energy_loss([m, m], tm, {k: jnp.asarray(q) for k, q in w.items()})),
                 mean_half=E(ht, STD), var_half=E(ht, s2, v, tv, False), sst=E(zero("T", lev0), no_eta), t50=E(zero("T", top), no_eta), mean_err=E(w, {f: jnp.asarray(e_lev[f]) for f in F}))
        sh = {}
        area = w["eta"]
        for f in F:
            q = (z[f"mean_{f}"][:180, :360] - t[f"mean_{f}"][:180, :360]) ** 2 / STD[f] ** 2; wk = w[f][:180, :360]
            sh[f] = float(((q * wk).sum(-1) / np.maximum(wk.sum(-1), 1e-30) * area).sum() if f != "eta" else (q * area).sum())
        sh["T50"] = float((((z["mean_T"] - t["mean_T"]) ** 2 / STD["T"] ** 2 * w["T"] * top).sum(-1) / np.maximum(w["T"].sum(-1), 1e-30) * area).sum())
        k100 = int(np.argmin(np.abs(np.abs(t["z_full"]) - 100)))
        out[a] = dict(r, share=sh, day6=dict(T=z["rms"][5, 0, 0], T100=z["rms"][5, 0, k100], S=z["rms"][5, 1, 0], uv=float(np.hypot(*z["rms"][5, 2:, 0])), eta=z["reta"][5], bias=z["bias"][5, 0]), prof=z["rms"][5, 0].tolist())
    return out


if __name__ == "__main__":
    with ProcessPoolExecutor(4) as ex:
        a = list(ex.map(one, [(d, None) for d in DATES]))
        e = {f: np.sqrt(sum(x[f][0] for x in a) / np.maximum(sum(x[f][1] for x in a), 1e-30)) for f in F}
        e["eta"] = float(np.sqrt(a and sum(x["eta"][0].sum() for x in a) / sum(x["eta"][1].sum() for x in a))); e = {f: np.where(v > 0, v, 1.0) if f != "eta" else v for f, v in e.items()}
        res = dict(zip(DATES, ex.map(one, [(d, e) for d in DATES])))
    json.dump(res, open(OUT, "w"), default=float)
    h = {json.loads(l)["epoch"]: json.loads(l)["stat_terms_by_step"] for l in open(f"{T}/training_history.jsonl")}
    for arm, ep in (("start", 35), ("trained", 42)):
        for i, d in enumerate(DATES):
            t = next(x for x in h[ep] if x["sample"] == i); print("CHECK", arm, d, {k: f"{res[d][arm][k]:.4f} vs {t[k]:.4f}" for k in ("mean", "var", "spec")})
    m = lambda arm, *k: np.array([(res[d][arm][k[0]] if len(k) == 1 else res[d][arm][k[0]][k[1]]) for d in DATES], float)
    for arm in ("untrained", "start", "trained"):
        s = {k: m(arm, "share", k).mean() for k in F + ("T50",)}; tot = sum(s[f] for f in F); print("SHARE of squared distance", arm, {k: f"{100 * v / tot:.2f} %" for k, v in s.items()})
    print("%-50s" % "arm (day-6 change vs trained)", *("%16s" % q for q in ("T", "T100", "S", "uv", "eta")), "   bias")
    for arm in ARMS: print("%-50s" % arm, *("%+8.2f %% %2d/4" % (100 * (m(arm, "day6", q).mean() / m("trained", "day6", q).mean() - 1), (m(arm, "day6", q) < m("trained", "day6", q)).sum()) for q in ("T", "T100", "S", "uv", "eta")), "%+.3f" % m(arm, "day6", "bias").mean())
    SC = json.load(open(f"{T}/energy_scales.json"))["scales"]   # the training's own scales; new terms: their start value here
    n = lambda arm, k: m(arm, k).mean() / SC.get(k, m("start", k).mean())
    C = {"now": lambda a: (n(a, "mean") + n(a, "var") + n(a, "spec")) / 3, "half top50": lambda a: (n(a, "mean_half") + n(a, "var_half") + n(a, "spec")) / 3, "+ surface T 1/4": lambda a: (n(a, "mean") + n(a, "var") + n(a, "spec") + n(a, "sst")) / 4,
         "+ top-50m T 1/4": lambda a: (n(a, "mean") + n(a, "var") + n(a, "spec") + n(a, "t50")) / 4, "error-scaled": lambda a: (n(a, "mean_err") + n(a, "var") + n(a, "spec")) / 3, "surface T only": lambda a: n(a, "sst"), "top-50m T only": lambda a: n(a, "t50"), "mean only": lambda a: n(a, "mean"), "var only": lambda a: n(a, "var"), "spec only": lambda a: n(a, "spec")}
    print("LOSS (mean, var, spec over the training scales, new terms over their start value)\n%-50s" % "arm", *("%16s" % c for c in C))
    for arm in ARMS: print("%-50s" % arm, *("%16.4f" % C[c](arm) for c in C))
    print("SCORE_DONE")
