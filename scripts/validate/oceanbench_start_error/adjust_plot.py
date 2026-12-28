"""Reads adjust_0/, adjust_8/ and start_0/, start_8/: controls, rules H9 and H10, errors at edges and centres, size and pattern by scale, figure (README.txt)."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; J = lambda p: json.load(open(f"{P}/{p}")); ns = {}; exec(compile(open(f"{P}/split.py").read().split("class Flow")[0], "split_head", "exec"), ns); std, zc = ns["std"], ns["zc"]
D = [j for j in (0, 8) if os.path.exists(f"{P}/adjust_{j}/adjust.json")]; A = {j: J(f"adjust_{j}/adjust.json") for j in D}; S = {j: J(f"start_{j}/start.json") for j in D}; SF, AF = "start as scored, no lateral friction", "start as scored"; day = {j: A[j]["date"] for j in D}
six = lambda m: sum(m[k] / std[k] for k in std) / 5; cur = lambda m: .5 * (m["u"] / std["u"] + m["v"] / std["v"]); R = {(j, r["arm"], r["step"] // 48): r for j in D for r in S[j]["rows"] + A[j]["rows"] if r["step"] % 48 == 0}; arms = [AF, SF] + [a for a in dict.fromkeys(r["arm"] for r in A[D[0]]["rows"])]
gap = lambda j, a, n: cur(R[j, a, n]["mae"]) - cur(R[j, a, n]["still"]); g5 = lambda j, a, n: six(R[j, a, n]["mae"]) - six(R[j, a, n]["still"])
for j in D:
    print(day[j], "misfit as a current (cm/s) [all, depth-mean, depth-varying] by round:", [q["misfit"] for q in A[j]["misfit"]])
    for a in arms:
        if (j, a, 1) in R: print("  ", a, "| currents, extra error days 1-3", [round(gap(j, a, n), 4) for n in (1, 2, 3) if (j, a, n) in R], "| all variables", [round(g5(j, a, n), 4) for n in (1, 2, 3) if (j, a, n) in R], "| T (K), S, sea level (cm) day 1", [round(R[j, a, 1]["mae"][k] * f, 4) for k, f in (("T", 1), ("S", 1), ("eta", 100))])
def rule(name, a, ref, hi, lo):
    if all((j, a, 1) in R for j in (0, 8)): q = [1 - gap(j, a, 1) / gap(j, ref, 1) for j in (0, 8)]; print(name, "YES" if min(q) >= hi else "NO" if max(q) < lo else "PARTLY", [f"{100 * x:.0f} %" for x in q])
rule("RULE H10 smoothed density, no lateral friction, closes the day-1 current gap:", "smoothed density, no lateral friction", SF, .40, .15); rule("RULE H9 adjusted density, no lateral friction, closes the day-1 current gap:", "adjusted density, no lateral friction", SF, .50, .25)
for a in ("smoothed density", "adjusted density"):
    if all((j, a, 3) in R for j in (0, 8)): q = [[1 - six(R[j, a, n]["mae"]) / six(R[j, AF, n]["mae"]) for n in (1, 2, 3)] for j in (0, 8)]; print(f"RULE usable as a start (5-variable error, friction as scored), {a}:", "YES" if min(map(min, q)) > 0 else "NO", [[f"{100 * x:.1f} %" for x in y] for y in q])
# size, pattern and error by scale, day 1, edges; the same at the cell centres
def box(a, r): a = np.concatenate([a[:, -r:], a, a[:, :r]], 1); a = np.pad(a, ((r + 1, r), (1, 0), (0, 0))).cumsum(0).cumsum(1); n = 2 * r + 1; return a[n:, n:] - a[:-n, n:] - a[n:, :-n] + a[:-n, :-n]
C = {"u": lambda q: .5 * (q + np.roll(q, -1, 1)), "v": lambda q: .5 * (q[:-1] + q[1:])}; out = {}
for j in D:
    w = np.load(f"{P}/model_oldparams_s8/fields_{day[j]}.npz"); W = {c: w[f"w_{c}"].astype(float)[:, :360] for c in "uv"}; get = lambda z, k: {c: np.where(W[c] > 0, z[k.format(c)][:, :360], 0.).astype(float) for c in "uv"}; o, s0 = get(w, "oras1_{}"), get(w, "start_{}")
    F = {"nothing changes": s0, AF: get(w, "model1_{}")}; F |= {a: get(np.load(f), "{}") for a in arms[2:] if os.path.exists(f := f"{P}/adjust_{j}/{a.replace(' ', '_').replace(',', '')}_48.npz")}
    if j == 0: F[SF] = get(np.load(f"{P}/floor_etopo/no_lateral_friction_at_all_2018-01-05.npz"), "{}48")
    op = (W["u"] > 0) & (np.roll(W["u"], -1, 1) > 0) & (W["v"][:-1] > 0) & (W["v"][1:] > 0); wc = w["w_T"].astype(float) * op; dot = lambda a, b, V: sum((V[c] * a[c] * b[c]).sum() / V[c].sum() / std[c] ** 2 for c in "uv") / 2
    wide = lambda x: {c: np.divide(b := box(W[c] * x[c], 1), q := box(W[c], 1), out=np.zeros(b.shape), where=q > 0) for c in "uv"}; ow = wide(o)
    for a, x in F.items():
        xw = wide(x); fine, ofine = {c: x[c] - xw[c] for c in "uv"}, {c: o[c] - ow[c] for c in "uv"}; q = {n: dict(size=np.sqrt(dot(y, y, W) / dot(z, z, W)), corr=dot(y, z, W) / np.sqrt(dot(y, y, W) * dot(z, z, W)), err=dot({c: y[c] - z[c] for c in "uv"}, {c: y[c] - z[c] for c in "uv"}, W)) for n, y, z in (("smoothed over 3 cells", xw, ow), ("rest (2-4 cells)", fine, ofine))}
        cen = .5 * sum((wc * np.abs(C[c](x[c]) - C[c](o[c]))).sum() / wc.sum() / std[c] for c in "uv"); out[day[j], a] = q; print(day[j], a, "| day 1, at the centres (both averaged alike)", round(float(cen), 4), "|", {n: {k: round(float(v), 3) for k, v in y.items()} for n, y in q.items()}, flush=True)
col = {AF: "#009E73", SF: "#D55E00", "smoothed density": "#0072B2", "smoothed density, no lateral friction": "#56B4E9", "adjusted density": "#CC79A7", "adjusted density, no lateral friction": "#E69F00"}; fig, ax = plt.subplots(1, 2, figsize=(14, 5.5), layout="constrained")
for a in arms:
    for x, f in zip(ax, (gap, g5)):
        y = [[f(j, a, n) for n in (1, 2, 3)] for j in D if (j, a, 3) in R]
        if y: x.plot((1, 2, 3), np.mean(y, 0), color=col[a], lw=2, ls="--" if "friction" in a else "-", marker="o", label=a); [x.plot((1, 2, 3), v, ".", color=col[a], ms=5) for v in y]
for x, t in zip(ax, ("Currents", "All five variables")): x.axhline(0, color="k", lw=1.5); x.set_title(t); x.set_xticks((1, 2, 3)); x.set_xlabel("forecast day"); x.set_ylabel('extra error over "nothing changes" (units of the score)'); x.grid(alpha=.3)
ax[0].legend(frameon=False, fontsize=9); fig.suptitle("Forecasts from a start whose density fits the model's grid, " + " and ".join(day.values())); fig.savefig(f"{P}/adjust.png", dpi=110); print("ADJUST_PLOT_DONE")
