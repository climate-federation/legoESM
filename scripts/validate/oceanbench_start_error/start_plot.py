"""Reads start_0/ and start_8/: controls, rules H4d and H5 of README.txt, figure."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; J = lambda p: json.load(open(f"{P}/{p}")); R = [J(f"start_{j}/start.json") for j in (0, 8)]; std = R[0]["spread"]; dates = [r["date"] for r in R]
g = {(q["date"], q["arm"], q["step"]): q for r in R for q in r["rows"]}; dec = {(q["date"], q["arm"], q["step"]): q for q in J("decay/decay.json")["rows"]}; six = lambda m: sum(m[k] / std[k] for k in std) / 5
S, H, B, SF, BF = "start as scored", "sharpened start", "balanced start", "start as scored, no lateral friction", "balanced start, no lateral friction"
c = max(abs(six(g[d, a, 48 * n]["mae"]) / six(dec[d, b, 48 * n]["mae"]) - 1) for d in dates for a, b in ((S, "as scored"), (SF, "no lateral friction at all")) for n in (1, 2, 3)); print(f"CONTROL runs from the scored start against decay.json {100 * c:.4f} %", "PASS" if c < 1e-3 else "FAIL")
gap = lambda d, a, n: g[d, a, 48 * n]["centres"] - g[d, a, 48 * n]["centres_still"]; eg = lambda d, a, n: six(g[d, a, 48 * n]["mae"]) - six(g[d, a, 48 * n]["still"])
for d in dates:
    for a in (S, H, B, SF, BF): print(d, a, "| currents at the centres, extra error days 1-3", [round(gap(d, a, n), 4) for n in (1, 2, 3)], "| all variables at the edges, extra error", [round(eg(d, a, n), 4) for n in (1, 2, 3)], "| moved after 0.5 2 4 12 24 h", [round(g[d, a, n]["moved_centres"], 3) for n in (1, 4, 8, 24, 48)], "| T K", [round(g[d, a, 48 * n]["mae"]["T"], 4) for n in (1, 2, 3)], "| depth-mean energy after a day", round(g[d, a, 48]["energy"][1], 2))
if c < 1e-3:
    m = [1 - g[d, H, 24]["moved_centres"] / g[d, S, 24]["moved_centres"] for d in dates]; q = [1 - gap(d, H, 1) / gap(d, S, 1) for d in dates]; print("RULE H4d sharpened start: moves 30 % less in 12 h and closes 25 % of the day-1 gap at the centres:", "YES" if min(m) >= .3 and min(q) >= .25 else "NO", [f"{100 * x:.0f} %" for x in m], [f"{100 * x:.0f} %" for x in q])
    h = [1 - gap(d, B, 1) / gap(d, S, 1) for d in dates]; print("RULE H5 the start's missing balance is a main cause:", "YES" if min(h) >= .5 else "NOT" if max(h) < .25 else "PARTLY", [f"{100 * x:.0f} %" for x in h], "| without lateral friction:", [f"{100 * (1 - gap(d, BF, 1) / gap(d, SF, 1)):.0f} %" for d in dates])
    for a in (H, B): e = [[1 - eg(d, a, n) / eg(d, S, n) for n in (1, 2, 3)] for d in dates]; print(f"RULE better forecast (all variables, edges, days 1-3), {a}:", "YES" if min(map(min, e)) > 0 else "NO", [[f"{100 * x:.0f} %" for x in y] for y in e])
C = {S: "#009E73", H: "#CC79A7", B: "#0072B2", SF: "#D55E00", BF: "#56B4E9"}; fig, ax = plt.subplots(1, 3, figsize=(17, 5), layout="constrained")
for a, k in C.items():
    n = (1, 2, 4, 8, 16, 24, 48, 72); ax[0].plot(np.r_[0, n] / 2, [0] + [np.mean([g[d, a, i]["moved_centres"] for d in dates]) for i in n], color=k, lw=2, marker="o", ms=4, label=a); ax[1].plot((1, 2, 3), [np.mean([gap(d, a, i) for d in dates]) for i in (1, 2, 3)], color=k, lw=2, marker="o"); ax[2].plot((1, 2, 3), [np.mean([eg(d, a, i) for d in dates]) for i in (1, 2, 3)], color=k, lw=2, marker="o")
    for d in dates: ax[1].plot((1, 2, 3), [gap(d, a, i) for i in (1, 2, 3)], ".", color=k, ms=5); ax[2].plot((1, 2, 3), [eg(d, a, i) for i in (1, 2, 3)], ".", color=k, ms=5)
for x, t, l, u in zip(ax, ("How far the currents move from their start", "Currents: extra error over \"nothing changes\"", "All variables: extra error over \"nothing changes\""), ("hours after the start", "forecast day", "forecast day"), ("units of their spread", "units of their spread (cell means)", "units of the score (cell edges)")): x.set_title(t); x.set_xlabel(l); x.set_ylabel(u); x.grid(alpha=.3); x.axhline(0, color="k", lw=1)
ax[0].legend(frameon=False, fontsize=9); [x.set_xticks((1, 2, 3)) for x in ax[1:]]; fig.suptitle("Forecasts from three start states, " + " and ".join(dates)); fig.savefig(f"{P}/start.png", dpi=110); print("START_PLOT_DONE")
