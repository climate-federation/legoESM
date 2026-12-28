"""Reads decay.json: control, share of the day-1 gap each arm closes, energy over three days, rule of README.txt."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; J = lambda p: json.load(open(f"{P}/{p}"))
D = J("decay/decay.json"); std = D["spread"]; R = D["rows"]; dates = sorted({r["date"] for r in R}); arms = list(dict.fromkeys(r["arm"] for r in R))
get = {(r["date"], r["arm"], r["step"]): r for r in R}; still = {r["date"]: r["mae"] for r in J("persist/mae.json")["rows"]}; scored = {r["date"]: r["mae"] for r in J("model_oldparams/mae.json")["rows"]}
cur = lambda m: .5 * (m["u"] / std["u"] + m["v"] / std["v"]); full = lambda m: sum(m[k] / std[k] for k in std) / 5
S, NONE, BT, LAT, BAL, CEN = "as scored", "no lateral friction at all", "no depth-mean friction", "no other lateral friction", "as scored, from the balanced state", "no lateral friction, centred free surface"
dev = max(abs(full(get[d, S, 48 * n]["mae"]) / full(scored[d][n - 1]) - 1) for d in dates for n in (1, 2, 3)); print(f"CONTROL unchanged run against the scorer, days 1-3: {100 * dev:.3f} %", "PASS" if dev < .005 else "FAIL")
finite = all(np.isfinite(r["energy"]).all() and np.isfinite(r.get("speed", 0.)) for r in R); print("all runs finite:", finite)
close = {}
for a in arms:
    for d in dates:
        if (d, a, 48) not in get: continue
        e, i0 = get[d, a, 48]["energy"], get[d, a, 0]
        if a != BAL:
            g = {n: (cur(get[d, S, 48 * n]["mae"]) - cur(get[d, a, 48 * n]["mae"])) / (cur(get[d, S, 48 * n]["mae"]) - cur(still[d][n - 1])) for n in (1, 2, 3) if (d, a, 48 * n) in get}; close[a, d] = g[1]
        print(f"{d} {a}: energy after 1 day: all {e[0]:.2f}, depth-mean {e[1]:.2f} (smoothed over 3 cells {e[2]:.2f}, over 5 {e[4]:.2f}), sea level {e[6]:.2f}", "" if a == BAL else "| closes of the gap in currents, days 1-3: " + " ".join(f"{100 * x:.0f} %" for x in g.values()),
              "| imbalance (m/day, rms, median) start %.2f %.2f, after 1 day %.2f %.2f" % (*i0["imbalance"], *get[d, a, 48]["imbalance"]), f"| top speed {get[d, a, 48]['speed']:.2f} m/s")
e0 = {d: get[d, S, 0]["energy"] for d in dates}; print("start: depth-mean flow's share of all energy", [round(e[1] / e[0], 2) for e in e0.values()], "| smoothed over 3 / 5 cells keeps", [(round(e[2] / e[1], 2), round(e[4] / e[1], 2)) for e in e0.values()])
if dev < .005 and finite:
    c, k = [close[NONE, d] for d in dates], [get[d, NONE, 48]["energy"][1] for d in dates]
    print("RULE lateral friction is the main cause of the excess day-1 current error:", "YES" if min(c) >= .5 and min(k) >= .85 else "REFUTED" if max(c) < .25 else "PARTLY", f"(closes {[f'{100 * x:.0f} %' for x in c]}, depth-mean energy kept {[round(x, 2) for x in k]})")
    print("RULE the depth-mean friction is the larger part:", "YES" if all(close[BT, d] > close[LAT, d] for d in dates) else "NO" if all(close[BT, d] < close[LAT, d] for d in dates) else "MIXED", [(f"{100 * close[BT, d]:.0f} %", f"{100 * close[LAT, d]:.0f} %") for d in dates], "both off minus the sum of the two:", [f"{100 * (close[NONE, d] - close[BT, d] - close[LAT, d]):+.0f} %" for d in dates])
    if all((d, BAL, 48) in get for d in dates):
        b = [get[d, BAL, 48]["energy"][1] - get[d, S, 48]["energy"][1] for d in dates]; print("RULE the start state's imbalance is a main cause:", "YES" if min(b) >= .2 else "NO" if max(b) < .1 else "UNDECIDED", f"(depth-mean energy kept over a day, balanced start minus ORAS5 start: {[round(x, 2) for x in b]})")
    n24 = {d: [1 - (cur(get[d, S, 48 * n + 24]["day_mean"]["mae"]) - cur(still[d][n - 1])) / (cur(get[d, S, 48 * n]["mae"]) - cur(still[d][n - 1])) for n in (1, 2, 3)] for d in dates}
    print("RULE the snapshot matters:", "YES" if min(v[0] for v in n24.values()) > .1 else "NO", "| the 24-hour mean closes of the gap in currents, days 1-3:", {d: [f"{100 * x:.0f} %" for x in v] for d, v in n24.items()})
    TI = "wind and heat interpolated in time"
    if all((d, TI, 96) in get for d in dates):
        g = {d: [[1 - get[d, TI, 48 * n + h][k]["top"][c] / get[d, S, 48 * n + h][k]["top"][c] if k else 1 - get[d, TI, 48 * n]["top"][c] / get[d, S, 48 * n]["top"][c] for c in ("u", "v", "T")] for n in (1, 2) for h, k in ((0, None), (24, "day_mean"))] for d in dates}
        w = min(np.mean(q[:2]) for v in g.values() for q in v[::2]); print("RULE the wind's timing matters:", "YES" if w > .05 else "NO", "| top 14 m, error lower by (u, v, T) for snapshot day 1, mean day 1, snapshot day 2, mean day 2:", {d: [[f"{100 * x:+.1f} %" for x in q] for q in v] for d, v in g.items()})
        print("   errors in the top 14 m, scored run, snapshot day 1 / nothing is needed from persist: u, v cm/s, T K", {d: [round((100 if c != "T" else 1) * get[d, S, 48]["top"][c], 3) for c in ("u", "v", "T")] for d in dates})
C = dict(zip((S, NONE, BT, LAT, BAL, CEN, "no wind, heat, water", "no bottom drag", "wind and heat interpolated in time"), ("#009E73", "#D55E00", "#CC79A7", "#0072B2", "#7F7F7F", "#F0E442", "#56B4E9", "#E69F00", "#000000")))
fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), layout="constrained")
for x, q, t in ((ax[0], 0, "energy of all currents"), (ax[1], 1, "energy of the depth-mean flow")):
    for a in arms:
        n = sorted({s for (d, b, s) in get if b == a}); y = [np.mean([1. if s == 0 else get[d, a, s]["energy"][q] for d in dates if (d, a, s) in get]) for s in n]; x.plot([s / 48 for s in n], y, color=C[a], lw=2.2 if a in (S, NONE) else 1.5, marker="o", ms=4, label=a)
    x.axhline(1, color="k", ls="--", lw=1.5); x.text(3, 1.01, "ORAS5", ha="right"); x.set_ylim(0, 1.3); x.set_xlabel("forecast day"); x.set_ylabel("share of the start value"); x.set_title(t); x.grid(alpha=.3)
ax[0].legend(frameon=False, fontsize=8, loc="lower left"); o = [a for a in arms if a not in (S, BAL)]
for i, a in enumerate(o):
    v = [100 * close[a, d] for d in dates if (a, d) in close]; ax[2].barh(i, np.mean(v), color=C[a]); ax[2].plot(v, [i] * len(v), "k.", ms=8); ax[2].annotate(f"{np.mean(v):.0f} %", (max(np.mean(v), max(v), 0), i), textcoords="offset points", xytext=(7, 0), va="center")
ax[2].set_yticks(range(len(o)), o); ax[2].invert_yaxis(); ax[2].axvline(0, color="k", lw=1); ax[2].axvline(100, color="k", ls="--", lw=1); ax[2].set_xlabel('part of the gap to "nothing changes" closed on day 1 (%)'); ax[2].set_title("gain in the current error when switched off"); ax[2].margins(x=.12)
fig.suptitle("Friction drains the currents (left, middle) but explains little of the model's error (right). One process switched off at a time, start dates " + " and ".join(dates)); fig.savefig(f"{P}/decay.png", dpi=110); print("DECAY_PLOT_DONE")
