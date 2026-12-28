"""Held-out score of the final setup (full_<name>/full.json) against the present one (drift_oldparams/drift.json): error by forecast day and by variable.  Usage: NAME=weak."""
import json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; NAME = os.environ.get("NAME", "weak"); new = json.load(open(f"{P}/full_{NAME}/full.json")); std = new["spread"]; K = ("u", "v", "eta", "T", "S"); LAB = ("eastward\ncurrent", "northward\ncurrent", "sea level", "temperature", "salinity")
old = {z["date"]: z["mae"] for z in json.load(open(f"{P}/drift_oldparams/drift.json"))["rows"]}; rows = new["rows"]
def days(get): return np.mean([[[d[k] / std[k] for k in K] for d in get(z)] for z in rows], 0)          # day, variable
C = {"nothing changes": (days(lambda z: z["mae"]["nothing changes"]), "#000000", "-"), "present setup": (days(lambda z: old[z["date"]]["model"]), "#D55E00", "-"), "corrected term + weaker friction": (days(lambda z: z["mae"]["as it is"]), "#0072B2", "-"),
     "present setup, learned correction": (days(lambda z: old[z["date"]]["nothing changes + real share of the predicted change"]), "#E69F00", "--"), "corrected term + weaker friction,\nlearned correction": (days(lambda z: z["mae"]["model only"]), "#56B4E9", "--")}
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained")
for n, (m, c, ls) in C.items(): ax[0].plot(range(1, 7), m.mean(1), color=c, ls=ls, lw=2.6, marker="o", ms=5, label=n); print(n.replace("\n", " "), "6-day", round(float(m.mean()), 5), "by day", np.round(m.mean(1), 4).tolist(), "by variable", dict(zip(K, np.round(m.mean(0), 4).tolist())))
ax[0].set(xlabel="forecast day", ylabel="mean absolute error / natural spread", ylim=(0, None), title=f"Error by forecast day, mean of five variables ({len(rows)} held-out starts)"); ax[0].legend(frameon=False, fontsize=10)
base = C["nothing changes"][0].mean(0)
for i, n in enumerate(list(C)[1:]): v = C[n][0].mean(0) / base; b = ax[1].bar(np.arange(5) + .2 * (i - 1.5), v, .185, color=C[n][1], label=n); [ax[1].text(q.get_x() + q.get_width() / 2, h + .03, f"{h:.2f}", ha="center", fontsize=8) for q, h in zip(b, v)]
ax[1].axhline(1, color="k", lw=1.6); ax[1].set_xticks(range(5), LAB); ax[1].set(ylabel="error relative to \"nothing changes\" (line at 1)", title="6-day error by variable"); [a.spines[["top", "right"]].set_visible(False) for a in ax]
fig.savefig(f"{P}/final_{NAME}.png", dpi=110); print("FINAL_DONE")
