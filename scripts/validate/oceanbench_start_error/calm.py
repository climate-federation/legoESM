"""Does the corrected vertical form stop the runaway?  Top speed by forecast day, old form (equator.json) against the corrected one (remedy_cpu_*/remedy.json, remedy_present/remedy.json when it exists)."""
import glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; old = json.load(open(f"{P}/equator/equator.json"))["long"]; new = []
for f in sorted(glob.glob(f"{P}/remedy_cpu_*/remedy.json")): new += json.load(open(f))["long"]
print("OLD ARMS", sorted({z["arm"] for z in old})); print("NEW ARMS", sorted({z["arm"] for z in new}))
OLD = {"as trained": ("present setup", "#000000", "-"), "no extra friction": ("no extra friction at the equator, old form", "#D55E00", "--"), os.environ.get("WEAKARM", "fourth-order 1e14, no separate depth-mean friction"): ("weak friction, old form", "#E69F00", "--")}
NEW = {"no extra friction, matching vertical form": ("no extra friction at the equator, corrected form", "#0072B2", "-"), "weak, matching vertical form": ("weak friction, corrected form", "#56B4E9", "-"), "weak, matching form + corrected energy gradient": ("weak friction, both terms corrected", "#009E73", "-"),
       "as trained, no polar filter": ("present setup, no polar filter", "#CC79A7", "-"), "weak, matching form + corrected energy gradient, no polar filter": ("weak, corrected, no polar filter", "#CC79A7", ":")}
fig, ax = plt.subplots(figsize=(10, 5.4), layout="constrained")
for rows, names in ((old, OLD), (new, NEW)):
    for z in rows:
        if z["arm"] in names and z["date"] == "1999-09-27":
            lab, c, ls = names[z["arm"]]; y = np.array(z["top"][:15], float); x = np.arange(1, len(y) + 1); y = np.where(np.isfinite(y), y, np.nan); ax.plot(x, np.minimum(y, 13), color=c, ls=ls, lw=2.4, marker="o", ms=4, label=lab); print(lab, np.round(y, 2).tolist())
ax.set(xlabel="forecast day", ylabel="fastest current anywhere (m/s)", ylim=(0, 12), xlim=(.5, 15.5), title="Forecast from 27 September 1999, the start that always blew up with weak friction"); ax.legend(frameon=False, loc="upper left"); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
fig.savefig(f"{P}/calm.png", dpi=120); print("CALM_DONE")
