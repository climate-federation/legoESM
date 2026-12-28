"""Kinetic energy created by momentum advection (jet along the equator over spreading water, no friction) against the grid spacing; reads the log of vertmom/energy_probe2.py."""
import re
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
B = "/work/bb1596/b381103/diffESM/oceanbench_retrain"; log = open(f"{B}/logs/ob28_unit_30297372.out").read(); D = {}
for kind, n, scheme, ke, odd in re.findall(r"^(latlon|mpas) (\d+) (\S+)\s+(\S+)\s+created \(odd part\) (\S+)", log, re.M):
    if ke in ("c2", "None"): D.setdefault((kind, scheme), []).append((180 / int(n) if kind == "latlon" else (41253 / (10 * 4 ** int(n) + 2)) ** .5, 100 * abs(float(odd))))
fig, ax = plt.subplots(figsize=(8.6, 5.2), layout="constrained")
for (kind, scheme), lab, c, m, ls in ((("latlon", "upwind_perturbation"), "old form, lat-lon grid", "#D55E00", "o", "-"), (("mpas", "upwind_perturbation"), "old form, hexagonal grid", "#E69F00", "s", "--"), (("mpas", "upwind_advective"), "corrected form, hexagonal grid", "#56B4E9", "s", "--"), (("latlon", "upwind_advective"), "corrected form, lat-lon grid", "#0072B2", "o", "-")):
    x, y = np.array(sorted(D[kind, scheme])).T; ax.loglog(x, y, color=c, marker=m, ls=ls, lw=2.4, ms=8, label=lab); print(lab, dict(zip(np.round(x, 2).tolist(), np.round(y, 3).tolist())))
ax.set_xticks([2, 4, 8, 16], ["2°", "4°", "8°", "16°"]); ax.minorticks_off(); ax.set_yticks([.01, .1, 1, 10, 100], ["0.01 %", "0.1 %", "1 %", "10 %", "100 %"]); ax.set(ylim=(.01, 150), xlabel="grid spacing (finer to the left)", ylabel="energy created by advection\n(share of all work done by it)", title="Advection may move kinetic energy, not create it\nTest flow: jet along the equator over upwelling water, no friction")
ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62)); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25); fig.savefig(f"{B}/persist27/energy.png", dpi=120); print("ENERGY_DONE")
