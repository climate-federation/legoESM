"""Where the first day's extra current error sits: budget.json as one figure."""
import json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/work/bb1596/b381103/diffESM/oceanbench_retrain/persist27"; B = json.load(open(f"{P}/budget.json")); R = ("steep floor (step above 10 % within a cell)", "within 10 deg of the equator", "elsewhere"); T = ("near steep sea floor\n(31 % of the water)", "within 10° of the equator\n(20 %)", "rest of the ocean\n(50 %)")
z = B["nothing changes"]; fig, ax = plt.subplots(1, 2, figsize=(13, 5), layout="constrained", sharey=True)
for a, (n, t) in zip(ax, (("as scored", "Model as scored"), ("no lateral friction", "Same model without any lateral friction"))):
    m, v = (np.array([B[n][r][k] - z[r][k] for r in R]) for k in (0, 1)); x = np.arange(3); a.bar(x - .2, m, .38, color="#0072B2", label="depth-mean flow"); a.bar(x + .2, v, .38, color="#E69F00", label="flow that varies with depth")
    for q, y in ((x - .2, m), (x + .2, v)):
        for i, j in zip(q, y): a.text(i, max(j, 0) + .001, f"{j:.3f}", ha="center", va="bottom", fontsize=10)
    a.axhline(0, color="k", lw=1); a.set_xticks(x, T); a.set_title(f"{t}: extra error {m.sum() + v.sum():.3f}"); a.grid(alpha=.3, axis="y"); a.set_axisbelow(True)
ax[0].margins(y=.12); ax[0].set_ylabel("squared current error on day 1, minus that of \"nothing changes\"\n(spread of the currents = 1)"); ax[0].legend(frameon=False); fig.suptitle("Where the model loses to \"nothing changes\" on the first day (forecast from 5 Jan 2018, against ORAS5)"); fig.savefig(f"{P}/budget.png", dpi=110); print("BUDGET_PLOT_DONE", {n: round(B[n]["squared"] - z["squared"], 4) for n in B})
