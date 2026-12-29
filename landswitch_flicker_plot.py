"""flicker_plot.py OUT.png"""
import sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E401,E402,E702
Z = [np.load(f"/scratch/b/b381103/issue_logs/campaign_2026-12-29/landswitch/out/flicker.p{i:02d}.npz") for i in range(4)]; X = {k: np.concatenate([z[k] for z in Z], -1) for k in Z[0].files}  # noqa: E702
def turns(le): d = np.diff(le, axis=0); return ((d[1:] * d[:-1] < 0) & (np.minimum(abs(d[1:]), abs(d[:-1])) > 20))  # noqa: E302,E702,E704
n = {k: turns(X[k + ".le"]).sum(0) for k in ("A", "s300", "mean", "hfix", "wfix")}; c = n["A"] >= 3; print({k: (int(v.sum()), int((v > 0).sum())) for k, v in n.items()}, "cells", n["A"].size, "with 3 or more", c.sum())  # noqa: E702
le, h = X["A.le"], X["A.h"]; t = turns(le); print("at the turns: h in the wetter half hour %.2f, in the drier one %.2f (medians)" % (np.median(np.maximum(h[1:-1], h[2:])[t]), np.median(np.minimum(h[1:-1], h[2:])[t])), "| correlation of the changes of h and LE at the turns %.2f" % np.corrcoef(np.diff(h, axis=0)[1:][t], np.diff(le, axis=0)[1:][t])[0, 1])
print("turns after which evaporation and h move the same way: %.3f" % (np.diff(h, axis=0)[1:][t] * np.diff(le, axis=0)[1:][t] > 0).mean(), "| mean LE of these cells", {k: round(float(X[k + ".le"][:, c].mean()), 2) for k in n}, "| all", {k: round(float(X[k + ".le"].mean()), 2) for k in n})
i = int(np.argmax(n["A"])); print("example", np.degrees(X["lat"][i]), np.degrees(X["lon"][i]), n["A"][i])  # noqa: E702
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False}); f, a = plt.subplots(1, 3, figsize=(16, 4.4), layout="constrained", width_ratios=(1.5, 1.5, 1)); x = 2 + np.arange(le.shape[0]) / 48 + 1  # noqa: E702
for k, col, lab in (("A", "#D55E00", "today: pore humidity from the start of the half hour"), ("mean", "#0072B2", "probe: from the mean of its start and end")): a[0].plot(x, X[k + ".le"][:, i], color=col, lw=1.4, label=lab); a[1].plot(x, X[k + ".h"][:, i], color=col, lw=1.4)  # noqa: E701,E702
a[0].set(title=f"Evaporation (latent heat), W/m², at {np.degrees(X['lat'][i]):.0f}° N {np.degrees(X['lon'][i]) % 360:.0f}° E", xlabel="day of June 1979", ylim=(None, 1.25 * le[:, i].max())); a[0].legend(frameon=False, loc="upper left"); a[1].set(title="Relative humidity in the pores of the top 3 mm", xlabel="day of June 1979")  # noqa: E702
v = [n[k].sum() for k in ("A", "s300", "mean", "hfix", "wfix")]; b = a[2].barh(["today", "steps of 300 s", "pore humidity and\nresistance from the mean", "pore humidity\nheld fixed", "resistance\nheld fixed"], v, color=["#D55E00"] + ["#7f7f7f"] * 4); a[2].bar_label(b, padding=3); a[2].invert_yaxis(); a[2].set(title="Reversals > 20 W/m², 252 cells, 3 days")  # noqa: E702
f.suptitle("Production's land alone, 3 to 5 June 1979: the evaporation of dry ground goes on and off", ha="left", x=.01); f.savefig(sys.argv[1], dpi=130)  # noqa: E702
