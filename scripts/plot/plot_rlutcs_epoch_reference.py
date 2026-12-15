#!/usr/bin/env python3
"""#2109: plot the clear-sky OLR error split written by
``scripts/validate/amip_bias/rlutcs_epoch_reference.py`` (its ``--out`` npz).

One row per run: zonal-mean terms (left) and global-mean bars (right).
Plot only; every number comes from the npz.  Okabe-Ito colours.

Usage: python -I plot_rlutcs_epoch_reference.py terms.npz out.png
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

LABELS = {"A": "model - CERES cloud-free (issue's number)",
          "M": "model - ERA5 same days (like-for-like)",
          "W": "ERA5 run days - ERA5 whole month (window)",
          "E": "ERA5 run month - ERA5 2000s (epoch)",
          "B": "ERA5 2000s - CERES total-region (ERA5 vs obs)",
          "S": "CERES total-region - cloud-free (sampling)"}
COLOURS = {"A": "#000000", "M": "#0072B2", "W": "#56B4E9", "E": "#E69F00", "B": "#009E73", "S": "#CC79A7"}


def main(npz, png):
    d = np.load(npz)
    runs = list(d["runs"])
    fig, axs = plt.subplots(len(runs), 2, figsize=(12, 4 * len(runs)),
                            gridspec_kw={"width_ratios": [2.2, 1]}, squeeze=False)
    for i, run in enumerate(runs):
        lat = d[f"{run}__lat"]
        y, m, y0, y1, n = (int(v) for v in d[f"{run}__ym"])
        g = d[f"{run}__global"]
        ax = axs[i, 0]
        for k in LABELS:
            ax.plot(lat, d[f"{run}__{k}"], color=COLOURS[k], lw=2.4 if k in "AM" else 1.4,
                    ls="-" if k in "AM" else "--", label=LABELS[k])
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xlabel("latitude [deg]")
        ax.set_ylabel("clear-sky OLR difference [W m$^{-2}$]")
        ax.set_title(f"{run}: model {y}-{m:02d} (simulated days of the month, 5 deg grid); "
                     f"climatologies {y0}-{y1}, {n} years of month {m}", fontsize=9)
        ax.set_xlim(-90, 90)
        if i == 0:
            ax.legend(fontsize=7, loc="lower center")
        ax = axs[i, 1]
        keys = list(LABELS)
        ax.bar(range(len(keys)), g, color=[COLOURS[k] for k in keys])
        for j, v in enumerate(g):
            ax.text(j, v, f"{v:+.2f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8)
        ax.axhline(0, color="0.5", lw=0.6)
        ax.set_xticks(range(len(keys)))
        ax.set_xticklabels(["A\ntotal", "M\nlike-for-\nlike", "W\nwindow", "E\nepoch",
                            "B\nERA5-\nobs", "S\nsampling"], fontsize=7)
        ax.set_ylabel("global cos-lat mean [W m$^{-2}$]")
        ax.set_title(f"A = M + W + E + B + S (real data, {run})", fontsize=9)
    fig.tight_layout()
    fig.savefig(png, dpi=130)
    print(f"wrote {png}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
