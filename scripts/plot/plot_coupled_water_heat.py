"""Before/after figure of ``scripts/validate/coupled_water_heat_budget.py``.

  python scripts/plot/plot_coupled_water_heat.py MAIN.npz BRANCH.npz OUT.png "run and dates"
"""
from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, BLACK = "#0072B2", "#E69F00", "#000000"      # Okabe-Ito
BARS = (("evap", "evaporation"), ("rain", "rain"), ("snow_sensible", "cold of\nsnow"),
        ("fusion", "melting\nsnow"), ("ocean", "ocean\nreceives"), ("atm", "atmosphere\nreceives"),
        ("balance", "created or\nlost"))


def make_figure(main, branch, title):
    """Four panels: ocean-mean terms, map, SST maps' difference, time series."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    x = np.arange(len(BARS))
    for off, run, color, name in ((-0.2, main, ORANGE, "before (main)"),
                                  (0.2, branch, BLUE, "after (this change)")):
        v = [run[f"ts_{k}"].mean() for k, _ in BARS]
        b = ax[0, 0].bar(x + off, v, 0.4, color=color, label=name)
        ax[0, 0].bar_label(b, fmt="%.2f", fontsize=7)
    ax[0, 0].axhline(0, color=BLACK, lw=0.8)
    ax[0, 0].set_xticks(x, [n for _, n in BARS], fontsize=7)
    ax[0, 0].set(ylabel="W/m² (ocean mean)", title="Heat of the water: terms, both sides, balance")
    ax[0, 0].legend()
    wet = branch["wet"] > 0
    lat, lon = np.rad2deg(branch["lat"]), np.rad2deg(branch["lon"])
    for a, f, label, name in (
            (ax[0, 1], branch["map_ocean"], "W/m²", "Heat added to the ocean for its water"),
            (ax[1, 0], branch["sst_final"] - main["sst_final"], "K",
             "Sea surface temperature at the end, after minus before")):
        f = np.where(wet, f, np.nan)
        lim = np.nanpercentile(np.abs(f), 99)
        m = a.pcolormesh(lon, lat, f, cmap="PuOr_r", vmin=-lim, vmax=lim, shading="nearest")
        fig.colorbar(m, ax=a, label=label, extend="both")
        a.set(xlabel="longitude [°]", ylabel="latitude [°]", title=name)
    for run, color, name in ((main, ORANGE, "before"), (branch, BLUE, "after")):
        ax[1, 1].plot(run["ts_day"], run["ts_ocean"], color=color, label=f"ocean receives, {name}")
        ax[1, 1].plot(run["ts_day"], run["ts_balance"], color=color, ls="--",
                      label=f"created or lost, {name}")
    ax[1, 1].set(xlabel="day", ylabel="W/m² (ocean mean)", title="Every coupling window")
    ax[1, 1].legend(fontsize=8)
    n = len(main["ts_day"]), len(branch["ts_day"])
    fig.suptitle(f"{title}, {n[0]} / {n[1]} coupling windows before / after")
    return fig


if __name__ == "__main__":
    a, b, out, title = sys.argv[1:]
    make_figure(np.load(a), np.load(b), title).savefig(out, dpi=130)
