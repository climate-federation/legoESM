#!/usr/bin/env python3
"""Plot the #2202 cover / brightness split written by cloud_sw_attribution.py.

Usage: plot_cloud_sw_attribution.py <json> <out_prefix> [--title-run TEXT]
Writes <out_prefix>_split.png (bars + water paths) and <out_prefix>_profiles.png
(cloud fraction and RH profiles, model vs ERA5 1979).  Bars are member means,
whiskers the member range.
"""
from __future__ import annotations

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9",
      "green": "#009E73", "yellow": "#F0E442", "blue": "#0072B2",
      "verm": "#D55E00", "purple": "#CC79A7"}
MNAME = {1: "Jan", 7: "Jul"}


def _stack(data, runs, mon, reg, key):
    return np.array([data[f"{r}|{mon}"][reg][key] for r in runs], float)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("out_prefix")
    ap.add_argument("--title-run", default="")
    a = ap.parse_args(argv)
    d = json.load(open(a.json))
    runs, months, data = d["runs"], d["months"], d["data"]
    years = sorted({u.split()[2][:4] for u in d["time_units"].values()})
    yr = "/".join(years)
    regs = list(data[f"{runs[0]}|{months[0]}"].keys())
    n = len(runs)
    cases = [(reg, mon) for reg in regs for mon in months]
    labels = [f"{reg.replace(' 18-30N', '')}\n{MNAME[mon]}" for reg, mon in cases]
    x = np.arange(len(cases))

    fig, axs = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True)
    series = [("d_cre", "total error (model - CERES)", OI["black"], None),
              ("cover_era5", "cover term (ERA5 cover)", OI["sky"], None),
              ("cover_esacci", "cover term (ESACCI cover)", OI["sky"], "//"),
              ("bright_era5", "brightness term (ERA5 cover)", OI["orange"], None),
              ("bright_esacci", "brightness term (ESACCI cover)", OI["orange"], "//"),
              ("d_rsutcs", "clear-sky reflected SW error", OI["purple"], None)]
    w = 0.13
    for i, (key, lab, col, hat) in enumerate(series):
        vals = np.array([_stack(data, runs, mon, reg, key) for reg, mon in cases])
        mu = vals.mean(1)
        # member range; NaN (no MAC over land) -> 0, and round-off below 0 clipped
        err = np.clip(np.nan_to_num(np.vstack([mu - vals.min(1), vals.max(1) - mu])), 0, None)
        axs[0].bar(x + (i - 2.5) * w, mu, w, yerr=err, color=col, hatch=hat,
                   edgecolor="k", lw=0.4, label=lab, capsize=2)
        if key.startswith(("cover_", "bright_")):     # symmetric gauge
            sym = np.array([_stack(data, runs, mon, reg, key.replace("_", "_sym_", 1))
                            for reg, mon in cases]).mean(1)
            axs[0].plot(x + (i - 2.5) * w, sym, "D", ms=4, color="k",
                        mfc="w", label="symmetric gauge" if i == 1 else None)
    axs[0].axhline(0, color="k", lw=0.6)
    axs[0].set_ylabel("SW cloud effect error [W m$^{-2}$]\n(negative = too little reflection by cloud)")
    axs[0].legend(ncol=3, fontsize=8, loc="lower left")
    axs[0].set_title(f"SW cloud-effect error split into cover and brightness: "
                     f"{a.title_run}, {yr} Jan/Jul monthly means, {n} members\n"
                     f"bars: cover at observed reflection per unit cover; "
                     f"diamonds: symmetric split; whiskers: member range")

    wser = [("lwp_m", "LWP model", OI["blue"], None),
            ("lwp_era5", "LWP ERA5 (reanalysis)", OI["green"], None),
            ("lwp_esacci", "LWP ESACCI", OI["green"], "//"),
            ("iwp_m", "IWP model", OI["verm"], None),
            ("iwp_era5", "IWP ERA5 (reanalysis)", OI["yellow"], None),
            ("iwp_esacci", "IWP ESACCI", OI["yellow"], "//"),
            ("lwp_m_ocean", "LWP model, MAC ocean cells", OI["blue"], ".."),
            ("lwp_mac", "LWP MAC-LWP (ocean)", OI["green"], "..")]
    w = 0.1
    for i, (key, lab, col, hat) in enumerate(wser):
        vals = np.array([[data[f"{r}|{mon}"][reg].get(key, np.nan) for r in runs]
                         for reg, mon in cases], float) * 1e3
        mu = vals.mean(1)
        # member range; NaN (no MAC over land) -> 0, and round-off below 0 clipped
        err = np.clip(np.nan_to_num(np.vstack([mu - vals.min(1), vals.max(1) - mu])), 0, None)
        axs[1].bar(x + (i - 3.5) * w, mu, w, yerr=err, color=col, hatch=hat,
                   edgecolor="k", lw=0.4, label=lab, capsize=2)
    axs[1].set_ylabel("grid-mean water path [g m$^{-2}$]")
    axs[1].legend(ncol=3, fontsize=8)
    axs[1].set_xticks(x, labels, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{a.out_prefix}_split.png", dpi=130)

    fig, axs = plt.subplots(2, 2 * len(regs) // 1, figsize=(20, 8.5),
                            sharey=True, squeeze=False)
    for j, mon in enumerate(months):
        for i, reg in enumerate(regs):
            for k, (var, xl) in enumerate((("cl", "cloud fraction [%]"),
                                          ("hur", "RH [%]"))):
                ax = axs[j, 2 * i + k]
                for r in runs:
                    pr = data[f"{r}|{mon}"][reg]["profile"]
                    pp = np.array(pr["plev_hPa"])
                    pm = np.array([np.nan if v is None else v for v in pr[f"{var}_m"]], float)
                    po = np.array([np.nan if v is None else v for v in pr[f"{var}_era5"]], float)
                    first = r == runs[0]
                    ax.plot(pm, pp, color=OI["blue"], lw=1.2,
                            label="model (per member)" if first else None)
                    # ERA5 on each member's own above-ground mask
                    ax.plot(po, pp, color=OI["orange"], lw=1.5, ls="--",
                            label="ERA5 1979 (reanalysis)" if first else None)
                ax.set_ylim(1000, 100)
                ax.set_title(f"{reg.replace(' 18-30N', '')} {MNAME[mon]}: {var}", fontsize=9)
                ax.set_xlabel(xl, fontsize=8)
                if 2 * i + k == 0:
                    ax.set_ylabel("pressure [hPa]")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f"Region-mean cloud fraction and RH profiles: {a.title_run}, "
                 f"{yr} monthly means, {n} members; levels below model surface dropped")
    fig.tight_layout()
    fig.savefig(f"{a.out_prefix}_profiles.png", dpi=110)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
