#!/usr/bin/env python
"""Figure for ``scripts/validate/nh_steady_flow_growth.py`` output (#2823).

(a) growth rate of one linearised step at rest by total wavenumber;
(b) spectral core: small-scale vorticity; (c) MPAS core: divergence;
(d) largest zonal wind.  Every item is ``LABEL=FILE.npz``.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = ["#D55E00", "#0072B2", "#009E73", "#000000", "#E69F00", "#56B4E9", "#CC79A7"]
STYLES = ["-", "--", "-", ":", "-.", "-", "--"]


def small_scale_vorticity(d, n_min=8):
    """Level mean of the area-rms vorticity [1/s] in wavenumbers >= n_min."""
    # orthonormal harmonics: the sum of |c|^2 is 4 pi times the area mean square
    return np.sqrt(d["P_vor"][:, n_min:].sum(1).mean(1) / (4.0 * np.pi))


def rms_divergence(d):
    """Level mean of the area-rms divergence [1/s]."""
    return np.sqrt((d["R_div"] ** 2).mean(1))


PANELS = (
    ("spectral", "(b) spectral core", "rms vorticity, n >= 8 [1/s]",
     small_scale_vorticity, True),
    ("mpas", "(c) MPAS core", "rms divergence [1/s]", rms_divergence, True),
    ("wind", "(d) both cores", "largest zonal wind [m/s]", lambda d: d["umax"], False),
)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("modes", *(q[0] for q in PANELS)):
        p.add_argument(f"--{name}", nargs="*", default=[], metavar="LABEL=FILE")
    p.add_argument("--title", required=True)
    p.add_argument("--out", required=True)
    a = vars(p.parse_args(argv))

    def items(name):
        for i, item in enumerate(a[name]):
            label, path = item.rsplit("=", 1)
            yield dict(color=COLORS[i % 7], ls=STYLES[i % 7], label=label), np.load(path)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5), constrained_layout=True)
    ax = axes.ravel()
    for style, d in items("modes"):
        ax[0].plot(d["n"], 86400 * d["rates"][:, 0], marker="o", ms=3, **style)
    ax[0].set(xlabel="total wavenumber n", ylabel="largest growth rate [1/day]",
              title="(a) spectral core, one linearised step, atmosphere at rest")
    for x, (name, title, ylabel, value, log) in zip(ax[1:], PANELS):
        for style, d in items(name):
            t, y = d["t"][1:] / 86400, value(d)[1:]
            x.plot(t, y, **style)
            if "non-finite" in str(d["meta"]):
                x.plot(t[-1], y[-1], "x", color=style["color"], ms=11, mew=3,
                       clip_on=False)
        if log:
            x.set_yscale("log")
        x.set(xlabel="day", ylabel=ylabel, title=f"{title} (x = last finite sample)")
    ax[3].set_ylim(0, 160)             # room for the legend above the curves
    for x in ax:
        x.legend(fontsize=9, loc="upper right" if x is ax[3] else "best")
        x.grid(alpha=0.3)
    fig.suptitle(a["title"])
    Path(a["out"]).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a["out"], dpi=120)


if __name__ == "__main__":
    main()
