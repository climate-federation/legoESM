#!/usr/bin/env python
"""Figure for ``scripts/validate/nh_steady_flow_growth.py`` output (#2823).

(a) growth rate of one linearised step at rest by total wavenumber;
(b) spectral and (c) MPAS time series of the rms vertical velocity.
Each ``--modes / --spectral / --mpas`` item is ``LABEL=FILE.npz``.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = ["#000000", "#D55E00", "#0072B2", "#009E73", "#E69F00", "#56B4E9", "#CC79A7"]
STYLES = ["-", "-", "--", "-", "-.", ":", "--"]


def rms_w(d):
    """Column mean of the area rms of w [m/s] at each sample."""
    if "R_w" in d:
        return np.sqrt(np.mean(d["R_w"] ** 2, axis=1))
    # orthonormal harmonics: the sum of |c|^2 is 4 pi times the area mean square
    return np.sqrt(np.mean(d["P_w"].sum(1), axis=1) / (4.0 * np.pi))


def _items(items):
    return [(k, np.load(v)) for k, v in (i.split("=", 1) for i in items)]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for name in ("modes", "spectral", "mpas"):
        p.add_argument(f"--{name}", nargs="*", default=[], metavar="LABEL=FILE")
    p.add_argument("--title", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.4), constrained_layout=True)
    for i, (label, d) in enumerate(_items(a.modes)):
        ax[0].plot(d["n"], 86400 * d["rates"][:, 0], color=OKABE_ITO[i % 7],
                   ls=STYLES[i % 7], marker="o", ms=3, label=label)
    ax[0].axhline(0, color="0.6", lw=0.8)
    ax[0].set(xlabel="total wavenumber n", ylabel="largest growth rate [1/day]",
              title="(a) one linearised step, atmosphere at rest")
    for k, name, items in ((1, "(b) spectral core", a.spectral),
                           (2, "(c) MPAS core", a.mpas)):
        for i, (label, d) in enumerate(_items(items)):
            t = d["t"] / 86400
            y = rms_w(d)
            ax[k].semilogy(t[1:], y[1:], color=OKABE_ITO[i % 7],
                           ls=STYLES[i % 7], label=label)
            if "non-finite" in str(d["meta"]):
                ax[k].plot(t[-1], y[-1], "x", color=OKABE_ITO[i % 7], ms=10, mew=2.5)
        ax[k].set(xlabel="day", ylabel="rms vertical velocity [m/s]",
                  title=f"{name} (x = last finite sample)")
    for x in ax:
        x.legend(fontsize=8)
        x.grid(alpha=0.3)
    fig.suptitle(a.title)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=130)


if __name__ == "__main__":
    main()
