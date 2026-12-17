"""Issue #2905: zonal monthly band means, cell-count vs area-weighted.

Feeds one SYNTHETIC analytic temperature field (T = 288 - 40 sin^2(lat)
+ 5 cos(lat) cos(3 lon) K) through ``MonthlyAccumulator`` on the production
MPAS mesh (level 6, 40962 cells) and a C48 cube, once without and once with
cell areas, and plots the band-mean difference (count minus area) [K].
"""
from __future__ import annotations

import argparse
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from legoesm.diagnostics.monthly_means import MonthlyAccumulator
from legoesm.grids.factory import create_grid

OKABE = ["#E69F00", "#56B4E9", "#009E73", "#0072B2", "#D55E00"]


def _field(lat, lon):
    return 288.0 - 40.0 * np.sin(lat) ** 2 + 5.0 * np.cos(lat) * np.cos(3 * lon)


def _bands(lat_rad, lon_rad, area):
    out = []
    for a in (None, area):
        acc = MonthlyAccumulator(nlev=1)
        acc.add_2d(15.0, 0, {"T": _field(lat_rad, lon_rad)},
                   np.degrees(lat_rad), area=a)
        out.append(acc.finalize(min_sample_fraction=0)["zonal_T"][0])
    return acc.lat_centers, out[0], out[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    mpas = create_grid("mpas", 6)
    cube = create_grid("cubed_sphere", 48)
    cases = [
        ("MPAS level 6 (40962 cells)",
         np.asarray(mpas.latCell), np.asarray(mpas.lonCell),
         np.asarray(mpas.areaCell)),
        ("cube C48 (13824 cells)",
         np.asarray(cube.grid_lat).ravel(), np.asarray(cube.grid_lon).ravel(),
         np.asarray(cube.grid_area).ravel()),
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    for (name, lat, lon, area), c in zip(cases, OKABE[3:]):
        latc, count, wmean = _bands(lat, lon, area)
        d = count - wmean
        print(f"{name}: max|count-area| = {np.nanmax(np.abs(d)):.4f} K, "
              f"rms = {np.sqrt(np.nanmean(d**2)):.4f} K")
        ax.plot(latc, d, color=c, marker=".", lw=1, label=name)
    ax.axhline(0.0, color="k", lw=0.5)
    ax.set_xlabel("latitude band centre [deg]")
    ax.set_ylabel("count mean - area mean [K]")
    ax.set_title("#2905 zonal band bias, SYNTHETIC T field, one sample "
                 f"(git {sha})", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
