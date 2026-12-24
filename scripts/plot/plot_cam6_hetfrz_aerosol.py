"""Zonal means of the CNT freezing aerosol file (interstitial dust and BC, CESM2-derived) against the PPE member-000
interstitial climatology it replaces, January and July, at the hybrid level nearest 600 hPa.

    python plot_cam6_hetfrz_aerosol.py --npz FILE --ppe-dir DIR --resolution 6 --out PNG
"""
from __future__ import annotations

import argparse

import numpy as np

OKABE = ("#000000", "#E69F00", "#56B4E9", "#009E73")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--ppe-dir", required=True)
    ap.add_argument("--resolution", type=int, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from legoesm.atmosphere.physics.microphysics import cam6_aerosol_climatology as C
    from legoesm.grids.voronoi import create_voronoi_mesh

    z = np.load(a.npz)
    lat = np.degrees(np.asarray(create_voronoi_mesh(a.resolution).latCell))
    k = int(np.argmin(np.abs(z["hyam"] * z["P0"] + z["hybm"] * 1.0e5 - 6.0e4)))
    bins = np.linspace(-90.0, 90.0, 37)
    mid = 0.5 * (bins[1:] + bins[:-1])
    idx = np.digitize(lat, bins) - 1
    zm = lambda x: np.array([x[idx == i].mean() for i in range(mid.size)])  # noqa: E731
    fig, ax = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for row, (name, keys) in enumerate((("dust", ("dst_a1", "dst_a3")), ("black carbon", ("bc_a1", "bc_a4")))):
        ppe = {kk: C.read_monthly_climatology(a.ppe_dir, kk, range(12)) for kk in keys}
        for col, m in enumerate((0, 6)):
            f = sum(z[kk][m, k] for kk in keys)
            ax[row, col].semilogy(mid, zm(f) * 1e9, color=OKABE[1], lw=2, label="arm file: CESM2 AMIP / (1+r), r = 1")
            pl, plon = ppe[keys[0]][1], ppe[keys[0]][2]
            p = sum(ppe[kk][0][m, k] for kk in keys)
            ax[row, col].semilogy(pl, p.mean(-1) * 1e9, color=OKABE[2], lw=2, ls="--",
                                  label="PPE member 000 interstitial (3-yr monthly mean)")
            ax[row, col].set_title(f"{name}, {'Jan' if m == 0 else 'Jul'}, level {k} (~600 hPa)")
            ax[row, col].set_ylabel(f"{name} interstitial [ug/kg]")
            ax[row, col].grid(alpha=0.3)
    for c in range(2):
        ax[1, c].set_xlabel("latitude [deg]")
    ax[0, 0].legend(fontsize=8)
    fig.suptitle(f"CNT freezing aerosol: {a.npz.split('/')[-1]} (zonal means, MPAS res {a.resolution} cells)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("level", k, "saved", a.out)


if __name__ == "__main__":
    main()
