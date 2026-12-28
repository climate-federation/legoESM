"""Winds in the waves the polar filter removes: what feeds them, and what they do.

  python scripts/plot/plot_coupled_polar_wave_growth.py OUT.png "TITLE" \
      LABEL=run.npz [LABEL=run.npz ...]

Reads the files of ``scripts/validate/coupled_polar_wave_growth.py``.  The first
run also shows its budget (energy fed by the dynamics and by the physics).
"""
from __future__ import annotations

import sys

import numpy as np

COLORS = ("#D55E00", "#0072B2", "#E69F00", "#009E73", "#CC79A7")   # Okabe-Ito


def series(path):
    """Day axis, wave energy with its two sources summed up, largest such wind and
    the lowest-level temperature minimum, up to the last finite step."""
    z = np.load(path)
    n = int(np.argmin(np.isfinite(z["energy"]))) if not np.isfinite(z["energy"]).all() else len(z["energy"])
    start = z["energy"][0] - z["from_dynamics"][0] - z["from_physics"][0]
    wind = np.maximum(z["u_row"].max(1), z["v_row"].max(1))
    return dict(day=np.arange(1, n + 1) * float(z["dt_s"]) / 86400.0, energy=z["energy"][:n], start=start,
                dynamics=np.cumsum(z["from_dynamics"][:n]), physics=np.cumsum(z["from_physics"][:n]),
                wind=wind[:n], T_low=z["T_low_min"][:n], status=str(z["status"]))


def main(argv=None) -> int:
    out, title, *specs = sys.argv[1:] if argv is None else argv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [(s.partition("=")[0], series(s.partition("=")[2])) for s in specs]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), constrained_layout=True)
    first = runs[0][1]
    ax[0].plot(first["day"], first["energy"], color=COLORS[0], lw=3, alpha=0.4, label="energy of these waves")
    ax[0].plot(first["day"], first["start"] + first["physics"], color="black", ls="--", lw=1.3, label="fed by the physics increments")
    ax[0].plot(first["day"], first["dynamics"], color=COLORS[1], ls=":", lw=2, label="fed by the dynamics")
    ax[0].set_title(f"Energy budget, {runs[0][0]}")
    ax[0].set_ylabel("kinetic energy, global mean [J m$^{-2}$]")
    ax[0].legend(fontsize=8)
    for (label, r), c in zip(runs, COLORS):
        blown = "BLOWUP" in r["status"]
        text = f"{label}: " + (f"blows up after {r['day'][-1]:.1f} days" if blown else f"runs {r['day'][-1]:.0f} days")
        ax[1].plot(r["day"], np.maximum(r["wind"], 1e-13), color=c, label=text)
        ax[2].plot(r["day"], r["T_low"], color=c, label=text)
        if blown:
            ax[1].plot(r["day"][-1], r["wind"][-1], "x", color=c, ms=9, mew=2)
            ax[2].plot(r["day"][-1], r["T_low"][-1], "x", color=c, ms=9, mew=2)
    ax[1].set_yscale("log")
    ax[1].set_title("Largest wind in the removed waves")
    ax[1].set_ylabel("wind [m s$^{-1}$]")
    ax[1].legend(fontsize=8)
    ax[2].set_title("Coldest lowest-level air")
    ax[2].set_ylabel("temperature [K]")
    for a in ax:
        a.set_xlabel("model day")
        a.grid(alpha=0.3)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
