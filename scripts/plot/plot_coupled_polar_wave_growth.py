"""Winds in the waves the polar filter removes: what feeds them, and what they do.

  python scripts/plot/plot_coupled_polar_wave_growth.py OUT.png "TITLE" \
      LABEL=run.npz [LABEL=run.npz ...]

Reads the files of ``scripts/validate/coupled_polar_wave_growth.py``.  The first
run also shows its budget (energy fed by the dynamics and by the physics).
"""
from __future__ import annotations

import sys

import numpy as np

STYLES = (("black", "-"), ("#0072B2", "-"), ("#D55E00", "--"), ("#E69F00", "-."), ("#CC79A7", ":"))   # Okabe-Ito


def series(path):
    """Day axis, wave energy with its two sources summed up, largest wind in these
    waves and in the whole model, up to the last finite step."""
    z = np.load(path)
    n = int(np.argmin(np.isfinite(z["energy"]))) if not np.isfinite(z["energy"]).all() else len(z["energy"])
    start = z["energy"][0] - z["from_dynamics"][0] - z["from_physics"][0]
    return dict(day=np.arange(1, n + 1) * float(z["dt_s"]) / 86400.0, energy=z["energy"][:n], start=start,
                dynamics=np.cumsum(z["from_dynamics"][:n]), physics=np.cumsum(z["from_physics"][:n]),
                wind=np.maximum(z["u_row"].max(1), z["v_row"].max(1))[:n],
                any_wind=np.maximum(z["u_max"], z["v_max"])[:n], status=str(z["status"]))


def main(argv=None) -> int:
    out, title, *specs = sys.argv[1:] if argv is None else argv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = [(s.partition("=")[0], series(s.partition("=")[2])) for s in specs]
    fig, ax = plt.subplots(1, 3, figsize=(15.5, 5), constrained_layout=True)
    first = runs[0][1]
    early = first["any_wind"] < 100.0          # before the blow-up hides the rest
    ax[0].plot(first["day"][early], first["energy"][early], color="black", lw=4, alpha=0.3, label="energy of these waves")
    ax[0].plot(first["day"][early], (first["start"] + first["physics"])[early], color="#D55E00", ls="--", label="supplied by the physics increments")
    ax[0].plot(first["day"][early], first["dynamics"][early], color="#0072B2", label="supplied by the dynamics")
    ax[0].set_title(f"Energy budget: {runs[0][0]}")
    ax[0].set_ylabel("kinetic energy, global mean [J m$^{-2}$]")
    for (label, r), (c, ls) in zip(runs, STYLES):
        blown = "BLOWUP" in r["status"]
        text = f"{label}: " + (f"blows up on day {r['day'][-1]:.1f}" if blown else f"completes {r['day'][-1]:.0f} days")
        for a, key in ((ax[1], "wind"), (ax[2], "any_wind")):
            a.plot(r["day"], np.maximum(r[key], 1e-14), color=c, ls=ls, label=text)
            if blown:
                a.plot(r["day"][-1], r[key][-1], "x", color=c, ms=9, mew=2)
    ax[1].set_title("Largest wind in the removed waves")
    ax[2].set_title("Largest wind of the model")
    for a in ax[1:]:
        a.set_yscale("log")
        a.set_ylabel("wind [m s$^{-1}$]")
    for a in ax:
        a.set_xlabel("model day")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out, dpi=130)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
