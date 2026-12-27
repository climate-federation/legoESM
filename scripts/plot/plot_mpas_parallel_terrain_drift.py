"""Plot static-terrain drift in the MPI / sharded MPAS steps, main vs fix (#2766).

Reads the JSON written by ``scripts/validate/mpas_parallel_terrain_drift.py``
for a ``before`` and an ``after`` directory and draws, per step path, the
largest one-step terrain change [ULP] for each integrator (fp64 and fp32), and
(bottom row) how far the fp64 prognostics after 5 steps differ fix vs main.
"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {("before", "fp64"): "#E69F00", ("before", "fp32"): "#F0E442",
          ("after", "fp64"): "#0072B2", ("after", "fp32"): "#56B4E9"}
ARMS = [("sharded_default", "sharded, default halo"),
        ("sharded_wide", "sharded, wide halo"), ("mpi_r0", "MPI, rank 0")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(3, len(ARMS), figsize=(16, 11), squeeze=False)
    for j, (arm, label) in enumerate(ARMS):
        data = {}
        for tag, d in (("before", a.before), ("after", a.after)):
            with open(os.path.join(d, f"{arm}.json")) as f:
                data[tag] = json.load(f)
        integs = [r["integ"] for r in data["before"]["rows"] if r["prec"] == "fp64"]
        x = np.arange(len(integs))
        for i, (key, ylab) in enumerate((
                ("max_ulp", "max |terrain change| after 1 step [ULP]"),
                ("stage_variants", "drifted terrain arrays seen by stages"))):
            ax = axes[i, j]
            for k, (tag, prec) in enumerate(COLORS):
                byi = {r["integ"]: r for r in data[tag]["rows"] if r["prec"] == prec}
                vals = [byi[n].get(key, np.nan) for n in integs]
                name = "main" if tag == "before" else "fix"
                sha = data[tag]["sha"][:8] + ("+diff" if data[tag]["packages_dirty"] else "")
                ax.bar(x + (k - 1.5) * 0.2, vals, 0.2, color=COLORS[(tag, prec)],
                       edgecolor="k", linewidth=0.3,
                       label=f"{name} {sha}, {prec}")
            ax.set_xticks(x, integs, rotation=30, fontsize=8)
            ax.set_ylabel(ylab, fontsize=8)
            ax.set_title(label, fontsize=10)
            ax.set_ylim(bottom=0, top=max(1.0, ax.get_ylim()[1]))
            ax.legend(fontsize=6)
        ax = axes[2, j]
        nb = np.load(os.path.join(a.before, f"{arm}.npz"))
        na = np.load(os.path.join(a.after, f"{arm}.npz"))
        integs5 = [n for n in integs if f"{n}_u" in nb.files]
        x = np.arange(len(integs5))
        for k, (var, col) in enumerate((("u", "#009E73"), ("T", "#CC79A7"),
                                         ("p_s", "#D55E00"))):
            rel = [float(np.max(np.abs(na[f"{n}_{var}"] - nb[f"{n}_{var}"]))
                         / np.max(np.abs(nb[f"{n}_{var}"]))) for n in integs5]
            ax.bar(x + (k - 1) * 0.27, np.maximum(rel, 1e-18), 0.27, color=col,
                   label=var)
        ax.set_yscale("log")
        ax.set_ylim(1e-18, 1e-12)
        ax.set_xticks(x, integs5, rotation=30, fontsize=8)
        ax.set_ylabel("max|fix-main| / max|main|, 5 steps fp64\n(1e-18 = identical)",
                      fontsize=8)
        ax.set_title(f"{label}: prognostic feedback", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("#2766 MPAS PE static terrain (phis), 2 km mountain, dt=120 s, "
                 "synthetic state; sharded = 4 CPU devices (2564 cells), "
                 "MPI = 2 ranks (321 owned cells on rank 0)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
