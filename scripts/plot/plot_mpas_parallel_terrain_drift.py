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

OKABE = {"before": "#E69F00", "after": "#0072B2"}
ARMS = [("sharded_default", "sharded (default halo)"),
        ("sharded_wide", "sharded (wide halo)"), ("mpi_r0", "MPI rank 0")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fig, axes = plt.subplots(3, len(ARMS), figsize=(15, 11), squeeze=False)
    for j, (arm, label) in enumerate(ARMS):
        data = {}
        for tag, d in (("before", a.before), ("after", a.after)):
            with open(os.path.join(d, f"{arm}.json")) as f:
                data[tag] = json.load(f)
        for i, prec in enumerate(("fp64", "fp32")):
            ax = axes[i, j]
            rows = {t: [r for r in data[t]["rows"] if r["prec"] == prec]
                    for t in data}
            integs = [r["integ"] for r in rows["before"]]
            x = np.arange(len(integs))
            for k, tag in enumerate(("before", "after")):
                byi = {r["integ"]: r for r in rows[tag]}
                vals = [byi[n].get("max_ulp", np.nan) for n in integs]
                stage = [byi[n].get("stage_variants", -1) for n in integs]
                bars = ax.bar(x + (k - 0.5) * 0.4, vals, 0.4,
                              color=OKABE[tag],
                              label=f"{'main' if tag == 'before' else 'fix'} "
                                    f"({data[tag]['sha'][:8]}"
                                    f"{'+diff' if data[tag]['packages_dirty'] else ''})")
                for b, v, sv in zip(bars, vals, stage):
                    txt = "err" if np.isnan(v) else f"s{sv}"
                    ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 0.1,
                            txt, ha="center", fontsize=7)
            ax.set_xticks(x, integs, rotation=30, fontsize=8)
            ax.set_ylabel("max |terrain change| after 1 step [ULP]")
            ax.set_title(f"{label}, {prec}")
            ax.legend(fontsize=7)
        ax = axes[2, j]
        nb = np.load(os.path.join(a.before, f"{arm}.npz"))
        na = np.load(os.path.join(a.after, f"{arm}.npz"))
        integs = [r["integ"] for r in data["before"]["rows"]
                  if r["prec"] == "fp64" and f"{r['integ']}_u" in nb.files]
        x = np.arange(len(integs))
        for k, (var, col) in enumerate((("u", "#009E73"), ("T", "#CC79A7"),
                                         ("p_s", "#56B4E9"))):
            rel = [float(np.max(np.abs(na[f"{n}_{var}"] - nb[f"{n}_{var}"]))
                         / np.max(np.abs(nb[f"{n}_{var}"]))) for n in integs]
            ax.bar(x + (k - 1) * 0.27, np.maximum(rel, 1e-18), 0.27, color=col,
                   label=var)
        ax.set_yscale("log")
        ax.set_ylim(1e-18, 1e-8)
        ax.set_xticks(x, integs, rotation=30, fontsize=8)
        ax.set_ylabel("max |fix - main| / max |main| after 5 steps (fp64)")
        ax.set_title(f"{label}: prognostic feedback (floor 1e-18 = identical)")
        ax.legend(fontsize=7)
    fig.suptitle("MPAS PE static terrain (phis) drift over a 2 km mountain, one "
                 "step dt=120 s, CPU (4 devices / 2 ranks); label sN = extra "
                 "terrain variants seen by stage tendencies (0 = all stages "
                 "saw the input)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=110)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
