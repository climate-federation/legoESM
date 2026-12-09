#!/usr/bin/env python
"""Plot the NH dycore conservation audit (scripts/validate/nh_dycore_conservation_audit.py).

One panel per conserved quantity, |relative change| on a log axis, all
cores overlaid.  Okabe-Ito colours per core; line style per arm (flat,
mountain, fixer on).  AAM change is scaled by ``Omega a^2 M`` and plane
momentum by ``M * 1 m/s`` (both start near zero).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OKABE_ITO = {"spectral": "#0072B2", "mpas": "#E69F00", "fv3": "#009E73",
             "plane": "#CC79A7"}
_TINY = 1e-18


def rel_series(d: dict) -> dict:
    """|relative change| series per quantity from one run's arrays."""
    out = {}
    M0 = d["M"][0]
    out["dry mass"] = np.abs(d["M"] / M0 - 1.0)
    if "Q" in d and d["Q"].ndim == 2 and d["Q"].shape[1]:
        for i in range(d["Q"].shape[1]):
            out[f"tracer {i + 1} mass"] = np.abs(d["Q"][:, i] / d["Q"][0, i] - 1.0)
    out["total energy"] = np.abs(d["E"] / d["E"][0] - 1.0)
    if "AAM" in d and "aam_scale" in d:
        out["AAM / (Omega a^2 M)"] = np.abs((d["AAM"] - d["AAM"][0])
                                            / d["aam_scale"])
    if "MOMX" in d:
        out["x-momentum / (M * 1 m/s)"] = np.abs((d["MOMX"] - d["MOMX"][0]) / M0)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    runs = {}
    for f in sorted(Path(a.run_dir).glob("*.npz")):
        d = dict(np.load(f))
        meta = json.loads(f.with_suffix(".json").read_text())
        d["aam_scale"] = meta.get("aam_scale")
        if d["aam_scale"] is None:
            d.pop("aam_scale")
        runs[f.stem] = (meta, d)
    qty = []
    for _, d in runs.values():
        for k in rel_series(d):
            if k not in qty:
                qty.append(k)
    fig, axes = plt.subplots(len(qty), 1, figsize=(8, 2.4 * len(qty)),
                             sharex=False, squeeze=False)
    for tag, (meta, d) in runs.items():
        core = meta["core"]
        ls = "-." if "halfdt" in tag else (
            ":" if tag.endswith("_fix") else ("--" if "_h0" not in tag else "-"))
        t_h = d["t"] / 3600.0
        for k, y in rel_series(d).items():
            ax = axes[qty.index(k), 0]
            ax.semilogy(t_h, np.maximum(y, _TINY), ls=ls,
                        lw=2.4 if ("x2res" in tag or "defdamp" in tag) else 1.0,
                        color=OKABE_ITO[core], label=f"{tag} [{meta['status']}]")
    for ax, k in zip(axes[:, 0], qty):
        ax.set_ylabel(f"|rel. change|\n{k}")
        ax.grid(True, which="both", alpha=0.3)
    axes[-1, 0].set_xlabel("simulated time [h]")
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("NH dycores, fp64, fixers and sponge off (dotted: fixer on; dash-dot: dt/2; thick: 2x resolution or default damping)")
    fig.tight_layout()
    fig.savefig(a.out, dpi=130)
    print(f"[PLOT] {a.out}")


if __name__ == "__main__":
    main()
