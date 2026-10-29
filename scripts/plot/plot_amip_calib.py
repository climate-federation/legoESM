#!/usr/bin/env python
"""Plots of an AMIP parameter calibration run (train_amip_params_era5.py
--mode train): total loss, per-variable loss and parameter trajectories in
normalised [0, 1] box coordinates, vs iteration, stages marked.

Reads ``<run>/trajectory.csv``; writes ``<run>/calib_curves.png``.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def read_trajectory(path: Path) -> dict:
    """Columns of trajectory.csv as float lists (``stage``/``iter`` int)."""
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: no iterations logged")
    out = {k: [float(r[k]) for r in rows] for k in rows[0]}
    out["stage"] = [int(s) for s in out["stage"]]
    return out


def plot(run: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = read_trajectory(run / "trajectory.csv")
    x = list(range(len(t["loss"])))
    edges = [i for i in range(1, len(x)) if t["stage"][i] != t["stage"][i - 1]]
    fig, ax = plt.subplots(3, 1, figsize=(9, 11), sharex=True)
    ax[0].semilogy(x, t["loss"], "k.-")
    ax[0].set_ylabel("loss (normalised MSE)")
    for v in ("T", "q_v", "u", "v"):
        ax[1].semilogy(x, t[f"L_{v}"], ".-", label=v)
    ax[1].set_ylabel("per-variable loss")
    ax[1].legend()
    for k in sorted(c for c in t if c.startswith("box_")):
        ax[2].plot(x, t[k], lw=0.8)
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("parameter (box coordinate)")
    ax[2].set_xlabel("iteration")
    for a in ax:
        for e in edges:
            a.axvline(e - 0.5, color="0.6", ls="--", lw=0.8)
    hours = {t["stage"][i]: t["hours"][i] for i in x}
    ax[0].set_title("stages: " + ", ".join(f"{s}: {h:g} h" for s, h in sorted(hours.items())))
    out = run / "calib_curves.png"
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    print(plot(ap.parse_args(argv).run))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
