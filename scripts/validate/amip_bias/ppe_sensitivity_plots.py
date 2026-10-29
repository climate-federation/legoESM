#!/usr/bin/env python3
"""Figures from the PPE sensitivity matrix (``ppe_sensitivity.py``'s CSV).

Inputs: ``sensitivity.csv`` (rows = parameters; per metric@region columns
"<key>" = hi - lo, "<key>|lo", "<key>|hi", each a member-minus-control
difference) and the CONTROL's score row from ``ppe_score.py`` (its
``bias`` per metric@region).  The control bias used is the FIRST observation
source in the row's ``bias`` dict that carries a number -- the scorer writes
the variable's default reference first (``regional_bias._SOURCE``), then the
extra datasets (``ppe_score.ALT_OBS`` / ``CKPT_OBS``).

Figures
  (a) sens_heatmap.png    (hi - lo) / |control bias|, clipped to +-CLIP,
                          parameters x metric@region
  (b) sens_bars.png       per metric@region: the TOP_N parameters by
                          |hi - lo|, the lo and hi members' member-minus-
                          control as two bars
  (c) sens_bias_removal.png  per metric@region, one dot per parameter: the
                          fraction of the control bias the parameter's best
                          end removes, 1 - min(|b + d_lo|, |b + d_hi|, |b|)/|b|
                          with b the control bias and d the member-minus-
                          control (so 0 = no end helps, 1 = bias removed;
                          member bias taken as b + d, i.e. on the control's
                          sampling, not re-scored)

Usage:
  ppe_sensitivity_plots.py SENSITIVITY_CSV CTL_SCORE_JSON OUT_DIR
                           [--regions GLOBAL ...] [--metrics rsut ...]
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

CLIP = 2.0          # |normalised sensitivity| shown up to 2x the control bias
TOP_N = 15
_FIXED = ("param_key", "scheme", "physics_version", "lo_member", "lo_value", "hi_member",
          "hi_value")


def _num(s):
    return None if s in ("", None) else float(s)


def read_csv(path):
    """(param rows as dicts, metric@region keys in file order)."""
    with open(path, newline="") as fh:
        rd = csv.DictReader(fh)
        rows = list(rd)
        head = rd.fieldnames or []
    keys = [h for h in head if h not in _FIXED and "|" not in h]
    for k in keys:
        if f"{k}|lo" not in head or f"{k}|hi" not in head:
            raise SystemExit(f"FATAL: {path}: column {k} lacks |lo / |hi")
    return rows, keys


def control_bias(ctl_row):
    """{metric@region: control bias} from the first numeric obs source."""
    out = {}
    for k, r in ctl_row["metrics"].items():
        for v in (r.get("bias") or {}).values():
            if isinstance(v, (int, float)):
                out[k] = float(v)
                break
    return out


def select_keys(keys, regions=None, metrics=None):
    sel = []
    for k in keys:
        met, _, reg = k.partition("@")
        if regions and reg not in regions:
            continue
        if metrics and met not in metrics:
            continue
        sel.append(k)
    return sel


def matrices(rows, keys, bias):
    """params, and arrays (n_param, n_key): d (hi-lo), lo, hi, normalised
    (clipped) and bias-removal fraction; NaN where undefined."""
    params = [r["param_key"] for r in rows]
    shape = (len(rows), len(keys))
    d, lo, hi = (np.full(shape, np.nan) for _ in range(3))
    for i, r in enumerate(rows):
        for j, k in enumerate(keys):
            for arr, col in ((d, k), (lo, f"{k}|lo"), (hi, f"{k}|hi")):
                v = _num(r[col])
                if v is not None:
                    arr[i, j] = v
    b = np.array([bias.get(k, np.nan) for k in keys])
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = np.clip(d / np.abs(b)[None, :], -CLIP, CLIP)
        best = np.fmin(np.fmin(np.abs(b + lo), np.abs(b + hi)), np.abs(b))
        removal = 1.0 - best / np.abs(b)[None, :]
    norm[:, ~(np.abs(b) > 0)] = np.nan
    removal[:, ~(np.abs(b) > 0)] = np.nan
    removal[np.isnan(lo) & np.isnan(hi)] = np.nan
    return params, d, lo, hi, norm, removal


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def heatmap(params, keys, norm, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(1.0 + 0.35 * len(keys),
                                    1.5 + 0.28 * len(params)),
                           constrained_layout=True)
    m = ax.imshow(np.ma.masked_invalid(norm), cmap="RdBu_r", vmin=-CLIP,
                  vmax=CLIP, aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(keys)), keys, rotation=90, fontsize=7)
    ax.set_yticks(range(len(params)), params, fontsize=7)
    fig.colorbar(m, ax=ax, label=f"(hi - lo) / |control bias|, clipped +-{CLIP:g}")
    ax.set_title("PPE sensitivity normalised by the control bias "
                 "(blank = undefined)", fontsize=9)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def bars(params, keys, d, lo, hi, out):
    plt = _plt()
    n = len(keys)
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.5 * ncol, 4.0 * nrow),
                             constrained_layout=True, squeeze=False)
    for j, k in enumerate(keys):
        ax = axes[j // ncol, j % ncol]
        mag = np.where(np.isfinite(d[:, j]), np.abs(d[:, j]), -1.0)
        top = [i for i in np.argsort(-mag, kind="stable")[:TOP_N] if mag[i] >= 0]
        y = np.arange(len(top))
        ax.barh(y - 0.2, np.nan_to_num(lo[top, j]), 0.4, label="lo member")
        ax.barh(y + 0.2, np.nan_to_num(hi[top, j]), 0.4, label="hi member")
        ax.set_yticks(y, [params[i] for i in top], fontsize=7)
        ax.invert_yaxis()
        ax.axvline(0.0, color="0.3", lw=0.6)
        ax.set_title(f"{k}: member - control", fontsize=8)
        ax.legend(fontsize=7)
    for j in range(n, nrow * ncol):
        axes[j // ncol, j % ncol].set_visible(False)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def removal_scatter(params, keys, removal, out):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(1.5 + 0.45 * len(keys), 4.5),
                           constrained_layout=True)
    for j in range(len(keys)):
        y = removal[:, j]
        ok = np.isfinite(y)
        ax.scatter(np.full(ok.sum(), j), y[ok], s=14, alpha=0.7)
        if ok.any():
            i = int(np.nanargmax(y))
            ax.annotate(params[i], (j, y[i]), fontsize=6, rotation=45,
                        xytext=(3, 3), textcoords="offset points")
    ax.set_xticks(range(len(keys)), keys, rotation=90, fontsize=7)
    ax.set_ylim(-0.05, 1.05)
    ax.set_ylabel("fraction of control bias removed by best end")
    ax.set_title("single-parameter bias removal (one dot per parameter)",
                 fontsize=9)
    fig.savefig(out, dpi=110)
    plt.close(fig)
    return out


def make_plots(csv_path, ctl_row, out_dir, regions=None, metrics=None):
    rows, keys = read_csv(csv_path)
    keys = select_keys(keys, regions, metrics)
    if not rows or not keys:
        raise SystemExit("FATAL: no parameter rows or no selected metric")
    bias = control_bias(ctl_row)
    params, d, lo, hi, norm, removal = matrices(rows, keys, bias)
    out = pathlib.Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return {"heatmap": heatmap(params, keys, norm, out / "sens_heatmap.png"),
            "bars": bars(params, keys, d, lo, hi, out / "sens_bars.png"),
            "removal": removal_scatter(params, keys, removal,
                                       out / "sens_bias_removal.png")}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("csv")
    ap.add_argument("ctl_score")
    ap.add_argument("out_dir")
    ap.add_argument("--regions", nargs="+", default=["GLOBAL"])
    ap.add_argument("--metrics", nargs="+", default=None)
    a = ap.parse_args(argv)
    ctl = json.loads(pathlib.Path(a.ctl_score).read_text())
    for name, p in make_plots(a.csv, ctl, a.out_dir, a.regions,
                              a.metrics).items():
        print(f"  {name}: {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
