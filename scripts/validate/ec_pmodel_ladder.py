"""Cross-site skill ladder for the P-model EC scoring campaign (PR#1698).

Reads ``run_ec_site.py`` outputs from one directory PER ARM (the
``diagnostics/ec_site_pmodel/<arm>/`` layout written by
``scripts/cluster/ec_site/run_pmodel_xsite*.sbatch``), scores every site with
the SAME skill code as ``plot_ec_site_xsite`` (imported, not re-derived), and
writes:

* ``ladder_skill.csv``  — per (arm, site, flux): n, r, rmse, bias
* ``ladder_summary.md`` — per (arm, flux): cross-site median r / RMSE / |bias|,
  plus the per-flux delta vs the arm's declared parent (one-variable ladder),
  and the count of sites improved/degraded in r.
* with ``--plot``: ``ladder_r_by_site.png`` (per-site Pearson r for every arm,
  one panel per flux) and ``ladder_scatter.png`` (pooled model-vs-observation
  scatter per arm and flux, with r / RMSE / bias annotated).

Only sites present in EVERY arm enter the summary (matched-site protocol —
an arm that failed on a site must not win by dropping it).

Usage::

    python scripts/validate/ec_pmodel_ladder.py \
        --base-dir diagnostics/ec_site_pmodel \
        --arms base_bb base_med cap cap_g1 \
        --parents none base_bb base_med cap
"""
from __future__ import annotations

import argparse
import glob
import os

import numpy as np
import xarray as xr

# Single home for the skill math: reuse the xsite collector's helpers.
import importlib.util as _ilu

_HERE = os.path.dirname(os.path.abspath(__file__))
_XSITE = os.path.join(_HERE, "..", "plot", "plot_ec_site_xsite.py")
_spec = _ilu.spec_from_file_location("_xsite", _XSITE)
_xsite = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(_xsite)

_FLUXES = [("gpp", "GPP"), ("le", "LE"), ("h", "H")]


def _site_of(path: str) -> str:
    """Site id parsed from an output filename (one parser for every consumer)."""
    return os.path.basename(path).split("_driver_v2")[0]


def arm_paths(arm_dir: str) -> dict[str, str]:
    """site -> output path.  Two files parsing to the SAME site (e.g. a plain
    and a ``_gapfree`` driver) are a hard error: the table would silently keep
    the lexicographically later one while a pooled statistic read both."""
    out: dict[str, str] = {}
    for path in sorted(glob.glob(os.path.join(arm_dir, "*_ec_*.nc"))):
        site = _site_of(path)
        if site in out:
            raise SystemExit(
                f"two outputs for site {site!r} in {arm_dir}: "
                f"{os.path.basename(out[site])} and {os.path.basename(path)}; "
                "keep exactly one per site")
        out[site] = path
    return out


def collect_arm(arm_dir: str) -> dict[str, dict[str, dict]]:
    """site -> flux -> skill dict, using the xsite _skill on each output."""
    out: dict[str, dict[str, dict]] = {}
    for site, path in arm_paths(arm_dir).items():
        ds = xr.open_dataset(path)
        out[site] = {label: _xsite._skill(ds, key) for key, label in _FLUXES}
        ds.close()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", default="diagnostics/ec_site_pmodel")
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--parents", nargs="+", required=True,
                    help="parent arm per arm ('none' for the anchor); same "
                         "length as --arms")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--plot", action="store_true",
                    help="also write ladder_r_by_site.png + ladder_scatter.png")
    args = ap.parse_args()
    if len(args.parents) != len(args.arms):
        raise SystemExit("--parents must match --arms one-for-one")
    out_dir = args.out_dir or args.base_dir

    arms = {a: collect_arm(os.path.join(args.base_dir, a)) for a in args.arms}
    for a, sites in arms.items():
        print(f"[{a}] {len(sites)} site outputs")
    common = sorted(set.intersection(*(set(s) for s in arms.values())))
    if not common:
        raise SystemExit("no site present in every arm - nothing comparable")
    dropped = {a: sorted(set(arms[a]) - set(common)) for a in args.arms}
    for a, d in dropped.items():
        if d:
            print(f"[{a}] dropped from matched set (missing elsewhere): {d}")
    print(f"matched sites ({len(common)}): {common}")

    rows = []
    for a in args.arms:
        for site in common:
            for _, label in _FLUXES:
                s = arms[a][site][label]
                rows.append((a, site, label, s["n"], s["r"], s["rmse"],
                             s["bias"]))
    csv = os.path.join(out_dir, "ladder_skill.csv")
    with open(csv, "w") as fh:
        fh.write("arm,site,flux,n,r,rmse,bias\n")
        for r in rows:
            fh.write(",".join(str(x) for x in r) + "\n")

    def med(a, label, key):
        vals = [arms[a][s][label][key] for s in common]
        return float(np.nanmedian(vals))

    lines = ["# P-model EC scoring ladder (matched sites: "
             f"{len(common)})", "",
             "| arm | flux | median r | median RMSE | median bias | "
             "dr vs parent | sites r up/down |",
             "|---|---|---|---|---|---|---|"]
    for a, parent in zip(args.arms, args.parents):
        for _, label in _FLUXES:
            r_m, rm_m, b_m = (med(a, label, "r"), med(a, label, "rmse"),
                              med(a, label, "bias"))
            if parent == "none":
                dr, updown = "-", "-"
            else:
                dr = f"{r_m - med(parent, label, 'r'):+.3f}"
                ups = sum(arms[a][s][label]["r"] > arms[parent][s][label]["r"]
                          for s in common)
                downs = sum(
                    arms[a][s][label]["r"] < arms[parent][s][label]["r"]
                    for s in common)
                updown = f"{ups}/{downs}"
            lines.append(f"| {a} | {label} | {r_m:.3f} | {rm_m:.2f} | "
                         f"{b_m:+.2f} | {dr} | {updown} |")
    md = os.path.join(out_dir, "ladder_summary.md")
    with open(md, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\n-> {csv}\n-> {md}")
    if args.plot:
        for path in plot_ladder(args.base_dir, args.arms, arms, common, out_dir):
            print(f"-> {path}")
    return 0


# A site enters a pooled statistic only if it also entered the TABLE: same mask,
# same degeneracy rejection (``_skill`` returns NaN below this many valid pairs
# or when either side has zero variance).  Otherwise a site the table dropped
# would still move the figure's annotated r / RMSE / bias.
_MIN_VALID = 10


def _pooled_pairs(arm_dir: str, sites, key: str):
    """Scored (model, obs) pairs of ``key`` pooled over the ELIGIBLE ``sites``.

    Returns ``(model, obs, n_sites_used, dropped_site_names)``; eligibility is
    ``_skill``'s own predicate, so the pooled sample is exactly the union of the
    per-site samples the summary table scored.
    """
    ms, os_, used, dropped = [], [], 0, []
    for site, path in arm_paths(arm_dir).items():
        if site not in sites:
            continue
        ds = xr.open_dataset(path)
        base = (ds["score_valid"].values if "score_valid" in ds
                else ds["valid"].values).astype(bool)
        m, o = _xsite._pair(ds, key)
        ds.close()
        keep = base & np.isfinite(m) & np.isfinite(o)
        mm, oo = m[keep], o[keep]
        if mm.size < _MIN_VALID or np.std(mm) == 0 or np.std(oo) == 0:
            dropped.append(site)
            continue
        ms.append(mm)
        os_.append(oo)
        used += 1
    if not ms:
        return np.array([]), np.array([]), 0, dropped
    return np.concatenate(ms), np.concatenate(os_), used, dropped


def pooled_stats(m, o) -> dict:
    """Micro-averaged skill of an already-masked pooled sample."""
    if m.size < 2 or np.std(m) == 0 or np.std(o) == 0:
        return dict(n=int(m.size), r=float("nan"), rmse=float("nan"),
                    bias=float("nan"))
    return dict(n=int(m.size), r=float(np.corrcoef(m, o)[0, 1]),
                rmse=float(np.sqrt(np.mean((m - o) ** 2))),
                bias=float(np.mean(m - o)))


def plot_ladder(base_dir: str, arm_names, arms, common, out_dir: str):
    """Per-site r bars per arm, and pooled model-vs-obs scatter per arm."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_arm = len(arm_names)
    width = 0.8 / n_arm
    x = np.arange(len(common))
    fig, axes = plt.subplots(len(_FLUXES), 1, figsize=(max(8, 0.6 * len(common) * n_arm), 3.2 * len(_FLUXES)),
                             sharex=True)
    for ax, (_, label) in zip(axes, _FLUXES):
        n_drop = 0
        for i, a in enumerate(arm_names):
            r = np.array([arms[a][s][label]["r"] for s in common], float)
            pos = x + (i - (n_arm - 1) / 2) * width
            ax.bar(pos, np.nan_to_num(r), width, label=a)
            # A site the table scored as NaN (too few valid hours, or a
            # constant series) would otherwise draw as a zero-height bar
            # indistinguishable from r = 0.  Mark it.
            miss = ~np.isfinite(r)
            n_drop += int(miss.sum())
            if miss.any():
                ax.plot(pos[miss], np.zeros(miss.sum()), "kx", ms=5, mew=1.2)
        ax.axhline(0.0, color="k", lw=0.5)
        ax.set_ylabel(f"{label}  Pearson r")
        # No fixed lower limit: a negative r is a real result, not a clip.
        ax.set_ylim(min(-0.4, ax.get_ylim()[0]), 1.0)
        ax.grid(axis="y", alpha=0.3)
        if n_drop:
            ax.text(0.995, 0.03, "x = not scored (degenerate site)",
                    transform=ax.transAxes, ha="right", fontsize=7)
    axes[0].legend(ncol=min(n_arm, 4), fontsize=8)
    axes[-1].set_xticks(x)
    axes[-1].set_xticklabels(common, rotation=60, ha="right")
    fig.suptitle(f"EC skill by site, matched sites ({len(common)})")
    fig.tight_layout()
    p_bars = os.path.join(out_dir, "ladder_r_by_site.png")
    fig.savefig(p_bars, dpi=130)
    plt.close(fig)

    fig, axes = plt.subplots(len(_FLUXES), n_arm, figsize=(3.5 * n_arm, 3.5 * len(_FLUXES)),
                             squeeze=False)
    pooled = {(a, label): _pooled_pairs(os.path.join(base_dir, a), set(common), key)
              for a in arm_names for key, label in _FLUXES}
    for i, (key, label) in enumerate(_FLUXES):
        # ONE pair of limits per flux row, so the arms are visually comparable.
        allv = np.concatenate([np.concatenate([pooled[(a, label)][0],
                                               pooled[(a, label)][1]])
                               for a in arm_names if pooled[(a, label)][0].size])
        lo, hi = (np.nanpercentile(allv, [0.5, 99.5]) if allv.size
                  else (0.0, 1.0))
        for j, a in enumerate(arm_names):
            m, o, n_sites, dropped = pooled[(a, label)]
            ax = axes[i, j]
            if m.size:
                ax.hexbin(o, m, gridsize=45, bins="log", mincnt=1,
                          cmap="viridis", extent=(lo, hi, lo, hi))
            ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            st = pooled_stats(m, o)
            # r / RMSE / bias here are MICRO-AVERAGED over every scored hour of
            # every site; the summary table reports the MEDIAN over per-site
            # values.  The two answer different questions and rarely agree, so
            # the statistic is named in the annotation, not just the title.
            clipped = float(np.mean((m < lo) | (m > hi) | (o < lo) | (o > hi))) if m.size else 0.0
            med = np.nanmedian([arms[a][s][label]["r"] for s in common])
            ax.text(0.03, 0.97,
                    f"pooled-hour r={st['r']:.3f}\nRMSE={st['rmse']:.2f}\n"
                    f"bias={st['bias']:+.2f}\nn={st['n']} ({n_sites} sites)\n"
                    f"median per-site r={med:.3f}\noff-axis {100 * clipped:.1f}%",
                    transform=ax.transAxes, va="top", fontsize=7,
                    bbox=dict(fc="white", alpha=0.85, lw=0))
            if dropped:
                ax.text(0.97, 0.03, "dropped: " + ",".join(dropped),
                        transform=ax.transAxes, ha="right", fontsize=6)
            if i == 0:
                ax.set_title(a)
            if j == 0:
                ax.set_ylabel(f"model {label}")
            if i == len(_FLUXES) - 1:
                ax.set_xlabel(f"observed {label}")
    fig.suptitle("Model vs observation, every scored hour pooled over the matched sites "
                 f"({len(common)} matched; axis range = 0.5-99.5 percentile, "
                 "statistics computed unclipped)")
    fig.tight_layout()
    p_sc = os.path.join(out_dir, "ladder_scatter.png")
    fig.savefig(p_sc, dpi=130)
    plt.close(fig)
    return [p_bars, p_sc]


if __name__ == "__main__":
    raise SystemExit(main())
