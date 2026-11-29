"""Figure: gradients through the coupled model against finite differences.

    python experiments/bgc_marbl/fig_gradcheck.py experiments/bgc_marbl/reference/gradcheck_90x180_L30_96blocks.json

Reads the .json written by gradcheck_coupled.py and writes <name>.png and <name>.pdf next to it
(or to --out).  Left: every derivative from automatic differentiation against its finite
difference, as an elasticity (theta/J dJ/dtheta) so that objectives with different units share
one axis.  Right: the relative difference for each parameter and objective.
"""
import argparse
import json
import os

import numpy as np

INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
SERIES = [("chl", "Surface chlorophyll", "#2a78d6", "o"), ("npp", "Net primary production", "#eb6834", "s"),
          ("export", "Export at 100 m", "#1baf7a", "^"), ("o2", "Surface oxygen", "#eda100", "D"),
          ("no3", "Surface nitrate", "#7a5cc4", "v")]
PNAME = {"m_PCref": "Maximum growth", "m_alphaPI": "Initial light slope", "m_thetaN_max": "Maximum Chl:N",
         "m_kFe": "Fe half-saturation", "m_kNO3": "NO$_3$ half-saturation", "m_z_umax": "Maximum grazing",
         "m_mort": "Phyto. mortality", "m_agg_min": "Minimum aggregation", "f_qsw_par": "PAR fraction of light",
         "Q_10": "Q$_{10}$", "z_mort_0_per_day": "Zoo. mortality, linear",
         "z_mort2_0_per_day": "Zoo. mortality, quadratic"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = os.environ.get("FIG_FONT") or next((f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "mathtext.default": "regular"})
    R = json.load(open(a.json))
    meta, res = R["meta"], R["results"]
    par, th0 = meta["params"], np.asarray(meta["theta0"], float)
    series = [s for s in SERIES if s[0] in res]
    tol = float(meta.get("tol", 1e-3))

    fig = plt.figure(figsize=(180 / 25.4, 98 / 25.4))
    ax = fig.add_axes([0.075, 0.385, 0.335, 0.455])
    bx = fig.add_axes([0.515, 0.385, 0.47, 0.455])

    lim, worst, ratios, n_ok, n_all = 0.0, 0.0, [], 0, 0
    for key, label, col, mk in series:
        r = res[key]
        ad, fd, rel, zero = (np.asarray(r[k]) for k in ("ad", "fd", "rel", "zero"))
        ea, ef = th0 * ad / r["value"], th0 * fd / r["value"]
        ax.plot(ef, ea, mk, ms=4.6, mfc=col, mec="white", mew=0.5, ls="none", label=label, zorder=3)
        lim = max(lim, np.abs(ea).max(), np.abs(ef).max())
        x = np.arange(len(par)) + (series.index((key, label, col, mk)) - (len(series) - 1) / 2) * 0.17
        nz = ~zero.astype(bool)
        bx.plot(x[nz], rel[nz], mk, ms=4.2, mfc=col, mec="white", mew=0.5, ls="none", zorder=3)
        if (~nz).any():
            bx.plot(x[~nz], np.full((~nz).sum(), 2.2e-12), mk, ms=4.2, mfc="white", mec=col, mew=0.9, ls="none", zorder=3)
        worst = max(worst, rel[nz].max() if nz.any() else 0.0)
        ratios.append(r["t_grad"] / r["t_forward"])
        n_ok += int(r["agree"]); n_all += int(r["n"])
    lt = 10.0 ** np.floor(np.log10(max(lim, 1e-12)) - 2.3)
    for axis in (ax.set_xscale, ax.set_yscale):
        axis("symlog", linthresh=lt, linscale=0.6)
    lim *= 2.0
    ax.plot([-lim, lim], [-lim, lim], color=INK, lw=0.7, zorder=2)
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.axhline(0, color=GRID, lw=0.5, zorder=1); ax.axvline(0, color=GRID, lw=0.5, zorder=1)
    ax.set_xlabel("Finite difference", fontsize=7); ax.set_ylabel("Automatic differentiation", fontsize=7)
    ax.set_title("Sensitivity of each objective to each parameter", fontsize=7.6, fontweight="bold", loc="left", pad=5)
    ax.text(0.04, 0.95, r"$\theta/J \cdot \partial J/\partial\theta$", transform=ax.transAxes, fontsize=7, va="top", color=MUTED)
    ax.grid(color=GRID, lw=0.4, zorder=0); ax.tick_params(labelsize=6, length=2)
    ax.legend(loc="lower right", fontsize=6.3, frameon=False, handletextpad=0.3, borderaxespad=0.4, labelspacing=0.35)

    bx.set_yscale("log"); bx.set_ylim(1e-12, 1e-2)
    bx.axhline(tol, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=2)
    bx.text(len(par) - 0.55, tol * 1.5, f"agreement threshold {tol:g}", ha="right", va="bottom", fontsize=6.4, color=INK)
    bx.set_xticks(range(len(par))); bx.set_xticklabels([PNAME.get(p, p) for p in par], rotation=40, ha="right", fontsize=6.3, color=INK)
    bx.set_xlim(-0.6, len(par) - 0.4)
    bx.set_ylabel("Relative difference", fontsize=7)
    bx.set_title("Difference between the two, by parameter", fontsize=7.6, fontweight="bold", loc="left", pad=5)
    bx.grid(axis="y", color=GRID, lw=0.4, zorder=0); bx.tick_params(labelsize=6, length=2)
    if any(np.asarray(res[s[0]]["zero"]).any() for s in series):
        bx.text(len(par) - 0.55, 2.2e-12, "open symbols: derivative is zero in both", fontsize=6.0, color=MUTED,
                va="center", ha="right")
    for axx in (ax, bx):
        for sp in ("top", "right"):
            axx.spines[sp].set_visible(False)

    res_s = meta["resolution"].replace("x", " × ")
    days = meta["hours"] / 24.0
    where = "one GPU" if "cuda" in meta.get("device", "") else "CPU"
    sci = lambda v: (lambda m, e: f"{float(m):.0f} × 10$^{{{int(e)}}}$")(*f"{v:.0e}".split("e"))   # noqa: E731
    fig.text(0.012, 0.955, "Gradients through the coupled model match finite differences", fontsize=8.6, fontweight="bold", va="center")
    fig.text(0.012, 0.05,
             f"MARBL coupled to the legoESM ocean, {res_s} × {meta['nlev']} cells, {days:g}-day window, {len(par)} parameters, {where}. "
             f"{n_ok} of {n_all} derivatives agree, largest relative difference {sci(worst)}.\n"
             f"A value with its gradient costs {min(ratios):.1f} to {max(ratios):.1f} forward runs.",
             fontsize=6.4, color=MUTED, va="center", linespacing=1.5)
    # (the footer sits below the rotated parameter labels)
    out = a.out or os.path.splitext(a.json)[0]
    for ext in ("png", "pdf"):
        fig.savefig(f"{out}.{ext}", dpi=400)
    print("wrote", out + ".png and .pdf")


if __name__ == "__main__":
    main()
