"""Two figures from the simulations of the simulation-based inference (any number of finished batches).

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/fig_sbi.py --name sbi1

Writes, in /work/bb1596/b384036/b384036/jax_marbl/jax_offline/output/figures/ :
    fig_sbi_<name>_sensitivity.png   which parameter moves which observed quantity (rank correlation)
    fig_sbi_<name>_tradeoff.png      interior oxygen against surface chlorophyll for every simulation
(and the same figures as .pdf). Needs only numpy and matplotlib; no model is built.
"""
import argparse
import glob
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("JAX_OFFLINE_OUT", os.path.join(HERE, "output"))
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]      # one hue, light to dark
DIV = ["#b3261e", "#d9685f", "#ecaaa4", "#f0efec", "#a9c9f2", "#5e9be6", "#1c5cab"]      # red, neutral grey, blue
NAMES = {
    "PCref_per_day:sp": "Maximum growth, small phytoplankton", "PCref_per_day:diat": "Maximum growth, diatoms",
    "z_umax_0_per_day:sp": "Maximum grazing, small phytoplankton", "z_umax_0_per_day:diat": "Maximum grazing, diatoms",
    "kFe:sp": "Iron half-saturation, small phytoplankton", "kFe:diat": "Iron half-saturation, diatoms",
    "agg_rate_min:sp": "Minimum aggregation, small phytoplankton", "parm_POC_diss": "Remineralisation length of POC",
    "z_mort2_0_per_day": "Zooplankton mortality", "Q_10": "Temperature sensitivity (Q10)",
}
GROUPS = [("chl", "Chl"), ("NO3", "NO$_3$"), ("PO4", "PO$_4$"), ("SiO3", "SiO$_3$"), ("O2", "O$_2$"),
          ("O2 100-200 m", "100–\n200"), ("O2 200-500 m", "200–\n500"), ("O2 500-1000 m", "500–\n1000"), ("O2 1000-2000 m", "1000–\n2000"),
          ("NO3 100-200 m", "100–\n200"), ("NO3 200-500 m", "200–\n500"), ("NO3 500-1000 m", "500–\n1000"), ("NO3 1000-2000 m", "1000–\n2000")]
BLOCKS = [("Surface", ["chl", "NO3", "PO4", "SiO3", "O2"]), ("Oxygen by depth (m)", [g for g, _ in GROUPS if g.startswith("O2 ")]),
          ("Nitrate by depth (m)", [g for g, _ in GROUPS if g.startswith("NO3 ")])]


def load(name):
    d = os.path.join(OUT, "sbi", name)
    files = sorted(glob.glob(os.path.join(d, "block_[0-9][0-9][0-9][0-9].npz")))
    if not files:
        raise SystemExit(f"no finished blocks in {d}")
    Z = [np.load(f) for f in files]
    cat = lambda k: np.concatenate([z[k] for z in Z])                        # noqa: E731
    ok = cat("ok").astype(bool)
    keys = [str(k) for k in Z[0]["keys"]]
    return dict(X=cat("X")[ok], S=cat("S")[ok], mem=cat("member")[ok], keys=keys, obs=np.asarray(Z[0]["obs"], float),
                par=[str(k) for k in Z[0]["par"]] if np.ndim(Z[0]["par"]) else list(NAMES), nblock=len(files),
                grp=[k.split("::")[0].strip() for k in keys])


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = next((f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in have), "DejaVu Sans")
    font = os.environ.get("FIG_FONT", font)
    plt.rcParams.update({"font.family": font, "font.size": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42, "mathtext.default": "regular"})
    return plt


def rank(v):
    r = np.empty(len(v)); r[np.argsort(v)] = np.arange(len(v)); return r


def correlations(D):
    X, S = D["X"], D["S"]
    RX = np.stack([rank(X[:, i]) for i in range(X.shape[1])], 1)
    RX = (RX - RX.mean(0)) / RX.std(0)
    rho = np.zeros((X.shape[1], S.shape[1]))
    for j in range(S.shape[1]):
        r = rank(S[:, j]); r = (r - r.mean()) / max(r.std(), 1e-30)
        rho[:, j] = RX.T @ r / len(r)
    return rho


def fig_sensitivity(D, out, name):
    from matplotlib.colors import LinearSegmentedColormap
    plt = style()
    rho = correlations(D)
    present = [(g, lab) for g, lab in GROUPS if g in D["grp"]]
    R = np.array([[np.mean([rho[i, j] for j in range(len(D["keys"])) if D["grp"][j] == g]) for g, _ in present] for i in range(rho.shape[0])])
    order = np.argsort(-np.abs(R).max(1))                                   # most influential parameter first
    R = R[order]
    par = [NAMES.get(D["par"][i], D["par"][i]) for i in order]
    cmap = LinearSegmentedColormap.from_list("div", DIV)
    vmax = 0.6
    fig = plt.figure(figsize=(180 / 25.4, 78 / 25.4))
    ax = fig.add_axes([0.275, 0.10, 0.655, 0.63])
    im = ax.imshow(R, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(present))); ax.set_xticklabels([lab for _, lab in present], fontsize=6.6)
    ax.set_yticks(range(len(par))); ax.set_yticklabels(par, fontsize=6.8, color=INK)
    ax.xaxis.tick_top(); ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(0.5, len(present) - 1), minor=True); ax.set_yticks(np.arange(0.5, len(par) - 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.4); ax.tick_params(which="minor", length=0)
    for i in range(R.shape[0]):
        for j in range(R.shape[1]):
            if abs(R[i, j]) >= 0.10:
                ax.text(j, i, f"{R[i, j]:+.2f}".replace("-", "−"), ha="center", va="center", fontsize=6.2,
                        color="white" if abs(R[i, j]) > 0.42 else INK)
    x0 = 0
    for title, members in BLOCKS:                                           # headings over the three blocks of columns
        n = sum(1 for g, _ in present if g in members)
        if n:
            ax.text(x0 + (n - 1) / 2.0, -1.75, title, ha="center", va="bottom", fontsize=7, fontweight="bold")
            if x0 > 0:
                ax.plot([x0 - 0.5, x0 - 0.5], [-0.5, len(par) - 0.5], color=MUTED, lw=0.7, clip_on=False)
            x0 += n
    fig.canvas.draw()                                                       # widen the left margin to the longest row label
    r = fig.canvas.get_renderer()
    wlab = max(t.get_window_extent(r).width for t in ax.get_yticklabels()) / fig.bbox.width
    left = wlab + 0.022
    ax.set_position([left, 0.10, 0.93 - left, 0.63])
    cax = fig.add_axes([0.945, 0.10, 0.012, 0.63])
    cb = fig.colorbar(im, cax=cax, ticks=[-0.6, -0.3, 0, 0.3, 0.6]); cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=6.2, length=2); cb.ax.set_yticklabels(["−0.6", "−0.3", "0", "0.3", "0.6"])
    fig.text(0.012, 0.955, "Which parameter moves which observed quantity", fontsize=8.4, fontweight="bold", va="center")
    fig.text(0.012, 0.035, f"Rank correlation across {len(D['X'])} simulations, mean of the five latitude bands. Blue: the quantity rises with the "
             "parameter. Values below 0.10 are not printed.", fontsize=6.4, color=MUTED, va="center")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_sbi_{name}_sensitivity.{ext}"), dpi=400)
    plt.close(fig)


def fig_tradeoff(D, out, name):
    from matplotlib.colors import LinearSegmentedColormap
    plt = style()
    S, obs, grp, X = D["S"], D["obs"], D["grp"], D["X"]
    jc = [j for j, g in enumerate(grp) if g == "chl"]
    layers = [(g, lab) for g, lab in [("O2 200-500 m", "200–500 m"), ("O2 500-1000 m", "500–1000 m")] if g in grp]
    if not jc or not layers:
        print("chlorophyll or interior oxygen missing: trade-off figure not drawn"); return
    chl, chl_o = S[:, jc].mean(1), obs[jc].mean()
    ctl = D["mem"] == 0
    rho = correlations(D)
    jo = [j for j, g in enumerate(grp) if g in [g for g, _ in layers]]
    ip = int(np.argmax(np.abs(rho[:, jo].mean(1))))                          # the parameter that moves interior oxygen most
    pname = NAMES.get(D["par"][ip], D["par"][ip])
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig = plt.figure(figsize=(180 / 25.4, 82 / 25.4))
    w, reached = 0.365, []
    for n, (g, lab) in enumerate(layers):
        ax = fig.add_axes([0.075 + n * (w + 0.075), 0.19, w, 0.61])
        jj = [j for j, gg in enumerate(grp) if gg == g]
        o2, o2_o = S[:, jj].mean(1), obs[jj].mean()
        sc = ax.scatter(chl, o2, c=X[:, ip], cmap=cmap, vmin=-1, vmax=1, s=7, lw=0.25, edgecolors="white", zorder=3)
        ax.axvline(chl_o, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=2); ax.axhline(o2_o, color=INK, lw=0.7, ls=(0, (4, 3)), zorder=2)
        ax.plot([chl_o], [o2_o], marker="o", ms=6.5, mfc="white", mec=INK, mew=1.3, zorder=5)
        ax.set_xscale("log")
        lo, hi = min(np.percentile(o2, 0.5), o2_o), max(np.percentile(o2, 99.5), o2_o)
        ax.set_ylim(lo - 0.08 * (hi - lo), hi + 0.14 * (hi - lo))
        ax.annotate("Observed", (chl_o, o2_o), xytext=(7, 6), textcoords="offset points", fontsize=7, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        if ctl.any():
            ax.plot(chl[ctl], o2[ctl], marker="D", ms=5.2, mfc="#eb6834", mec="white", mew=0.8, zorder=5, ls="none")
            ax.annotate("CESM2 values", (chl[ctl][0], o2[ctl][0]), xytext=(34, 30), textcoords="offset points", fontsize=7, zorder=6,
                        ha="left", va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.7, shrinkA=1, shrinkB=4),
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))
        near = np.abs(np.log(chl / chl_o)) < np.log(1.15)                    # simulations with about the observed chlorophyll
        if near.sum() >= 5:
            best = np.percentile(o2[near], 95)
            reached.append(best >= o2_o)
            ax.annotate(f"With observed chlorophyll (±15%), oxygen reaches\nat most {best:.0f} of {o2_o:.0f} mmol m$^{{-3}}$",
                        xy=(0.03, 0.035), xycoords="axes fraction", fontsize=6.6, color=MUTED, va="bottom", zorder=7,
                        bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.92))
        ax.set_title(f"Oxygen at {lab}", fontsize=7.6, fontweight="bold", loc="left", pad=4)
        ax.set_xlabel("Surface chlorophyll, mean of five bands (mg m$^{-3}$)", fontsize=6.8)
        ax.set_ylabel("Oxygen, mean of five bands (mmol m$^{-3}$)", fontsize=6.8)
        ax.grid(color=GRID, lw=0.4, zorder=0); ax.tick_params(labelsize=6.4, length=2)
        from matplotlib.ticker import FixedLocator, NullLocator
        ticks = [t for t in (0.05, 0.1, 0.2, 0.5, 1.0, 2.0) if chl.min() * 0.8 <= t <= chl.max() * 1.2]
        ax.xaxis.set_major_locator(FixedLocator(ticks)); ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:g}" for t in ticks])
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    cax = fig.add_axes([0.925, 0.19, 0.012, 0.61])
    cb = fig.colorbar(sc, cax=cax, ticks=[-1, 0, 1]); cb.outline.set_visible(False)
    cb.ax.set_yticklabels(["lowest", "CESM2", "highest"], fontsize=6.2); cb.ax.tick_params(length=2)
    cb.ax.set_title(pname.replace(", ", ",\n"), fontsize=6.2, loc="right", pad=5, color=INK)
    title = ("No parameter set gives both the observed chlorophyll and the observed interior oxygen" if reached and not any(reached)
             else "Interior oxygen against surface chlorophyll across the simulations")
    fig.text(0.012, 0.955, title, fontsize=8.4, fontweight="bold", va="center")
    fig.text(0.012, 0.03, f"Each point is one of {len(chl)} twenty-year simulations at 4° with its own ten ecosystem parameters. "
             "Dashed lines: observations.", fontsize=6.4, color=MUTED, va="center")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"fig_sbi_{name}_tradeoff.{ext}"), dpi=400)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="sbi1")
    a = ap.parse_args()
    D = load(a.name)
    des = os.path.join(OUT, "sbi", a.name, "design.npz")
    if os.path.exists(des):
        D["par"] = [str(k) for k in np.load(des)["keys"]]
    out = os.path.join(OUT, "figures")
    os.makedirs(out, exist_ok=True)
    print(f"{D['nblock']} batches, {len(D['X'])} usable simulations")
    fig_sensitivity(D, out, a.name)
    fig_tradeoff(D, out, a.name)
    for f in ("sensitivity", "tradeoff"):
        print("wrote", os.path.join(out, f"fig_sbi_{a.name}_{f}.png"))


if __name__ == "__main__":
    main()
