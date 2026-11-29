"""Paper figure 1: the differentiable coupled system.

One step of the coupled model, in the operator order the production run
actually uses, with the reverse-mode path marked.  The physics carries no
dependence on the biogeochemical parameters -- shortwave penetration is a
prescribed Jerlov water type, not modelled chlorophyll -- so the adjoint
traverses the tracer path alone and stop_gradient on the dynamics is exact.
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = "/work/bb1596/b384036/b384036/bgc_grad/figs"
os.makedirs(OUT, exist_ok=True)

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, INK2, MUTED, SURF = "#1c1c1a", "#4a4a46", "#8a8a84", "#fcfcfb"
BLUE_F, GREEN_F, GREY_F = "#e9f1f7", "#e7f4ef", "#f1f0ed"

plt.rcParams.update({"font.size": 8, "figure.facecolor": SURF,
                     "savefig.facecolor": SURF})

fig, ax = plt.subplots(figsize=(7.3, 4.5))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis("off")
fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)


def box(x0, y0, x1, y1, title, sub=None, fc=BLUE_F, ec=BLUE, tc=INK,
        ts=7.4, ss=6.2):
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0,rounding_size=1.4",
        facecolor=fc, edgecolor=ec, linewidth=0.9, zorder=3))
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    if sub:
        ax.text(cx, cy + (y1 - y0) * 0.21, title, ha="center", va="center",
                fontsize=ts, color=tc, zorder=4)
        ax.text(cx, cy - (y1 - y0) * 0.17, sub, ha="center", va="center",
                fontsize=ss, color=INK2, linespacing=1.45, zorder=4)
    else:
        ax.text(cx, cy, title, ha="center", va="center", fontsize=ts,
                color=tc, linespacing=1.45, zorder=4)


def arrow(x0, y0, x1, y1, color=BLUE, lw=1.3, ls="-", z=5, rad=0.0):
    ax.add_patch(FancyArrowPatch(
        (x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9,
        linewidth=lw, color=color, linestyle=ls, zorder=z,
        connectionstyle=f"arc3,rad={rad}",
        shrinkA=0, shrinkB=0))


# ---- scan boundary -------------------------------------------------------
ax.add_patch(FancyBboxPatch(
    (1.5, 44), 97, 53, boxstyle="round,pad=0,rounding_size=1.6",
    facecolor="none", edgecolor=MUTED, linewidth=0.8, linestyle=(0, (4, 3)),
    zorder=1))
ax.text(3.5, 94.4, "jax.lax.scan  \u2014  N steps, jax.checkpoint(body)",
        fontsize=6.6, color=MUTED, ha="left", va="center", zorder=2)

# ---- physics -------------------------------------------------------------
box(5, 74, 95, 90,
    "legoESM ocean core  \u2014  C-grid lat\u2013lon, 60 levels",
    "momentum, T, S, KPP vertical mixing, barotropic solve\n"
    "shortwave penetration: prescribed Jerlov water type, no modelled "
    "chlorophyll",
    fc=GREY_F, ec=MUTED, tc=INK2, ts=7.6)
ax.text(95, 71.6, "independent of $\\theta$  \u2192  stop_gradient, exact",
        fontsize=6.4, color=MUTED, ha="right", va="center")

# ---- tracer chain --------------------------------------------------------
box(2, 52, 10.5, 68, "$C^{\\,n}$\n32 tracers", ts=7.0)
box(12.5, 52, 35, 68, "horizontal transport",
    "$K_h\\nabla^2$ diffusion, then\nflux-form advection on the\n"
    "physics step's own mass fluxes")
box(37, 52, 56, 68, "vertical mixing",
    "implicit,\ntridiagonal solve")
box(58, 52, 80, 68, "MARBL sources & sinks",
    "marbl_step_3d \u2014 autotrophs,\nzooplankton, DOM, particles,\n"
    "N, Fe, carbonate (custom_root)")
box(82, 52, 98, 68, "$J(C)$\n$\\sum$ surface\nchlorophyll",
    fc=SURF, ec=INK2, ts=7.0)

for x0, x1 in ((10.5, 12.5), (35, 37), (56, 58), (80, 82)):
    arrow(x0, 60, x1, 60)

# physics -> tracer operators
for x, lab in ((23.7, "$U,\\,V,\\,w,\\,h_k$"), (46.5, "$\\kappa_v$ (KPP)"),
               (69, "$T,\\,S$")):
    arrow(x, 74, x, 68.4, color=MUTED, lw=1.0)
    ax.text(x + 1.2, 71.2, lab, fontsize=6.2, color=MUTED, ha="left",
            va="center")

# ---- parameters ----------------------------------------------------------
box(44, 6, 80, 20, "$\\theta \\subseteq$  MarblConfig",
    "104 scalar parameters\n($Q_{10}$, f_qsw_par, z_mort$_0$, "
    "parm_labile_ratio, \u2026)",
    fc=GREEN_F, ec=GREEN)
arrow(63, 20, 63, 51.6, color=GREEN, lw=1.3)
ax.text(62, 36, "$\\theta$", fontsize=7.6, color=GREEN, ha="right",
        va="center")

# ---- reverse-mode path ---------------------------------------------------
ax.add_patch(FancyArrowPatch(
    (90, 51.6), (74, 20.4), arrowstyle="-|>", mutation_scale=10,
    linewidth=1.5, color=VERM, zorder=5,
    connectionstyle="angle,angleA=-90,angleB=0,rad=3",
    shrinkA=0, shrinkB=0))
ax.text(91.5, 31, "$\\partial J/\\partial\\theta$",
        fontsize=7.8, color=VERM, ha="left", va="center")
ax.text(91.5, 26.6, "reverse-mode AD", fontsize=6.3, color=VERM,
        ha="left", va="center")
ax.text(44, 26.6,
        "the adjoint traverses the tracer path only:\n"
        "the circulation carries no dependence on $\\theta$",
        fontsize=6.4, color=VERM, ha="right", va="center", linespacing=1.5)

for ext in ("png", "pdf"):
    fp = os.path.join(OUT, f"fig1_coupled_schematic.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight"); print("wrote", fp)
