"""Figure 3: gradients through the coupled model are correct and stable.

(a) reverse-mode AD against centred finite differences, every parameter,
    over three orders of magnitude in gradient magnitude
(b) the relative disagreement against gradient magnitude -- it grows as the
    gradient shrinks, which is the signature of finite-difference error,
    not of the adjoint.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG = "/work/bb1596/b384036/b384036/bgc_grad"
OUT = os.path.join(BG, "figs"); os.makedirs(OUT, exist_ok=True)
z = np.load(os.path.join(BG, "coupled_gradcheck.npz"), allow_pickle=True)
P = [str(p) for p in z["params"]]
ad = np.asarray(z["ad"], float)
fd = np.asarray(z["fd"], float)[:, 0]
hs = np.asarray(z["hs"], float)
t_f, t_r = float(z["t_fwd"]), float(z["t_rev"])
nb = int(z["nblock"])

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, INK2, MUTED, SURF, GRID = "#1c1c1a", "#4a4a46", "#8a8a84", "#fcfcfb", "#e8e6e2"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF})

fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.4))
fig.subplots_adjust(left=0.095, right=0.985, top=0.86, bottom=0.145, wspace=0.30)

# ----------------------------------------------------------------- (a)
a = ax[0]
lim = 10 ** np.ceil(np.log10(np.abs(np.r_[ad, fd]).max())) * 1.5
a.plot([-lim, lim], [-lim, lim], "-", color=MUTED, lw=0.8, zorder=2)
a.scatter(ad, fd, s=34, facecolor=BLUE, edgecolor=SURF, linewidth=0.8, zorder=4)
a.set_xscale("symlog", linthresh=1e-3); a.set_yscale("symlog", linthresh=1e-3)
a.set_xlim(-lim, lim); a.set_ylim(-lim, lim)
a.set_xlabel("reverse-mode AD,  $\\partial J/\\partial\\theta$")
a.set_ylabel("centred finite difference")
a.set_title("(a)  AD vs finite differences", loc="left", color=INK)
a.grid(True, color=GRID, lw=0.5, zorder=0); a.set_axisbelow(True)
order = np.argsort(-np.abs(ad))
for i, off, ha in ((order[0], (26, -16), "left"), (order[-1], (-18, 26), "right")):
    a.annotate(P[i], (ad[i], fd[i]), textcoords="offset points", xytext=off,
               fontsize=6.6, color=INK2, ha=ha,
               arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6,
                               shrinkA=0, shrinkB=3))
a.text(0.03, 0.95, f"$h={hs[0]:g}$\n{len(P)} parameters",
       transform=a.transAxes, fontsize=6.8, color=INK2, va="top",
       linespacing=1.5)

# ----------------------------------------------------------------- (b)
b = ax[1]
dev = np.abs(ad - fd) / np.maximum(np.abs(fd), 1e-30)
b.scatter(np.abs(ad), dev, s=34, facecolor=GREEN, edgecolor=SURF,
          linewidth=0.8, zorder=4)
xs = np.logspace(np.log10(np.abs(ad).min()) - 0.3,
                 np.log10(np.abs(ad).max()) + 0.3, 50)
b.plot(xs, 1e-6 / xs, "--", color=VERM, lw=1.0, zorder=3)
b.text(0.97, 0.80, "finite-difference error\n$\\propto 1/|\\partial J/\\partial\\theta|$",
       transform=b.transAxes, color=VERM, fontsize=6.6, ha="right",
       va="top", linespacing=1.5)
b.set_xscale("log"); b.set_yscale("log")
b.set_xlabel("$|\\partial J/\\partial\\theta|$")
b.set_ylabel("$|$AD $-$ FD$|\\,/\\,|$FD$|$")
b.set_title("(b)  disagreement vs gradient size", loc="left", color=INK)
b.grid(True, color=GRID, lw=0.5, zorder=0); b.set_axisbelow(True)
for i in np.argsort(-dev)[:2]:
    b.annotate(P[i], (abs(ad[i]), dev[i]), textcoords="offset points",
               xytext=(6, 2), fontsize=6.4, color=INK2)

fig.suptitle(
    f"coupled legoESM + 32-tracer MARBL, 1$\\degree$, 60 levels, "
    f"{nb}-hour window  \u2014  forward {t_f:.0f} s, value+gradient {t_r:.0f} s "
    f"(\u00d7{t_r/t_f:.2f} for all {len(P)} parameters)",
    x=0.095, ha="left", fontsize=8, color=INK2, y=0.975)

for ext in ("png", "pdf"):
    fp = os.path.join(OUT, f"fig3_coupled_gradcheck.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight"); print("wrote", fp)

print(f"\nworst deviation {dev.max():.2e} ({P[int(np.argmax(dev))]}), "
      f"median {np.median(dev):.2e}")
print(f"gradient range {np.abs(ad).min():.2e} to {np.abs(ad).max():.2e} "
      f"({np.abs(ad).max()/np.abs(ad).min():.0f}x)")
