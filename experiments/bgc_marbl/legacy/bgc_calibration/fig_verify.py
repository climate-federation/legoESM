"""Paper B, figure 4a: AD agrees with finite differences."""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory as blend

D = "/work/bb1596/b384036/b384036/bgc_grad"
OUT = os.path.join(D, "figs"); os.makedirs(OUT, exist_ok=True)
f = sorted(glob.glob(os.path.join(D, "marbl_verify_n*.npz")))
if not f:
    raise SystemExit("no marbl_verify_n*.npz")
z = np.load(f[-1], allow_pickle=True)
print("reading", os.path.basename(f[-1]))

P = [str(x) for x in z["params"]]
ad, fd4, fd6 = (np.asarray(z[k], float) for k in ("ad", "fd4", "fd6"))
nst, ncol, dt, day = int(z["nsteps"]), int(z["ncol"]), float(z["dt"]), float(z["day"])

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, INK2, MUTED, SURF, GRID = "#1c1c1a", "#4a4a46", "#8a8a84", "#fcfcfb", "#e8e6e2"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF, "axes.grid": False})

zero = ad == 0.0
order = np.argsort(-np.abs(ad))
y = np.arange(len(P))

def rel(a, b):
    return np.where(b != 0, np.abs(a - b) / np.where(b != 0, np.abs(b), 1.0), 0.0)
d4, d6 = rel(ad, fd4), rel(ad, fd6)

fig, ax = plt.subplots(1, 2, figsize=(7.3, 3.05))
fig.subplots_adjust(left=0.235, right=0.975, top=0.80, bottom=0.215, wspace=0.09)

# ------------------------------------------------------------------ (a)
a = ax[0]
v = ad[order]
a.barh(y, v, height=0.62, zorder=3, edgecolor=SURF, linewidth=0.4,
       color=[SURF if t == 0 else (VERM if t > 0 else BLUE) for t in v])
a.axvline(0.0, color=MUTED, lw=0.7, zorder=2)
for j, i in enumerate(order):
    if zero[i]:
        a.plot([0], [j], "x", ms=5, mew=1.1, color=INK2, zorder=4,
               clip_on=False)
a.set_yticks(y); a.set_yticklabels([P[i] for i in order], fontsize=7)
a.invert_yaxis()
a.set_xlabel("$\\partial$ (surface Chl) / $\\partial\\theta$")
a.set_title("(a)  gradient", loc="left", color=INK)
a.grid(True, axis="x", color=GRID, lw=0.5, zorder=0); a.set_axisbelow(True)
a.text(0.02, -0.165, "\u2715  no sensitivity", transform=a.transAxes,
       fontsize=6.8, color=INK2, ha="left", va="top")

# ------------------------------------------------------------------ (b)
b = ax[1]
tr = blend(b.transData, b.transAxes)
b.set_xscale("log"); b.set_xlim(1e-17, 1e-5)
for xv, col, lab in ((1e-8, GREEN, "$h=10^{-4}$"), (1e-12, BLUE, "$h=10^{-6}$")):
    b.axvline(xv, color=col, lw=0.9, ls="--", zorder=2, alpha=0.85)
    b.text(xv / 1.45, 0.025, f"$O(h^2)$, {lab}", transform=tr, rotation=90,
           ha="right", va="bottom", fontsize=6.3, color=col)
b.axvline(2.2e-16, color=MUTED, lw=0.8, ls=":", zorder=2)
b.text(2.2e-16 / 1.45, 0.025, "float64 $\\epsilon$", transform=tr, rotation=90,
       ha="right", va="bottom", fontsize=6.3, color=MUTED)

for j, i in enumerate(order):
    if zero[i]:
        b.text(1.4e-17, j, "both exactly zero", fontsize=6.6, color=INK2,
               ha="left", va="center", zorder=5)
        continue
    b.plot([min(d4[i], d6[i]), max(d4[i], d6[i])], [j, j], "-",
           color=MUTED, lw=0.8, zorder=3)
    b.plot(d4[i], j, "o", ms=6.5, color=GREEN, mec=SURF, mew=1.2, zorder=4,
           label="$h=10^{-4}$" if j == 0 else None)
    b.plot(d6[i], j, "D", ms=5.5, color=BLUE, mec=SURF, mew=1.2, zorder=4,
           label="$h=10^{-6}$" if j == 0 else None)

b.set_yticks(y); b.set_yticklabels([]); b.invert_yaxis()
b.set_xlabel("$|$AD $-$ FD$|\\,/\\,|$FD$|$")
b.set_title("(b)  disagreement", loc="left", color=INK)
b.grid(True, axis="x", color=GRID, lw=0.5, zorder=0); b.set_axisbelow(True)
b.legend(loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2, frameon=False,
         handletextpad=0.3, columnspacing=1.1, borderpad=0.0)

fig.suptitle(f"32-tracer MARBL, {ncol} columns from day {day:.0f}, "
             f"{nst} steps of {dt/3600:.0f} h",
             x=0.235, ha="left", fontsize=8.5, color=INK2, y=0.975)

for ext in ("png", "pdf"):
    fp = os.path.join(OUT, f"figB4a_ad_vs_fd.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight"); print("wrote", fp)

print(f"\n  {'param':26s} {'AD':>13s} {'FD(1e-4)':>13s} {'FD(1e-6)':>13s}"
      f" {'dev4':>9s} {'dev6':>9s}")
for i in order:
    print(f"  {P[i]:26s} {ad[i]:+13.5e} {fd4[i]:+13.5e} {fd6[i]:+13.5e}"
          f" {d4[i]:9.2e} {d6[i]:9.2e}")
nz = ~zero
print(f"\nnon-zero params: worst dev4 {d4[nz].max():.2e}, "
      f"worst dev6 {d6[nz].max():.2e}")
print(f"NCOL={ncol}  NSTEPS={nst}  day={day:.0f}")
