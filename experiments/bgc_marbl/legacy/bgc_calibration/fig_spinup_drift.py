"""Spin-up drift of the coupled legoESM-MARBL run (1 deg, 60 levels).

Global diagnostics from the 30-day MARBL diagnostic files.  Thin lines are
the 30-day windows, heavy lines a 12-window (~1 year) running mean, so the
seasonal swing and the underlying drift can be read separately.
"""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

S = "/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy/results/marbl_L60_spinup/latlon/180x360"
OUT = "/work/bb1596/b384036/b384036/bgc_grad/figs"
os.makedirs(OUT, exist_ok=True)

fs = sorted(glob.glob(os.path.join(S, "marbl_diag_day*.npz")))
print(f"{len(fs)} diagnostic files")

R = 6.371e6
lat = np.linspace(-89.5, 89.5, 180)
dl = np.deg2rad(1.0)
area = (R ** 2 * np.cos(np.deg2rad(lat)) * dl * dl)[:, None] * np.ones((180, 360))
MM2PG = 12.011e-3 * 1e-15 * 3.156e7      # mmol C m-2 s-1 -> Pg C yr-1 per m2

day, npp, npp3, poc, co2, chl, pco2, ph = [], [], [], [], [], [], [], []
for f in fs:
    z = np.load(f, allow_pickle=True)
    day.append(float(z["day_end"]))
    a3 = np.nan_to_num(np.asarray(z["NPP"], float))
    npp3.append([float((a3[i] * area).sum() * MM2PG) for i in range(a3.shape[0])])
    npp.append(sum(npp3[-1]))
    poc.append(float((np.nan_to_num(np.asarray(z["POC_flux_100m"], float)) * area).sum() * MM2PG))
    co2.append(float((np.nan_to_num(np.asarray(z["flux_co2"], float)) * area).sum() * MM2PG))
    for key, store in (("Chl_surf", chl), ("pCO2surf", pco2), ("pH_surf", ph)):
        a = np.asarray(z[key], float); m = np.isfinite(a) & (a != 0)
        store.append(float((a[m] * area[m]).sum() / area[m].sum()))

yr = np.asarray(day) / 365.0
npp, npp3 = np.asarray(npp), np.asarray(npp3)
poc, co2, chl = np.asarray(poc), np.asarray(co2), np.asarray(chl)
pco2, ph = np.asarray(pco2), np.asarray(ph)

W = 12
def smooth(a):
    if len(a) < W:
        return yr, a
    k = np.ones(W) / W
    return yr[W - 1:], np.convolve(a, k, mode="valid")

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, INK2, MUTED, SURF, GRID = "#1c1c1a", "#4a4a46", "#8a8a84", "#fcfcfb", "#e8e6e2"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 8.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF})

fig, axs = plt.subplots(3, 2, figsize=(7.3, 7.2))
fig.subplots_adjust(left=0.085, right=0.985, top=0.945, bottom=0.085,
                    hspace=0.70, wspace=0.26)

def panel(ax, a, title, ylab, col, ref=None, reflab=None):
    ax.plot(yr, a, "-", color=col, lw=0.8, alpha=0.34, zorder=2)
    sx, sa = smooth(a)
    ax.plot(sx, sa, "-", color=col, lw=2.0, zorder=4)
    if ref is not None:
        ax.axhspan(ref[0], ref[1], color=MUTED, alpha=0.16, zorder=1)
        ax.text(yr[-1], ref[1], reflab, fontsize=6.2, color=INK2,
                ha="right", va="bottom")
    k5 = sx >= sx[-1] - 5.0
    sl = np.polyfit(sx[k5], sa[k5], 1)[0] if k5.sum() > 3 else float("nan")
    ax.set_title(f"{title}\nlast 5 yr: {sl:+.3g} / yr", loc="left",
                 color=INK, fontsize=8.2, linespacing=1.5)
    ax.set_ylabel(ylab)
    ax.grid(True, color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
    ax.set_xlim(0, 30)


panel(axs[0, 0], npp, "(a)  net primary production", "PgC yr$^{-1}$", GREEN,
      ref=(45, 55), reflab="satellite-based estimates")
panel(axs[0, 1], poc, "(b)  POC export at 100 m", "PgC yr$^{-1}$", BLUE)
panel(axs[1, 0], co2, "(c)  air\u2013sea CO$_2$ flux (into ocean)",
      "PgC yr$^{-1}$", VERM)
axs[1, 0].axhline(0.0, color=MUTED, lw=0.7, zorder=3)
panel(axs[1, 1], chl, "(d)  surface chlorophyll, area-weighted mean",
      "mg m$^{-3}$", GREEN, ref=(0.15, 0.25), reflab="satellite range (approx.)")

for nm, i, c in (("small phyto.", 0, BLUE), ("diatoms", 1, GREEN),
                 ("diazotrophs", 2, VERM)):
    a = npp3[:, i]
    axs[2, 0].plot(yr, a, "-", color=c, lw=0.7, alpha=0.3, zorder=2)
    sx, sa = smooth(a)
    axs[2, 0].plot(sx, sa, "-", color=c, lw=2.0, zorder=4, label=nm)
axs[2, 0].set_title("(e)  NPP by autotroph type", loc="left", color=INK)
axs[2, 0].set_ylabel("PgC yr$^{-1}$")
axs[2, 0].legend(frameon=False, loc="center right")
axs[2, 0].grid(True, color=GRID, lw=0.5, zorder=0); axs[2, 0].set_axisbelow(True)
axs[2, 0].set_xlim(0, 30)

for i, c in ((0, BLUE), (1, GREEN), (2, VERM)):
    sx, sa = smooth(npp3[:, i] / np.maximum(npp, 1e-9))
    axs[2, 1].plot(sx, sa, "-", color=c, lw=2.0, zorder=4)
axs[2, 1].set_title("(f)  share of total NPP", loc="left", color=INK)
axs[2, 1].set_ylabel("fraction")
axs[2, 1].grid(True, color=GRID, lw=0.5, zorder=0); axs[2, 1].set_axisbelow(True)
axs[2, 1].set_xlim(0, 30)

for ax in axs[2]:
    ax.set_xlabel("model year")

fig.suptitle(f"legoESM ocean + 32-tracer MARBL, 1\u00b0, 60 levels  \u2014  "
             f"{len(fs)} 30-day windows to day {day[-1]:.0f}",
             x=0.085, ha="left", fontsize=8.5, color=INK2, y=0.985)

for ext in ("png", "pdf"):
    fp = os.path.join(OUT, f"fig_spinup_drift.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight"); print("wrote", fp)

print(f"\nlast window (day {day[-1]:.0f}, year {yr[-1]:.2f}):")
print(f"  NPP total      {npp[-1]:8.2f} PgC/yr   "
      f"(sp {npp3[-1,0]:.2f}, diat {npp3[-1,1]:.2f}, diaz {npp3[-1,2]:.2f})")
print(f"  POC export     {poc[-1]:8.2f} PgC/yr   e-ratio {poc[-1]/npp[-1]:.3f}")
print(f"  air-sea CO2    {co2[-1]:8.3f} PgC/yr")
print(f"  surface Chl    {chl[-1]:8.4f} mg/m3")
print(f"  pCO2 / pH      {pco2[-1]:8.1f} uatm / {ph[-1]:.3f}")
print("\n  quantity         yr1-5 mean   last 5 yr mean   slope/yr (last 5)")
for nm, a in (("NPP", npp), ("POC export", poc), ("air-sea CO2", co2),
              ("Chl_surf", chl), ("pCO2", pco2)):
    e = yr <= 5.0
    m = yr >= yr[-1] - 5.0
    sx2, sa2 = smooth(a)
    k5 = sx2 >= sx2[-1] - 5.0
    sl = np.polyfit(sx2[k5], sa2[k5], 1)[0]
    print(f"  {nm:14s} {a[e].mean():10.4g} {a[m].mean():15.4g} {sl:18.4g}")
