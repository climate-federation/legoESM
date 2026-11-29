"""Figures 5 and 6: skill of the coupled model against observations.

Model fields come from the last 12 MARBL diagnostic windows of the spin-up
(model year 30), which form a monthly climatology; observations from the
1-degree monthly climatology on the same grid.  No new model runs.

fig5  annual-mean maps: model, observations, log ratio, for chlorophyll and NPP
fig6  seasonal cycle by latitude band
"""
import os, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc

S = "/work/bb1596/b384036/diffESM/legoesm_ggn_newcopy/results/marbl_L60_spinup/latlon/180x360"
OBS = "/work/bb1596/b384036/diffESM/data/obs_1deg_mc_surface_monthly.nc"
OUT = "/work/bb1596/b384036/b384036/bgc_grad/figs"; os.makedirs(OUT, exist_ok=True)
MM2G = 12.011e-3 * 3.156e7          # mmol C m-2 s-1 -> g C m-2 yr-1

fs = sorted(glob.glob(os.path.join(S, "marbl_diag_day*.npz")))[-12:]
print(f"model climatology from {len(fs)} windows: "
      f"{os.path.basename(fs[0])} .. {os.path.basename(fs[-1])}")
mod_chl, mod_npp = [], []
for f in fs:
    z = np.load(f, allow_pickle=True)
    mod_chl.append(np.asarray(z["Chl_surf"], float))
    mod_npp.append(np.nan_to_num(np.asarray(z["NPP"], float)).sum(0) * MM2G)
mod_chl = np.array(mod_chl); mod_npp = np.array(mod_npp)

d = nc.Dataset(OBS)
obs_chl = np.asarray(d["chl_ESACCI"][:], float)
obs_npp = np.asarray(d["NPP_VGPM"][:], float)
lat = np.asarray(d["lat"][:], float); lon = np.asarray(d["lon"][:], float)
d.close()

wet = mod_chl[0] > 0
R = 6.371e6; dl = np.deg2rad(1.0)
area = (R**2*np.cos(np.deg2rad(lat))*dl*dl)[:, None]*np.ones((180, 360))

BLUE, VERM, GREEN = "#0072B2", "#D55E00", "#009E73"
INK, INK2, MUTED, SURF, GRID = "#1c1c1a", "#4a4a46", "#8a8a84", "#fcfcfb", "#e8e6e2"
plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.labelcolor": INK, "figure.facecolor": SURF, "axes.facecolor": SURF,
    "savefig.facecolor": SURF})


def skill(m, o, w):
    k = w & np.isfinite(m) & np.isfinite(o) & (m > 0) & (o > 0)
    lm, lo, a = np.log(m[k]), np.log(o[k]), area[k]
    mm = (lm*a).sum()/a.sum(); oo = (lo*a).sum()/a.sum()
    r = (((lm-mm)*(lo-oo)*a).sum()
         / np.sqrt(((lm-mm)**2*a).sum()*((lo-oo)**2*a).sum()))
    rmsd = np.sqrt((((lm-lo)**2)*a).sum()/a.sum())
    return r, mm-oo, rmsd, int(k.sum())


# ================================================== figure 5: maps
fig, axs = plt.subplots(2, 3, figsize=(7.3, 4.4))
fig.subplots_adjust(left=0.05, right=0.97, top=0.90, bottom=0.08,
                    hspace=0.30, wspace=0.12)
def co_mean(M, O, min_months=2):
    """Annual means over the months where observations exist, per cell.
    A plain mean would discard every cell with one missing month, which
    removes the polar oceans entirely (no satellite data in winter)."""
    v = np.isfinite(O) & (O > 0)
    n = v.sum(0)
    ok = n >= min_months
    Mm = np.where(ok, np.where(v, M, 0.0).sum(0) / np.maximum(n, 1), np.nan)
    Om = np.where(ok, np.where(v, np.nan_to_num(O), 0.0).sum(0)
                  / np.maximum(n, 1), np.nan)
    return Mm, Om, ok

mc, oc, okc = co_mean(mod_chl, obs_chl)
mn, on, okn = co_mean(mod_npp, obs_npp)
print(f"chlorophyll: {int(okc.sum())} cells with >=2 months of observations")
print(f"NPP        : {int(okn.sum())} cells")
rows = [("surface chlorophyll", "mg m$^{-3}$", mc, oc, (-2.1, 0.5)),
        ("net primary production", "g C m$^{-2}$ yr$^{-1}$", mn, on, (0.3, 3.1))]
for r, (name, unit, M, O, vr) in enumerate(rows):
    k = wet & np.isfinite(O) & (O > 0)
    for c, (F, ttl) in enumerate(((M, "model"), (O, "observations"))):
        A = np.where(k, np.log10(np.maximum(F, 1e-4)), np.nan)
        im = axs[r, c].pcolormesh(lon, lat, A, cmap="viridis",
                                  vmin=vr[0], vmax=vr[1],
                                  rasterized=True, shading="auto")
        axs[r, c].set_title(f"({'abcdef'[r*3+c]})  {ttl}", loc="left", color=INK)
        if c == 1:
            cb = fig.colorbar(im, ax=axs[r, :2], fraction=0.021, pad=0.012)
            cb.set_label(f"log$_{{10}}$ {unit}", fontsize=7)
            cb.ax.tick_params(labelsize=6.5)
    ratio = np.where(k, np.log10(np.maximum(M, 1e-4)/np.maximum(O, 1e-4)), np.nan)
    im = axs[r, 2].pcolormesh(lon, lat, ratio, cmap="RdBu_r", vmin=-1.2, vmax=1.2,
                              rasterized=True, shading="auto")
    rr, bias, rmsd, n = skill(M, O, wet)
    axs[r, 2].set_title(f"({'abcdef'[r*3+2]})  model / observations",
                        loc="left", color=INK)
    axs[r, 2].text(0.02, 0.04, f"$r$={rr:+.2f}  bias={bias:+.2f}  "
                   f"RMSD={rmsd:.2f} (log)", transform=axs[r, 2].transAxes,
                   fontsize=6.3, color=INK)
    cb = fig.colorbar(im, ax=axs[r, 2], fraction=0.043, pad=0.012)
    cb.set_label("log$_{10}$ ratio", fontsize=7); cb.ax.tick_params(labelsize=6.5)
    axs[r, 0].set_ylabel(name, fontsize=8)
    print(f"{name:26s} r={rr:+.3f}  bias={bias:+.3f}  RMSD={rmsd:.3f}  n={n}")
for ax in axs.ravel():
    ax.set_xticks([-180, -90, 0, 90, 180] if lon.min() < 0 else [0, 90, 180, 270, 360])
    ax.set_yticks([-60, -30, 0, 30, 60]); ax.set_facecolor("#ebeae7")
fig.suptitle("legoESM + 32-tracer MARBL, model year 30, uncalibrated  "
             "\u2014  annual means", x=0.05, ha="left", fontsize=8.5,
             color=INK2, y=0.975)
for ext in ("png", "pdf"):
    fp = os.path.join(OUT, f"fig5_skill_maps.{ext}")
    fig.savefig(fp, dpi=220, bbox_inches="tight"); print("wrote", fp)
plt.close(fig)

# ================================================== figure 6: seasonal cycle
BANDS = [("Southern Ocean\n<50\u00b0S", -90, -50), ("S subtropics\n50\u201315\u00b0S", -50, -15),
         ("equatorial\n15\u00b0S\u201315\u00b0N", -15, 15),
         ("N subtropics\n15\u201345\u00b0N", 15, 45), ("subpolar N\n>45\u00b0N", 45, 90)]
lat2d = np.repeat(lat[:, None], 360, axis=1)
fig, axs = plt.subplots(2, 5, figsize=(7.3, 3.6), sharex=True)
fig.subplots_adjust(left=0.085, right=0.985, top=0.84, bottom=0.12,
                    hspace=0.42, wspace=0.34)
mon = np.arange(1, 13)
for c, (nm, lo, hi) in enumerate(BANDS):
    for r, (M, O, ylab) in enumerate(
            ((mod_chl, obs_chl, "Chl (mg m$^{-3}$)"),
             (mod_npp, obs_npp, "NPP (gC m$^{-2}$yr$^{-1}$)"))):
        band = wet & (lat2d >= lo) & (lat2d < hi)
        m_ts, o_ts = np.full(12, np.nan), np.full(12, np.nan)
        for t in range(12):
            k = band & np.isfinite(O[t]) & (O[t] > 0)
            if k.sum() < 20:
                continue
            w = np.where(k, area, 0.0); w = w / w.sum()
            m_ts[t] = (M[t]*w).sum(); o_ts[t] = (np.nan_to_num(O[t])*w).sum()
        axs[r, c].plot(mon, o_ts, "-o", color=BLUE, lw=1.6, ms=3, mec=SURF,
                       mew=0.7, label="observed", zorder=3)
        axs[r, c].plot(mon, m_ts, "-o", color=VERM, lw=1.6, ms=3, mec=SURF,
                       mew=0.7, label="model", zorder=4)
        axs[r, c].grid(True, color=GRID, lw=0.5, zorder=0)
        axs[r, c].set_axisbelow(True); axs[r, c].margins(x=0.04)
        axs[r, c].set_xticks([1, 4, 7, 10])
        if r == 0:
            axs[r, c].set_title(nm, loc="left", fontsize=7.2, color=INK)
        if c == 0:
            axs[r, c].set_ylabel(ylab, fontsize=7.2)
        if r == 1:
            axs[r, c].set_xlabel("month", fontsize=7.2)
axs[0, 0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.30),
                 ncol=2, handletextpad=0.4, columnspacing=1.2)
fig.suptitle("seasonal cycle, model year 30 against monthly climatology "
             "\u2014 never seen by the calibration",
             x=0.085, ha="left", fontsize=8.5, color=INK2, y=0.985)
for ext in ("png", "pdf"):
    fp = os.path.join(OUT, f"fig6_seasonal.{ext}")
    fig.savefig(fp, dpi=300, bbox_inches="tight"); print("wrote", fp)
