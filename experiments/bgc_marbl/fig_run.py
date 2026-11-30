"""Figures of a coupled run (ocean + sea ice + 32-tracer MARBL) made by spinup/submit_spinup_levante.sh.

    python experiments/bgc_marbl/fig_run.py /work/bb1596/b384036/diffESM/runs/marbl_nov2026

Reads, in the run directory, the logs (marbl_spinup_*.log) and the tracer state saved at the end of
every link (restart_linkNNNN.bgc.npz, 32 fields of shape (y, x, level) in mmol m-3, mg m-3 for
chlorophyll), the NEMO mesh file for coordinates, cell sizes and the land mask, and the initial
tracer fields (bgc_init.npz, mol m-3) as the reference.  Needs numpy, scipy, netCDF4 and
matplotlib, no JAX; it runs on a login node in about a minute.  Writes to <run>/figures/:

    fig_run_timeseries   global numbers printed by the model against model day
    fig_run_maps         surface chlorophyll, surface nitrate, oxygen at 300 m and its change
    fig_run_profiles     global mean vertical profiles, one line per saved link, against the initial state
    fig_run_sections     zonal mean oxygen and nitrate against depth, and their change

The reference is the INITIAL state (an observation-based climatology), so "change" is the drift of
the run, which is the quantity to watch in a spin-up.  It is not yet a comparison with CESM2.
"""
import argparse
import glob
import os
import re

import numpy as np

INK, MUTED, GRID, LAND = "#0b0b0b", "#52514e", "#d9d8d3", "#e4e3de"
BLUE, ORANGE, GREEN, AMBER = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
MESH = "/work/bb1596/b384036/diffESM/legoesm_main_nov10/data/grids/eORCA1.2_mesh_mask.nc"
INIT = "/work/bb1596/b384036/diffESM/data/bgc_init/bgc_init.npz"
FROM_INIT = {"DIC": "DIC", "ALK": "ALK", "NO3": "NO3", "PO4": "PO4", "SiO3": "Si", "O2": "O2"}   # tracer -> key in bgc_init.npz
UNIT = "mmol m$^{-3}$"


# ----------------------------------------------------------------------------- reading
def read_logs(run):
    """Global numbers the model prints at every diagnostic time; one record per model day."""
    rec = {}
    for path in sorted(glob.glob(os.path.join(run, "marbl_spinup_*.log"))):
        day = None
        for line in open(path, errors="replace"):
            m = re.match(r"\[marbl\] day=([0-9.]+) ", line)
            if m:
                day = float(m.group(1))
                r = rec.setdefault(day, {"day": day})
                for el, val in re.findall(r"(\w+)=[-+0-9.e]+ \(([-+0-9.e]+)\)", line.split("element inventories")[-1]):
                    r["d" + el] = float(val)
                continue
            if day is None or not line.startswith("[marbl]  "):
                continue
            r = rec[day]
            m = re.search(r"NPP ([-+0-9.e]+) PgC/yr, export\(100 m\) ([-+0-9.e]+) PgC/yr, air-sea CO2 ([-+0-9.e]+) PgC/yr.*"
                          r"surface Chl ([-+0-9.e]+) mg/m3, pCO2 ([-+0-9.e]+) ppm", line)
            if m:
                r.update(zip(("npp", "export", "co2", "chl", "pco2"), map(float, m.groups())))
            m = re.search(r"negative wet cells: (.*)", line)
            if m:
                r["neg"] = sum(int(n) for n in re.findall(r": (\d+)", m.group(1)))
    days = sorted(rec)
    keys = sorted({k for r in rec.values() for k in r})
    return {k: np.array([rec[d].get(k, np.nan) for d in days]) for k in keys}


def read_mesh(path):
    import netCDF4
    with netCDF4.Dataset(path) as d:
        g = lambda n: np.ma.filled(d.variables[n][:], 0.0).squeeze()          # noqa: E731
        lon, lat = g("glamt") if "glamt" in d.variables else g("nav_lon"), g("gphit") if "gphit" in d.variables else g("nav_lat")
        tm = np.moveaxis(g("tmask"), 0, -1) > 0.5                              # (level, y, x) -> (y, x, level)
        e3 = np.moveaxis(g("e3t_0"), 0, -1)
        area = g("e1t") * g("e2t")
        z = g("gdept_1d")
    return dict(lon=lon, lat=lat, wet=tm, vol=area[..., None] * e3 * tm, area=area, z=np.asarray(z, float))


def links(run):
    """[(link number, model day, path of the tracer file)] for every finished link."""
    out = []
    for p in sorted(glob.glob(os.path.join(run, "restart_link[0-9][0-9][0-9][0-9].bgc.npz"))):
        n = int(re.search(r"link(\d{4})\.bgc", p).group(1))
        phys = p.replace(".bgc.npz", ".npz")
        day = float(np.load(phys)["_time_days"]) if os.path.exists(phys) else float("nan")
        out.append((n, day, p))
    return out


class Fields:
    """Lazy access to the tracers of one file; land and below-bottom cells become NaN."""

    def __init__(self, path, wet, scale=1.0, names=None):
        self.z, self.wet, self.scale, self.names = np.load(path), wet, scale, names or {}

    def has(self, name):
        return self.names.get(name, name) in self.z.files

    def __call__(self, name):
        if name == "Chl":
            a = sum(np.asarray(self.z[k], float) for k in ("spChl", "diatChl", "diazChl"))
        else:
            a = np.asarray(self.z[self.names.get(name, name)], float) * self.scale
        if a.shape != self.wet.shape:
            raise SystemExit(f"{name} has shape {a.shape}, the mesh has {self.wet.shape}: wrong --mesh for this run")
        return np.where(self.wet, a, np.nan)


# ----------------------------------------------------------------------------- reductions
def profile(a, vol):
    """Global volume-weighted mean on every level."""
    w = np.where(np.isfinite(a), vol, 0.0)
    return np.nansum(np.where(np.isfinite(a), a, 0.0) * w, axis=(0, 1)) / np.maximum(w.sum(axis=(0, 1)), 1e-30)


def zonal(a, vol, lat, edges):
    """Volume-weighted zonal mean in latitude bins: (bin, level), NaN where there is no water."""
    idx = np.clip(np.digitize(lat, edges) - 1, 0, len(edges) - 2)
    ok = np.isfinite(a)
    w = np.where(ok, vol, 0.0)
    num, den = np.zeros((len(edges) - 1, a.shape[-1])), np.zeros((len(edges) - 1, a.shape[-1]))
    np.add.at(num, idx, np.where(ok, a, 0.0) * w)
    np.add.at(den, idx, w)
    return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)


class Regrid:
    """Nearest neighbour from the curvilinear grid to a regular 1-degree grid, for drawing maps."""

    def __init__(self, lon, lat, d=1.0):
        from scipy.spatial import cKDTree
        self.lon, self.lat = np.arange(-180 + d / 2, 180, d), np.arange(-90 + d / 2, 90, d)
        xyz = lambda lo, la: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),      # noqa: E731
                                       np.cos(np.radians(la)) * np.sin(np.radians(lo)), np.sin(np.radians(la))], -1)
        lo2, la2 = np.meshgrid(self.lon, self.lat)
        dist, self.idx = cKDTree(xyz(lon.ravel(), lat.ravel())).query(xyz(lo2.ravel(), la2.ravel()))
        self.far, self.shape = dist > np.radians(2.0 * d), lo2.shape

    def __call__(self, a2d):
        out = a2d.ravel()[self.idx].astype(float)
        out[self.far] = np.nan
        return out.reshape(self.shape)


# ----------------------------------------------------------------------------- drawing
def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import LinearSegmentedColormap
    have = {f.name for f in font_manager.fontManager.ttflist}
    font = os.environ.get("FIG_FONT") or next((f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in have), "DejaVu Sans")
    plt.rcParams.update({"font.family": font, "font.size": 7, "axes.edgecolor": MUTED, "axes.linewidth": 0.6, "xtick.color": MUTED,
                         "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42,
                         "mathtext.default": "regular", "axes.titlesize": 7.5, "axes.titleweight": "bold", "axes.titlelocation": "left"})
    seq = LinearSegmentedColormap.from_list("seq", ["#f1f5fb", "#a9c8ee", BLUE, "#174a8c", "#0b2547"])   # one hue, light to dark
    div = LinearSegmentedColormap.from_list("div", ["#0f3a73", BLUE, "#a9c8ee", "#ecebe7", "#f3b79d", ORANGE, "#8a3413"])
    for c in (seq, div):
        c.set_bad(LAND)
    return plt, seq, div


def clean(ax, grid="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2.5, width=0.5)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=300)
    print("wrote", os.path.join(out, name + ".png"), "and .pdf")


def robust(a, lo=2, hi=98, sym=False):
    v = a[np.isfinite(a)]
    if v.size == 0:
        return 0.0, 1.0
    if sym:
        m = float(np.percentile(np.abs(v), hi)) or 1.0
        return -m, m
    return float(np.percentile(v, lo)), float(np.percentile(v, hi))


def fig_timeseries(plt, L, out, title):
    panels = [("npp", "Net primary production", "PgC yr$^{-1}$"), ("export", "Export at 100 m", "PgC yr$^{-1}$"),
              ("co2", "CO$_2$ flux into the ocean", "PgC yr$^{-1}$"), ("chl", "Surface chlorophyll", "mg m$^{-3}$"),
              ("pco2", "Surface pCO$_2$", "ppm"), ("neg", "Negative tracer values", "cells")]
    fig, axs = plt.subplots(2, 4, figsize=(180 / 25.4, 100 / 25.4))
    fig.subplots_adjust(left=0.065, right=0.99, top=0.86, bottom=0.2, wspace=0.5, hspace=0.62)
    day = L["day"]
    for ax, (k, name, unit) in zip(axs.ravel(), panels):
        y = L.get(k, np.full_like(day, np.nan))
        ok = np.isfinite(y)
        ax.plot(day[ok], y[ok], color=BLUE, lw=1.4, marker="o", ms=2.2 if ok.sum() < 60 else 0, mec="none")
        ax.set_title(name)
        ax.set_ylabel(unit)
        clean(ax)
    for ax, group, name in ((axs[1, 2], (("dP", "Phosphorus", BLUE, "o"), ("dSi", "Silicon", ORANGE, "s")), "Conserved inventories"),
                            (axs[1, 3], (("dN", "Nitrogen", BLUE, "o"), ("dC", "Carbon", ORANGE, "s"), ("dFe", "Iron", GREEN, "^")),
                             "Open inventories")):
        ax.axhline(0, color=MUTED, lw=0.5)
        for k, lab, col, mk in group:
            y = L.get(k, np.full_like(day, np.nan)) * 1e6
            ok = np.isfinite(y)
            ax.plot(day[ok], y[ok], color=col, lw=1.4, marker=mk, ms=2.6 if ok.sum() < 60 else 0, mec="none", label=lab)
        if name.startswith("Open"):
            ax.set_yscale("symlog", linthresh=1.0)
        ax.set_title(name)
        ax.set_ylabel("change, 10$^{-6}$ of inventory")
        ax.legend(frameon=False, fontsize=6, handlelength=1.4, ncol=3, columnspacing=0.9, loc="upper right", bbox_to_anchor=(1.02, -0.36))
        clean(ax)
    for ax in axs[1]:
        ax.set_xlabel("Model day")
    fig.text(0.065, 0.955, f"Coupled run {title}: global numbers against model day", fontsize=8.5, fontweight="bold")
    save(fig, out, "fig_run_timeseries")


def fig_maps(plt, seq, div, M, cur, ini, day, out, title):
    from matplotlib.colors import LogNorm
    rg = Regrid(M["lon"], M["lat"])
    k300 = int(np.argmin(np.abs(M["z"] - 300.0)))
    chl, no3, o2 = cur("Chl")[..., 0], cur("NO3")[..., 0], cur("O2")[..., k300]
    panels = [("Surface chlorophyll", "mg m$^{-3}$", rg(chl), seq, dict(norm=LogNorm(0.02, 5.0))),
              ("Surface nitrate", UNIT, rg(no3), seq, dict(vmin=0.0, vmax=robust(no3)[1])),
              (f"Oxygen at {M['z'][k300]:.0f} m", UNIT, rg(o2), seq, dict(vmin=0.0, vmax=robust(o2)[1]))]
    if ini is not None and ini.has("O2"):
        d = o2 - ini("O2")[..., k300]
        lo, hi = robust(d, sym=True)
        panels.append((f"Oxygen at {M['z'][k300]:.0f} m, change since the initial state", UNIT, rg(d), div, dict(vmin=lo, vmax=hi)))
    fig, axs = plt.subplots(2, 2, figsize=(180 / 25.4, 108 / 25.4), constrained_layout=True)
    for ax in axs.ravel()[len(panels):]:
        ax.axis("off")
    for ax, (name, unit, a, cmap, kw) in zip(axs.ravel(), panels):
        im = ax.pcolormesh(rg.lon, rg.lat, np.ma.masked_invalid(a), cmap=cmap, shading="nearest", rasterized=True, **kw)
        ax.set_facecolor(LAND)
        ax.set_title(name)
        ax.set_xticks(np.arange(-120, 181, 60))
        ax.set_yticks(np.arange(-60, 91, 30))
        ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'W' if v < 0 else 'E' if v > 0 else ''}")
        ax.yaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'S' if v < 0 else 'N' if v > 0 else ''}")
        ax.set_ylim(-80, 90)
        clean(ax, grid="")
        cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.035, extend="both")
        cb.set_label(unit, fontsize=6.5)
        cb.outline.set_linewidth(0.4)
        if isinstance(kw.get("norm"), LogNorm):
            ticks = [t for t in (0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5) if kw["norm"].vmin <= t <= kw["norm"].vmax]
            cb.set_ticks(ticks)
            cb.set_ticklabels([f"{t:g}" for t in ticks])
            cb.ax.minorticks_off()
        cb.ax.tick_params(length=2, width=0.4, labelsize=6)
    fig.suptitle(f"Coupled run {title}: state at model day {day:g}", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    save(fig, out, "fig_run_maps")


def depth_axis(ax, zmax):
    ax.set_yscale("function", functions=(lambda v: np.sqrt(np.maximum(v, 0.0)), lambda v: v ** 2))
    ax.set_ylim(zmax, 0)
    ax.set_yticks([t for t in (0, 100, 500, 1000, 2000, 3000, 4000, 5000) if t <= zmax])


def fig_profiles(plt, seq, M, runs, ini, out, title):
    names = [("NO3", "Nitrate"), ("PO4", "Phosphate"), ("SiO3", "Silicate"), ("O2", "Oxygen"),
             ("DIC", "Inorganic carbon"), ("ALK", "Alkalinity")]
    pick = runs if len(runs) <= 5 else [runs[i] for i in np.unique(np.linspace(0, len(runs) - 1, 5).round().astype(int))]
    fig, axs = plt.subplots(1, 6, figsize=(180 / 25.4, 84 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.99, top=0.8, bottom=0.2, wspace=0.16)
    zmax = float(min(5500.0, M["z"].max()))
    table = {}
    for ax, (k, name) in zip(axs, names):
        if ini is not None and ini.has(k):
            p0 = profile(ini(k), M["vol"])
            ax.plot(p0, M["z"], color=MUTED, lw=1.1, ls=(0, (3, 2)), label="Initial state")
            table[(k, "initial")] = p0
        for i, (n, day, f) in enumerate(pick):
            p = profile(f(k), M["vol"])
            shade = seq(0.35 + 0.6 * (i + 1) / len(pick))
            ax.plot(p, M["z"], color=shade, lw=1.5, label=f"Model day {day:g}")
            table[(k, day)] = p
        ax.set_title(name, fontsize=7)
        ax.set_xlabel(UNIT)
        depth_axis(ax, zmax)
        clean(ax, grid="both")
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    axs[0].set_ylabel("Depth (m)")
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, frameon=False, ncol=len(lab), loc="lower left", bbox_to_anchor=(0.06, 0.005), fontsize=6.5, handlelength=2.2)
    fig.text(0.065, 0.93, f"Coupled run {title}: global mean vertical profiles", fontsize=8.5, fontweight="bold")
    save(fig, out, "fig_run_profiles")
    return table


def fig_sections(plt, seq, div, M, cur, ini, day, out, title):
    # bins no finer than the grid's own meridional spacing, or empty bins show as stripes
    dlat = np.abs(np.diff(M["lat"], axis=0))[(np.abs(M["lat"][:-1]) < 60.0) & M["wet"][:-1, :, 0]]
    width = max(1.0, np.ceil(2.0 * 1.05 * float(dlat.max())) / 2.0) if dlat.size else 1.0
    edges = np.arange(-80.0, 90.0 + width, width)
    latc = 0.5 * (edges[1:] + edges[:-1])
    rows = [(k, name) for k, name in (("O2", "Oxygen"), ("NO3", "Nitrate"))]
    ncol = 2 if ini is not None else 1
    fig, axs = plt.subplots(2, ncol, figsize=(180 / 25.4, 104 / 25.4), squeeze=False, constrained_layout=True)
    zmax = float(min(5500.0, M["z"].max()))
    for r, (k, name) in enumerate(rows):
        zc = zonal(cur(k), M["vol"], M["lat"], edges)
        todo = [(f"{name}, zonal mean", zc, seq, dict(vmin=0.0, vmax=robust(zc)[1]))]
        if ini is not None and ini.has(k):
            d = zc - zonal(ini(k), M["vol"], M["lat"], edges)
            lo, hi = robust(d, sym=True)
            todo.append((f"{name}, change since the initial state", d, div, dict(vmin=lo, vmax=hi)))
        for ax, (ttl, a, cmap, kw) in zip(axs[r], todo):
            im = ax.pcolormesh(latc, M["z"], np.ma.masked_invalid(a.T), cmap=cmap, shading="nearest", rasterized=True, **kw)
            ax.set_facecolor(LAND)
            ax.set_title(ttl)
            depth_axis(ax, zmax)
            ax.set_xticks(np.arange(-60, 91, 30))
            ax.xaxis.set_major_formatter(lambda v, _: f"{abs(v):.0f}°{'S' if v < 0 else 'N' if v > 0 else ''}")
            if ax is axs[r][0]:
                ax.set_ylabel("Depth (m)")
            clean(ax, grid="")
            cb = fig.colorbar(im, ax=ax, pad=0.015, fraction=0.04, extend="both")
            cb.set_label(UNIT, fontsize=6.5)
            cb.outline.set_linewidth(0.4)
            cb.ax.tick_params(length=2, width=0.4, labelsize=6)
    fig.suptitle(f"Coupled run {title}: zonal means at model day {day:g}", x=0.01, ha="left", fontsize=8.5, fontweight="bold")
    save(fig, out, "fig_run_sections")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", help="run directory (OUT of submit_spinup_levante.sh)")
    ap.add_argument("--mesh", default=MESH)
    ap.add_argument("--init", default=INIT, help="bgc_init.npz (mol m-3); '' to leave the reference out")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    run = os.path.abspath(a.run)
    out = a.out or os.path.join(run, "figures")
    os.makedirs(out, exist_ok=True)
    title = os.path.basename(run)
    plt, seq, div = style()

    L = read_logs(run)
    if L and len(L["day"]):
        fig_timeseries(plt, L, out, title)
        last = {k: v[-1] for k, v in L.items()}
        print(f"last diagnostics, day {last['day']:g}: NPP {last.get('npp', np.nan):.1f} PgC/yr, export {last.get('export', np.nan):.2f}, "
              f"CO2 flux {last.get('co2', np.nan):+.2f}, surface Chl {last.get('chl', np.nan):.3f} mg/m3")
    else:
        print("no [marbl] lines found in", os.path.join(run, "marbl_spinup_*.log"))

    found = links(run)
    if not found:
        print("no restart_linkNNNN.bgc.npz in", run, "- only the time series was drawn")
        return
    M = read_mesh(a.mesh)
    runs = [(n, day, Fields(p, M["wet"])) for n, day, p in found]
    ini = Fields(a.init, M["wet"], scale=1.0e3, names=FROM_INIT) if a.init and os.path.exists(a.init) else None
    if ini is None:
        print("no initial fields (--init): the figures show the state without its change")
    n, day, cur = runs[-1]
    fig_maps(plt, seq, div, M, cur, ini, day, out, title)
    table = fig_profiles(plt, seq, M, runs, ini, out, title)
    fig_sections(plt, seq, div, M, cur, ini, day, out, title)

    print(f"\nglobal mean of the upper 100 m and of 200-1000 m, {UNIT.replace('$', '').replace('^{-3}', '-3')}")
    up, mid = M["z"] <= 100.0, (M["z"] >= 200.0) & (M["z"] <= 1000.0)
    w = M["vol"].sum(axis=(0, 1))
    for (k, when), p in table.items():
        label = when if isinstance(when, str) else f"day {when:g}"
        print(f"  {k:5s} {label:10s} 0-100 m {np.sum(p[up] * w[up]) / w[up].sum():9.2f}   200-1000 m {np.sum(p[mid] * w[mid]) / w[mid].sum():9.2f}")


if __name__ == "__main__":
    main()
