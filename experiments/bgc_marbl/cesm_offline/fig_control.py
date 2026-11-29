"""Evaluation figures of a model run against observations: maps, vertical profiles, seasonal cycle.

    /work/bb1596/b384036/b384036/envs/legoesm_cuda/bin/python \
        /work/bb1596/b384036/b384036/jax_marbl/jax_offline/fig_control.py --tag full4 --y0 2003 --y1 2014 2>/dev/null

Reads the yearly files output/jaxglobal_cesm2_1deg_<tag>_<year>.npz and writes, in output/figures/:
    fig_<tag>_maps.png      sea surface temperature, surface oxygen and surface chlorophyll: model, observations, difference
    fig_<tag>_profiles.png  oxygen and nutrients with depth: mean profile, bias, RMSE and pattern correlation
    fig_<tag>_seasonal.png  seasonal cycle of the three surface quantities in five latitude bands
    fig_<tag>_stats.csv     bias, RMSE and correlation behind the figures
(and the same figures as .pdf).

Observations: OC-CCI chlorophyll (the monthly 1 degree file), World Ocean Atlas 2018 for temperature, oxygen and
nutrients. The atlas is read from MARBL_WOA_DIR when the files are there, otherwise from NCEI over the network,
and kept in output/obs_cache/. If the atlas cannot be reached, oxygen and nutrients fall back to the model's own
atlas cache (0-2,000 m) and the temperature and monthly oxygen panels show the model alone.

Sea surface temperature is not computed by this model: it is the CESM2 field that drives it.
The three-dimensional fields in the yearly files are the state at the end of each year, not annual means.
"""
import argparse
import glob
import os
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import LogNorm, Normalize

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("JAX_OFFLINE_OUT", os.path.join(HERE, "output"))
NUMPY_MODEL = os.environ.get("NUMPY_MODEL_DIR", "/work/bb1596/b384036/b384036/CESM_1dcolumn")
CHL_FILE = os.environ.get("MARBL_CHL_FILE", "/work/bb1596/b384036/b384036/data/occci_v6/occci_v6_chlor_a_1deg_2003-2014.nc")
WOA_DIR = os.environ.get("MARBL_WOA_DIR", "")
WOA_BASE = os.environ.get("MARBL_WOA_BASE", "https://www.ncei.noaa.gov/thredds-ocean/dodsC/ncei/woa")
WOA = {"T": ("temperature", "decav", "t"), "O2": ("oxygen", "all", "o"), "NO3": ("nitrate", "all", "n"),
       "PO4": ("phosphate", "all", "p"), "SiO3": ("silicate", "all", "i")}
BANDS = [("Southern Ocean", -90.0, -50.0), ("S subtropical gyres", -40.0, -15.0), ("Equatorial", -5.0, 5.0),
         ("N subtropical gyres", 15.0, 40.0), ("Subpolar North", 45.0, 90.0)]
MONTHS = "JFMAMJJASOND"
INK, MUTED, GRID, LAND = "#0b0b0b", "#52514e", "#d9d8d3", "#d9d8d3"
C_MODEL, C_OBS = "#2a78d6", "#0b0b0b"
TRACERS = [("O2", "Oxygen", "#2a78d6", "-"), ("NO3", "Nitrate", "#eb6834", (0, (5, 2))),
           ("PO4", "Phosphate", "#1baf7a", (0, (5, 2, 1, 2))), ("SiO3", "Silicate", "#52514e", (0, (1, 1.5)))]
NETWORK = {"ok": True}
_HAVE = {f.name for f in font_manager.fontManager.ttflist}
FONT = next((f for f in ("Liberation Sans", "Arial", "Helvetica", "DejaVu Sans") if f in _HAVE), "DejaVu Sans")
plt.rcParams.update({"font.family": FONT, "font.size": 7, "pdf.fonttype": 42, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
                     "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5})


# ----------------------------------------------------------------------------------------------------------------- data
def load_model(tag, y0, y1):
    files = [(y, os.path.join(OUT, f"jaxglobal_cesm2_1deg_{tag}_{y}.npz")) for y in range(y0, y1 + 1)]
    files = [(y, f) for y, f in files if os.path.exists(f)]
    if not files:
        raise SystemExit(f"no yearly files of run '{tag}' for {y0}-{y1} in {OUT}")
    m = dict(years=[y for y, _ in files], mon={k: [] for k in ("SST", "O2_surf", "chl_surf")}, d3={})
    for y, f in files:
        z = np.load(f)
        for k in m["mon"]:
            m["mon"][k].append(np.asarray(z[k], np.float32))
        for k in ("O2", "NO3", "PO4", "SiO3"):
            m["d3"][k] = m["d3"].get(k, 0.0) + np.asarray(z[f"{k}_3d"], np.float64) / len(files)
    for k in ("lat", "lon", "zc", "zw", "wet", "kbot"):
        m[k] = np.asarray(z[k])
    m["mon"] = {k: np.stack(v) for k, v in m["mon"].items()}                 # (years, 12, ny, nx)
    nz = len(m["zc"])
    m["wet"] = m["wet"].astype(bool)
    m["wet3"] = (np.arange(nz)[:, None, None] <= m["kbot"][None]) & m["wet"][None]
    m["area"] = np.cos(np.deg2rad(m["lat"]))[:, None] * np.ones((1, len(m["lon"])))
    print(f"model run '{tag}': {len(files)} years ({files[0][0]}-{files[-1][0]}), grid {len(m['lat'])} x {len(m['lon'])} x {nz}")
    return m


def to_model(lat_s, lon_s, A, m):
    """Nearest cell of a regular latitude-longitude field (..., lat, lon) for every model cell."""
    lat_s, lon_s = np.asarray(lat_s, float), np.asarray(lon_s, float) % 360.0
    j = np.abs(lat_s[None, :] - m["lat"][:, None]).argmin(1)
    i = np.abs((lon_s[None, :] - (m["lon"] % 360.0)[:, None] + 180.0) % 360.0 - 180.0).argmin(1)
    return A[..., j[:, None], i[None, :]]


def read_chl(m, y0, y1):
    """OC-CCI monthly climatology (12, ny, nx) in mg m-3 on the model grid, or None."""
    if not os.path.exists(CHL_FILE):
        print(f"chlorophyll: {CHL_FILE} not found"); return None
    try:
        import xarray as xr
        ds = xr.open_dataset(CHL_FILE)
        v = "chlor_a" if "chlor_a" in ds else [n for n in ds.data_vars if ds[n].ndim >= 3][0]
        latn = next(n for n in ("lat", "latitude") if n in ds[v].dims)
        lonn = next(n for n in ("lon", "longitude") if n in ds[v].dims)
        da = ds[v].sel(time=slice(f"{y0}-01-01", f"{y1}-12-31"))
        if da.sizes["time"] == 0:
            da = ds[v]
        n = da.sizes["time"]
        clim = da.groupby("time.month").mean("time", skipna=True).transpose("month", latn, lonn)
        A = np.asarray(clim.values, float)
        A = np.where(np.isfinite(A) & (A > 0) & (A < 100), A, np.nan)
        out = to_model(ds[latn].values, ds[lonn].values, A, m)
        print(f"chlorophyll: {n} months of {v} [{ds[v].attrs.get('units', '?')}] from {CHL_FILE}")
        ds.close()
        return np.where(m["wet"][None], out, np.nan)
    except Exception as e:                                                  # noqa: BLE001
        print(f"chlorophyll: could not read {CHL_FILE} ({type(e).__name__}: {e})"); return None


def read_woa(var, period, cache, surface=False):
    """World Ocean Atlas 2018 at 1 degree: (depth, lat, lon, field[depth, lat, lon]) or None. period 0 = annual, 1-12 = month."""
    folder, decade, code = WOA[var]
    name = f"woa18_{decade}_{code}{period:02d}_01.nc"
    path = os.path.join(cache, name.replace(".nc", "_surf.npz" if surface else ".npz"))
    if os.path.exists(path):
        z = np.load(path)
        return z["depth"], z["lat"], z["lon"], z["A"]
    local = os.path.join(WOA_DIR, name) if WOA_DIR else ""
    src = local if local and os.path.exists(local) else f"{WOA_BASE}/{folder}/{decade}/1.00/{name}"
    if src != local and not NETWORK["ok"]:
        return None
    err = None
    for attempt in range(2):
        try:
            import xarray as xr
            ds = xr.open_dataset(src, decode_times=False)
            da = ds[f"{code}_an"].isel(time=0)
            if surface:
                da = da.isel(depth=[0])
            A = np.asarray(da.transpose("depth", "lat", "lon").load().values, np.float32)
            depth, lat, lon = (np.asarray(ds[k].values, float) for k in ("depth", "lat", "lon"))
            ds.close()
            if var != "T":
                A = A * 1.025                                               # micromol per kg to mmol per m3
            depth = depth[:A.shape[0]]
            os.makedirs(cache, exist_ok=True)
            np.savez_compressed(path, depth=depth, lat=lat, lon=lon, A=A)
            print(f"atlas: {var} period {period:02d} from {src}")
            return depth, lat, lon, A
        except Exception as e:                                              # noqa: BLE001
            err = e
            time.sleep(3)
    if src != local:
        NETWORK["ok"] = False
        print(f"atlas: {src} could not be read ({type(err).__name__}); no further downloads are tried in this run")
    else:
        print(f"atlas: {src} could not be read ({type(err).__name__})")
    return None


def atlas_3d(var, m, cache):
    """Annual atlas field on the model grid and levels (nz, ny, nx), NaN where there are no data; and its source."""
    r = read_woa(var, 0, cache)
    if r is not None:
        depth, lat, lon, A = r
        A = to_model(lat, lon, A, m)
        zc = np.clip(m["zc"], depth[0], None)
        k1 = np.clip(np.searchsorted(depth, zc), 1, len(depth) - 1)
        w = ((zc - depth[k1 - 1]) / (depth[k1] - depth[k1 - 1]))[:, None, None]
        out = A[k1 - 1] * (1 - w) + A[k1] * w
        out[m["zc"] > depth[-1]] = np.nan
        return np.where(m["wet3"], out, np.nan), "World Ocean Atlas 2018"
    for p in (os.path.join(NUMPY_MODEL, "output", "woa_glob_1deg.npz"), os.path.join(OUT, "woa_glob_1deg.npz"),
              *glob.glob(os.path.join(OUT, "*", "woa_glob_1deg.npz"))):
        if os.path.exists(p):
            z = np.load(p)
            if var in z.files and z[var].shape[1:] == m["wet"].shape:
                zs, A = np.asarray(z["zc"], float), np.asarray(z[var], float)
                zc = np.clip(m["zc"], zs[0], zs[-1])
                k1 = np.clip(np.searchsorted(zs, zc), 1, len(zs) - 1)
                w = ((zc - zs[k1 - 1]) / (zs[k1] - zs[k1 - 1]))[:, None, None]
                out = A[k1 - 1] * (1 - w) + A[k1] * w
                out[m["zc"] > zs[-1]] = np.nan
                print(f"atlas: {var} from the model's cache {p} (to {zs[-1]:.0f} m)")
                return np.where(m["wet3"], out, np.nan), "World Ocean Atlas 2018 (model cache, to 2,000 m)"
    return None, ""


def atlas_surface(var, m, cache, monthly):
    """(ny, nx) annual or (12, ny, nx) monthly surface field of the atlas on the model grid, or None."""
    out = []
    for p in (range(1, 13) if monthly else [0]):
        r = read_woa(var, p, cache, surface=True)
        if r is None:
            return None
        out.append(np.where(m["wet"], to_model(r[1], r[2], r[3][0], m), np.nan))
    return np.stack(out) if monthly else out[0]


def stats(mod, obs, w):
    ok = np.isfinite(mod) & np.isfinite(obs) & (w > 0)
    if ok.sum() < 3:
        return dict(n=int(ok.sum()), bias=np.nan, rmse=np.nan, r=np.nan, sd_obs=np.nan)
    a, b, ww = mod[ok], obs[ok], w[ok] / w[ok].sum()
    ma, mb = (ww * a).sum(), (ww * b).sum()
    va, vb = (ww * (a - ma) ** 2).sum(), (ww * (b - mb) ** 2).sum()
    r = (ww * (a - ma) * (b - mb)).sum() / np.sqrt(va * vb) if va > 0 and vb > 0 else np.nan
    return dict(n=int(ok.sum()), bias=float(ma - mb), rmse=float(np.sqrt((ww * (a - b) ** 2).sum())), r=float(r), sd_obs=float(np.sqrt(vb)))


# --------------------------------------------------------------------------------------------------------------- figures
def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=400 if ext == "png" else 300)
    plt.close(fig)
    print(f"wrote {os.path.join(out, name + '.png')}")


def fig_maps(m, obs, out, tag, rows_csv):
    lon_e = np.concatenate([[m["lon"][0] - 0.5 * (m["lon"][1] - m["lon"][0])], 0.5 * (m["lon"][1:] + m["lon"][:-1]),
                            [m["lon"][-1] + 0.5 * (m["lon"][-1] - m["lon"][-2])]])
    lat_e = np.concatenate([[m["lat"][0] - 0.5 * (m["lat"][1] - m["lat"][0])], 0.5 * (m["lat"][1:] + m["lat"][:-1]),
                            [m["lat"][-1] + 0.5 * (m["lat"][-1] - m["lat"][-2])]])
    land = np.where(m["wet"], np.nan, 1.0)
    sst = m["mon"]["SST"].mean((0, 1)); o2 = m["mon"]["O2_surf"].mean((0, 1)); chl_mon = m["mon"]["chl_surf"].mean(0)
    if obs["chl"] is not None:                         # sample the model in the months the satellite saw each cell
        seen = np.isfinite(obs["chl"])
        with np.errstate(invalid="ignore"):
            chl = np.where(seen.any(0), np.where(seen, chl_mon, 0).sum(0) / np.maximum(seen.sum(0), 1), np.nan)
            chl_o = np.where(seen.any(0), np.nansum(obs["chl"], 0) / np.maximum(seen.sum(0), 1), np.nan)
    else:
        chl, chl_o = chl_mon.mean(0), None
    spec = [("Sea surface temperature", "°C", sst, obs["sst"], "Oranges", Normalize(-2, 30), 3.0, False,
             "Sea surface temperature (CESM2)", "World Ocean Atlas", "Model minus atlas"),
            ("Surface oxygen", "mmol m$^{-3}$", o2, obs["o2"], "Blues", Normalize(190, 370), 30.0, False,
             "Surface oxygen, model", "World Ocean Atlas", "Model minus atlas"),
            ("Surface chlorophyll", "mg m$^{-3}$", chl, chl_o, "Greens", LogNorm(0.03, 3.0), 1.0, True,
             "Surface chlorophyll, model", "OC-CCI satellite", "Model divided by satellite")]
    fig = plt.figure(figsize=(180 / 25.4, 112 / 25.4))
    x0, wmap, gap, cb = 0.045, 0.268, 0.012, 0.008
    xs = [x0, x0 + wmap + gap, x0 + 2 * (wmap + gap) + 0.062]
    for r, (title, unit, mod, ob, cmap, norm, dlim, logd, src_m, src_o, src_d) in enumerate(spec):
        y = 0.715 - r * 0.3
        mod = np.where(m["wet"], mod, np.nan)
        panels = [(mod, src_m), (ob, src_o)]
        for c, (fld, ttl) in enumerate(panels):
            ax = fig.add_axes([xs[c], y, wmap, 0.225]); ax.set_facecolor("white")
            ax.pcolormesh(lon_e, lat_e, land, cmap="Greys", vmin=0, vmax=5, rasterized=True)
            if fld is not None:
                im = ax.pcolormesh(lon_e, lat_e, fld, cmap=cmap, norm=norm, rasterized=True)
            else:
                ax.text(0.5, 0.5, "observations not available", transform=ax.transAxes, ha="center", va="center", color=MUTED)
            ax.set_title(("(%s) " % "abcdefghi"[3 * r + c]) + ttl, loc="left", fontsize=7, fontweight="bold", pad=3)
            decorate(ax, lon_e, lat_e, left=(c == 0), bottom=(r == 2))
            if c == 0:
                im0 = ax.pcolormesh(lon_e, lat_e, mod, cmap=cmap, norm=norm, rasterized=True)
        cax = fig.add_axes([xs[1] + wmap + 0.006, y, cb, 0.225])
        cbar = fig.colorbar(im0, cax=cax); cbar.outline.set_visible(False); cbar.ax.tick_params(length=2, labelsize=6.4)
        cbar.set_label(unit, fontsize=6.4, labelpad=2)
        if isinstance(norm, LogNorm):
            cbar.set_ticks([0.03, 0.1, 0.3, 1, 3]); cbar.set_ticklabels(["0.03", "0.1", "0.3", "1", "3"])
        ax = fig.add_axes([xs[2], y, wmap, 0.225]); ax.set_facecolor("white")
        ax.pcolormesh(lon_e, lat_e, land, cmap="Greys", vmin=0, vmax=5, rasterized=True)
        decorate(ax, lon_e, lat_e, left=False, bottom=(r == 2))
        ax.set_title("(%s) %s" % ("abcdefghi"[3 * r + 2], src_d), loc="left", fontsize=7, fontweight="bold", pad=3)
        if ob is None:
            ax.text(0.5, 0.5, "observations not available", transform=ax.transAxes, ha="center", va="center", color=MUTED)
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            dif = np.log10(mod / ob) if logd else mod - ob
        im = ax.pcolormesh(lon_e, lat_e, dif, cmap="RdBu_r", norm=Normalize(-dlim, dlim), rasterized=True)
        cax = fig.add_axes([xs[2] + wmap + 0.006, y, cb, 0.225])
        cbar = fig.colorbar(im, cax=cax, extend="both"); cbar.outline.set_visible(False); cbar.ax.tick_params(length=2, labelsize=6.4)
        if logd:
            cbar.set_ticks(np.log10([0.1, 0.3, 1, 3, 10])); cbar.set_ticklabels(["0.1", "0.3", "1", "3", "10"]); cbar.set_label("ratio", fontsize=6.4, labelpad=2)
            s = stats(np.log10(mod), np.log10(ob), m["area"]); sl = stats(mod, ob, m["area"])
            note = f"median ratio {10 ** np.nanmedian(dif):.2f}, RMSE {sl['rmse']:.2f} {unit}, r {s['r']:.2f} (of log)"
            rows_csv.append((title, "annual mean, map", sl["bias"], sl["rmse"], s["r"], sl["n"], "correlation of log10 fields"))
        else:
            cbar.set_label(unit, fontsize=6.4, labelpad=2)
            s = stats(mod, ob, m["area"])
            note = f"bias {s['bias']:+.2f}, RMSE {s['rmse']:.2f} {unit}, r {s['r']:.3f}"
            rows_csv.append((title, "annual mean, map", s["bias"], s["rmse"], s["r"], s["n"], ""))
        ax.text(0.5, -0.07 if r < 2 else -0.24, note, transform=ax.transAxes, ha="center", va="top", fontsize=6.6, color=INK)
        print(f"{title:<26s} {note}")
    save(fig, out, f"fig_{tag}_maps")


def decorate(ax, lon_e, lat_e, left, bottom):
    ax.set_xlim(lon_e[0], lon_e[-1]); ax.set_ylim(lat_e[0], lat_e[-1])
    ax.set_xticks([60, 120, 180, 240, 300]); ax.set_yticks([-60, -30, 0, 30, 60])
    ax.set_xticklabels(["60°E", "120°E", "180°", "120°W", "60°W"] if bottom else [], fontsize=6.4)
    ax.set_yticklabels(["60°S", "30°S", "0°", "30°N", "60°N"] if left else [], fontsize=6.4)
    for s in ax.spines.values():
        s.set_linewidth(0.5)


def fig_profiles(m, atlas, out, tag, rows_csv):
    zc, area3 = m["zc"], np.broadcast_to(m["area"], m["wet3"].shape)
    prof = {}
    for var, *_ in TRACERS:
        ob, src = atlas.get(var, (None, ""))
        if ob is None:
            continue
        mod = np.where(m["wet3"], m["d3"][var], np.nan)
        st = [stats(mod[k], ob[k], area3[k]) for k in range(len(zc))]
        both = np.isfinite(mod) & np.isfinite(ob)
        wsum = np.where(both, area3, 0).sum((1, 2))
        with np.errstate(invalid="ignore", divide="ignore"):
            mm = np.where(both, mod * area3, 0).sum((1, 2)) / wsum
            mo = np.where(both, ob * area3, 0).sum((1, 2)) / wsum
        prof[var] = dict(st=st, mean_m=mm, mean_o=mo, src=src, ok=np.array([s["n"] >= 50 for s in st]))
        for k in range(len(zc)):
            if prof[var]["ok"][k]:
                rows_csv.append((var, f"{zc[k]:.0f} m", st[k]["bias"], st[k]["rmse"], st[k]["r"], st[k]["n"], "state at the end of each year"))
    if not prof:
        print("profiles: no atlas fields, figure skipped"); return
    zmax = max(zc[p["ok"]].max() for p in prof.values())
    fig, axes = plt.subplots(1, 4, figsize=(180 / 25.4, 92 / 25.4), sharey=True,
                             gridspec_kw=dict(left=0.075, right=0.985, top=0.86, bottom=0.13, wspace=0.14))
    fwd, inv = (lambda z: np.sqrt(np.maximum(z, 0))), (lambda s: s ** 2)
    for ax in axes:
        ax.set_yscale("function", functions=(fwd, inv))
        ax.set_ylim(min(zmax * 1.02, 5400), 0)
        ax.set_yticks([t for t in (0, 100, 250, 500, 1000, 2000, 3000, 4000, 5000) if t <= zmax * 1.02])
        ax.yaxis.grid(True, color=GRID, lw=0.4); ax.xaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("depth (m)")
    axes[0].set_yticklabels([f"{t:,}" for t in axes[0].get_yticks()])
    if "O2" in prof:
        p = prof["O2"]; ok = p["ok"]
        axes[0].plot(p["mean_o"][ok], zc[ok], color=C_OBS, lw=1.3, marker="o", ms=2.2, label="World Ocean Atlas")
        axes[0].plot(p["mean_m"][ok], zc[ok], color=C_MODEL, lw=1.5, label="Model")
        axes[0].legend(frameon=False, fontsize=6.6, loc="lower left", handlelength=1.6)
        axes[0].set_xlabel("oxygen (mmol m$^{-3}$)")
        axes[1].axvline(0, color=MUTED, lw=0.7)
        axes[1].plot(np.array([s["bias"] for s in p["st"]])[ok], zc[ok], color=C_MODEL, lw=1.5, label="Mean bias")
        axes[1].plot(np.array([s["rmse"] for s in p["st"]])[ok], zc[ok], color=C_MODEL, lw=1.3, ls=(0, (4, 2)), label="RMSE")
        axes[1].legend(frameon=False, fontsize=6.6, loc="lower left", handlelength=2.0)
        axes[1].set_xlabel("model minus atlas (mmol m$^{-3}$)")
    for var, label, col, ls in TRACERS:
        if var not in prof:
            continue
        p = prof[var]; ok = p["ok"]
        axes[2].plot(np.array([s["r"] for s in p["st"]])[ok], zc[ok], color=col, ls=ls, lw=1.4, label=label)
        with np.errstate(invalid="ignore", divide="ignore"):
            axes[3].plot((np.array([s["rmse"] for s in p["st"]]) / np.array([s["sd_obs"] for s in p["st"]]))[ok], zc[ok],
                         color=col, ls=ls, lw=1.4, label=label)
    axes[2].set_xlim(min(0.0, axes[2].get_xlim()[0]), 1.0); axes[2].set_xlabel("correlation with the atlas")
    axes[2].legend(frameon=False, fontsize=6.6, loc="lower left", handlelength=2.4)
    axes[3].axvline(1, color=MUTED, lw=0.7, ls=(0, (4, 3)))
    axes[3].set_xlim(0, min(3.0, max(1.5, axes[3].get_xlim()[1]))); axes[3].set_xlabel("RMSE / standard deviation of the atlas")
    for ax, t in zip(axes, ("(a) Mean oxygen", "(b) Oxygen bias and RMSE", "(c) Pattern correlation", "(d) RMSE relative to spread")):
        ax.set_title(t, loc="left", fontsize=7.6, fontweight="bold", pad=4)
    save(fig, out, f"fig_{tag}_profiles")
    for var in prof:
        p = prof[var]; sel = [np.abs(zc - d).argmin() for d in (100, 500, 1000, 2000, 4000) if d <= zmax]
        print(f"{var:<5s} " + "  ".join(f"{zc[k]:.0f} m: bias {p['st'][k]['bias']:+.1f} rmse {p['st'][k]['rmse']:.1f} r {p['st'][k]['r']:.2f}" for k in sel))


def fig_seasonal(m, obs, out, tag, rows_csv):
    rows = [("chl_surf", "Chlorophyll (mg m$^{-3}$)", obs["chl"], "OC-CCI satellite"),
            ("O2_surf", "Oxygen (mmol m$^{-3}$)", obs["o2_mon"], "World Ocean Atlas"),
            ("SST", "Temperature (°C)", obs["sst_mon"], "World Ocean Atlas")]
    fig, axes = plt.subplots(3, 5, figsize=(180 / 25.4, 118 / 25.4), sharex=True,
                             gridspec_kw=dict(left=0.07, right=0.99, top=0.9, bottom=0.07, wspace=0.34, hspace=0.2))
    x = np.arange(12)
    for r, (key, ylab, ob, src) in enumerate(rows):
        for c, (band, la0, la1) in enumerate(BANDS):
            ax = axes[r, c]
            sel = (m["lat"][:, None] >= la0) & (m["lat"][:, None] <= la1) & m["wet"]
            w = np.where(sel, m["area"], 0.0)
            mod = m["mon"][key]                                             # (years, 12, ny, nx)
            mask = np.isfinite(ob) & (w[None] > 0) if ob is not None else np.broadcast_to(w[None] > 0, mod.shape[1:])
            ww = np.where(mask, w[None], 0.0)                               # (12, ny, nx): the model is sampled where there are data
            with np.errstate(invalid="ignore", divide="ignore"):
                ym = (np.where(mask[None], mod, 0) * ww[None]).sum((2, 3)) / ww.sum((1, 2))[None]      # (years, 12)
                yo = (np.where(mask, ob, 0) * ww).sum((1, 2)) / ww.sum((1, 2)) if ob is not None else None
            few = ww.sum((1, 2)) < 0.2 * w.sum()                           # months with too little coverage (polar night)
            ym[:, few] = np.nan
            ax.fill_between(x, np.nanmin(ym, 0), np.nanmax(ym, 0), color=C_MODEL, alpha=0.18, lw=0)
            ax.plot(x, np.nanmean(ym, 0), color=C_MODEL, lw=1.5, label="Model, mean and range of the years")
            if yo is not None:
                yo = np.where(few, np.nan, yo)
                ax.plot(x, yo, color=C_OBS, lw=1.1, marker="o", ms=2.6, label="Observations")
                ok = np.isfinite(yo) & np.isfinite(np.nanmean(ym, 0))
                if ok.sum() >= 4:
                    a, b = np.nanmean(ym, 0)[ok], yo[ok]
                    rr = np.corrcoef(a, b)[0, 1] if a.std() > 0 and b.std() > 0 else np.nan
                    ax.text(0.97, 0.95, f"r {rr:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=6.4, color=MUTED)
                    rows_csv.append((key, f"seasonal cycle, {band}", float(np.mean(a - b)), float(np.sqrt(np.mean((a - b) ** 2))), float(rr), int(ok.sum()),
                                     "twelve monthly means"))
            ax.set_xticks(x); ax.set_xticklabels(list(MONTHS), fontsize=6.2)
            ax.tick_params(axis="x", length=0); ax.tick_params(axis="y", labelsize=6.4)
            ax.yaxis.grid(True, color=GRID, lw=0.4); ax.set_axisbelow(True)
            ax.margins(y=0.18)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            if r == 0:
                ax.set_title(band, fontsize=7.4, fontweight="bold", pad=4)
            if c == 0:
                ax.set_ylabel(ylab)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, fontsize=7, bbox_to_anchor=(0.53, 1.0), handlelength=1.8)
    save(fig, out, f"fig_{tag}_seasonal")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="full4"); ap.add_argument("--y0", type=int, default=2003); ap.add_argument("--y1", type=int, default=2014)
    ap.add_argument("--out", default=os.path.join(OUT, "figures"))
    a = ap.parse_args()
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    os.makedirs(a.out, exist_ok=True)
    cache = os.path.join(OUT, "obs_cache")
    m = load_model(a.tag, a.y0, a.y1)
    obs = dict(chl=read_chl(m, a.y0, a.y1), sst=atlas_surface("T", m, cache, False), o2=atlas_surface("O2", m, cache, False),
               sst_mon=atlas_surface("T", m, cache, True), o2_mon=atlas_surface("O2", m, cache, True))
    atlas = {v: atlas_3d(v, m, cache) for v, *_ in TRACERS}
    if obs["o2"] is None and atlas["O2"][0] is not None:
        obs["o2"] = atlas["O2"][0][0]                                       # top level of the fallback
    rows = []
    fig_maps(m, obs, a.out, a.tag, rows)
    fig_profiles(m, atlas, a.out, a.tag, rows)
    fig_seasonal(m, obs, a.out, a.tag, rows)
    p = os.path.join(a.out, f"fig_{a.tag}_stats.csv")
    with open(p, "w") as f:
        f.write("quantity,where,bias,rmse,correlation,cells,note\n")
        for q, wh, b, e, r, n, note in rows:
            f.write(f"\"{q}\",\"{wh}\",{b:.4f},{e:.4f},{r:.4f},{n},\"{note}\"\n")
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
