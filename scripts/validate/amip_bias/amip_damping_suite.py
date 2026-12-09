#!/usr/bin/env python3
"""Damping diagnostics: is a run's small-scale flow realistic, or grid-scale noise?

Three offline diagnostics for one legoESM MPAS run, each as model / reference /
difference, written to OUT/damping_*.png, OUT/damping_summary.json and
OUT/damping_arrays.json (format: compare_page/DATA_SPEC_damping.txt).

    amip_damping_suite.py --ref-only --cache CACHE.npz          # ERA5 + controls, once
    amip_damping_suite.py --run RUN_DIR --out OUT --cache CACHE.npz
    amip_damping_suite.py --collect OUT_ROOT main pert ah0 ...  # table of numbers

1. spectrum  kinetic-energy spectra (rotational + divergent) at 250 and 500 hPa
   from the instantaneous 5-day checkpoints, against ERA5 1979 00 UTC analyses on
   the SAME dates.  The model path is the one of amip_validation_suite.sec_spectra:
   vorticity at mesh vertices / divergence at mesh cells -> 3-point inverse-distance
   interpolation to the T``nmax`` Gaussian grid -> spherical-harmonic analysis ->
   ``ke_spectrum``.  ERA5 (0.5 deg) is first averaged onto the same mesh vertices /
   cells ("ERA5 on mesh") and then takes exactly that path; a second ERA5 curve
   ("ERA5 direct") averages 0.5 deg onto the Gaussian grid points without the mesh.
2. noise     500 hPa omega and divergence on the native mesh: a representative
   snapshot and the snapshot standard deviation of the grid-scale residual, plus
   the grid-scale variance fraction F (``noise_fraction``) and the structure-function
   exponent of gridscale_speckle.structure_slope; annual precipitation over steep
   terrain against GPCP.
3. stationary  500 hPa height minus its zonal mean, DJF and JJA of 1979, against
   ERA5 1979 monthly means: pattern correlation and amplitude ratio per hemisphere.

The probe prints numbers only, no verdict.
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import pathlib
import re
import time
import warnings

import numpy as np

from legoesm import constants

_DIR = pathlib.Path(__file__).resolve().parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _DIR / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


avs = _load("amip_validation_suite")        # ke_spectrum, Run, era5_1979, ref_clim, season, wmean, rnd
ass = _load("amip_stratosphere_suite")      # interp_columns
gsp = _load("gridscale_speckle")            # ring_pairs, structure_slope

ERA5_DYN = "/work/bb1596/b309178/diffESM/amip_runs/laplcheck_1125/dyn/era5"
LEVELS_PA = (25000.0, 50000.0)
DAY0 = np.datetime64("1979-01-01")
REP_DAY = 200                       # representative snapshot for the maps (1979-07-20 00 UTC)
EFF_FRAC = 0.5                      # effective resolution: E_model / E_ERA5direct first falls below this
EFF_NMIN = 10
UPTURN_SLOPE = -5.0 / 3.0           # last-octave slope shallower than this = upturn
BAND = (20, 40)                     # band for the model / ERA5 energy ratio
OROG_MIN_M = 500.0                  # terrain-box cells must be higher than this
TERRAIN_BOXES = {                   # (lat_lo, lat_hi, lon_lo, lon_hi), lon in 0..360
    "Andes": (-45.0, 10.0, 280.0, 295.0),
    "Himalaya-Tibet": (25.0, 40.0, 70.0, 105.0),
    "Rockies": (30.0, 60.0, 235.0, 255.0),
    "Greenland": (60.0, 83.0, 300.0, 340.0),
    "Antarctic margin": (-80.0, -60.0, 0.0, 360.0),
}


def warn(msg):
    print(f"WARNING: {msg}", flush=True)


# ------------------------------------------------------------ metrics ----
def neighbour_table(mesh):
    """(cellsOnCell (maxEdges, nCells) with -1 padding, number of neighbours per cell)."""
    con = np.asarray(mesh.cellsOnCell)
    if con.shape[1] < con.shape[0]:
        raise SystemExit(f"cellsOnCell is {con.shape}; expected (maxEdges, nCells)")
    n = (con >= 0).sum(axis=0)
    ne = np.asarray(mesh.nEdgesOnCell)
    if not np.array_equal(n, ne):
        raise SystemExit("valid cellsOnCell entries disagree with nEdgesOnCell")
    return con, n


def grid_residual(f, con, n):
    """f minus the plain mean of its neighbours; NaN where the cell or any neighbour is NaN."""
    f = np.asarray(f, float)
    safe = np.maximum(con, 0)
    nb = np.where(con >= 0, f[safe], 0.0)
    return f - nb.sum(axis=0) / n


def noise_fraction(f, con, n, area):
    """Grid-scale variance fraction F of a per-cell field.

    r = f - mean(neighbours).  For cell-to-cell uncorrelated noise of variance s^2,
    E[r_i^2] = s^2 (1 + 1/N_i), so
        F = sum_i A_i r_i^2 / sum_i A_i (1 + 1/N_i) (f_i - fbar)^2
    is ~1 for pure cell-scale noise, ~0 for a field smooth on the cell scale
    (r ~ dx^2 Laplacian), and Vn / (Vs + Vn) for smooth (Vs) plus noise (Vn).
    Cells that are NaN or have a NaN neighbour are left out of both sums.
    """
    f = np.asarray(f, float)
    r = grid_residual(f, con, n)
    ok = np.isfinite(r)
    if ok.sum() < 0.5 * f.size:
        raise SystemExit(f"noise_fraction: only {ok.sum()} of {f.size} cells valid")
    w = np.asarray(area, float)[ok]
    fbar = np.sum(w * f[ok]) / w.sum()
    den = np.sum(w * (1.0 + 1.0 / n[ok]) * (f[ok] - fbar) ** 2)
    return float(np.sum(w * r[ok] ** 2) / den)


def speckle_slope(f, mesh, pairs1, pairs2):
    """gridscale_speckle.structure_slope over the pairs whose two cells are both finite."""
    f = np.asarray(f, float)
    p1 = pairs1[:, np.isfinite(f[pairs1]).all(axis=0)]
    p2 = pairs2[:, np.isfinite(f[pairs2]).all(axis=0)]
    return gsp.structure_slope(np.nan_to_num(f), mesh, p1, p2)[0]


def synthetic_controls(mesh, seed=0):
    """F and the structure exponent on fields with known answers (cell-scale noise -> F 1)."""
    con, n = neighbour_table(mesh)
    area = np.asarray(mesh.areaCell, float)
    lat = np.asarray(mesh.latCell, float)
    lon = np.asarray(mesh.lonCell, float)
    dx = float(np.sqrt(area.mean()))
    rng = np.random.default_rng(seed)
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    dist = constants.R_earth * np.arccos(np.clip(xyz @ np.array([0.5, 0.5, np.sqrt(0.5)]), -1, 1))

    def unit(x):
        x = x - np.sum(area * x) / area.sum()
        return x / np.sqrt(np.sum(area * x ** 2) / area.sum())

    smooth = unit(np.cos(lat) ** 10 * np.cos(10 * lon))      # sectoral harmonic l = m = 10
    noise = unit(rng.standard_normal(lat.size))
    fields = {
        "wave_l2 (expect ~0)": unit(np.cos(lat) ** 2 * np.cos(2 * lon)),
        "wave_l10 (expect ~0)": smooth,
        "cell_noise (expect ~1)": noise,
        "mix_0.3_noise (expect ~0.30)": np.sqrt(0.7) * smooth + np.sqrt(0.3) * noise,
        "mix_0.1_noise (expect ~0.10)": np.sqrt(0.9) * smooth + np.sqrt(0.1) * noise,
        "gauss_bump_sigma_2dx (sharp smooth)": np.exp(-0.5 * (dist / (2 * dx)) ** 2),
        "gauss_bump_sigma_1dx (sharp smooth)": np.exp(-0.5 * (dist / dx) ** 2),
        "tanh_front_width_1dx (sharp smooth)": np.tanh(constants.R_earth * lat / dx),
    }
    p1, p2 = gsp.ring_pairs(mesh)
    out = {}
    for k, f in fields.items():
        out[k] = {"F": noise_fraction(f, con, n, area), "structure_exponent": speckle_slope(f, mesh, p1, p2)}
    out["mesh_dx_km"] = dx / 1e3
    return out


def operator_checks(mesh):
    """Sign / scale check of the mesh divergence and curl on analytic winds.

    v = cos(lat) northward: div = -2 sin(lat) / a.   u = cos(lat) eastward: vort = 2 sin(lat) / a.
    Returns the regression slope (numerical on analytic) and correlation for each; ~1, ~1 expected.
    """
    from legoesm.core.operators_voronoi import curl_vertex, divergence_cell
    a = constants.R_earth
    le, ang = np.asarray(mesh.latEdge, float), np.asarray(mesh.angleEdge, float)
    vn = np.cos(le) * np.sin(ang)                 # normal component of (0, cos lat)
    un = np.cos(le) * np.cos(ang)                 # normal component of (cos lat, 0)
    d = np.asarray(divergence_cell(vn, mesh))
    da = -2.0 * np.sin(np.asarray(mesh.latCell)) / a
    z = np.asarray(curl_vertex(un, mesh))
    za = 2.0 * np.sin(np.asarray(mesh.latVertex)) / a
    return {"div_slope": float(np.dot(d, da) / np.dot(da, da)), "div_corr": float(np.corrcoef(d, da)[0, 1]),
            "vort_slope": float(np.dot(z, za) / np.dot(za, za)), "vort_corr": float(np.corrcoef(z, za)[0, 1])}


def stationary_stats(m, o, lat):
    """Eddy (zonal-mean removed) pattern correlation and amplitude ratio per hemisphere, cos-lat weighted.

    m, o: (lat, lon).  Returns {"NH": (r, a), "SH": (r, a)}; r uncentred over the eddy fields,
    a = sqrt(sum w m'^2 / sum w o'^2).  The equator row (if any) belongs to neither hemisphere.
    """
    me = m - m.mean(axis=-1, keepdims=True)
    oe = o - o.mean(axis=-1, keepdims=True)
    w = np.broadcast_to(np.cos(np.deg2rad(lat))[:, None], m.shape)
    out = {}
    for h, sel in (("NH", lat > 0), ("SH", lat < 0)):
        ww, a, b = w[sel], me[sel], oe[sel]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            raise SystemExit(f"stationary_stats: non-finite values in {h}")
        r = np.sum(ww * a * b) / np.sqrt(np.sum(ww * a * a) * np.sum(ww * b * b))
        out[h] = (float(r), float(np.sqrt(np.sum(ww * a * a) / np.sum(ww * b * b))))
    return out


def loglog_slope(n, e, lo, hi):
    s = (n >= lo) & (n <= hi) & (e > 0)
    if s.sum() < 4:
        raise SystemExit(f"slope over n {lo}-{hi}: only {s.sum()} points")
    return float(np.polyfit(np.log(n[s]), np.log(e[s]), 1)[0])


def effective_n(n, e, eref, frac=EFF_FRAC, nmin=EFF_NMIN):
    """First n >= nmin where e / eref < frac; None if it never does within n."""
    s = (n >= nmin) & (eref > 0)
    hit = np.nonzero(s & (e < frac * np.where(eref > 0, eref, np.inf)))[0]
    return int(n[hit[0]]) if hit.size else None


def band_ratio(n, e, eref, lo=BAND[0], hi=BAND[1]):
    s = (n >= lo) & (n <= hi)
    return float(np.exp(np.mean(np.log(e[s] / eref[s]))))


# --------------------------------------------------------- mesh / grids ----
class Geometry:
    """Mesh, vertical grid, Gaussian grid and the interpolation weights, built once."""

    def __init__(self, nc, nmax):
        import jax
        jax.config.update("jax_enable_x64", True)
        from legoesm.core.operators_voronoi import curl_vertex_3d, divergence_cell_3d
        from legoesm.grids import gaussian as gs
        from legoesm.grids.vertical import make_cam6_l32_levels
        from legoesm.grids.voronoi import create_voronoi_mesh
        from scipy.spatial import cKDTree
        level = int(round(np.log((nc - 2) / 10) / np.log(4)))
        t0 = time.time()
        self.mesh = create_voronoi_mesh(level)
        print(f"mesh level {level}: {time.time() - t0:.0f} s", flush=True)
        if np.asarray(self.mesh.areaCell).size != nc:
            raise SystemExit("mesh size does not match the checkpoint")
        self.div3 = jax.jit(lambda u: divergence_cell_3d(u, self.mesh))
        self.curl3 = jax.jit(lambda u: curl_vertex_3d(u, self.mesh))
        vg = make_cam6_l32_levels()
        self.A, self.B, self.p0 = np.asarray(vg.A_half, float), np.asarray(vg.B_half, float), float(vg.p_ref)
        self.gs = gs
        self.grid = gs.create_gaussian_grid(nmax)
        g = self.grid
        self.glat, self.glon = np.asarray(g.lat2d).ravel(), np.asarray(g.lon2d).ravel()
        self.tgt = xyz(self.glat, self.glon)
        m = self.mesh
        self.lat_c, self.lon_c = np.asarray(m.latCell, float), np.asarray(m.lonCell, float)
        self.lat_v, self.lon_v = np.asarray(m.latVertex, float), np.asarray(m.lonVertex, float)
        self.area = np.asarray(m.areaCell, float)
        self.tree_c = cKDTree(xyz(self.lat_c, self.lon_c))
        self.tree_v = cKDTree(xyz(self.lat_v, self.lon_v))
        self.tree_g = cKDTree(self.tgt)
        # same 3-point inverse-distance weights as amip_validation_suite.sec_spectra
        self.iv, self.wv = self._idw(self.tree_v)
        self.ic, self.wc = self._idw(self.tree_c)
        c1, c2 = np.asarray(m.cellsOnEdge)
        self.c1, self.c2 = c1, c2
        self.con, self.nnb = neighbour_table(m)
        self.dx = float(np.sqrt(self.area.mean()))
        self.n_mesh = 2 * np.pi * constants.R_earth / (2 * self.dx)
        plat, plon = np.meshgrid(np.deg2rad(np.arange(-89.5, 90, 1.0)), np.deg2rad(np.arange(0.5, 360, 1.0)), indexing="ij")
        self.plot_lat, self.plot_lon = np.rad2deg(plat[:, 0]), np.rad2deg(plon[0])
        self.plot_idx = self.tree_c.query(xyz(plat.ravel(), plon.ravel()))[1].reshape(plat.shape)

    def _idw(self, tree):
        d, i = tree.query(self.tgt, k=3)
        w = 1.0 / np.maximum(d, 1e-12)
        return i, w / w.sum(1, keepdims=True)

    def spectrum(self, vort_v, div_c):
        g = self.grid
        zg = (vort_v[self.iv] * self.wv).sum(1).reshape(g.n_lat, g.n_lon)
        dg = (div_c[self.ic] * self.wc).sum(1).reshape(g.n_lat, g.n_lon)
        return self.spectrum_gauss(zg, dg)

    def spectrum_gauss(self, zg, dg):
        n, er, ed, ratio = avs.ke_spectrum(self.grid, self.gs.sh_analysis(self.grid, zg), self.gs.sh_analysis(self.grid, dg))
        return n, er, ed, ratio

    def to_plot(self, f_cell):
        return np.asarray(f_cell)[self.plot_idx]


def xyz(la, lo):
    la, lo = np.asarray(la, float), np.asarray(lo, float)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def snapshot_days(run_dir, spinup, last):
    days = list(range(spinup + 5, last + 1, 5))
    if run_dir is not None:
        miss = [d for d in days if not (pathlib.Path(run_dir) / f"checkpoint_day_{d:04d}.npz").exists()]
        if miss:
            raise SystemExit(f"{run_dir}: missing checkpoints for days {miss}")
    return days


# ----------------------------------------------------------- model state ----
def model_snapshot(G, path):
    """Instantaneous fields of one checkpoint on the native mesh.

    Returns vort_{250,500} (vertices), div_{250,500} and omega500 (cells), with
    below500_cells (cells where 500 hPa lies below the lowest model mid level: NaN in
    omega500, masked from the noise numbers; the spectra fill those columns with the lowest level).
    """
    z = np.load(path)
    u = np.asarray(z["u"], float)
    ps = np.asarray(z["p_s"], float)
    vg = np.asarray(z["meta_vgrid"], float)
    if u.shape != (G.c1.size, G.A.size - 1) or ps.shape != (G.lat_c.size,):
        raise SystemExit(f"{path}: u {u.shape}, p_s {ps.shape} not (nEdges, nlev), (nCells,)")
    if not (np.allclose(vg[0], G.A) and np.allclose(vg[1], G.B)):
        raise SystemExit(f"{path}: checkpoint vertical grid differs from CAM6 L32")
    A, B, p0 = G.A, G.B, G.p0
    ps_e = 0.5 * (ps[G.c1] + ps[G.c2])
    pmid_e = 0.5 * ((A[1:] + A[:-1]) * p0 + (B[1:] + B[:-1]) * ps_e[:, None])
    pmid_c = 0.5 * ((A[1:] + A[:-1]) * p0 + (B[1:] + B[:-1]) * ps[:, None])
    targets = np.array(LEVELS_PA)
    ue = ass.interp_columns(u, pmid_e, targets)                 # NaN below the lowest mid level
    below_e = np.isnan(ue)
    ue = np.where(below_e, u[:, -1:], ue)
    out = {}
    vort = np.asarray(G.curl3(ue))
    div = np.asarray(G.div3(ue))
    for j, p in enumerate(LEVELS_PA):
        out[f"vort{int(p / 100)}"] = vort[:, j]
        out[f"div{int(p / 100)}"] = div[:, j]
    # omega at mid levels from continuity (hybrid coordinate, levels top -> bottom):
    # omega_k = B_k V.grad p_s - sum_{j<k} D_j - D_k / 2,  D_j = div(V_j dp_j)
    dpe = np.diff(A) * p0 + np.diff(B) * ps_e[:, None]
    D = np.asarray(G.div3(u * dpe))
    vgps = np.asarray(G.div3(u * ps_e[:, None])) - ps[:, None] * np.asarray(G.div3(u))
    bmid = 0.5 * (B[1:] + B[:-1])
    omega = bmid * vgps - (np.cumsum(D, axis=1) - 0.5 * D)
    om5 = ass.interp_columns(omega, pmid_c, np.array([50000.0]))[:, 0]
    below_c = np.isnan(om5)
    out["omega500"] = om5
    out["below500_cells"] = below_c
    out["below_edge_fraction"] = {int(p / 100): float(below_e[:, j].mean()) for j, p in enumerate(LEVELS_PA)}
    return out


# ------------------------------------------------------------------ ERA5 ----
class Era5:
    """ERA5 00 UTC analyses staged by laplcheck_1125/dyn/stage_era5.sbatch (0.5 deg)."""

    def __init__(self, root, G):
        import xarray as xr
        self.ds = {v: xr.open_dataset(pathlib.Path(root) / f"era5_{c}_00utc_1979.nc") for v, c in (("vo", 138), ("d", 155), ("w", 135))}
        d = self.ds["vo"]
        lat = np.deg2rad(np.asarray(d.lat, float))
        lon = np.deg2rad(np.asarray(d.lon, float))
        la, lo = np.meshgrid(lat, lon, indexing="ij")
        pts = xyz(la.ravel(), lo.ravel())
        self.w = np.cos(la.ravel())
        self.ic = G.tree_c.query(pts)[1]     # nearest generator = inside the Voronoi cell
        self.iv = G.tree_v.query(pts)[1]     # nearest vertex (approximates the dual triangle)
        self.ig = G.tree_g.query(pts)[1]     # nearest Gaussian-grid point
        self.G = G
        for k in ("c", "v", "g"):
            idx = getattr(self, "i" + k)
            nn = {"c": G.lat_c.size, "v": G.lat_v.size, "g": G.glat.size}[k]
            wsum = np.bincount(idx, weights=self.w, minlength=nn)
            if (wsum <= 0).any():
                raise SystemExit(f"ERA5 0.5 deg leaves {(wsum <= 0).sum()} target points ({k}) empty")
            setattr(self, "w" + k, wsum)

    def _bin(self, f, k):
        idx = getattr(self, "i" + k)
        return np.bincount(idx, weights=self.w * f.ravel(), minlength=getattr(self, "w" + k).size) / getattr(self, "w" + k)

    def field(self, var, day, plev):
        d = self.ds[var]
        name = [k for k in d.data_vars if k.lower() == var][0]
        t = DAY0 + np.timedelta64(day, "D")
        a = d[name].sel(time=t)
        lv = [c for c in a.dims if c not in ("lat", "lon")]
        if lv:
            pl = a[lv[0]]
            sc = 100.0 if float(pl.max()) < 2000 else 1.0
            a = a.sel({lv[0]: plev / sc})
        if abs(float((a.time - t) / np.timedelta64(1, "h"))) > 0.01:
            raise SystemExit(f"ERA5 {var}: no 00 UTC field for {t}")
        f = np.asarray(a, float)
        if not np.isfinite(f).all():
            raise SystemExit(f"ERA5 {var} {t}: non-finite values")
        return f

    def snapshot(self, day):
        out = {}
        for p in LEVELS_PA:
            L = int(p / 100)
            vo, dv = self.field("vo", day, p), self.field("d", day, p)
            out[f"vort{L}"] = self._bin(vo, "v")
            out[f"div{L}"] = self._bin(dv, "c")
            g = self.G.grid
            out[f"g_vort{L}"] = self._bin(vo, "g").reshape(g.n_lat, g.n_lon)
            out[f"g_div{L}"] = self._bin(dv, "g").reshape(g.n_lat, g.n_lon)
        out["omega500"] = self._bin(self.field("w", day, 50000.0), "c")
        return out


# -------------------------------------------------------- accumulation ----
def accumulate(G, days, get, below_mask_by_day=None, direct=False):
    """Mean spectra and noise numbers over the snapshots returned by get(day)."""
    p1, p2 = gsp.ring_pairs(G.mesh)
    acc = {}
    per = {"F_omega500": [], "F_div500": [], "p_omega500": [], "p_div500": []}
    rep = None
    sq = {"omega500": 0.0, "div500": 0.0}
    for d in days:
        s = get(d)
        mask = s.get("below500_cells") if below_mask_by_day is None else below_mask_by_day[d]
        for L in (250, 500):
            n, er, ed, ratio = G.spectrum(s[f"vort{L}"], s[f"div{L}"])
            acc.setdefault(f"rot{L}", []).append(er)
            acc.setdefault(f"div{L}", []).append(ed)
            acc.setdefault("parseval", []).append(ratio)
            if direct:
                n2, er2, ed2, _ = G.spectrum_gauss(s[f"g_vort{L}"], s[f"g_div{L}"])
                acc.setdefault(f"direct_rot{L}", []).append(er2)
                acc.setdefault(f"direct_div{L}", []).append(ed2)
        om = np.where(mask, np.nan, s["omega500"])
        dv = np.where(mask, np.nan, s["div500"])
        for key, f in (("omega500", om), ("div500", dv)):
            per[f"F_{key}"].append(noise_fraction(f, G.con, G.nnb, G.area))
            per[f"p_{key}"].append(speckle_slope(f, G.mesh, p1, p2))
            r = grid_residual(f, G.con, G.nnb)
            sq[key] = sq[key] + r ** 2
        if d == REP_DAY:
            rep = {"omega500": om, "div500": dv}
        print(f"  day {d}: F_omega500 {per['F_omega500'][-1]:.3f}  F_div500 {per['F_div500'][-1]:.3f}", flush=True)
    res = {k: np.mean(v, axis=0) for k, v in acc.items()}
    res["n"] = n
    res["res_std_omega500"] = np.sqrt(sq["omega500"] / len(days))
    res["res_std_div500"] = np.sqrt(sq["div500"] / len(days))
    res["rep"] = rep
    for k, v in per.items():
        res[k] = np.asarray(v)
    return res


def build_reference(args):
    days = snapshot_days(None, args.spinup_days, args.last_day)
    z0 = np.load(sorted(glob.glob(str(pathlib.Path(args.mask_run) / "checkpoint_day_*.npz")))[0])
    G = Geometry(z0["T"].shape[0], args.spectral_nmax)
    ctl = synthetic_controls(G.mesh)
    ops = operator_checks(G.mesh)
    print(json.dumps({"controls": ctl, "operator_checks": ops}, indent=1), flush=True)
    E = Era5(args.era5_dyn, G)
    # ERA5 is masked with the MAIN run's below-ground cells on each date (identical sampling)
    masks = {d: model_snapshot(G, pathlib.Path(args.mask_run) / f"checkpoint_day_{d:04d}.npz")["below500_cells"] for d in days}
    res = accumulate(G, days, E.snapshot, below_mask_by_day=masks, direct=True)
    flat = {k: v for k, v in res.items() if k != "rep"}
    flat.update({f"rep_{k}": v for k, v in res["rep"].items()})
    np.savez(args.cache, days=np.array(days), controls=json.dumps(ctl), operator_checks=json.dumps(ops),
             mask_run=str(args.mask_run), **flat)
    print(f"reference cache {args.cache}", flush=True)


# ------------------------------------------------------------- plotting ----
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_spectra(G, M, E, S, title, path):
    plt = _plt()
    n = M["n"]
    fig, axs = plt.subplots(2, 3, figsize=(17, 10))
    for i, L in enumerate((250, 500)):
        em = M[f"rot{L}"] + M[f"div{L}"]
        eo = E[f"rot{L}"] + E[f"div{L}"]
        ed = E[f"direct_rot{L}"] + E[f"direct_div{L}"]
        nn = np.arange(10, n.max() + 1, dtype=float)
        for j, curves in enumerate((((em, "total"), (M[f"rot{L}"], "rotational"), (M[f"div{L}"], "divergent")), ((eo, "on mesh, total"), (ed, "direct 0.5 deg, total"), (E[f"div{L}"], "on mesh, divergent")))):
            ax = axs[i, j]
            for c, l in curves:
                ax.loglog(n[1:], c[1:], label=l)
            ax.loglog(nn, curves[0][0][10] * (nn / 10) ** -3, "k--", lw=0.8, label="n^-3 reference slope")
            ax.axvline(G.n_mesh, color="r", lw=0.8, label=f"mesh 2dx, n={G.n_mesh:.0f}")
            ax.axvspan(G.n_mesh / 2, G.n_mesh, color="0.85", alpha=0.5, lw=0, label="last octave (slope fit)")
            key = "model" if j == 0 else "era5_mesh"
            ne = S[f"spec{L}_{key}_n_eff"]
            if ne is not None:
                ax.axvline(ne, color="g", lw=1.0, ls=":", label=f"effective resolution n={ne}")
            sl = S[f"spec{L}_{key}_tail_slope"]
            ax.set_title(f"{L} hPa {'legoESM' if j == 0 else 'ERA5 1979 00 UTC'}: last-octave slope {sl:.2f}"
                         + ("  UPTURN" if j == 0 and S[f"spec{L}_model_upturn"] else ""), fontsize=9)
            ax.set_ylim(1e-5, 3e2)
            ax.set_xlabel("total wavenumber n")
            ax.set_ylabel("KE per wavenumber [m2 s-2]")
            ax.legend(fontsize=7)
        ax = axs[i, 2]
        ax.semilogx(n[1:], (em / eo)[1:], label="legoESM / ERA5 on mesh (same path)")
        ax.semilogx(n[1:], (em / ed)[1:], label="legoESM / ERA5 direct")
        ax.semilogx(n[1:], (eo / ed)[1:], "k:", label="ERA5 on mesh / ERA5 direct")
        ax.axhline(1, color="k", lw=0.5)
        ax.axhline(EFF_FRAC, color="g", lw=0.8, ls="--", label=f"{EFF_FRAC} (effective-resolution threshold)")
        ax.axvline(G.n_mesh, color="r", lw=0.8)
        ax.set_ylim(0, 3)
        ax.set_title(f"{L} hPa ratio; band n{BAND[0]}-{BAND[1]} legoESM/ERA5-mesh {S[f'spec{L}_band_ratio_vs_era5_mesh']:.2f}", fontsize=9)
        ax.set_xlabel("total wavenumber n")
        ax.legend(fontsize=7)
    fig.suptitle(title + f"\nEffective resolution = first n>={EFF_NMIN} where E/E_ERA5direct < {EFF_FRAC}; "
                 f"UPTURN = last-octave slope (n {G.n_mesh / 2:.0f}-{G.n_mesh:.0f}) > {UPTURN_SLOPE:.2f}", fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def map_triples(G, rows, title, path):
    """rows: (label, model_cell, ref_cell, units, lim, cmap)."""
    plt = _plt()
    fig, axs = plt.subplots(len(rows), 3, figsize=(17, 3.3 * len(rows)), squeeze=False)
    w = np.cos(np.deg2rad(G.plot_lat))[:, None]
    for i, (lab, m, o, units, lim, cmap) in enumerate(rows):
        lo = -lim if cmap == "RdBu_r" else 0.0
        for j, (f, t) in enumerate(((m, "legoESM"), (o, "ERA5 1979 on mesh"), (None, "difference"))):
            ax = axs[i, j]
            g = G.to_plot(m - o) if f is None else G.to_plot(f)
            pc = ax.pcolormesh(G.plot_lon, G.plot_lat, g, cmap="RdBu_r" if f is None else cmap,
                               vmin=-lim if f is None else lo, vmax=lim, shading="auto")
            ok = np.isfinite(g)
            rms = np.sqrt(np.sum(np.where(ok, g, 0) ** 2 * w) / np.sum(w * ok))
            ax.set_title(f"{lab} {t}: area-weighted RMS {rms:.3g}", fontsize=8)
            fig.colorbar(pc, ax=ax, shrink=0.8, label=units)
    fig.suptitle(title, fontsize=10)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- run ----
def run_one(args):
    R = avs.Run(args.run)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    C = dict(np.load(args.cache, allow_pickle=False))
    days = [int(d) for d in C["days"]]
    snapshot_days(R.dir, args.spinup_days, args.last_day)
    if days != snapshot_days(None, args.spinup_days, args.last_day):
        raise SystemExit("cache dates differ from the requested dates")
    z0 = np.load(R.dir / f"checkpoint_day_{days[0]:04d}.npz")
    G = Geometry(z0["T"].shape[0], args.spectral_nmax)
    # instrument check: the regenerated mesh carries this run's orography
    orog = np.asarray(R.xr.open_dataset(R._file("fx", "orog")).orog, float)
    la, lo = np.meshgrid(np.deg2rad(R.lat), np.deg2rad(R.lon), indexing="ij")
    ph = np.asarray(z0["phis"], float)[G.tree_c.query(xyz(la.ravel(), lo.ravel()))[1]].reshape(orog.shape) / constants.g
    S = {"run": str(R.dir), "date_written": time.strftime("%Y-%m-%d %H:%M %Z"),
         "snapshot_days": days, "snapshot_dates": f"{DAY0 + np.timedelta64(days[0], 'D')} .. {DAY0 + np.timedelta64(days[-1], 'D')} every 5 days, 00 UTC",
         "n_snapshots": len(days), "mesh_dx_km": G.dx / 1e3, "mesh_2dx_wavenumber": G.n_mesh,
         "spectral_truncation": args.spectral_nmax, "mesh_orog_corr_with_cmor_orog": float(np.corrcoef(ph.ravel(), orog.ravel())[0, 1]),
         "noise_metric_controls": json.loads(str(C["controls"])), "operator_checks": json.loads(str(C["operator_checks"])),
         "era5_mask_run": str(C["mask_run"])}
    below = []

    def get(d):
        s = model_snapshot(G, R.dir / f"checkpoint_day_{d:04d}.npz")
        below.append(s["below_edge_fraction"])
        return s

    M = accumulate(G, days, get)
    E = C
    n = M["n"]
    lo_o, hi_o = int(np.ceil(G.n_mesh / 2)), int(np.floor(G.n_mesh))
    A = {"format": "legoesm damping arrays v1", "run": R.name, "rounding": "4 significant digits; null = no data",
         "lines": {}}
    for L in (250, 500):
        em = M[f"rot{L}"] + M[f"div{L}"]
        eo = E[f"rot{L}"] + E[f"div{L}"]
        ed = E[f"direct_rot{L}"] + E[f"direct_div{L}"]
        for key, e in (("model", em), ("era5_mesh", eo), ("era5_direct", ed)):
            S[f"spec{L}_{key}_slope_n10_40"] = loglog_slope(n, e, 10, 40)
            S[f"spec{L}_{key}_tail_slope"] = loglog_slope(n, e, lo_o, hi_o)
            S[f"spec{L}_{key}_n_eff"] = effective_n(n, e, ed) if key != "era5_direct" else None
        S[f"spec{L}_model_upturn"] = bool(S[f"spec{L}_model_tail_slope"] > UPTURN_SLOPE)
        S[f"spec{L}_era5_mesh_upturn"] = bool(S[f"spec{L}_era5_mesh_tail_slope"] > UPTURN_SLOPE)
        S[f"spec{L}_band_ratio_vs_era5_mesh"] = band_ratio(n, em, eo)
        S[f"spec{L}_band_ratio_vs_era5_direct"] = band_ratio(n, em, ed)
        S[f"spec{L}_total_ke_model"] = float(em[1:].sum())
        S[f"spec{L}_total_ke_era5_mesh"] = float(eo[1:].sum())
        S[f"spec{L}_below_ground_edge_fraction_mean"] = float(np.mean([b[L] for b in below]))
        for comp in ("rot", "div"):
            A["lines"][f"damping_spectrum/{comp}{L}"] = {
                "units": "m2 s-2 per wavenumber", "x": avs.rnd(n), "x_name": "total wavenumber n",
                "model": avs.rnd(M[f"{comp}{L}"]),
                "ref": {"ERA5 1979 00 UTC on mesh (same path)": avs.rnd(E[f"{comp}{L}"]),
                        "ERA5 1979 00 UTC direct 0.5 deg": avs.rnd(E[f"direct_{comp}{L}"])}}
    S["spec_parseval_ratio_model"] = float(np.mean(M["parseval"]))
    for key in ("F_omega500", "F_div500", "p_omega500", "p_div500"):
        S[f"{key}_model_mean"] = float(M[key].mean())
        S[f"{key}_model_sd_over_snapshots"] = float(M[key].std(ddof=1))
        S[f"{key}_era5_mesh_mean"] = float(E[key].mean())
        S[f"{key}_era5_mesh_sd_over_snapshots"] = float(E[key].std(ddof=1))
    if M["rep"] is None:
        raise SystemExit(f"representative day {REP_DAY} not among the snapshots")
    for key, f in (("model", M["rep"]["omega500"]), ("era5_mesh", E["rep_omega500"])):
        ok = np.isfinite(f)
        S[f"omega500_rms_day{REP_DAY}_{key}"] = float(np.sqrt(np.sum(G.area[ok] * f[ok] ** 2) / G.area[ok].sum()))
    tl = f"{R.name}: {len(days)} instantaneous 00 UTC snapshots, {S['snapshot_dates']}; ERA5 1979 on the same dates"
    plot_spectra(G, M, E, S, f"{tl}\nKinetic-energy spectra, T{args.spectral_nmax} transform of mesh vorticity/divergence", out / "damping_spectrum.png")
    rep_t = DAY0 + np.timedelta64(REP_DAY, "D")
    lim_o = float(np.nanpercentile(np.abs(E["rep_omega500"]), 99))
    lim_r = float(np.nanpercentile(E["res_std_omega500"], 99))
    lim_d = float(np.nanpercentile(E["res_std_div500"], 99))
    rows = [(f"omega500 snapshot {rep_t} 00 UTC", M["rep"]["omega500"], E["rep_omega500"], "Pa s-1", lim_o, "RdBu_r"),
            ("omega500 grid-scale residual, std over snapshots", M["res_std_omega500"], E["res_std_omega500"], "Pa s-1", lim_r, "magma_r"),
            ("div500 grid-scale residual, std over snapshots", M["res_std_div500"], E["res_std_div500"], "s-1", lim_d, "magma_r")]
    map_triples(G, rows, f"{tl}\nresidual = cell value minus mean of its neighbours (native mesh); 500 hPa below ground masked in both. "
                f"F(omega500) model {S['F_omega500_model_mean']:.3f} / ERA5 {S['F_omega500_era5_mesh_mean']:.3f}; "
                f"F(div500) model {S['F_div500_model_mean']:.3f} / ERA5 {S['F_div500_era5_mesh_mean']:.3f}", out / "damping_noise_maps.png")
    orog_rain(R, args, S, A, orog, out)
    stationary(R, args, S, A, out)
    json.dump(S, open(out / "damping_summary.json", "w"), indent=1, default=float)
    with open(out / "damping_arrays.json", "w") as f:
        json.dump(A, f, separators=(",", ":"))
    print(json.dumps({k: v for k, v in S.items() if not isinstance(v, (dict, list))}, indent=1, default=float))


def orog_rain(R, args, S, A, orog, out):
    plt = _plt()
    pr = R.mon("pr").mean(axis=0) * 86400.0
    gp = avs.ref_clim("pr", R, args.gpcp, avs.SEASONS["ANN"], scale=86400.0)
    if gp is None:
        raise SystemExit("GPCP reference not available")
    fig, axs = plt.subplots(len(TERRAIN_BOXES), 3, figsize=(15, 3.2 * len(TERRAIN_BOXES)), squeeze=False)
    rm = []
    for i, (name, (a, b, c, d)) in enumerate(TERRAIN_BOXES.items()):
        la = (R.lat >= a) & (R.lat <= b)
        lo = (R.lon >= c) & (R.lon <= d)
        box = la[:, None] & lo[None, :] & (orog > OROG_MIN_M)
        diff = pr - gp
        e = np.sqrt(avs.wmean(diff ** 2, R.lat, box))
        S[f"orog_pr_{name}_rmse_mmday"] = e
        S[f"orog_pr_{name}_bias_mmday"] = avs.wmean(diff, R.lat, box)
        S[f"orog_pr_{name}_model_mmday"] = avs.wmean(pr, R.lat, box)
        S[f"orog_pr_{name}_gpcp_mmday"] = avs.wmean(gp, R.lat, box)
        rm.append(e)
        for j, (f, t, cm, vmin, vmax) in enumerate(((pr, "legoESM", "YlGnBu", 0, 12), (gp, "GPCP v3.3 1983-2024", "YlGnBu", 0, 12), (diff, "legoESM - GPCP", "BrBG", -6, 6))):
            ax = axs[i, j]
            sub = np.where(la[:, None] & lo[None, :], f, np.nan)
            pc = ax.pcolormesh(R.lon[lo], R.lat[la], sub[np.ix_(la, lo)], cmap=cm, vmin=vmin, vmax=vmax, shading="auto")
            ax.contour(R.lon[lo], R.lat[la], orog[np.ix_(la, lo)], levels=[OROG_MIN_M, 1500, 3000], colors="k", linewidths=0.5)
            ax.set_title(f"{name} {t}" + (f": RMSE {e:.2f}, bias {S[f'orog_pr_{name}_bias_mmday']:+.2f} (cells > {OROG_MIN_M:.0f} m)" if j == 2 else ""), fontsize=8)
            fig.colorbar(pc, ax=ax, shrink=0.8, label="mm/day")
    S["orog_pr_rmse_mean_of_boxes_mmday"] = float(np.mean(rm))
    fig.suptitle(f"{R.name}: annual-mean precipitation 1979 (monthly CMOR, 2.5 deg) over steep terrain vs GPCP v3.3 1983-2024 "
                 f"(no 1979 GPCP v3.3); contours orography {OROG_MIN_M:.0f}/1500/3000 m", fontsize=10)
    fig.savefig(out / "damping_orog_rain.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def stationary(R, args, S, A, out):
    plt = _plt()
    zm = R.mon("zg", plev=50000.0)
    ze = avs.era5_1979(R, "z_mon_1979.nc", "z", 1.0 / constants.g, plev=50000.0, root=args.era5_1979)
    if ze is None:
        raise SystemExit("ERA5 1979 monthly z not available")
    fig, axs = plt.subplots(2, 3, figsize=(17, 7.5))
    for i, s in enumerate(("DJF", "JJA")):
        m, o = avs.season(zm, s), avs.season(ze, s)
        me, oe = m - m.mean(-1, keepdims=True), o - o.mean(-1, keepdims=True)
        st = stationary_stats(m, o, R.lat)
        for h, (r, a) in st.items():
            S[f"stwave_{s}_{h}_corr"] = r
            S[f"stwave_{s}_{h}_amp_ratio"] = a
        for j, (f, t, lim) in enumerate(((me, "legoESM", 200), (oe, "ERA5 1979", 200), (me - oe, "legoESM - ERA5", 150))):
            ax = axs[i, j]
            pc = ax.pcolormesh(R.lon, R.lat, f, cmap="RdBu_r", vmin=-lim, vmax=lim, shading="auto")
            avs.coast(ax, R)
            ttl = f"{s} {t}"
            if j == 2:
                ttl += f": NH r {st['NH'][0]:.2f} amp {st['NH'][1]:.2f}; SH r {st['SH'][0]:.2f} amp {st['SH'][1]:.2f}"
            ax.set_title(ttl, fontsize=8)
            fig.colorbar(pc, ax=ax, shrink=0.8, label="m")
        A["lines"][f"damping_stationary_waves/eddy_sd_{s}"] = {
            "units": "m", "x": avs.rnd(R.lat, 6), "x_name": "latitude", "model": avs.rnd(me.std(-1)),
            "ref": {"ERA5 1979 monthly z 500 hPa": avs.rnd(oe.std(-1))}}
    fig.suptitle(f"{R.name}: 500 hPa height minus zonal mean, 1979 (DJF = Jan, Feb, Dec 1979; mean of monthly means); "
                 "r = cos-lat weighted pattern correlation, amp = eddy std ratio, per hemisphere", fontsize=10)
    fig.savefig(out / "damping_stationary_waves.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


# -------------------------------------------------------------- collect ----
COLLECT_KEYS = ["spec250_model_n_eff", "spec500_model_n_eff", "spec250_model_tail_slope", "spec500_model_tail_slope",
                "spec250_model_upturn", "spec500_model_upturn", "spec250_band_ratio_vs_era5_mesh", "spec500_band_ratio_vs_era5_mesh",
                "F_omega500_model_mean", "F_div500_model_mean", "p_omega500_model_mean", "p_div500_model_mean",
                "orog_pr_rmse_mean_of_boxes_mmday",
                "stwave_DJF_NH_corr", "stwave_DJF_NH_amp_ratio", "stwave_JJA_NH_corr", "stwave_JJA_NH_amp_ratio",
                "stwave_DJF_SH_corr", "stwave_DJF_SH_amp_ratio", "stwave_JJA_SH_corr", "stwave_JJA_SH_amp_ratio"]


def _dist(k, v, ref):
    """Distance to the reference as pre-registered in marks_dyn.txt."""
    if "band_ratio" in k or "amp_ratio" in k:
        return abs(np.log(v))
    if k.endswith("_corr"):
        return 1.0 - v
    if k.startswith("orog_pr"):
        return v
    return None if ref is None else abs(v - ref)


def reading(rows):
    """Each other run vs main: d, noise |main - pert| (and |ah0 - ah0pert| when present), and the
    marks_dyn.txt class (toward / away / within noise).  Arithmetic only; interpretation is not printed."""
    m, p = rows["main"], rows["pert"]
    refs = {k: m[k.replace("_model_", "_era5_mesh_")] for k in COLLECT_KEYS if "_model_" in k and k.replace("_model_", "_era5_mesh_") in m}
    print("\nclass vs main (noise = |main-pert|; noise2 = |ah0-ah0pert| if available)")
    for lab, r in rows.items():
        if lab in ("main", "pert") or r is None:
            continue
        out = []
        for k in COLLECT_KEYS:
            if isinstance(m[k], bool) or m[k] is None or r.get(k) is None or p.get(k) is None:
                continue
            nz = abs(m[k] - p[k])
            dm, da = _dist(k, m[k], refs.get(k)), _dist(k, r[k], refs.get(k))
            if dm is None:
                continue
            cls = "toward" if da < dm - nz else "away" if da > dm + nz else "within"
            n2 = ""
            if rows.get("ah0pert") and rows.get("ah0") and rows["ah0pert"].get(k) is not None:
                n2 = f" n2={abs(rows['ah0'][k] - rows['ah0pert'][k]):.3f}"
            out.append(f"  {k}: d={r[k] - m[k]:+.3f} noise={nz:.3f}{n2} dist main {dm:.3f} -> {da:.3f}: {cls}")
        print(f"{lab}:\n" + "\n".join(out))


def collect(root, labels):
    rows = {}
    for lab in labels:
        name = "presc_res5_365donmain" + ("" if lab == "main" else f"_{lab}")
        p = pathlib.Path(root) / name / "damping_summary.json"
        rows[lab] = json.load(open(p)) if p.exists() else None
    print("key".ljust(36) + "".join(l.rjust(10) for l in labels) + "   |main-pert|")
    for k in COLLECT_KEYS:
        vals = [None if rows[l] is None else rows[l].get(k) for l in labels]
        nz = abs(rows["main"][k] - rows["pert"][k]) if rows.get("main") and rows.get("pert") and not isinstance(rows["main"][k], bool) and rows["main"][k] is not None and rows["pert"][k] is not None else None
        print(k.ljust(36) + "".join(("n/a" if v is None else (str(v) if isinstance(v, (bool, int)) else f"{v:.3f}")).rjust(10) for v in vals)
              + ("" if nz is None else f"   {nz:.3f}"))
    if rows.get("main") and rows.get("pert"):
        reading(rows)
    if rows.get("main"):
        e = rows["main"]
        print("ERA5 on mesh: " + ", ".join(f"{k} {e[k]:.3f}" for k in ("spec250_era5_mesh_tail_slope", "spec500_era5_mesh_tail_slope",
              "spec250_era5_mesh_slope_n10_40", "F_omega500_era5_mesh_mean", "F_div500_era5_mesh_mean", "p_omega500_era5_mesh_mean", "p_div500_era5_mesh_mean"))
              + f", n_eff250 {e['spec250_era5_mesh_n_eff']}, n_eff500 {e['spec500_era5_mesh_n_eff']}")


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run")
    ap.add_argument("--out")
    ap.add_argument("--cache", help="ERA5 reference cache (.npz) written by --ref-only")
    ap.add_argument("--ref-only", dest="ref_only", action="store_true")
    ap.add_argument("--mask-run", dest="mask_run", help="run whose below-ground cells mask ERA5 (--ref-only)")
    ap.add_argument("--collect", nargs="+", metavar=("ROOT", "LABEL"))
    ap.add_argument("--era5-dyn", dest="era5_dyn", default=ERA5_DYN)
    ap.add_argument("--era5-1979", dest="era5_1979", default=avs.ERA5_1979)
    ap.add_argument("--gpcp", default=avs.rb.GPCP)
    ap.add_argument("--spinup-days", dest="spinup_days", type=int, default=30)
    ap.add_argument("--last-day", dest="last_day", type=int, default=360)
    ap.add_argument("--spectral-nmax", dest="spectral_nmax", type=int, default=106)
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.collect:
        return collect(args.collect[0], args.collect[1:])
    if args.ref_only:
        if not (args.cache and args.mask_run):
            raise SystemExit("--ref-only needs --cache and --mask-run")
        return build_reference(args)
    if not (args.run and args.out and args.cache):
        raise SystemExit("need --run, --out and --cache")
    run_one(args)


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        main()
