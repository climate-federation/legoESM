"""Round 5: does a non-zeta group explain the MOST residual r = log(phi_obs / phi_ref(zeta))?

Within site: inside (site, zeta-bin) cells remove the cell mean and the cell-wise linear trend in log|zeta|,
then the per-site slope of r on G; summary = median over sites + site bootstrap of the 1-SD effect.
Nulls: (1) time-shift permutation (G rolled by >= 5 days within site, same rule), (2) shared-variable
self-correlation (u*, H, 1/L rows shuffled within cell, phi AND G recomputed).
Across sites: site medians over matched rows, tie-aware Spearman, leave-one-site-out linear prediction.
Also: parameter-free exact two-level operator vs point evaluation at the log-mean height, same rows.
Prints numbers and coverage only, no verdicts.
"""
import json, os, sys, traceback, zlib
import numpy as np
import xarray as xr
from scipy.stats import spearmanr

MR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, MR)
import flux_gradient_sites as fs  # noqa: E402
from flux_gradient import VIRTUAL_COEFF  # noqa: E402
from standard_formulations import ZETA_DOMAIN  # noqa: E402  producer keeps |z2/L| < 10
from legoesm import constants as C  # noqa: E402
from legoesm.core.bulk_flux import psi_h as _psi_h_bd, psi_m as _psi_m_bd  # noqa: E402  Dyer unstable branch

B = "/work/bb1596/b309178/diffESM/most_revisit"
OUT = os.environ.get("MOST_OUT", f"{B}/coscientist/round5")
NPZ = np.load(os.environ.get("MOST_NPZ", f"{B}/coscientist/oddoffset/samples_v7.npz"))
J3 = json.load(open(os.environ.get("MOST_BENCH", f"{B}/out/standard_benchmark_v7.json")))["global_fit"]["J3"]
TABLES = os.environ.get("MOST_TABLES", f"{B}/data/flux_profile")
BINS = [(0, 0.1), (0.1, 0.3), (0.3, 1), (1, 3), (3, np.inf)]  # vote V2
MIN_CELL, MIN_SITE = 10, 30  # vote V2
MIN_SITES_GROUP = 5
N_BOOT, N_SELF, N_SHIFT = 2000, 20, 100  # votes B7
N_PROC = 16
MIN_SHIFT_S = 5 * 86400.0
MIN_VALID_DRAWS = 40  # resolves a 5% exceedance
POWER_SIZES = (0.0, 0.03)
POWER_BASELINES = 3  # planted 1-SD effects on the effect-removed residual: false-pass check and recovery check
N_TRIAL, MIN_TRIAL_OK = 10, 8  # shift-testable site: >= 8 of 10 trial shifts give a slope
FINE_BINS = [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1), (1, 2), (2, 3), (3, 5), (5, np.inf)]  # sensitivity
STATIC = {"z2_over_z1": "pair geometry", "z_over_z0": "height contrast (one z0 per site)"}  # no time variation within pair: not eligible to pass
SHARE_MIN_ABS_BUOY = 5.0  # W/m2 equivalent, vote B1
MEMORY_WINDOW_S = 7200.0
rng = np.random.default_rng(0)
SITES = sorted({k.split("|")[0] for k in NPZ.files})
SHARED = {"rot_zf_over_ustar": "u*", "heat_storage_dthdt_z_over_kinematic_H": "H", "moisture_buoyancy_share": "H",
          "log_ustar": "u*", "N_aloft_ztop_over_ustar": "u*", "heating_tendency_zi_over_wstar": "H", "stress_memory": "u*",
          "shear_aloft_ztop_over_ustar": "u*"}


def psi_ref(kind, zeta):
    """Integral form of ref(): Dyer unstable (model code), J3 stable (closed form of its nonlinear part)."""
    z = np.maximum(zeta, 0)
    st = -J3["a_inf"] * z - (J3["a0"] - J3["a_inf"]) * J3["zc"] * np.log1p(z / J3["zc"])
    un = np.asarray((_psi_m_bd if kind == "m" else _psi_h_bd)(np.minimum(zeta, 0)))
    return np.where(zeta < 0, un, st)


def phi_two_level(kind, zeta1, zeta2, lnr):
    """Exact MOST prediction of kappa*dX/(scale*ln(z2/z1)) for a finite two-level difference.
    Unstable phi = pr*phi_dyer, so pr scales psi too; stable J3 phi = pr + (nonlinear part), so it does not."""
    pr = J3["pr0"] if kind == "h" else 1.0
    dpsi = (psi_ref(kind, zeta2) - psi_ref(kind, zeta1)) / lnr
    return np.where(zeta1 < 0, pr * (1.0 - dpsi), pr - dpsi)


def ref(kind, zeta):
    x, z = -np.minimum(zeta, 0), np.maximum(zeta, 0)
    pr = J3["pr0"] if kind == "h" else 1.0
    st = pr + J3["a_inf"] * z + (J3["a0"] - J3["a_inf"]) * z / (1 + z / J3["zc"])
    un = pr * (1 + 16 * x) ** (-0.25 if kind == "m" else -0.5)
    return np.where(zeta < 0, un, st)


def tendency(x, t, cadence):
    """Centred d/dt; NaN unless both neighbours sit exactly one native cadence away."""
    out = np.full(len(x), np.nan)
    ok = (np.abs(t[2:] - t[1:-1] - cadence) < 1) & (np.abs(t[1:-1] - t[:-2] - cadence) < 1)
    out[1:-1] = np.where(ok, (x[2:] - x[:-2]) / (2 * cadence), np.nan)
    return out


def top_gradient(z, x):
    """Gradient between the top two levels (by median height) with per-row spacing; also the per-row raw level heights."""
    zm = np.nanmedian(np.where(np.isfinite(x), z, np.nan), axis=0)
    o = np.argsort(np.where(np.isfinite(zm), zm, -np.inf))
    a, b = o[-2], o[-1]
    dz = z[:, b] - z[:, a]
    return np.where(np.isfinite(dz) & (dz > 0), (x[:, b] - x[:, a]) / dz, np.nan), z[:, a], z[:, b], b


def site_extra(site):
    """Per table row: latitude, ERA5 zi (exact stamp join), fluxes, tendencies, z0, stratification and shear aloft."""
    ds = fs.open_site(f"{TABLES}/{site}.nc")
    t = ds.time.values.astype(float)
    cadence = float(np.median(np.diff(t)))
    low = fs.lowest_flux_level(ds)
    d = fs.displacement(ds)
    zi_ds = xr.open_dataset(f"{B}/data/zi/{site}_era5.nc")
    zt = zi_ds.time.values.astype("datetime64[s]").astype(np.int64).astype(float)
    j = np.clip(np.searchsorted(zt, t), 0, len(zt) - 1)
    zi = np.where(zt[j] == t, zi_ds.zi.values.astype(float)[j], np.nan)
    f = {k: ds[k].values[:, low].astype(float) for k in ("ustar", "h", "le", "t_flux")}
    p = ds.pressure.values.astype(float)
    good = fs.clean_flux(f, 0.10)  # cache min u* (rebuild.sbatch --min-ustar 0.10)
    rho = p / (C.R_d * f["t_flux"])
    moist = np.where(np.isfinite(f["le"]), VIRTUAL_COEFF * f["t_flux"] * f["le"] / (rho * C.L_v), np.nan)  # latent-ok: NaN = no LE, follow-up: use tower flux temperature for LE conversion
    z_t, z_u = ds.z_t.values.astype(float), ds.z_u.values.astype(float)
    theta = ds.temp.values.astype(float) + fs.potential_temperature_offset(z_t)  # table temp is absolute T [K]
    ztm = np.nanmedian(np.where(np.isfinite(theta), z_t, np.nan), axis=0)
    canopy0 = float(ds.attrs["canopy_height_m"]) if np.isfinite(float(ds.attrs["canopy_height_m"])) else 0.0
    jt = int(np.nanargmin(np.where(ztm > max(canopy0, 0.0), ztm, np.nan)))  # lowest level above the canopy
    dthdt = tendency(theta[:, jt], t, cadence)
    dhdt = tendency(np.where(good, f["h"], np.nan), t, cadence)
    dthdz_top, za_t, zb_t, jtop = top_gradient(z_t, theta)
    n2 = C.g / theta[:, jtop] * dthdz_top  # dry estimate (no humidity profile)
    wind = np.where(ds.wind.values <= fs.MAX_WIND, ds.wind.values, np.nan).astype(float)
    shear_top, za_u, zb_u, _ = top_gradient(z_u, wind)
    canopy = float(ds.attrs["canopy_height_m"]) if np.isfinite(float(ds.attrs["canopy_height_m"])) else 0.0
    zum = np.nanmedian(z_u, axis=0)
    ju = int(np.nanargmin(np.where(zum > canopy, zum, np.nan)))
    neutral = good & (np.abs(f["h"]) < fs.OFFSET_MAX_ABS_H) & (f["ustar"] > fs.OFFSET_MIN_USTAR) & np.isfinite(wind[:, ju])
    z0 = float(np.nanmedian((z_u[neutral, ju] - d) * np.exp(-C.kappa_von_karman * wind[neutral, ju] / f["ustar"][neutral]))) if neutral.sum() > 20 else np.nan
    nlag = int(round(MEMORY_WINDOW_S / cadence))  # RMS of QC-good u* over the previous window, all lags required
    us_q = np.where(good, f["ustar"], np.nan)
    lagged = []
    for lag in range(1, nlag + 1):
        sh = np.full(len(t), np.nan)
        sh[lag:] = np.where(np.abs(t[lag:] - t[:-lag] - cadence * lag) < 1, us_q[:-lag], np.nan)
        lagged.append(sh ** 2)
    return dict(t=t, cadence=cadence, lat=float(ds.attrs["latitude"]), zi=zi, d=d, moist=moist, thv=f["t_flux"],
                zf=np.where(np.isfinite(ds.z_f.values[:, low]), ds.z_f.values[:, low], np.nanmedian(ds.z_f.values[:, low])).astype(float) - d,
                dthdt=dthdt, dhdt=dhdt, n2=n2, za_t=za_t, zb_t=zb_t, shear_top=shear_top, za_u=za_u, zb_u=zb_u,
                z0=z0, us_prev=np.sqrt(np.mean(lagged, axis=0)), n_rows=len(t), n_zi=int(np.isfinite(zi).sum()))


def make_groups(kind, c, F):
    """Groups from row components c and timestamp-level fluxes F (u*, H, 1/L, rho, moisture buoyancy, theta_v),
    so the shared-variable null can hand a row another timestamp's fluxes coherently."""
    zg, zi, us, h = c["zg"], c["zi"], F["us"], F["h"]
    sens = h / (F["rho"] * C.c_pd)
    wtv_dry_ok = sens + np.nan_to_num(F["moist"])  # cache convention: sensible buoyancy alone where LE is missing
    wstar = np.cbrt(np.where((wtv_dry_ok > 0) & (zi > 0), C.g / F["thv"] * wtv_dry_ok * zi, np.nan))
    wtv = sens + F["moist"]
    return {
        "rot_zf_over_ustar": np.log(zg * c["f"] / us),
        "z_over_zi": np.log(zg / zi),
        "z2_over_z1": np.log(c["z2"] / c["z1"]),
        "heat_storage_dthdt_z_over_kinematic_H": np.where(np.abs(h) > 0, c["dthdt"] * zg * F["rho"] * C.c_pd / h, np.nan),  # > 0: warming with upward H
        "moisture_buoyancy_share": np.where(np.abs(wtv) * F["rho"] * C.c_pd > SHARE_MIN_ABS_BUOY, F["moist"] / wtv, np.nan),
        "flux_height_gap_over_zi": (zg - c["zf"]) / zi,
        "log_ustar": np.log(us),
        "z_over_z0": np.log(zg / c["z0"]) if np.isfinite(c["z0"]) and c["z0"] > 0 else np.full(len(zg), np.nan),
        "N_aloft_ztop_over_ustar": np.where(c["aloft_t"], np.sign(c["n2"]) * np.sqrt(np.abs(c["n2"])) * c["ztop_t"], np.nan) / us,
        "heating_tendency_zi_over_wstar": np.where(h > 0, c["dhdt"] / h * zi / wstar, np.nan),
        "stress_memory": np.log(us / c["us_prev"]),
        "shear_aloft_ztop_over_ustar": np.where(c["aloft_u"], c["shear_top"] * c["ztop_u"], np.nan) / us,
    }


def samples(site, kind, extra):
    out, cover = [], {"rows": 0, "unmatched_time": 0, "bad_geometry": 0, "phi_nonpositive": 0}
    for par in (0, 1):
        g = lambda f: NPZ[f"{site}|{kind}|{par}|{f}"]  # noqa: E731
        if f"{site}|{kind}|{par}|zeta" not in NPZ.files:
            continue
        zeta, phi, il, us, h, rho = (g(f) for f in ("zeta", "phi", "inv_l", "ustar", "h", "rho"))
        z1, z2, tt, pair = g("z1"), g("z2"), g("time"), g("pair")  # z1, z2 displaced (v7 producer)
        idx = np.clip(np.searchsorted(extra["t"], tt), 0, len(extra["t"]) - 1)
        ok_t = extra["t"][idx] == tt
        at = lambda a: np.where(ok_t, a[idx], np.nan)  # noqa: E731
        zg = np.sqrt(z1 * z2)  # log-mean height from the endpoints; zeta must equal zg/L
        geom = np.isfinite(z1) & np.isfinite(z2) & (z1 > 0) & (z2 > z1) & (np.abs(zeta - zg * il) <= 1e-6 * np.maximum(np.abs(zeta), 1e-12))
        top_raw = z2 + extra["d"]
        za_t, za_u = at(extra["za_t"]), at(extra["za_u"])
        c = dict(zg=zg, zi=at(extra["zi"]), z1=z1, z2=z2, f=2 * C.Omega * abs(np.sin(np.deg2rad(extra["lat"]))),
                 dthdt=at(extra["dthdt"]), zf=at(extra["zf"]), z0=extra["z0"], n2=at(extra["n2"]), ztop_t=at(extra["zb_t"]) - extra["d"],
                 dhdt=at(extra["dhdt"]), us_prev=at(extra["us_prev"]), shear_top=at(extra["shear_top"]), ztop_u=at(extra["zb_u"]) - extra["d"],
                 aloft_t=za_t > top_raw * 1.02, aloft_u=za_u > top_raw * 1.02,  # both predictor levels above the response pair, per row
                 tt=tt, pair=pair, par=np.full(len(tt), par))
        F = dict(us=us, h=h, il=il, rho=rho, moist=at(extra["moist"]), thv=at(extra["thv"]))
        G = make_groups(kind, c, F)
        r_exact = np.log(phi / phi_two_level(kind, z1 * il, z2 * il, np.log(z2 / z1)))
        ok = (phi > 0) & ok_t & geom
        cover["rows"] += len(phi)
        cover["unmatched_time"] += int((~ok_t).sum())
        cover["bad_geometry"] += int((~geom).sum())
        cover["phi_nonpositive"] += int((phi <= 0).sum())
        cut = lambda dct: {k: (v[ok] if isinstance(v, np.ndarray) and v.shape == ok.shape else v) for k, v in dct.items()}  # noqa: E731
        out.append(dict(zeta=zeta[ok], phi=phi[ok], r=np.log(phi[ok] / ref(kind, zeta[ok])), r_exact=r_exact[ok], G=cut(G), c=cut(c), F=cut(F)))
    if not out:
        return None, cover
    join = lambda key: {k: (np.concatenate([o[key][k] for o in out]) if isinstance(out[0][key][k], np.ndarray) else out[0][key][k]) for k in out[0][key]}  # noqa: E731
    return dict(zeta=np.concatenate([o["zeta"] for o in out]), phi=np.concatenate([o["phi"] for o in out]), r=np.concatenate([o["r"] for o in out]),
                r_exact=np.concatenate([o["r_exact"] for o in out]), G=join("G"), c=join("c"), F=join("F")), cover


def cells(zeta, side, bins=BINS):
    x = -zeta if side == "unstable" else zeta
    lab = np.full(len(x), -1)
    for i, (lo, hi) in enumerate(bins):
        lab[(x >= lo) & (x < hi)] = i
    return lab


def resid(y, lab, zeta, m, cov=None):
    """y minus its cell mean and cell-wise linear trend in log|zeta| (and in cov if given), on rows m of cells with
    >= MIN_CELL rows; NaN elsewhere."""
    out = np.full(len(y), np.nan)
    lz = np.log(np.abs(zeta))
    for c in np.unique(lab[lab >= 0]):
        mm = m & (lab == c)
        if mm.sum() < MIN_CELL:
            continue
        cols = [np.ones(mm.sum()), lz[mm] - lz[mm].mean()]
        if cov is not None:
            cols.append(cov[mm] - cov[mm].mean())
        X = np.column_stack(cols)
        out[mm] = y[mm] - X @ np.linalg.lstsq(X, y[mm], rcond=None)[0]
    return out


def within_slope(r, g, lab, zeta, cov=None):
    """(slope, within-site SD of residualised g, rows used, residualised g) or None when coverage is too thin
    or g has no variation left after the controls (scale-aware)."""
    m = np.isfinite(g) & np.isfinite(r) & (lab >= 0)
    if cov is not None:
        m &= np.isfinite(cov)
    rr, gg = resid(r, lab, zeta, m, cov), resid(g, lab, zeta, m, cov)
    u = np.isfinite(gg)
    if u.sum() < MIN_SITE:
        return None
    sd = float(np.std(gg[u]))
    if sd <= 1e-9 * max(float(np.max(np.abs(g[m]))), 1e-300):  # nothing left but roundoff relative to the predictor's magnitude
        return None
    return np.dot(gg[u], rr[u]) / np.dot(gg[u], gg[u]), sd, int(u.sum()), gg


def phys(s):
    return "cardington" if s.startswith("cardington") else s  # two eras of one physical site


def by_phys(d):
    """Mean of per-era values per physical site (bootstrap and LOSO resample physical sites)."""
    acc = {}
    for s, x in d.items():
        if x is not None and np.isfinite(x):
            acc.setdefault(phys(s), []).append(x)
    return {k: float(np.mean(v)) for k, v in acc.items()}


def med(d):
    ph = by_phys(d)
    return round(float(np.median(list(ph.values()))), 4) if ph else None


def boot(v, rounded=True):
    v = np.asarray([x for x in v if np.isfinite(x)])
    if len(v) == 0:
        return [np.nan, np.nan]
    ci = np.percentile([np.median(rng.choice(v, len(v))) for _ in range(N_BOOT)], [2.5, 97.5])
    return ci.round(4).tolist() if rounded else ci.tolist()


def shifted(v, g, delta):
    """G moved by elapsed time delta (wrapped over the record) on the same level pair; NaN where no row sits at the target time."""
    out = np.full(len(g), np.nan)
    tt, pair = v["c"]["tt"], v["c"]["pair"]
    t0, period = tt.min(), tt.max() - tt.min() + v["cadence"]
    for q in np.unique(pair):
        m = np.where(pair == q)[0]
        o = m[np.argsort(tt[m])]
        target = t0 + np.mod(tt[m] - t0 + delta, period)
        j = np.clip(np.searchsorted(tt[o], target), 0, len(o) - 1)
        hit = np.abs(tt[o][j] - target) < 1
        out[m] = np.where(hit, g[o][j], np.nan)
    return out


def delta_draw(v):
    span = v["c"]["tt"].max() - v["c"]["tt"].min()
    if span < 2 * MIN_SHIFT_S:  # short campaign: the farthest shift the record allows (vote C1)
        return round(span / 2 / v["cadence"]) * v["cadence"]
    k = rng.uniform(MIN_SHIFT_S, span - MIN_SHIFT_S)
    return round(k / v["cadence"]) * v["cadence"]


def shift_effect(v, g, r, g_obs=None, offset=0.0):
    """(null effect, observed effect) on the same rows (where the shifted G exists), both scaled by the observed G's SD there.
    g_obs/offset: the observed predictor is g shifted by offset (power check), the null shifts g by offset + a fresh draw."""
    g_obs = g if g_obs is None else g_obs
    gs = shifted(v, g, offset + delta_draw(v))
    sup = np.isfinite(gs) & np.isfinite(g_obs)
    wo = within_slope(np.where(sup, r, np.nan), g_obs, v["lab"], v["zeta"])
    wn = within_slope(np.where(sup, r, np.nan), gs, v["lab"], v["zeta"])
    if wo is None or wn is None:
        return None
    return wn[0] * wo[1], wo[0] * wo[1]


def testable_sites(data, sites, gname):
    ok, out = [], {}
    for s in sites:
        n = sum(shift_effect(data[s], data[s]["G"][gname], data[s]["r"]) is not None for _ in range(N_TRIAL))
        (ok if n >= MIN_TRIAL_OK else []).append(s)
        if n < MIN_TRIAL_OK:
            out[s] = f"{n}/{N_TRIAL} trial shifts usable"
    return ok, out


def null_medians(data, sites, gfun, n, rfun=None, gobs=None, offset=None):
    """Per draw: (median null effect, median observed effect on the same support) over physical sites.
    Each site collects up to n valid matched shifts within 3n attempts; draw i uses every site's i-th shift."""
    per = {}
    for s in sites:
        got, tries = [], 0
        while len(got) < n and tries < 3 * n:
            tries += 1
            e = shift_effect(data[s], gfun(s), rfun(s) if rfun else data[s]["r"],
                             gobs[s] if gobs else None, offset[s] if offset else 0.0)
            if e is not None:
                got.append(e)
        per[s] = got
    k = min(len(v) for v in per.values())
    meds = [(float(np.median(list(by_phys({s: per[s][i][0] for s in sites}).values()))),
             float(np.median(list(by_phys({s: per[s][i][1] for s in sites}).values())))) for i in range(k)]
    return np.array(meds).reshape(-1, 2)


def decide(eff_by_site, nulls):
    """Vote B4 on one statistic: CI of median 1-SD effect excludes 0, Monte Carlo p <= 0.05 with >= MIN_VALID_DRAWS, |effect| >= 0.02."""
    ph = by_phys(eff_by_site)
    obs = float(np.median(list(ph.values())))
    ci = boot(ph.values(), rounded=False)
    if len(nulls) < MIN_VALID_DRAWS:
        return obs, ci, None, None
    p = float((1 + np.sum(np.abs(nulls[:, 0]) >= np.abs(nulls[:, 1]))) / (1 + len(nulls)))  # matched support per draw
    return obs, ci, p, bool((ci[0] > 0 or ci[1] < 0) and p <= 0.05 and abs(obs) >= 0.02)  # ci unrounded here; round on output


def check_operator():
    from scipy.integrate import quad
    zt = np.array([-5.0, -1.0, -0.1, 0.05, 0.5, 3.0])
    for k in "mh":  # the two-level operator must collapse to ref() for vanishing spacing ...
        e = 1e-4
        err = np.max(np.abs(phi_two_level(k, zt * np.exp(-e), zt * np.exp(e), 2 * e) / ref(k, zt) - 1))
        print("CHECK two-level -> point", k, f"{err:.1e}", flush=True)
        assert err < 1e-6, err
        for z1 in (-3.0, -0.4, -0.02, 0.02, 0.3, 2.0):  # ... and equal the log-height average of phi over a finite interval
            for lnr in (0.3, 1.0, 2.3):
                if abs(z1) * np.exp(lnr) >= ZETA_DOMAIN:  # model psi is clipped beyond the producer's domain
                    continue
                q = quad(lambda u: float(ref(k, np.array(z1 * np.exp(u)))), 0, lnr, epsabs=1e-13, epsrel=1e-12)[0] / lnr
                rel = abs(float(phi_two_level(k, np.array(z1), np.array(z1 * np.exp(lnr)), lnr)) / q - 1)
                assert rel < 1e-8, (k, z1, lnr, rel)
        print("CHECK two-level == quadrature", k, "ok", flush=True)


PANELS = {}


def group_entry(task):
    """All statistics for one (panel, group); runs in a forked worker reading PANELS."""
    panel, gname = task
    kind, side = panel.split("_")
    data = PANELS[panel]
    global rng
    rng = np.random.default_rng(zlib.crc32(f"{panel}|{gname}".encode()))
    eff, eff_pair, eff_x, eff_u, eff_fine, eff_pu, selfc, rows, why = {}, {}, {}, {}, {}, {}, {}, {}, {}
    for s, v in data.items():
        g = v["G"][gname]
        w = within_slope(v["r"], g, v["lab"], v["zeta"])
        if w is None:
            why[s] = f"finite G rows {int(np.isfinite(g).sum())}, finite joint {int((np.isfinite(g) & np.isfinite(v['r'])).sum())}"
            continue
        eff[s], rows[s] = w[0] * w[1], w[2]
        for dst, args in ((eff_pair, (v["r"], g, np.where(v["lab"] >= 0, v["lab"] * 1000 + v["c"]["pair"], -1), v["zeta"])),
                          (eff_x, (v["r_exact"], g, v["lab"], v["zeta"])),
                          (eff_u, (v["r"], g, v["lab"], v["zeta"], np.log(v["F"]["us"]))),
                          (eff_fine, (v["r"], g, cells(v["zeta"], side, FINE_BINS), v["zeta"])),
                          (eff_pu, (v["r"], g, np.where(v["lab"] >= 0, v["lab"] * 1000 + v["c"]["pair"], -1), v["zeta"], np.log(v["F"]["us"])))):
            ww = within_slope(*args)
            dst[s] = ww[0] * ww[1] if ww else np.nan
        if gname in SHARED:  # sensitivity: timestamp-level donor fluxes; phi, L, zeta, domain, cells, G recomputed together
            sc = []
            ut, inv = np.unique(v["c"]["tt"], return_inverse=True)
            first = np.zeros(len(ut), int)
            first[inv[::-1]] = np.arange(len(inv))[::-1]
            for _ in range(N_SELF):
                donor = first[rng.permutation(len(ut))][inv]
                Fr = {k: x[donor] for k, x in v["F"].items()}
                zeta_r = v["c"]["zg"] * Fr["il"]
                if kind == "m":
                    phi_r = v["phi"] * v["F"]["us"] / Fr["us"]
                else:  # phi_h = kappa z dtheta/dz / theta*, theta* = -H/(rho cp u*)
                    phi_r = v["phi"] * (v["F"]["h"] / Fr["h"]) * (Fr["rho"] / v["F"]["rho"]) * (Fr["us"] / v["F"]["us"])
                okr = (phi_r > 0) & ((zeta_r < 0) if side == "unstable" else (zeta_r > 0)) & (np.abs(v["c"]["z2"] * Fr["il"]) < ZETA_DOMAIN)
                if kind == "h":
                    okr &= np.abs(zeta_r) >= fs.MIN_HEAT_ABS_ZETA
                lab_r = np.where(okr, cells(zeta_r, side), -1)
                r_r = np.where(okr, np.log(np.where(okr, phi_r, 1.0) / ref(kind, zeta_r)), np.nan)
                wr = within_slope(r_r, make_groups(kind, v["c"], Fr)[gname], lab_r, zeta_r)
                if wr:
                    sc.append(wr[0] * wr[1])
            selfc[s] = float(np.mean(sc)) if len(sc) >= N_SELF // 2 else np.nan
    entry = {"n_sites": len(eff), "n_phys_sites": len(by_phys(eff)), "rows_used": int(sum(rows.values())), "not_scored": why,
             "shared_input": SHARED.get(gname, ""), "static": STATIC.get(gname, ""), "across": across_sites(data, gname)}
    if len(by_phys(eff)) < MIN_SITES_GROUP:
        entry["insufficient"] = True
        print(panel, gname, "INSUFFICIENT", len(eff), flush=True)
        return entry
    entry.update({"effect_1sd_median_all": med(eff), "effect_1sd_ci95_all": boot(by_phys(eff).values()),
                  "sites_positive": int(sum(x > 0 for x in by_phys(eff).values())),
                  "sens_within_pair": med(eff_pair), "sens_exact_operator": med(eff_x), "sens_given_ln_ustar": med(eff_u),
                  "sens_fine_bins": med(eff_fine), "selfcorr_donor_effect": med(selfc) if selfc else None,
                  "selfcorr_note": "donor replaces current u*, H, 1/L only; tendencies and u* history stay the recipient's" if selfc else None,
                  "sens_within_pair_given_ln_ustar": med(eff_pu)})
    if gname not in STATIC:
        sites, untest = testable_sites(data, list(eff), gname)
        entry["shift_untestable"] = untest
        if len(by_phys({s: eff[s] for s in sites})) >= MIN_SITES_GROUP:
            e_t = {s: eff[s] for s in sites}
            nulls = null_medians(data, sites, lambda s: data[s]["G"][gname], N_SHIFT)
            obs, ci, pval, passed = decide(e_t, nulls)
            # power: a time-shifted copy of G is an independent predictor carrying the real residual noise; plant a 1-SD effect
            # of each size on it and run the full rule; size 0 measures false passes. Pass fractions over POWER_BASELINES copies.
            power = {str(z): [] for z in POWER_SIZES}
            for _ in range(POWER_BASELINES):
                off = {s: delta_draw(data[s]) for s in sites}
                gb = {s: shifted(data[s], data[s]["G"][gname], off[s]) for s in sites}
                base = {s: within_slope(data[s]["r"], gb[s], data[s]["lab"], data[s]["zeta"]) for s in sites}
                if any(b is None for b in base.values()):
                    continue
                for size in POWER_SIZES:
                    planted = {s: data[s]["r"] + size * np.nan_to_num(base[s][3] / base[s][1]) for s in sites}
                    peff = {}
                    for s in sites:
                        w = within_slope(planted[s], gb[s], data[s]["lab"], data[s]["zeta"])
                        peff[s] = w[0] * w[1] if w else np.nan
                    pn = null_medians(data, sites, lambda s: data[s]["G"][gname], N_SHIFT, rfun=lambda s, pl=planted: pl[s], gobs=gb, offset=off)
                    power[str(size)].append(decide(peff, pn)[3])
            power = {k: {"pass_frac": (float(np.mean([x for x in v if x is not None])) if any(x is not None for x in v) else None),
                         "baselines": len(v), "untestable": sum(x is None for x in v)} for k, v in power.items()}
            entry.update({"tested_sites": len(by_phys(e_t)), "effect_1sd_median": round(obs, 4), "effect_1sd_ci95": np.round(ci, 4).tolist(),
                          "shift_p": None if pval is None else round(pval, 4), "shift_valid_draws": len(nulls),
                          "PASS_rule_B4": passed, "pass_means": "association (shared input)" if gname in SHARED else "within-site effect",
                          "power_planted": power})
        else:
            entry["PASS_rule_B4"] = None
    else:
        entry["PASS_rule_B4"] = None  # static within pair: not eligible
    entry["per_site_effect"] = {k: round(float(x), 4) for k, x in eff.items()}
    print(panel, gname, {k: x for k, x in entry.items() if k not in ("per_site_effect", "not_scored", "shift_untestable")}, flush=True)

    return entry


def across_sites(data, gname):
    """Site-median r vs site-median G over joint finite rows, physical sites, tie-aware Spearman, LOSO."""
    mr, mg = {}, {}
    for s in data:
        m = np.isfinite(data[s]["G"][gname]) & np.isfinite(data[s]["r"])
        if m.sum() >= MIN_SITE:
            mr[s], mg[s] = float(np.median(data[s]["r"][m])), float(np.median(data[s]["G"][gname][m]))
    mr, mg = by_phys(mr), by_phys(mg)
    ks = sorted(set(mr) & set(mg))
    x_, y_ = np.array([mg[k] for k in ks]), np.array([mr[k] for k in ks])
    if len(ks) > 3 and np.ptp(x_) > 0:
        loso, base = [], []
        for i in range(len(ks)):
            o = np.arange(len(ks)) != i
            if np.ptp(x_[o]) == 0:
                continue
            a, b0 = np.polyfit(x_[o], y_[o], 1)
            loso.append((a * x_[i] + b0 - y_[i]) ** 2)
            base.append((y_[o].mean() - y_[i]) ** 2)
        return {"spearman": round(float(spearmanr(x_, y_).statistic), 3), "loso_rmse": round(float(np.sqrt(np.mean(loso))), 4),
                           "const_rmse": round(float(np.sqrt(np.mean(base))), 4), "n": len(ks), "loso_folds": len(loso)}
    return {"constant_or_too_few": True, "n": len(ks)}


def safe_entry(task):
    """A crash in one group is reported in its JSON entry (and log), never hidden and never fatal to the others.
    Each finished task is also written to its own file, so a lost worker or a walltime kill keeps the rest."""
    try:
        entry = group_entry(task)
    except Exception:
        entry = {"error": traceback.format_exc()}
        print("ERROR", task, entry["error"], flush=True)
    json.dump(entry, open(f"{OUT}/tasks/{task[0]}__{task[1]}.json", "w"), indent=1)
    return task, entry


def build_panels():
    """Fill PANELS (panel -> site -> rows) and return the per-panel summary dict with coverage and the exact operator."""
    extras = {s: site_extra(s) for s in SITES}
    for s, e in extras.items():
        print("SITE", s, "cadence_s", e["cadence"], "z0", round(e["z0"], 5), "zi rows", e["n_zi"], "/", e["n_rows"], flush=True)
    res = {"coverage": {}}
    for kind in "mh":
        for side in ("unstable", "stable"):
            panel = f"{kind}_{side}"
            data = {}
            for s in SITES:
                d, cover = samples(s, kind, extras[s])
                res["coverage"][f"{panel}|{s}"] = cover
                if d is None:
                    continue
                sel = (d["zeta"] < 0) if side == "unstable" else (d["zeta"] > 0)
                if kind == "h":
                    sel &= np.abs(d["zeta"]) >= fs.MIN_HEAT_ABS_ZETA
                if sel.sum() < MIN_SITE:
                    res["coverage"][f"{panel}|{s}"]["dropped"] = f"{int(sel.sum())} rows < {MIN_SITE}"
                    continue
                sub = lambda dct: {k: (v[sel] if isinstance(v, np.ndarray) and v.shape == sel.shape else v) for k, v in dct.items()}  # noqa: E731
                data[s] = dict(zeta=d["zeta"][sel], r=d["r"][sel], r_exact=d["r_exact"][sel], phi=d["phi"][sel], c=sub(d["c"]), F=sub(d["F"]),
                               G=sub(d["G"]), cadence=extras[s]["cadence"])
                data[s]["lab"] = cells(data[s]["zeta"], side)
            if not data:
                res[panel] = {"empty": True}
                print(panel, "EMPTY", flush=True)
                continue
            res[panel] = {"site_median_r": {s: round(float(np.median(v["r"])), 3) for s, v in data.items()}}
            dx = {}
            for s, v in data.items():
                m = np.isfinite(v["r_exact"]) & np.isfinite(v["r"])
                if m.sum() >= MIN_SITE:
                    dx[s] = float(np.sqrt(np.mean(v["r_exact"][m] ** 2)) - np.sqrt(np.mean(v["r"][m] ** 2)))
            ph = by_phys(dx)
            res[panel]["exact_two_level"] = {"median_delta_log_rmse": round(float(np.median(list(ph.values()))), 4), "ci95": boot(ph.values()),
                                             "sites_better": int(sum(x < 0 for x in ph.values())), "n_phys_sites": len(ph),
                                             "not_scored": sorted(set(data) - set(dx))}
            print(panel, "exact_two_level", res[panel]["exact_two_level"], flush=True)
            PANELS[panel] = data
    return res, extras


def main():
    check_operator()
    res, _ = build_panels()
    tasks = [(pn, g) for pn, d in PANELS.items() for g in next(iter(d.values()))["G"]]
    import os
    os.makedirs(f"{OUT}/tasks", exist_ok=True)
    import multiprocessing as mp
    with mp.get_context("fork").Pool(N_PROC) as pool:
        for (pn, g), entry in pool.imap_unordered(safe_entry, tasks):
            res[pn][g] = entry
    missing = [t for t in tasks if t[1] not in res[t[0]]]
    res["missing_tasks"] = missing
    json.dump(res, open(f"{OUT}/groups_v1.json", "w"), indent=1)
    print("WROTE", f"{OUT}/groups_v1.json")


def neutral_check():
    """Instrument suspects: near-neutral (|zeta|<0.05) phi_m / exact two-level MOST prediction, per site and pair. MOST says 1."""
    for s in SITES:
        rows = []
        for par in (0, 1):
            k = f"{s}|m|{par}|"
            if k + "zeta" not in NPZ.files:
                continue
            rows.append(tuple(NPZ[k + f] for f in ("zeta", "phi", "z1", "z2", "pair", "inv_l")))
        if not rows:
            continue
        z, p, z1, z2, pr, il = (np.concatenate([r[i] for r in rows]) for i in range(6))
        near0 = np.abs(z) < 0.05
        m = near0 & (p > 0)
        ratio = p / phi_two_level("m", z1 * il, z2 * il, np.log(z2 / z1))
        out = []
        for q in np.unique(pr[m]):
            mm = m & (pr == q)
            if mm.sum() >= 20:
                out.append(f"{np.median(z1[mm]):.1f}-{np.median(z2[mm]):.1f}m n{mm.sum()} ratio{np.median(ratio[mm]):.2f}")
        print("NEUTRAL", s, f"n{m.sum()} nonpositive_excluded {int((near0 & (p <= 0)).sum())} median phi/MOST "
              f"{np.median(ratio[m]) if m.any() else np.nan:.2f} |", "; ".join(out), flush=True)


if __name__ == "__main__":
    if "--smoke" in sys.argv:  # two sites, few draws: proves the code path before the full run
        SITES[:] = ["cabauw", "sheba"]
        N_SHIFT, N_SELF, N_BOOT, MIN_VALID_DRAWS, MIN_SITES_GROUP, OUT = 19, 2, 50, 19, 2, f"{OUT}/smoke"
        import os
        os.makedirs(OUT, exist_ok=True)
    neutral_check()
    main()
