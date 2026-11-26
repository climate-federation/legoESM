"""Why does the model's Nino3.4 low-level wind collapse so much more than ERA5's
in the Dec-1997 fixed-SST pair?

Companion to ``enso_model_flux_inputs.py`` (same pair, same window: model days
345..364 = 1997 Dec 12..31; arm X = Dec-1997 SST, arm Y = Dec 1991-2000 mean
SST).  Two instruments:

  cmor X_RUN Y_RUN ERA5_DIR   daily means on the run's own 5-degree CMOR grid
        (sea-level pressure, precipitation, 850 hPa wind, SST), anomaly X-Y,
        next to ERA5 Dec-1997 minus the 1991-2000 mean over the same days,
        box-averaged from 1.5 degree to the same 5-degree cells.  Reports the
        Nino3.4 box anomalies, the zonal SLP gradient across the box and the
        equatorial (5S-5N) longitude profiles of the SLP and rain anomalies.
  budget X_RUN Y_RUN EX_X EX_Y OUT.npz  lowest-model-level zonal momentum terms per 00 UTC
        checkpoint: pressure-gradient force on the model level, Coriolis,
        horizontal + vertical advection, surface drag spread over the lowest
        layer.  Turbulent flux at the layer top, convective momentum transport
        and the tendency are NOT stored, so they are one residual: the budget
        cannot be closed from these files and the residual is reported, not
        interpreted as any one process.
  fetch ERA5_DIR              mean sea-level pressure and 6-hourly precipitation
        for the same Decembers/box as the existing ERA5 cache.

Horizontal derivatives on the cubed sphere: quadratic least-squares fit over
the columns within ``_FIT_RADIUS_DEG`` in the local tangent plane, checked
against analytic fields before use (``selftest``).
"""
import glob
import json
import os
import sys

import numpy as np

_NINO34 = (-5.0, 5.0, 190.0, 240.0)
DAY0, DAY1 = 345, 364
DAY1_CMOR = 363   # the CMOR daily sidecar/files end at Dec 30 (day 363); day 364 is not stored
_FIT_RADIUS_DEG = 10.0
_ERA5_EXTRA = ["mean_sea_level_pressure", "total_precipitation_6hr"]


# ---------------------------------------------------------------- CMOR daily
def _cmor_daily(run_dir):
    """{name: (ndays, 36, 72)} daily means for DAY0..DAY1 from the last sidecar."""
    f = sorted(glob.glob(os.path.join(run_dir, "cmor_accum_day_*.npz")))[-1]
    c = np.load(f, allow_pickle=False)
    man = json.loads(str(c["daily.__manifest__"]))
    out = {}
    for _yr, day, name, cnt, a_sum, _a_min, _a_max in man["data"]:
        if DAY0 <= day <= DAY1_CMOR:
            out.setdefault(name, {})[day] = c[f"daily.{a_sum}"] / cnt
    days = list(range(DAY0, DAY1_CMOR + 1))
    for name, by in out.items():
        assert sorted(by) == days, (run_dir, name, sorted(by))
    nlat, nlon = man["nlat"], man["nlon"]
    lat = np.linspace(-90 + 90 / nlat, 90 - 90 / nlat, nlat)
    lon = np.linspace(180 / nlon, 360 - 180 / nlon, nlon)
    return {k: np.stack([v[d] for d in days]) for k, v in out.items()}, lat, lon, f


def _era5_5deg(field, elat, elon, lat5, lon5):
    """cos-weighted box average of 1.5 deg cells whose centres fall in each 5 deg cell."""
    out = np.full(field.shape[:-2] + (lat5.size, lon5.size), np.nan)
    w = np.cos(np.deg2rad(elat))
    d5 = lat5[1] - lat5[0]
    for i, la in enumerate(lat5):
        mi = (elat >= la - d5 / 2) & (elat < la + d5 / 2)
        if not mi.any():
            continue
        for j, lo in enumerate(lon5):
            mj = (elon >= lo - d5 / 2) & (elon < lo + d5 / 2)
            if not mj.any():
                continue
            blk = field[..., mi, :][..., mj]
            ww = np.broadcast_to(w[mi][:, None], blk.shape[-2:])
            out[..., i, j] = (blk * ww).sum((-2, -1)) / ww.sum()
    return out


def _era5_daily(era5_dir, y):
    """Daily means for Dec 12..30 of year y: day d = stamps (d 06, 12, 18, d+1 00)."""
    import pandas as pd
    f = np.load(os.path.join(era5_dir, f"era5_dec{y}.npz"))
    g = np.load(os.path.join(era5_dir, f"era5_dec{y}_extra.npz"))
    assert np.array_equal(f["time"], g["time"]), y
    t = pd.to_datetime(f["time"], unit="s")
    out = {}
    for d in range(12, 12 + DAY1_CMOR - DAY0 + 1):
        start = pd.Timestamp(f"{y}-12-{d:02d} 00:00")
        k = (t > start) & (t <= start + pd.Timedelta("1D"))
        assert k.sum() == 4, (y, d, k.sum())
        out.setdefault("psl", []).append(g["mean_sea_level_pressure"][k].mean(0))
        out.setdefault("pr", []).append(g["total_precipitation_6hr"][k].sum(0) * 1e3)  # mm/day
        out.setdefault("u10", []).append(f["10m_u_component_of_wind"][k].mean(0))
        out.setdefault("sst", []).append(f["sea_surface_temperature"][k].mean(0))
    return {k: np.stack(v) for k, v in out.items()}, f["lat"], f["lon"]


def _box_mask(lat, lon, box=_NINO34):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return (la >= box[0]) & (la <= box[1]) & (lo >= box[2]) & (lo <= box[3])


def _boxmean(a, lat, lon, box=_NINO34):
    m = _box_mask(lat, lon, box)
    w = np.cos(np.deg2rad(lat))[:, None] * np.ones(lon.size)[None, :]
    a = np.asarray(a)[..., m]
    assert np.isfinite(a).all(), "non-finite inside box"
    return (a * w[m]).sum(-1) / w[m].sum()


def cmor(x_run, y_run, era5_dir):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from enso_model_flux_inputs import _se_neff
    from enso_bulk_flux_anomaly import _REF_YEARS, _YEARS
    print(f"# ERA5 reference years {list(_REF_YEARS)}")
    x, lat, lon, fx = _cmor_daily(x_run)
    y, lat2, lon2, fy = _cmor_daily(y_run)
    assert np.array_equal(lat, lat2) and np.array_equal(lon, lon2)
    print(f"# model 5-deg CMOR daily means, days {DAY0}-{DAY1_CMOR} (Dec 12-30); ERA5 same days; "
          f"X {fx}; Y {fy}")
    pm = lambda s: "{:8.3f}+-{:6.3f}".format(*_se_neff(s)[:2])  # noqa: E731
    # instrument: the CMOR tos of a fixed-SST arm must be constant in time
    for nm, d in (("X", x), ("Y", y)):
        tos = _boxmean(d["tos"], lat, lon)
        print(f"  control {nm}: Nino3.4 tos box mean {tos.mean():.3f} K, day-to-day range "
              f"{np.ptp(tos):.2e} K (fixed SST -> ~0)")
    units = {"psl": (1e-2, "hPa"), "pr": (86400.0, "mm/day"), "ua850": (1.0, "m/s"),
             "va850": (1.0, "m/s"), "tos": (1.0, "K"), "hfls": (1.0, "W/m2")}
    an = {k: (x[k] - y[k]) * units[k][0] for k in units}
    for k, (_, u) in units.items():
        print(f"  model Nino3.4 {k:6s} anom X-Y {pm(_boxmean(an[k], lat, lon))} {u}")
    # ERA5 on the same 5-deg cells
    e = {yy: _era5_daily(era5_dir, yy) for yy in _YEARS}
    elat, elon = e[1997][1], e[1997][2]
    sl = (slice(None),)
    era = {}
    for k in ("psl", "pr", "u10", "sst"):
        f97 = _era5_5deg(e[1997][0][k], elat, elon, lat, lon)
        clim = np.mean([_era5_5deg(e[yy][0][k], elat, elon, lat, lon) for yy in _REF_YEARS], 0)
        era[k] = (f97 - clim)[sl] * (1e-2 if k == "psl" else 1.0)
    for k, u in (("psl", "hPa"), ("pr", "mm/day"), ("u10", "m/s"), ("sst", "K")):
        print(f"  ERA5  Nino3.4 {k:6s} anom 1997-clim {pm(_boxmean(era[k], lat, lon))} {u}")
    # zonal SLP gradient across the box: east half (215-240E) minus west half (190-215E)
    for nm, a in (("model", an["psl"]), ("ERA5", era["psl"])):
        east = _boxmean(a, lat, lon, (-5, 5, 215, 240))
        west = _boxmean(a, lat, lon, (-5, 5, 190, 215))
        wide_e = _boxmean(a, lat, lon, (-5, 5, 240, 280))
        wide_w = _boxmean(a, lat, lon, (-5, 5, 120, 160))
        print(f"  {nm:5s} SLP anom east-west within Nino3.4 {pm(east - west)} hPa; "
              f"east Pacific (240-280E) - west Pacific (120-160E) {pm(wide_e - wide_w)} hPa")
    # paired-run scores: 145-200E rain and the equatorial rain centroid, per day
    rb = (-5, 5, 145, 200)
    print(f"  model rain 145-200E 5S-5N    X {_boxmean(x['pr'] * 86400, lat, lon, rb).mean():7.3f} "
          f"Y {_boxmean(y['pr'] * 86400, lat, lon, rb).mean():7.3f} X-Y {pm(_boxmean(an['pr'], lat, lon, rb))} mm/day")
    cm = _box_mask(lat, lon, (-5, 5, 120, 280))
    cw = np.cos(np.deg2rad(lat))[:, None] * np.ones(lon.size)[None, :]
    lo2 = np.broadcast_to(lon[None, :], cw.shape)

    def centroid(p):
        p = np.asarray(p)[..., cm] * cw[cm]
        return (p * lo2[cm]).sum(-1) / p.sum(-1)
    cx, cy = centroid(x["pr"]), centroid(y["pr"])
    print(f"  model rain centroid 5S-5N 120-280E  X {cx.mean():7.2f} Y {cy.mean():7.2f} X-Y {pm(cx - cy)} deg E")
    # equatorial longitude profiles (5S-5N), mean of the window
    row = (lat >= -5) & (lat <= 5)
    cols = (lon >= 120) & (lon <= 280)
    print("  lon   model_psl  ERA5_psl  model_pr  ERA5_pr  model_ua850  ERA5_u10   (anom, 5S-5N)")
    for j in np.flatnonzero(cols):
        f = lambda a: float(np.mean(a[:, row, j]))  # noqa: E731
        print(f"  {lon[j]:5.1f} {f(an['psl']):9.3f} {f(era['psl']):9.3f} {f(an['pr']):9.3f} "
              f"{f(era['pr']):8.3f} {f(an['ua850']):11.3f} {f(era['u10']):9.3f}")
    # mean state: arm Y (normal-December SST) vs the ERA5 1991-2000 December mean
    eclim = {k: np.mean([_era5_5deg(e[yy][0][k], elat, elon, lat, lon) for yy in _REF_YEARS], 0)
             for k in ("psl", "pr", "u10")}
    print(f"  ERA5 clim rain 145-200E {_boxmean(eclim['pr'], lat, lon, rb).mean():.3f} mm/day; "
          f"centroid {np.mean([centroid(_era5_5deg(e[yy][0]['pr'], elat, elon, lat, lon)).mean() for yy in _REF_YEARS]):.2f} "
          f"deg E (per year-day, then averaged; same cells)")
    ew = lambda a, b1, b2: float(np.mean(_boxmean(a, lat, lon, b1) - _boxmean(a, lat, lon, b2)))  # noqa: E731
    E, W = (-5, 5, 240, 280), (-5, 5, 120, 160)
    print(f"  mean state, Y vs ERA5 clim: Nino3.4 pr {_boxmean(y['pr'] * 86400, lat, lon).mean():.2f} "
          f"vs {_boxmean(eclim['pr'], lat, lon).mean():.2f} mm/day; SLP east(240-280E)-west(120-160E) "
          f"{ew(y['psl'] * 1e-2, E, W):.2f} vs {ew(eclim['psl'] * 1e-2, E, W):.2f} hPa; within Nino3.4 "
          f"east-west {ew(y['psl'] * 1e-2, (-5, 5, 215, 240), (-5, 5, 190, 215)):.2f} vs "
          f"{ew(eclim['psl'] * 1e-2, (-5, 5, 215, 240), (-5, 5, 190, 215)):.2f} hPa; "
          f"ua850 Y {_boxmean(y['ua850'], lat, lon).mean():.2f} m/s")
    print("  lon   Y_pr  ERA5clim_pr  Y_psl-mean  ERA5_psl-mean  (5S-5N, psl minus 120-280E mean)")
    yp, ep = y["psl"].mean(0) * 1e-2, eclim["psl"].mean(0) * 1e-2
    for j in np.flatnonzero(cols):
        f = lambda a: float(np.mean(a[row, j]))  # noqa: E731
        g = lambda a: float(np.mean(a[np.ix_(row, cols)]))  # noqa: E731
        print(f"  {lon[j]:5.1f} {f(y['pr'].mean(0) * 86400):6.2f} {f(eclim['pr'].mean(0)):8.2f} "
              f"{f(yp) - g(yp):10.2f} {f(ep) - g(ep):10.2f}")


def fetch(era5_dir):
    import gcsfs
    import xarray as xr
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import enso_bulk_flux_anomaly as e
    fs = gcsfs.GCSFileSystem(token="anon")
    ds = xr.open_zarr(fs.get_mapper(e._WB2), chunks=None)
    for y in e._YEARS:
        f = os.path.join(era5_dir, f"era5_dec{y}_extra.npz")
        if os.path.exists(f):
            continue
        sel = ds[_ERA5_EXTRA].sel(time=e.stamps(y)).sel(**e._BOX).load()
        sel = sel.transpose("time", "latitude", "longitude")
        base = np.load(os.path.join(era5_dir, f"era5_dec{y}.npz"))
        assert np.array_equal(sel.latitude.values, base["lat"]) \
            and np.array_equal(sel.longitude.values, base["lon"]), y
        np.savez(f, time=base["time"], src=e._WB2, **{v: sel[v].values for v in _ERA5_EXTRA})
        print(f"# saved {f}", flush=True)


# ---------------------------------------------------------------- budget
def _tangent(lat0, lon0, lat, lon, R):
    dlon = (lon - lon0 + 180.0) % 360.0 - 180.0
    return (R * np.cos(np.deg2rad(lat0)) * np.deg2rad(dlon), R * np.deg2rad(lat - lat0))


def fit_operator(lat, lon, targets, R, radius=_FIT_RADIUS_DEG):
    """Per target: (neighbour idx, rows giving d/dx and d/dy at the target)."""
    ops = []
    for t in targets:
        cosd = (np.sin(np.deg2rad(lat[t])) * np.sin(np.deg2rad(lat))
                + np.cos(np.deg2rad(lat[t])) * np.cos(np.deg2rad(lat))
                * np.cos(np.deg2rad(lon - lon[t])))
        nb = np.flatnonzero(np.degrees(np.arccos(np.clip(cosd, -1, 1))) <= radius)
        x, yv = _tangent(lat[t], lon[t], lat[nb], lon[nb], R)
        A = np.stack([np.ones_like(x), x, yv, x * x, x * yv, yv * yv], 1)
        assert len(nb) >= 10, (t, len(nb))
        P = np.linalg.pinv(A)
        ops.append((nb, P[1], P[2]))
    return ops


def _ddx(ops, f):
    return np.array([op[1] @ f[..., op[0]].T if f.ndim > 1 else op[1] @ f[op[0]]
                     for op in ops]).T


def _ddy(ops, f):
    return np.array([op[2] @ f[..., op[0]].T if f.ndim > 1 else op[2] @ f[op[0]]
                     for op in ops]).T


def selftest(lat, lon, targets, R):
    ops = fit_operator(lat, lon, targets, R)
    lam, phi = np.deg2rad(lon), np.deg2rad(lat)
    # f = sin(2 lambda) cos(phi)^2 * 1e3 -> df/dx = 2 cos(2l) cos(phi) / R * 1e3
    f = np.sin(2 * lam) * np.cos(phi) ** 2 * 1e3
    gx = 2 * np.cos(2 * lam) * np.cos(phi) / R * 1e3
    gy = -2 * np.sin(2 * lam) * np.cos(phi) * np.sin(phi) / R * 1e3
    ex = np.abs(_ddx(ops, f) - gx[targets]).max() / np.abs(gx[targets]).max()
    ey = np.abs(_ddy(ops, f) - gy[targets]).max() / max(np.abs(gy[targets]).max(), 1e-30)
    print(f"  selftest gradient fit: max rel err d/dx {ex:.2e}, d/dy {ey:.2e} "
          f"(radius {_FIT_RADIUS_DEG} deg)")
    assert ex < 0.05, ex
    return ops


def budget(x_run, y_run, ex_x, ex_y, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from enso_model_flux_inputs import _bundle, _col_model, _se_neff
    from legoesm import constants
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
    R = constants.R_earth
    res = {}
    for nm, run in (("X", x_run), ("Y", y_run)):
        files = [os.path.join(run, f"checkpoint_day_{d:04d}.npz") for d in range(DAY0, DAY1 + 1)]
        col, ops, rec = None, None, {}
        for f in files:
            ck = np.load(f, allow_pickle=False)
            if col is None:
                col = _col_model(ck)
                lat = np.degrees(np.asarray(col.mesh.latCell))
                lon = np.degrees(np.asarray(col.mesh.lonCell)) % 360.0
                area = np.asarray(col.mesh.areaCell)
                box = np.flatnonzero((lat >= -5) & (lat <= 5) & (lon >= 190) & (lon <= 240))
                ops = selftest(lat, lon, box, R)
            state, _ = col.column_view(_bundle(ck))
            u, v = np.asarray(state.u.data), np.asarray(state.v.data)
            T, qv, ps = ck["T"], ck["trc_q_v"], ck["p_s"]
            A, B = ck["meta_vgrid"]
            p_half = A[None, :] * constants.p_ref + B[None, :] * ps[:, None]
            p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
            z_full, _ = compute_heights_from_sigma(T, p_half, q_v=qv)
            z_full = np.asarray(z_full)
            phis = np.asarray(ck["phis"]).reshape(-1) if np.size(ck["phis"]) == lat.size else 0.0
            Tv = T * (1 + (constants.R_v / constants.R_d - 1) * qv)
            f_cor = 2 * constants.Omega * np.sin(np.deg2rad(lat[box]))
            km = T.shape[1]
            prof = {k: np.zeros((box.size, km)) for k in ("pgf", "cor", "hadv")}
            for lev in range(km):
                Phi = constants.g * z_full[:, lev] + phis
                prof["pgf"][:, lev] = -(_ddx(ops, Phi)
                                        + constants.R_d * Tv[box, lev] * _ddx(ops, np.log(p_full[:, lev])))
                prof["cor"][:, lev] = f_cor * v[box, lev]
                prof["hadv"][:, lev] = -(u[box, lev] * _ddx(ops, u[:, lev])
                                         + v[box, lev] * _ddy(ops, u[:, lev]))
            pgf_ps = -(constants.R_d * Tv[box, -1] / p_full[box, -1]) * _ddx(ops, ps)
            for k, val in (("prof_pgf", prof["pgf"]), ("prof_cor", prof["cor"]),
                           ("prof_hadv", prof["hadv"]), ("prof_u", u[box]),
                           ("p_half", p_half[box]), ("p_full", p_full[box]),
                           ("pgf", prof["pgf"][:, -1]), ("pgf_ps", pgf_ps),
                           ("cor", prof["cor"][:, -1]), ("hadv", prof["hadv"][:, -1]),
                           ("u", u[box, -1]), ("dp_low", p_half[box, -1] - p_half[box, -2])):
                rec.setdefault(k, []).append(val)
        res[nm] = {k: np.asarray(val) for k, val in rec.items()}
        res[nm + "_meta"] = (lat, lon, area, box)
    lat, lon, area, box = res["X_meta"]
    w = area[box]
    bm = lambda a: (np.asarray(a) * w).sum(-1) / w.sum()  # noqa: E731  over the box axis (last)
    bmc = lambda a: np.einsum("tck,c->tk", a, w) / w.sum()  # noqa: E731  (time, col, lev) -> (time, lev)
    # surface drag from the production law with the held SST
    ex = {"X": dict(np.load(ex_x)), "Y": dict(np.load(ex_y))}
    for nm in ("X", "Y"):
        d = ex[nm]
        k = (d["day"] >= DAY0) & (d["day"] <= DAY1)
        assert np.array_equal(d["day"][k], np.arange(DAY0, DAY1 + 1))
        assert np.allclose(d["u"][k][:, box], res[nm]["u"], atol=1e-9), \
            "extract and checkpoint lowest-level u disagree"
        taux, rho = map(np.asarray, zip(*[_law_taux(d, i) for i in np.flatnonzero(k)]))
        taux, rho = taux[:, box], rho[:, box]
        # tau_x = -rho Cd |V| u is the stress ON the atmosphere (surface_layer.py), so the
        # lowest layer gains +g tau_x / dp
        res[nm]["drag"] = constants.g * taux / res[nm]["dp_low"]
        res[nm]["taux"] = taux
        U = np.hypot(d["u"][k][:, box], d["v"][k][:, box])
        res[nm]["cd_eff"] = np.abs(taux) / (rho * U * np.abs(d["u"][k][:, box]))
    an = lambda t, sc=1.0: "{:9.3f} +- {:6.3f}".format(  # noqa: E731
        *_se_neff((bm(res["X"][t]) - bm(res["Y"][t])) * sc)[:2])
    print(f"# Nino3.4 {box.size} cols area-weighted, days {DAY0}-{DAY1} 00 UTC checkpoints. "
          "Not stored: vertical advection, turbulent flux at the layer top, convective "
          "momentum transport, tendency -> one residual")
    print("## lowest model level, 1e-5 m/s2 (X / Y / anomaly X-Y)")
    for nm in ("X", "Y"):
        r = res[nm]
        r["resid"] = -(r["pgf"] + r["cor"] + r["hadv"] + r["drag"])
    for t in ("pgf", "pgf_ps", "cor", "hadv", "drag", "resid"):
        print(f"  {t:7s} {1e5 * bm(res['X'][t]).mean():9.3f} {1e5 * bm(res['Y'][t]).mean():9.3f} "
              f"{an(t, 1e5)}")
    print(f"  u_low   {bm(res['X']['u']).mean():9.3f} {bm(res['Y']['u']).mean():9.3f} {an('u')} m/s")
    print(f"  taux    {bm(res['X']['taux']).mean():9.4f} {bm(res['Y']['taux']).mean():9.4f} "
          f"{an('taux')} Pa (stress on the atmosphere)")
    print(f"  Cd      {1e3 * bm(res['X']['cd_eff']).mean():9.3f} "
          f"{1e3 * bm(res['Y']['cd_eff']).mean():9.3f} {an('cd_eff', 1e3)} x1e-3")
    # layer-integrated (surface to p_top) zonal momentum: sum term*dp/g + tau_x + residual = 0
    for p_top in (85000.0, 70000.0):
        print(f"## surface-to-{p_top / 100:.0f} hPa layer integral, Pa (=N/m2): X / Y / anomaly")
        for nm in ("X", "Y"):
            r = res[nm]
            ph = r["p_half"]
            dp = ph[..., 1:] - ph[..., :-1]
            inl = ph[..., :-1] >= p_top        # whole layers below p_top
            for t in ("pgf", "cor", "hadv"):
                r[f"I_{t}"] = (r[f"prof_{t}"] * dp * inl).sum(-1) / constants.g
            r["I_resid"] = -(r["I_pgf"] + r["I_cor"] + r["I_hadv"] + r["taux"])
            r["I_nlev"] = inl.sum(-1).astype(float)
        for t in ("I_pgf", "I_cor", "I_hadv", "taux", "I_resid"):
            print(f"  {t:8s} {bm(res['X'][t]).mean():9.4f} {bm(res['Y'][t]).mean():9.4f} {an(t)}")
        print(f"  layers in integral: {bm(res['Y']['I_nlev']).mean():.1f}")
    print("## box-mean u profile, lowest 12 levels: p_full(Y) hPa, u X, u Y, anomaly, pgf anom 1e-5")
    pX, pY = bmc(res["X"]["p_full"]).mean(0), bmc(res["Y"]["p_full"]).mean(0)
    uX, uY = bmc(res["X"]["prof_u"]).mean(0), bmc(res["Y"]["prof_u"]).mean(0)
    gX, gY = bmc(res["X"]["prof_pgf"]).mean(0), bmc(res["Y"]["prof_pgf"]).mean(0)
    for lev in range(len(pY) - 1, len(pY) - 13, -1):
        print(f"  {pY[lev] / 100:7.1f} {uX[lev]:8.3f} {uY[lev]:8.3f} {uX[lev] - uY[lev]:8.3f} "
              f"{1e5 * (gX[lev] - gY[lev]):8.3f}")
    np.savez(out.replace(".npz", "_budget.npz"),
             **{f"{nm}_{t}": res[nm][t] for nm in ("X", "Y") for t in res[nm]})


def _law_taux(d, i):
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        surface_fluxes_at_lowest_level)
    from legoesm.core.bulk_flux import ocean_surface_q_sat
    from legoesm.thermo import mixing_ratio_to_specific_humidity
    from legoesm.atmosphere.physics._shared import compute_rho
    cfg = SurfaceLayerConfig(bulk_scheme="large_yeager_cesm", ocean_q_sfc_saline=True,
                             z_ref_model_level=True)
    q_sfc = constants.q_sat_saline_fraction * mixing_ratio_to_specific_humidity(
        ocean_surface_q_sat(d["sst"], d["ps"][i], thermo_convention=cfg.thermo_convention,
                            bulk_scheme=cfg.bulk_scheme))
    rho = np.asarray(compute_rho(d["T"][i], d["p_low"][i], q_v=d["q"][i]))
    out = surface_fluxes_at_lowest_level(
        jnp.asarray(d["u"][i]), jnp.asarray(d["v"][i]), jnp.asarray(d["T"][i]),
        jnp.asarray(d["q"][i]), jnp.asarray(d["sst"]), jnp.asarray(q_sfc), jnp.asarray(rho),
        cfg, jnp.asarray(d["z_low_moist"][i]))
    return np.asarray(out[0]), rho


_LEVELS = [1000, 925, 850, 700]


def era5prof(era5_dir):
    """ERA5 Nino3.4 at 00 UTC Dec 12-31 (the budget's checkpoint times): surface stress
    from the production law on ERA5 10 m inputs, and zonal wind at 1000-700 hPa;
    1991-2000 mean and 1997 minus that mean."""
    import gcsfs
    import pandas as pd
    import xarray as xr
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import enso_bulk_flux_anomaly as e
    from enso_model_flux_inputs import _se_neff
    fs = gcsfs.GCSFileSystem(token="anon")
    st = np.load(os.path.join(era5_dir, "static.npz"))
    lat, lon = st["lat"], st["lon"]
    ocean = st["lsm"] < 0.5
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    w = np.where(ocean & (la >= -5) & (la <= 5) & (lo >= 190) & (lo <= 240),
                 np.cos(np.deg2rad(lat))[:, None], 0.0)
    inb = w > 0
    bm = lambda a: (np.asarray(a)[..., inb] * w[inb]).sum(-1) / w[inb].sum()  # noqa: E731
    ds = None
    out = {}
    for y in e._YEARS:
        d = e.load_year(era5_dir, y)
        t = pd.to_datetime(d["time"], unit="s")
        k = np.asarray((t.hour == 0) & (t.month == 12) & (t.day >= 12) & (t.year == y))
        assert k.sum() == 20, (y, k.sum())
        sst = np.where(ocean, d["sea_surface_temperature"][k], 300.0)
        _, tau_sfc = e.model_fluxes(d["10m_u_component_of_wind"][k], d["10m_v_component_of_wind"][k],
                                    d["2m_temperature"][k], d["2m_dewpoint_temperature"][k],
                                    sst, d["surface_pressure"][k])
        rec = {"taux": bm(-tau_sfc), "u10": bm(d["10m_u_component_of_wind"][k])}
        f = os.path.join(era5_dir, f"era5_dec{y}_u00.npz")
        if not os.path.exists(f):
            if ds is None:
                ds = xr.open_zarr(fs.get_mapper(e._WB2), chunks=None)
            times = pd.DatetimeIndex(t[k])
            sel = ds["u_component_of_wind"].sel(time=times, level=_LEVELS).sel(**e._BOX)
            sel = sel.transpose("time", "level", "latitude", "longitude").load()
            assert np.array_equal(sel.latitude.values, lat) and np.array_equal(sel.longitude.values, lon)
            np.savez(f, time=d["time"][k], level=np.asarray(_LEVELS), u=sel.values, src=e._WB2)
        g = np.load(f)
        assert np.array_equal(g["time"], d["time"][k]), y
        for i, lev in enumerate(_LEVELS):
            rec[f"u{lev}"] = bm(g["u"][:, i])
        out[y] = rec
    print(f"# ERA5 ref {list(e._REF_YEARS)}")
    print("# ERA5 Nino3.4 ocean, 00 UTC Dec 12-31: clim | 1997 | anomaly (+- 1 SE daily N_eff)")
    for key in ["taux", "u10"] + [f"u{lev}" for lev in _LEVELS]:
        clim = np.mean([out[y][key] for y in e._REF_YEARS], 0)
        mu, se, _ = _se_neff(out[1997][key] - clim)
        print(f"  {key:6s} {clim.mean():9.4f} {out[1997][key].mean():9.4f} {mu:9.4f} +- {se:6.4f}"
              + ("  Pa (on atmosphere, law at 10 m)" if key == "taux" else "  m/s"))


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"cmor": cmor, "fetch": fetch, "budget": budget, "era5prof": era5prof}[cmd](*a)
