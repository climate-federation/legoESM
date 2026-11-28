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

# ---------------------------------------------------------------- pressure-level PGF / omega
# Same instrument on both sides: model fields -> the 13 ERA5 pressure levels (log-p per
# column), ERA5 fields -> the model's columns (area overlap), then the same least-squares
# derivative.  PGF = -dPhi/dx; split: PGF_p = PGF_700 + (-d(Phi_p - Phi_700)/dx), the
# second part being the lower-tropospheric thermal (Lindzen-Nigam) term.  Omega from
# continuity, top-down from 50 hPa with omega(50 hPa) = 0, no correction.
_PLEV_VARS = (("Phi", "geopotential"), ("u", "u_component_of_wind"),
              ("v", "v_component_of_wind"), ("w", "vertical_velocity"))
_PLEV_BOX = ((-20.01, 20.01), (99.99, 300.01))
_P_SPLIT_HPA = 700.0
_TARGET_BAND = (-5.0, 5.0, 120.0, 280.0)
_BOXES = {"nino34": (-5.0, 5.0, 190.0, 240.0), "w145_200": (-5.0, 5.0, 145.0, 200.0),
          "w120_160": (-5.0, 5.0, 120.0, 160.0)}


def fetch_plev(era5_dir):
    """WB2 13-level Phi, u, v, omega at 00 UTC Dec 12-31, 1991-2000, 20S-20N 100-300E."""
    import gcsfs
    import pandas as pd
    import xarray as xr
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import enso_bulk_flux_anomaly as e
    ds = None
    for y in e._YEARS:
        f = os.path.join(era5_dir, f"era5_dec{y}_plev00.npz")
        if os.path.exists(f):
            continue
        if ds is None:
            ds = xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(e._WB2), chunks=None)
            lat, lon = ds.latitude.values, ds.longitude.values
            ila = np.flatnonzero((lat >= _PLEV_BOX[0][0]) & (lat <= _PLEV_BOX[0][1]))
            ilo = np.flatnonzero((lon >= _PLEV_BOX[1][0]) & (lon <= _PLEV_BOX[1][1]))
        t = pd.date_range(f"{y}-12-12 00:00", f"{y}-12-31 00:00", freq="1D")
        b = ds[[v for _, v in _PLEV_VARS]].sel(time=t).isel(latitude=ila, longitude=ilo)
        b = b.sortby("latitude").sortby("level")
        out = {k: b[v].transpose("time", "level", "latitude", "longitude").values for k, v in _PLEV_VARS}
        assert all(np.isfinite(v).all() for v in out.values()), y
        np.savez(f, time=t.values.astype("datetime64[s]").astype(np.int64), src=e._WB2,
                 level=b.level.values.astype(float), lat=b.latitude.values, lon=b.longitude.values, **out)
        print(f"# saved {f}", flush=True)


def _omega(ops, tgt, u, v, lat_t, plev_pa, R):
    """continuity omega (t, lev, target) from u, v (t, lev, col); levels ascending in p.
    div = du/dx + dv/dy - v tan(lat)/R (spherical metric term at the target)."""
    div = np.stack([_ddx(ops, u[:, k]) + _ddy(ops, v[:, k])
                    - v[:, k][:, tgt] * np.tan(np.deg2rad(lat_t))[None, :] / R
                    for k in range(u.shape[1])], 1)
    om = np.zeros_like(div)
    om[:, 1:] = -np.cumsum(0.5 * (div[:, 1:] + div[:, :-1]) * np.diff(plev_pa)[None, :, None], 1)
    return om


def _plev_fields(lat, tgt, plev, ops, Phi, u, v, R):
    """(t, lev, col) -> target-column PGF, thermal part, omega, u."""
    pgf = -np.stack([_ddx(ops, Phi[:, k]) for k in range(Phi.shape[1])], 1)
    k7 = list(plev).index(_P_SPLIT_HPA)
    thick = -np.stack([_ddx(ops, Phi[:, k] - Phi[:, k7]) for k in range(Phi.shape[1])], 1)
    return {"pgf": pgf, "thick": thick, "deep": np.broadcast_to(pgf[:, [k7]], pgf.shape),
            "omega": _omega(ops, tgt, u, v, lat[tgt], plev * 100.0, R), "u": u[:, :, tgt]}


def _layer_mean(a, plev, p_lo=850.0, p_hi=1000.0):
    """pressure-weighted trapezoid mean over [p_lo, p_hi] on the level axis (axis 1)."""
    k = np.flatnonzero((plev >= p_lo) & (plev <= p_hi))
    pk = plev[k]
    w = np.zeros(pk.size)
    w[:-1] += 0.5 * np.diff(pk)
    w[1:] += 0.5 * np.diff(pk)
    return np.tensordot(a[:, k], w / w.sum(), axes=([1], [0]))


def _model_plev(run, plev, elat, elon, ctx):
    """model checkpoints DAY0..DAY1 -> ERA5 pressure levels on the fit-neighbour columns:
    {Phi, u, v: (t, lev, col), ps, plow: (t, col), below}.  First call fills ``ctx`` with
    the mesh, the target band, the fit operator and the ERA5->column weights."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from enso_model_flux_inputs import _bundle, _col_model
    from enso_zm_offline import _col_weights, _to_plev
    from legoesm import constants
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
    R = constants.R_earth
    rec = {"Phi": [], "u": [], "v": [], "plow": [], "ps": []}
    for d in range(DAY0, DAY1 + 1):
        ck = np.load(os.path.join(run, f"checkpoint_day_{d:04d}.npz"), allow_pickle=False)
        if "col" not in ctx:
            col = _col_model(ck)
            lat = np.degrees(np.asarray(col.mesh.latCell))
            lon = np.degrees(np.asarray(col.mesh.lonCell)) % 360.0
            area = np.asarray(col.mesh.areaCell)
            b = _TARGET_BAND
            tgt = np.flatnonzero((lat >= b[0]) & (lat <= b[1]) & (lon >= b[2]) & (lon <= b[3]))
            ops = selftest(lat, lon, tgt, R)
            nbr = np.unique(np.concatenate([op[0] for op in ops]))
            W = _col_weights(lat, lon, elat, elon)
            # _col_weights normalises rows, so check coverage by geometry: every fit
            # neighbour's cell (C24 ~4 deg) lies inside the fetched ERA5 box
            assert (np.abs(lat[nbr]) <= _PLEV_BOX[0][1] - 3).all() and \
                (lon[nbr] >= _PLEV_BOX[1][0] + 3).all() and (lon[nbr] <= _PLEV_BOX[1][1] - 3).all(), \
                "ERA5 box does not cover the fit neighbours"
            ctx.update(col=col, lat=lat, lon=lon, area=area, tgt=tgt, ops=ops, nbr=nbr, W=W)
        col, lat, nbr = ctx["col"], ctx["lat"], ctx["nbr"]
        state, _ = col.column_view(_bundle(ck))
        u, v = np.asarray(state.u.data), np.asarray(state.v.data)
        T, qv, ps = ck["T"], ck["trc_q_v"], ck["p_s"]
        A, B = ck["meta_vgrid"]
        p_half = A[None, :] * constants.p_ref + B[None, :] * ps[:, None]
        p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
        z_full, _ = compute_heights_from_sigma(T, p_half, q_v=qv)
        phis = np.asarray(ck["phis"]).reshape(-1) if np.size(ck["phis"]) == lat.size else 0.0
        Phi = constants.g * np.asarray(z_full) + np.reshape(phis, (-1, 1))
        for k, f in (("Phi", Phi), ("u", u), ("v", v)):
            g = np.zeros((lat.size, plev.size))
            g[nbr] = _to_plev(f[nbr], p_full[nbr], plev)
            if k == "Phi":
                # below the lowest full level: hydrostatic extrapolation with that level's Tv
                Tv = T[nbr, -1] * (1 + (constants.R_v / constants.R_d - 1) * qv[nbr, -1])
                pl = p_full[nbr, -1][:, None]
                ext = Phi[nbr, -1][:, None] - constants.R_d * Tv[:, None] * np.log(plev[None, :] * 100.0 / pl)
                g[nbr] = np.where(plev[None, :] * 100.0 > pl, ext, g[nbr])
            rec[k].append(g.T)                       # (lev, col)
        rec["plow"].append(p_full[:, -1])
        rec["ps"].append(np.asarray(ps))
    r = {k: np.asarray(val) for k, val in rec.items()}
    r["below"] = (r["plow"][:, nbr] < plev.max() * 100.0).mean()
    return r


def pgf(x_run, y_run, t_run, era5_dir, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from enso_model_flux_inputs import _se_neff
    import enso_bulk_flux_anomaly as e
    from legoesm import constants
    R = constants.R_earth
    ref = list(e._REF_YEARS)
    assert 1997 not in ref, "set ENSO_REF_EXCLUDE=1997"
    E = {y: np.load(os.path.join(era5_dir, f"era5_dec{y}_plev00.npz")) for y in e._YEARS}
    plev = E[1991]["level"]
    elat, elon = E[1991]["lat"], E[1991]["lon"]
    ctx, res = {}, {}
    for nm, run in (("X", x_run), ("Y", y_run), ("T", t_run)):
        r = _model_plev(run, plev, elat, elon, ctx)
        res[nm] = {**_plev_fields(ctx["lat"], ctx["tgt"], plev, ctx["ops"], r["Phi"], r["u"], r["v"], R),
                   "below": r["below"]}
    lat, lon, area, tgt, ops, W = (ctx[k] for k in ("lat", "lon", "area", "tgt", "ops", "W"))
    # ERA5 on model columns
    for y in e._YEARS:
        g = E[y]
        m = {k: g[k].reshape(g[k].shape[:2] + (-1,)) @ W.T for k, _ in _PLEV_VARS}
        res[y] = _plev_fields(lat, tgt, plev, ops, m["Phi"], m["u"], m["v"], R)
        res[y]["w_era5"] = m["w"][:, :, tgt]
    # gate: continuity omega500 vs ERA5 omega500, pooled
    k5 = list(plev).index(500.0)
    a = np.concatenate([res[y]["omega"][:, k5].ravel() for y in e._YEARS])
    o = np.concatenate([res[y]["w_era5"][:, k5].ravel() for y in e._YEARS])
    corr = float(np.corrcoef(a, o)[0, 1])
    slope = float(np.polyfit(o, a, 1)[0])
    gate = corr >= 0.8 and 0.75 <= slope <= 1.25
    print(f"# GATE omega500 continuity vs ERA5 own, 5S-5N 120-280E pooled n={a.size}: "
          f"corr {corr:.3f} slope {slope:.3f} -> {'PASS' if gate else 'FAIL'}")
    k8 = list(plev).index(850.0)
    a8 = np.concatenate([res[y]["omega"][:, k8].ravel() for y in e._YEARS])
    o8 = np.concatenate([res[y]["w_era5"][:, k8].ravel() for y in e._YEARS])
    print(f"#   omega850 (not gated): corr {np.corrcoef(a8, o8)[0, 1]:.3f} slope {np.polyfit(o8, a8, 1)[0]:.3f}")
    print(f"# ERA5 ref {ref}; model fraction of fit-neighbour samples whose lowest full level is above {plev.max():.0f} hPa (Phi extrapolated): "
          + " ".join(f"{nm} {res[nm]['below']:.3f}" for nm in ("X", "Y", "T")))
    tl, tn = lat[tgt], lon[tgt]
    wt = area[tgt]

    def bm(a, box):
        m = (tl >= box[0]) & (tl <= box[1]) & (tn >= box[2]) & (tn <= box[3])
        return (a[..., m] * wt[m]).sum(-1) / wt[m].sum()

    clim = lambda f: np.mean([f(y) for y in ref], 0)  # noqa: E731
    fmt = lambda s: "{:8.3f} +- {:6.3f}".format(*_se_neff(s)[:2])  # noqa: E731
    qty = {
        "pgf_1000_850": lambda r: _layer_mean(r["pgf"], plev) * 1e5,
        "deep700": lambda r: r["deep"][:, 0] * 1e5,
        "thermal_1000_850": lambda r: _layer_mean(r["thick"], plev) * 1e5,
        "pgf850split_thermal": lambda r: _layer_mean(r["pgf"] - np.broadcast_to(
            r["pgf"][:, [k8]], r["pgf"].shape), plev) * 1e5,
        **{f"pgf{int(p)}": (lambda r, i=list(plev).index(p): r["pgf"][:, i] * 1e5)
           for p in (1000.0, 925.0, 850.0, 700.0, 500.0)},
        **{f"u{int(p)}": (lambda r, i=list(plev).index(p): r["u"][:, i])
           for p in (1000.0, 925.0, 850.0, 700.0)},
        "omega500": lambda r: r["omega"][:, k5] * 864.0,   # hPa/day
        "omega850": lambda r: r["omega"][:, k8] * 864.0,
    }
    print("# PGF 1e-5 m/s2 (positive = eastward force); u m/s; omega hPa/day (continuity, both sides)")
    print("# columns: model Y | ERA5 clim | Y/ERA5 | model X-Y | ERA5 1997-clim | T-Y")
    for bn, box in _BOXES.items():
        print(f"## box {bn} {box}")
        for qn, f in qty.items():
            Y = bm(f(res["Y"]), box)
            C = clim(lambda y: bm(f(res[y]), box))
            A97 = bm(f(res[1997]), box) - C
            print(f"  {qn:20s} {fmt(Y)} | {fmt(C)} | {Y.mean() / C.mean():6.2f} | "
                  f"{fmt(bm(f(res['X']), box) - Y)} | {fmt(A97)} | {fmt(bm(f(res['T']), box) - Y)}")
    np.savez(out, plev=plev, tgt_lat=tl, tgt_lon=tn, tgt_area=wt, corr=corr, slope=slope,
             **{f"{k}_{q}": res[k][q] for k in ("X", "Y", "T") for q in ("pgf", "thick", "omega", "u")},
             **{f"E{y}_{q}": res[y][q] for y in e._YEARS for q in ("pgf", "thick", "omega", "u", "w_era5")})


# ---------------------------------------------------------------- low-level zonal momentum budget
# 1000-850 hPa layer (ERA5 levels 1000/925/850), same instrument as ``pgf`` on both sides.
# Integrated terms, Pa (= N/m2, positive eastward): I_x = (layer mean of x) * 150 hPa / g.
# Balance: I_pgf + I_cor + I_hadv + I_vadv + taux + top = I_tend, so ``top`` (momentum
# entering through 850 hPa by turbulence and convective transport, plus instrument error)
# is the residual.  taux = production bulk law, stress ON the atmosphere, both sides.
# Omega: continuity integrated BOTTOM-UP from omega(1000 hPa) = 0, gated at 850 hPa vs
# ERA5's own omega on the ERA5 states.  Samples dropped: every day of every target whose
# fit stencil holds a model column with surface pressure < 1000 hPa (Phi below ground).
_MB_LEV = (850.0, 925.0, 1000.0)
_MB_BOXES = {"w145_200": (-5.0, 5.0, 145.0, 200.0), "nino34": (-5.0, 5.0, 190.0, 240.0)}


def _mb_terms(lat_t, tgt, plev, ops, Phi, u, v, R, Omega):
    """(t, lev, col) on the 13 levels -> per-target (t, 3 lev) terms on 850/925/1000."""
    k = [list(plev).index(p) for p in _MB_LEV]
    pa = np.asarray(_MB_LEV) * 100.0
    ut = u[:, k][:, :, tgt]
    dudx = np.stack([_ddx(ops, u[:, i]) for i in k], 1)
    dudy = np.stack([_ddy(ops, u[:, i]) for i in k], 1)
    div = np.stack([_ddx(ops, u[:, i]) + _ddy(ops, v[:, i])
                    - v[:, i][:, tgt] * np.tan(np.deg2rad(lat_t))[None, :] / R for i in k], 1)
    om = np.zeros_like(div)                     # omega(p) = int_p^1000 div dp'
    om[:, 1] = 0.5 * (div[:, 1] + div[:, 2]) * (pa[2] - pa[1])
    om[:, 0] = om[:, 1] + 0.5 * (div[:, 0] + div[:, 1]) * (pa[1] - pa[0])
    dudp = np.gradient(ut, pa, axis=1)
    return {"pgf": -np.stack([_ddx(ops, Phi[:, i]) for i in k], 1),
            "hadv": -(ut * dudx + v[:, k][:, :, tgt] * dudy),
            "cor": 2 * Omega * np.sin(np.deg2rad(lat_t))[None, None, :] * v[:, k][:, :, tgt],
            "omega": om, "dudp": dudp, "vadv": -om * dudp, "u": ut}


def mombud(y_run, ex_y, era5_dir, out):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from enso_model_flux_inputs import _se_neff
    from enso_zm_offline import _col_weights
    import enso_bulk_flux_anomaly as e
    import pandas as pd
    from legoesm import constants
    R, g0 = constants.R_earth, constants.g
    ref = list(e._REF_YEARS)
    assert 1997 not in ref, "set ENSO_REF_EXCLUDE=1997"
    E = {y: np.load(os.path.join(era5_dir, f"era5_dec{y}_plev00.npz")) for y in ref}
    plev = E[ref[0]]["level"]
    ctx = {}
    r = _model_plev(y_run, plev, E[ref[0]]["lat"], E[ref[0]]["lon"], ctx)
    lat, lon, area, tgt, ops, W = (ctx[k] for k in ("lat", "lon", "area", "tgt", "ops", "W"))
    lt = lat[tgt]
    ok = np.array([(r["ps"][:, op[0]] >= 1.0e5).all() for op in ops])
    print(f"# targets kept (no stencil column with model ps < 1000 hPa on any day): {ok.sum()}/{ok.size}")
    lay = lambda a: _layer_mean(a, np.asarray(_MB_LEV)) * 15000.0 / g0  # noqa: E731  Pa
    S = {"Y": _mb_terms(lt, tgt, plev, ops, r["Phi"], r["u"], r["v"], R, constants.Omega)}
    # surface stress, model: production law on the saved lowest-level extract
    d = dict(np.load(ex_y))
    kd = (d["day"] >= DAY0) & (d["day"] <= DAY1)
    assert np.array_equal(d["day"][kd], np.arange(DAY0, DAY1 + 1))
    S["Y"]["taux"] = np.asarray([_law_taux(d, i)[0] for i in np.flatnonzero(kd)])[:, tgt]
    # ERA5: states on the model columns, own omega kept for the gate, law stress at 10 m
    st = np.load(os.path.join(era5_dir, "static.npz"))
    ocean = st["lsm"] < 0.5
    Ws = _col_weights(lat, lon, st["lat"], st["lon"])[tgt]
    wo = Ws @ ocean.ravel().astype(float)
    for y in ref:
        gE = E[y]
        m = {k: gE[k].reshape(gE[k].shape[:2] + (-1,)) @ W.T for k, _ in _PLEV_VARS}
        S[y] = _mb_terms(lt, tgt, plev, ops, m["Phi"], m["u"], m["v"], R, constants.Omega)
        S[y]["w_era5"] = m["w"][:, [list(plev).index(p) for p in _MB_LEV]][:, :, tgt]
        dd = e.load_year(era5_dir, y)
        t = pd.to_datetime(dd["time"], unit="s")
        kk = np.asarray((t.hour == 0) & (t.month == 12) & (t.day >= 12) & (t.year == y))
        assert kk.sum() == 20 and np.array_equal(dd["time"][kk], gE["time"]), y
        sst = np.where(ocean, dd["sea_surface_temperature"][kk], 300.0)
        _, tau = e.model_fluxes(dd["10m_u_component_of_wind"][kk], dd["10m_v_component_of_wind"][kk],
                                dd["2m_temperature"][kk], dd["2m_dewpoint_temperature"][kk],
                                sst, dd["surface_pressure"][kk])
        tau = np.where(ocean, -np.asarray(tau), 0.0).reshape(kk.sum(), -1)   # on the atmosphere
        S[y]["taux"] = (tau @ Ws.T) / np.where(wo > 0, wo, np.nan)
    # gate: bottom-up continuity omega850 vs ERA5 own, pooled over the band, ERA5 states
    a = np.concatenate([S[y]["omega"][:, 0].ravel() for y in ref])
    o = np.concatenate([S[y]["w_era5"][:, 0].ravel() for y in ref])
    corr, slope = float(np.corrcoef(a, o)[0, 1]), float(np.polyfit(o, a, 1)[0])
    gate = corr >= 0.8 and 0.75 <= slope <= 1.25
    print(f"# GATE omega850 bottom-up continuity vs ERA5 own, 5S-5N 120-280E, n={a.size}: "
          f"corr {corr:.3f} slope {slope:.3f} -> {'PASS' if gate else 'FAIL'}")
    a9 = np.concatenate([S[y]["omega"][:, 1].ravel() for y in ref])
    o9 = np.concatenate([S[y]["w_era5"][:, 1].ravel() for y in ref])
    print(f"#   omega925 (not gated): corr {np.corrcoef(a9, o9)[0, 1]:.3f} slope {np.polyfit(o9, a9, 1)[0]:.3f}")
    for nm in S:
        q = S[nm]
        for t_ in ("pgf", "hadv", "cor", "vadv", "u"):
            q[f"I_{t_}"] = lay(q[t_]) if t_ != "u" else _layer_mean(q["u"], np.asarray(_MB_LEV))
        q["I_tend"] = np.broadcast_to((q["I_u"][-1] - q["I_u"][0]) / ((DAY1 - DAY0) * 86400.0)
                                      * 15000.0 / g0, q["I_u"].shape)
        q["top"] = q["I_tend"] - (q["I_pgf"] + q["I_cor"] + q["I_hadv"] + q["I_vadv"] + q["taux"])
        if nm != "Y":
            q["I_vadv_own"] = lay(-q["w_era5"] * q["dudp"])
            q["top_own"] = q["I_tend"] - (q["I_pgf"] + q["I_cor"] + q["I_hadv"] + q["I_vadv_own"]
                                          + q["taux"])
    # vertical-advection bound for the model: |ERA5-own omega, clim per target/level| x |model du/dp|
    wc = np.mean([np.abs(S[y]["w_era5"]).mean(0) for y in ref], 0)
    S["Y"]["I_vadv_bound"] = lay(wc[None] * np.abs(S["Y"]["dudp"]))
    print("# 1000-850 hPa layer, 00 UTC Dec 12-31; Pa (=N/m2) positive eastward; u_layer m/s")
    print("# columns: model Y (normal Dec) +- SE | ERA5 clim +- SE | Y - ERA5 +- SE")
    print(f"# ERA5 ref {ref}; SE: model daily N_eff, ERA5 std of {len(ref)} year-means / sqrt(n)")
    rows = ["I_pgf", "I_cor", "I_hadv", "I_vadv", "I_vadv_bound", "I_vadv_own", "taux", "I_tend",
            "top", "top_own", "I_u"]
    for bn, box in _MB_BOXES.items():
        m = ok & (lt >= box[0]) & (lt <= box[1]) & (lon[tgt] >= box[2]) & (lon[tgt] <= box[3])
        w = area[tgt][m]
        bm = lambda a: (a[:, m] * w).sum(-1) / w.sum()  # noqa: E731
        print(f"## box {bn} {box}: {m.sum()} targets kept of "
              f"{((lt >= box[0]) & (lt <= box[1]) & (lon[tgt] >= box[2]) & (lon[tgt] <= box[3])).sum()}")
        for rn in rows:
            if rn in S["Y"]:
                my, sy, _ = _se_neff(bm(S["Y"][rn]))
            else:
                my, sy = np.nan, np.nan
            if rn in S[ref[0]]:
                ym = np.array([bm(S[y][rn]).mean() for y in ref])
                mc, sc = ym.mean(), ym.std(ddof=1) / np.sqrt(ym.size)
            else:
                mc, sc = np.nan, np.nan
            print(f"  {rn:13s} {my:9.4f} +- {sy:7.4f} | {mc:9.4f} +- {sc:7.4f} | "
                  f"{my - mc:9.4f} +- {np.hypot(sy, sc):7.4f}")
        # signed ratio of means: a per-year mean of ratios lets a westerly year flip sign
        cy = -bm(S["Y"]["taux"]).mean() / bm(S["Y"]["I_u"]).mean()
        ce = -np.mean([bm(S[y]["taux"]).mean() for y in ref]) / np.mean([bm(S[y]["I_u"]).mean() for y in ref])
        print(f"  drag per unit layer wind -taux/u_layer (Pa s/m): model {cy:.5f} "
              f"ERA5 {ce:.5f} ratio {cy / ce:.3f}")
    np.savez(out, corr=corr, slope=slope, ok=ok, tgt_lat=lt, tgt_lon=lon[tgt], tgt_area=area[tgt],
             **{f"{nm}_{k}": v for nm in S for k, v in S[nm].items()})


# ---------------------------------------------------------------- the model's own momentum budget
# momdiag_day_NNNN.npz (--momentum-budget-diag): daily means of every step's wind change split into
# the Lagrangian dynamics (lag), the remap (= vertical advection) and the applied physics, plus the
# physics' per-process rows.  Integrated over [850, 1000] hPa with fractional layer weights
# (process_ledger.pressure_band_weight) on the window-mean p_s; Pa (= N/m2), positive eastward.
# F850_x = -(row x integrated above 850 hPa): the momentum process x moves down through 850 hPa
# (valid for a process with no flux through the model top).  ERA5 terms come from mombud's npz.
_MB2_FILES = range(int(DAY0) + 1, int(DAY1) + 1)        # windows [d-1, d): Dec 12 00Z .. Dec 31 00Z


def _band_int(x, p_half, lo, hi, g0):
    """sum_k x_k dp_k w_k / g over the pressure band [lo, hi) Pa; x (..., col, lev)."""
    from legoesm.diagnostics.process_ledger import pressure_band_weight
    w = np.asarray(pressure_band_weight(p_half, lo, hi))
    return (x * w * np.diff(p_half, axis=-1)).sum(-1) / g0


def mombud2(run, mombud_npz, ctl_run, era5_dir, out, ex_run):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from enso_model_flux_inputs import _se_neff
    from enso_zm_offline import _to_plev
    import enso_bulk_flux_anomaly as e
    from legoesm import constants
    from legoesm.diagnostics.process_ledger import LEDGER_PROCESSES
    g0, R = constants.g, constants.R_earth
    ref = list(e._REF_YEARS)
    assert ref == [y for y in range(1991, 2001) if y != 1997], f"pre-registered ERA5 years, got {ref}"
    P = list(LEDGER_PROCESSES)
    import hashlib
    # the registered ERA5/snapshot budget (mombud, probe a37c1dc860, job 11421861)
    assert hashlib.md5(open(mombud_npz, "rb").read()).hexdigest() == "08f1f79f964d9bced8865a2a25f5e0f6", "unregistered mombud.npz"
    M = dict(np.load(mombud_npz))
    tgt_lat, tgt_lon, tgt_area, ok = M["tgt_lat"], M["tgt_lon"], M["tgt_area"], M["ok"]
    ck0 = np.load(os.path.join(run, f"checkpoint_day_{int(DAY0):04d}.npz"))
    A, B = ck0["meta_vgrid"]
    # ---- (0) provenance: registered commits, config differs from the control only in output rows
    import json
    sha_run = str(ck0["_git_sha"])
    sha_ctl = str(np.load(os.path.join(ctl_run, f"checkpoint_day_{int(DAY0):04d}.npz"))["_git_sha"])
    print(f"# (0) commits: run {sha_run} control {sha_ctl}")
    # the registered control is the normal-December arm the pinned mombud.npz was made from
    assert os.path.realpath(ctl_run) == os.path.realpath(
        "/burg/glab/users/pg2328/enso_logs/dec97/run_decclim9100"), f"unregistered control {ctl_run}"
    assert sha_run.startswith("438f18a8e1") and sha_ctl.startswith("b58586c9f8"), "GATE (0) FAIL: commits"
    for d in [335] + list(range(int(DAY0) - 1, int(DAY1) + 1)):     # every checkpoint read
        assert str(np.load(os.path.join(run, f"checkpoint_day_{d:04d}.npz"))["_git_sha"]) == sha_run, d
    for y in ref:                                   # 00 UTC Dec 12-31, every ERA5 term the probe reads
        for k in ("I_pgf", "I_cor", "I_hadv", "I_vadv_own", "top_own"):
            assert M[f"{y}_{k}"].shape == (20, tgt_lat.size), (y, k, M[f"{y}_{k}"].shape)
    for d in (335, int(DAY1)):                      # the control checkpoints gate (1) compares against
        assert str(np.load(os.path.join(ctl_run, f"checkpoint_day_{d:04d}.npz"))["_git_sha"]) == sha_ctl, d
    # the momdiag sidecars carry no commit: they are accepted only from the run directory whose
    # every checkpoint passed above, each with its own day / dt / process order (asserted below)

    def _flat(d, p_=""):
        return ({k2: v2 for k, v in d.items() for k2, v2 in _flat(v, f"{p_}.{k}" if p_ else k).items()}
                if isinstance(d, dict) else {p_: d})
    ca = _flat(json.load(open(os.path.join(run, "experiment_config.json"))))
    cb = _flat(json.load(open(os.path.join(ctl_run, "experiment_config.json"))))
    diff = sorted(k for k in set(ca) | set(cb) if ca.get(k, "<absent>") != cb.get(k, "<absent>"))
    print(f"# (0) resolved-config rows that differ: {diff}")
    assert set(diff) <= {"output.momentum_budget_diag", "output.output_dir"}, "GATE (0) FAIL: config"
    # ---- (1) replaced (vote 2026-11-28): the GPU rerun is not bitwise; it is scored ALONE, and the
    # statistical gate (1s) below checks it reproduces the control's normal-December climate
    # ---- daily terms
    rec = {k: [] for k in ("lag", "remap", "phys", "ret", "rows", "F850", "tend", "rowerr", "colint")}
    for d in _MB2_FILES:
        z = np.load(os.path.join(run, f"momdiag_day_{d:04d}.npz"))
        assert int(z["n_steps"]) == 288, (d, int(z["n_steps"]))
        assert abs(float(z["day"]) - d) < 1e-9 and float(z["dt"]) == 300.0, (d, float(z["day"]), float(z["dt"]))
        assert list(z["processes"]) == P, list(z["processes"])
        ph = A[None, :] * constants.p_ref + B[None, :] * z["p_s"][:, None]
        lay = lambda x: _band_int(x, ph, 85000.0, 100000.0, g0)  # noqa: E731
        abv = lambda x: _band_int(x, ph, 0.0, 85000.0, g0)  # noqa: E731
        rows = z["momentum_rows"][:, :, 0, :]                     # (col, proc, lev), du only
        rec["lag"].append(lay(z["du_lag"]))
        rec["remap"].append(lay(z["du_remap"]))
        rec["phys"].append(lay(z["du_phys"]))
        rec["ret"].append(lay(z["du_phys_ret"]))
        rec["rows"].append(np.stack([lay(rows[:, i]) for i in range(len(P))], 1))
        rec["F850"].append(np.stack([-abv(rows[:, i]) for i in range(len(P))], 1))
        rec["colint"].append(np.stack([_band_int(rows[:, i], ph, 0.0, 2.0e5, g0)
                                       for i in range(len(P))], 1))
        u0 = np.load(os.path.join(run, f"checkpoint_day_{d - 1:04d}.npz"))["u"]
        u1 = np.load(os.path.join(run, f"checkpoint_day_{d:04d}.npz"))["u"]
        rec["tend"].append(lay((u1 - u0) / 86400.0))
        rel = np.abs(rows.sum(1) - z["du_phys_ret"]).max() / max(np.abs(z["du_phys_ret"]).max(), 1e-30)
        rec["rowerr"].append(rel)
    r = {k: np.asarray(v) for k, v in rec.items()}
    print(f"# (4) rows vs returned physics, worst daily max rel err: {r['rowerr'].max():.2e} (gate 1e-9)")
    assert r["rowerr"].max() <= 1e-9, "GATE (4) FAIL"
    # target columns = mombud's (same mesh order); the ok mask drops below-ground stencils as before
    ckc = np.load(os.path.join(run, f"momdiag_day_{_MB2_FILES[0]:04d}.npz"))
    lat_all = np.degrees(ckc["lat"])
    lon_all = np.degrees(ckc["lon"]) % 360.0
    b = _TARGET_BAND
    tgt = np.flatnonzero((lat_all >= b[0]) & (lat_all <= b[1]) & (lon_all >= b[2]) & (lon_all <= b[3]))
    assert np.allclose(lat_all[tgt], tgt_lat) and np.allclose(lon_all[tgt], tgt_lon), "target mismatch"
    # ---- (3) omega gate on the SAME checkpoint states: model omga vs bottom-up continuity
    # (reported, never fatal: the budget does not use omega)
    E0 = np.load(os.path.join(era5_dir, f"era5_dec{ref[0]}_plev00.npz"))
    plev = E0["level"]
    ctx = {}
    rm = _model_plev(run, plev, E0["lat"], E0["lon"], ctx)
    ops = ctx["ops"]
    S = _mb_terms(tgt_lat, tgt, plev, ops, rm["Phi"], rm["u"], rm["v"], R, constants.Omega)
    om_m = []
    for d in range(int(DAY0), int(DAY1) + 1):
        ck = np.load(os.path.join(run, f"checkpoint_day_{d:04d}.npz"))
        n = int(ck["_resolution"])
        om = ck["omga"][:, 3:3 + n, 3:3 + n].reshape(6 * n * n, -1)
        # post-physics p_s (the physics moves layer mass by its water only, ~0.1 Pa/step)
        ph = A[None, :] * constants.p_ref + B[None, :] * ck["p_s"][:, None]
        # fv_mapz interpolates omga to the log-pressure layer midpoints
        pf = np.exp(0.5 * (np.log(ph[:, :-1]) + np.log(ph[:, 1:])))
        om_m.append(_to_plev(om[tgt], pf[tgt], np.asarray(_MB_LEV)))     # (tgt, 3)
    om_m = np.asarray(om_m)                                               # (t, tgt, 3)
    for j, pl in ((0, 850), (1, 925)):
        a_ = S["omega"][:, j][:, ok].ravel()          # above-ground stencils only (mombud's ok)
        o_ = om_m[:, :, j][:, ok].ravel()
        if not (np.isfinite(a_).all() and np.isfinite(o_).all() and o_.std() > 0 and a_.std() > 0):
            print(f"# (3) omega{pl}: FAIL (non-finite or constant field)")
            continue
        c_, s_ = float(np.corrcoef(a_, o_)[0, 1]), float(np.polyfit(o_, a_, 1)[0])
        tag = (" -> " + ("PASS" if (c_ >= 0.8 and 0.75 <= s_ <= 1.25) else "FAIL")) if pl == 850 else ""
        print(f"# (3) omega{pl} continuity vs model omga, same states, n={a_.size}: corr {c_:.3f} slope {s_:.3f}{tag}")
    # ---- the diag run's own snapshot budget, mombud's estimator unchanged (layer integrals, law stress)
    lay_p = lambda a: _layer_mean(a, np.asarray(_MB_LEV)) * 15000.0 / g0  # noqa: E731  Pa
    dx = dict(np.load(ex_run))
    kd = (dx["day"] >= DAY0) & (dx["day"] <= DAY1)
    assert np.array_equal(dx["day"][kd], np.arange(DAY0, DAY1 + 1))
    assert str(dx["git_sha"]) == sha_run, ("extract not from this run", str(dx["git_sha"]))
    # same SST field as the control's registered extract (the one mombud.npz was built from)
    ex_ctl = os.path.join(os.path.dirname(os.path.realpath(ctl_run)), "ex_decclim9100.npz")
    assert hashlib.md5(open(ex_ctl, "rb").read()).hexdigest() == "83477e24cb6ccdad1fb0c0ca0f013f53", ex_ctl
    assert np.array_equal(dx["sst"], np.load(ex_ctl)["sst"]), "extract SST"
    for i_, d_ in zip(np.flatnonzero(kd), range(int(DAY0), int(DAY1) + 1)):     # the extract IS this run
        assert np.array_equal(dx["ps"][i_], np.load(os.path.join(run, f"checkpoint_day_{d_:04d}.npz"))["p_s"]), d_
    S["taux"] = np.asarray([_law_taux(dx, i)[0] for i in np.flatnonzero(kd)])[:, tgt]
    for t_ in ("pgf", "hadv", "cor", "vadv"):
        S[f"I_{t_}"] = lay_p(S[t_])
    S["I_u"] = _layer_mean(S["u"], np.asarray(_MB_LEV))
    S["I_tend"] = np.broadcast_to((S["I_u"][-1] - S["I_u"][0]) / ((DAY1 - DAY0) * 86400.0)
                                  * 15000.0 / g0, S["I_u"].shape)
    S["top"] = S["I_tend"] - (S["I_pgf"] + S["I_cor"] + S["I_hadv"] + S["I_vadv"] + S["taux"])
    # ---- (1s) statistical gate, 145-200E 5S-5N (pre-registered box): daily paired differences
    # diag - control, lag-1 autocorrelation-adjusted SE; |mean| <= 2 SE for every quantity, else no verdict
    import xarray as xr
    # stencils above ground in BOTH runs (control's mombud mask and this run's own)
    ok = ok & np.array([(rm["ps"][:, op[0]] >= 1.0e5).all() for op in ops])
    print(f"# targets kept, both runs above ground: {ok.sum()}/{ok.size}")
    bx = _MB_BOXES["w145_200"]
    m1 = ok & (tgt_lat >= bx[0]) & (tgt_lat <= bx[1]) & (tgt_lon >= bx[2]) & (tgt_lon <= bx[3])
    b1 = lambda a: (a[:, m1] * tgt_area[m1]).sum(-1) / tgt_area[m1].sum()  # noqa: E731

    def _cmor_box(rd, var):
        f = sorted(glob.glob(os.path.join(rd, "cmor", "day", f"{var}_day_*.nc")))
        assert len(f) == 1, (rd, var, f)
        x = xr.open_dataset(f[0])[var]
        x = x.sel(time=(x["time.month"] == 12) & (x["time.day"] >= 12) & (x["time.day"] <= 30))
        assert [(t.year, t.month, t.day) for t in x["time"].values] == [(1997, 12, d) for d in range(12, 31)], (rd, var)
        x = x.sel(lat=slice(bx[0], bx[1]))
        x = x.where((x["lon"] % 360.0 >= bx[2]) & (x["lon"] % 360.0 <= bx[3]), drop=True)
        wl = np.cos(np.deg2rad(x["lat"]))
        return np.asarray(x.weighted(wl).mean(("lat", "lon")))

    g1 = {}
    for k in ("I_u", "taux", "top"):          # 00Z Dec 12..30 snapshots, the CMOR days' span
        g1[k] = (b1(S[k]) - b1(M[f"Y_{k}"]))[:-1]
    for v in ("psl", "pr"):
        g1[v] = _cmor_box(run, v) - _cmor_box(ctl_run, v)
    ok1 = True
    for k, dser in g1.items():
        mu, se = _se_neff(dser)[:2]
        p1 = bool(np.isfinite([mu, se]).all() and abs(mu) <= 2.0 * se)
        ok1 &= p1
        print(f"# (1s) {k}: diag - control mean {mu:.4g} +- {se:.4g} (n={dser.size}) -> {'PASS' if p1 else 'FAIL'}")
    assert ok1, "GATE (1s) FAIL: the diagnostic run does not reproduce the control's December"
    # ---- box statistics
    rows_out = {"I_lag": r["lag"], "I_remap": r["remap"], "I_phys": r["phys"], "I_tend": r["tend"]}
    for i, nm in enumerate(P):
        if np.abs(r["rows"][:, :, i]).max() > 0 or np.abs(r["F850"][:, :, i]).max() > 0:
            rows_out[f"I_{nm}"] = r["rows"][:, :, i]
            rows_out[f"F850_{nm}"] = r["F850"][:, :, i]
            rows_out[f"COL_{nm}"] = r["colint"][:, :, i]     # whole column: 0 for a pure flux divergence
    rows_out["F850_mix"] = r["F850"][:, :, P.index("turbulence")] + r["F850"][:, :, P.index("convection")]
    rows_out["I_dyn"] = r["lag"] + r["remap"]
    rows_out["closure"] = r["lag"] + r["remap"] + r["phys"] - r["tend"]
    era = {"I_remap": "I_vadv_own", "F850_mix": "top_own"}
    era_sum = {"I_dyn": ("I_pgf", "I_cor", "I_hadv", "I_vadv_own")}   # post-hoc, not pre-registered
    boxes = {}
    for bn, box in _MB_BOXES.items():                # pass 1: every gate, every box, before any number
        m = ok & (tgt_lat >= box[0]) & (tgt_lat <= box[1]) & (tgt_lon >= box[2]) & (tgt_lon <= box[3])
        w = tgt_area[m]
        bm = (lambda m, w: lambda a: (a[:, tgt][:, m] * w).sum(-1) / w.sum())(m, w)
        bE = (lambda m, w: lambda a: (a[:, m] * w).sum(-1) / w.sum())(m, w)
        dterm = np.abs(np.stack([bm(rows_out[k]) for k in ("I_lag", "I_remap", "I_phys", "I_tend")])).max(0)
        dclo = np.abs(bm(rows_out["closure"]))
        worst = float((dclo / np.maximum(dterm, 1e-30)).max())
        print(f"# (2) {bn}: {m.sum()} targets, worst daily closure / largest term {worst:.4f} "
              f"-> {'PASS' if worst <= 0.05 else 'FAIL'}")
        assert worst <= 0.05, f"GATE (2) FAIL in {bn}"
        stats = {rn: _se_neff(bm(arr))[:2] for rn, arr in rows_out.items()}
        assert all(np.isfinite(v).all() for v in stats.values()), (bn, stats)
        cmp_ = {}
        for rn in rows_out:
            keys = (era[rn],) if rn in era else era_sum.get(rn)
            if keys:
                ym = np.array([sum(bE(M[f"{y}_{k}"]).mean() for k in keys) for y in ref])
                mc, sc = ym.mean(), ym.std(ddof=1) / np.sqrt(ym.size)
                assert np.isfinite([mc, sc]).all(), (bn, rn, mc, sc)
                cmp_[rn] = (mc, sc)
        # interpretation gates (codex/GLM): (5) the remap reads as Eulerian vertical advection
        # only if the Lagrangian term matches the snapshot pgf + cor + hadv to 0.015 Pa;
        # (6) the convective flux inversion needs a column-conserving scheme: |COL_convection|
        # <= 10% of max(|F850_convection|, 0.005 Pa)
        # the diag run's own snapshot terms (scored alone, vote T8)
        old = float(np.mean(sum(bE(S[t_]) for t_ in ("I_pgf", "I_cor", "I_hadv"))))
        # (2b, GLM) the time-mean box closure must be small against the 0.015 Pa signal
        clo_m = abs(stats["closure"][0])
        g2b = clo_m <= 0.005
        g5 = abs(stats["I_lag"][0] - old) <= 0.015 and abs(old) > 0.015 and g2b
        # per column-day magnitudes: no cancellation across days or columns
        ic = P.index("convection")
        # per column-day bound, met on >= 90% of the box's column-days
        cc = np.abs(r["colint"][:, tgt][:, m, ic])
        ff = np.abs(r["F850"][:, tgt][:, m, ic])
        # weighted by |F850| (GLM): the failing column-days cannot carry the flux unseen
        frac6 = float(((cc <= 0.1 * np.maximum(ff, 0.005)) * ff).sum() / max(ff.sum(), 1e-30))
        col_abs, f_abs = float(cc.mean()), float(ff.mean())
        g6 = frac6 >= 0.9 and g2b
        gl = (f"# (5) {bn}: I_lag {stats['I_lag'][0]:.4f} vs snapshot pgf+cor+hadv {old:.4f} (tol 0.015 Pa) -> "
              f"{'PASS' if g5 else 'FAIL'};  (6) mean |column convection| {col_abs:.4f} vs mean "
              f"|F850_convection| {f_abs:.4f}, column-days within 10% (floor 0.005 Pa) {frac6:.3f} (need 0.9)"
              f" -> {'PASS' if g6 else 'FAIL'};  (2b) |mean closure| {clo_m:.4f} Pa (need <= 0.005) -> "
              f"{'PASS' if g2b else 'FAIL'}")
        taux_y = float(bE(S["taux"]).mean())
        assert np.isfinite(taux_y), bn
        boxes[bn] = (bm, bE, stats, cmp_, g5, g6, gl, taux_y)
    print("# 1000-850 hPa layer, daily means Dec 12 00Z - Dec 31 00Z (19 days); Pa positive eastward")
    print("# columns: model +- SE(daily N_eff) | ERA5 clim +- SE | model - ERA5 +- SE (ERA5 only where defined)")
    print("# ERA5: 00 UTC snapshots, own omega; its residual includes analysis increments (caveat)")
    res = {}
    for v in boxes.values():
        print(v[-2])
    for bn, (bm, bE, stats, cmp_, g5, g6, _, taux_y) in boxes.items():        # pass 2: numbers
        print(f"## box {bn} {_MB_BOXES[bn]}")
        for rn in rows_out:
            my, sy = stats[rn]
            line = f"  {rn:18s} {my:9.4f} +- {sy:7.4f}"
            if rn in cmp_:
                mc, sc = cmp_[rn]
                dd, sd = my - mc, np.hypot(sy, sc)
                line += f" | {mc:9.4f} +- {sc:7.4f} | {dd:9.4f} +- {sd:7.4f}"
                if rn in era:
                    ok_ = dd <= -0.015 and abs(dd) / sd >= 2
                    valid = g5 if rn == "I_remap" else g6
                    tag = ("CONFIRMED" if ok_ else "not confirmed") if valid else "UNDECIDED (gate)"
                    # the pre-registered rule is the 145-200E box; Nino3.4 is reference
                    line += f"  [{tag}{'' if bn == 'w145_200' else ', reference'}]"
                    res[(bn, rn)] = (dd, sd, ok_ and valid, valid)
                else:
                    line += "  [post-hoc]"
            print(line)
        print(f"  I_phys {stats['I_phys'][0]:9.4f} vs law taux (00Z, this run) + F850_mix "
              f"{taux_y + stats['F850_mix'][0]:9.4f}")
    for bn in boxes:
        rb = {k[1]: v for k, v in res.items() if k[0] == bn}
        conf = [k for k, v in rb.items() if v[2]]
        und = [k for k, v in rb.items() if not v[3]]
        lab = "VERDICT" if bn == "w145_200" else "reference (not pre-registered)"
        if conf:
            msg = f"CONFIRMED {conf}"
        elif und:
            msg = "not confirmed among the decidable hypotheses"
        else:
            west = {k: v for k, v in rb.items() if v[0] < 0 and v[3]}
            msg = ("residual not carried by either; " + (
                f"largest westward D: {min(west, key=lambda k: west[k][0])} "
                f"{min(v[0] for v in west.values()):.4f}" if west else "no westward D"))
        print(f"# {lab} {bn}: {msg}" + (f"; UNDECIDED by gate: {und}" if und else ""))
    np.savez(out, **{k: v for k, v in rows_out.items()}, tgt=tgt, om_model=om_m, om_cont=S["omega"])


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"cmor": cmor, "fetch": fetch, "budget": budget, "era5prof": era5prof,
     "fetch_plev": fetch_plev, "pgf": pgf, "mombud": mombud, "mombud2": mombud2}[cmd](*a)
