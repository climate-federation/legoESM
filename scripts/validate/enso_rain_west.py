"""Why does the normal-December arm's tropical Pacific rain sit too far west?

Arm Y of the Dec-1997 fixed-SST pair (Dec 1991-2000 mean SST, 30 days from the
ERA5 1997-12-01 state), scored against the ERA5 1991-2000 December mean over the
same calendar days (Dec 12-30).  Companion to ``enso_wind_response.py``.

Candidate causes and the measurement that separates them:
  (a) prescribed SST pattern     model held SST vs ERA5 SST, same 5-degree cells
  (d) reference not like-for-like ERA5 target with and without Dec 1997, median
  (b) convection                 rain vs column water vapour (CWV), model vs ERA5
  (c) moisture supply            CWV and q(925, 1000 hPa) at fixed SST; E and P-E
  (e) circulation                500 hPa ascent, model vs ERA5
  spin-up                        Y days 12-20 vs 21-30

  fetch ERA5_DIR             ERA5 00 UTC CWV, q and omega (925/1000, 500 hPa)
  extract RUN OUT.npz        per checkpoint: CWV, q at 925/1000 hPa, omega 500
  analyze Y_RUN EX_Y ERA5_DIR

Model columns -> 5 degrees: area overlap (each 5-degree cell sampled at 0.25 deg,
each sample given to the nearest column centre).
Instrument control: the held SST pushed through that map must reproduce the CMOR
``tos`` written by the run (a bilinear sensitivity was dropped: its control failed).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DAY0, DAY1 = 345, 363            # CMOR rain days = Dec 12..30; CWV needs checkpoints 345..364
_REGION = (-15.0, 15.0, 120.0, 280.0)
_NINO34 = (-5.0, 5.0, 190.0, 240.0)
_WEST = (-5.0, 5.0, 120.0, 160.0)
_CWV_BINS = np.arange(30.0, 72.0, 2.0)
_SST_BINS = np.arange(296.0, 304.5, 0.5)
_MIN_COUNT = 10                  # per bin, in BOTH datasets
_LEVELS_Q = (925, 1000)
_ERA5_Q = "era5_dec{y}_q00.npz"


def _years():
    from enso_bulk_flux_anomaly import _YEARS
    return list(_YEARS)


# ---------------------------------------------------------------- ERA5
def fetch(era5_dir):
    import gcsfs
    import pandas as pd
    import xarray as xr
    import enso_bulk_flux_anomaly as e
    ds = xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(e._WB2), chunks=None)
    st = np.load(os.path.join(era5_dir, "static.npz"))
    for y in _years():
        f = os.path.join(era5_dir, _ERA5_Q.format(y=y))
        if os.path.exists(f):
            continue
        t = pd.date_range(f"{y}-12-12 00:00", f"{y}-12-31 00:00", freq="1D")
        b = ds.sel(time=t).sel(**e._BOX)
        cwv = b["total_column_water_vapour"].transpose("time", "latitude", "longitude").load()
        q = b["specific_humidity"].sel(level=list(_LEVELS_Q)).transpose(
            "time", "level", "latitude", "longitude").load()
        w = b["vertical_velocity"].sel(level=500).transpose("time", "latitude", "longitude").load()
        assert np.array_equal(cwv.latitude.values, st["lat"]) \
            and np.array_equal(cwv.longitude.values, st["lon"]), y
        np.savez(f, time=t.values.astype("datetime64[s]").astype(np.int64), src=e._WB2,
                 level=np.asarray(_LEVELS_Q), cwv=cwv.values, q=q.values, w500=w.values)
        print(f"# saved {f}", flush=True)


# ---------------------------------------------------------------- model
def extract(run_dir, out):
    from enso_model_flux_inputs import _bundle, _col_model
    from legoesm import constants
    rec = {k: [] for k in ("day", "cwv", "q925", "q1000", "w500")}
    col = None
    for d in range(DAY0, DAY1 + 2):
        ck = np.load(os.path.join(run_dir, f"checkpoint_day_{d:04d}.npz"), allow_pickle=False)
        if col is None:
            col = _col_model(ck)
            lat = np.degrees(np.asarray(col.mesh.latCell))
            lon = np.degrees(np.asarray(col.mesh.lonCell)) % 360.0
            area = np.asarray(col.mesh.areaCell)
        A, B = ck["meta_vgrid"]
        ps = ck["p_s"]
        p_half = A[None, :] * constants.p_ref + B[None, :] * ps[:, None]
        dp = np.diff(p_half, axis=1)
        assert (dp > 0).all(), "interfaces must increase downward"
        q = ck["trc_q_v"]                         # specific humidity (repo convention)
        rec["cwv"].append((q * dp).sum(1) / constants.g)
        lnp = np.log(0.5 * (p_half[:, :-1] + p_half[:, 1:]))
        for lev in _LEVELS_Q:
            rec[f"q{lev}"].append(np.array([np.interp(np.log(lev * 100.0), lnp[i], q[i], right=np.nan)
                                            for i in range(q.shape[0])]))
        om = _native_cols(ck["omga"], q.shape[0])
        # control: the same slicing applied to the native temperature gives the checkpoint's T
        assert np.allclose(_native_cols(ck["state_pt"], q.shape[0]), ck["T"]), "native->column order"
        rec["w500"].append(np.array([np.interp(np.log(5e4), lnp[i], om[i]) for i in range(q.shape[0])]))
        rec["day"].append(d)
    np.savez(out, lat=lat, lon=lon, area=area, **{k: np.asarray(v) for k, v in rec.items()})
    c = np.asarray(rec["cwv"])
    print(f"extract {run_dir}: days {DAY0}..{DAY1 + 1}; CWV 20S-20N range "
          f"{np.nanmin(c[:, np.abs(lat) < 20]):.1f}..{np.nanmax(c[:, np.abs(lat) < 20]):.1f} mm")


def _native_cols(a, ncol):
    """(6, n[+2ng], n[+2ng], km) native face array -> (ncol, km) columns, face-major."""
    a = np.asarray(a)
    n = int(round(np.sqrt(ncol / 6)))
    g = (a.shape[1] - n) // 2
    return a[:, g:g + n, g:g + n].reshape(ncol, -1)


def _overlap_matrix(lat, lon, lat5, lon5, sub=0.25):
    """(ncell5, ncol) area-overlap weights: 0.25 deg samples -> nearest column centre."""
    from scipy.spatial import cKDTree
    xyz = lambda la, lo: np.stack([np.cos(np.radians(la)) * np.cos(np.radians(lo)),  # noqa: E731
                                   np.cos(np.radians(la)) * np.sin(np.radians(lo)),
                                   np.sin(np.radians(la))], -1)
    tree = cKDTree(xyz(lat, lon))
    d5 = lat5[1] - lat5[0]
    off = np.arange(-d5 / 2 + sub / 2, d5 / 2, sub)
    M = np.zeros((lat5.size * lon5.size, lat.size))
    for i, la in enumerate(lat5):
        sla = la + off
        for j, lo in enumerate(lon5):
            g1, g2 = np.meshgrid(sla, lo + off, indexing="ij")
            _, idx = tree.query(xyz(g1.ravel(), g2.ravel()))
            np.add.at(M[i * lon5.size + j], idx, np.cos(np.radians(g1.ravel())))
    return M / M.sum(1, keepdims=True)


def _to5(field, M, shape):
    """area-overlap average; a 5-degree cell is NaN unless all its overlap weight is finite."""
    f = np.asarray(field)
    ok = np.isfinite(f)
    num, den = np.where(ok, f, 0.0) @ M.T, ok.astype(float) @ M.T
    return np.where(den > 1 - 1e-9, num / np.where(den > 0, den, 1.0), np.nan).reshape(f.shape[:-1] + shape)


def _box(lat, lon, b):
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return (la >= b[0]) & (la <= b[1]) & (lo >= b[2]) & (lo <= b[3])


def _bm(a, lat, lon, b, ocean):
    a = np.asarray(a)
    m = _box(lat, lon, b) & ocean & np.isfinite(a.reshape((-1,) + a.shape[-2:])).all(0)
    assert m.any(), b
    w = np.cos(np.radians(lat))[:, None] * np.ones(lon.size)
    return (a[..., m] * w[m]).sum(-1) / w[m].sum()


def _binned(x, y, bins, xe, ye):
    """bin means of y vs x for model (x,y) and ERA5 (xe,ye); day-blocked SE; both need _MIN_COUNT."""
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        out = []
        for xx, yy in ((x, y), (xe, ye)):          # (ndays, ncell)
            k = (xx >= lo) & (xx < hi) & np.isfinite(yy)
            n = int(k.sum())
            per_day = [yy[t][k[t]].mean() for t in range(xx.shape[0]) if k[t].any()]
            se = np.std(per_day, ddof=1) / np.sqrt(len(per_day)) if len(per_day) > 1 else np.nan
            out.append((n, yy[k].mean() if n else np.nan, se))
        if min(out[0][0], out[1][0]) >= _MIN_COUNT:
            rows.append((lo, hi, *out[0], *out[1]))
    return rows


def analyze(y_run, ex_y, rw_y, era5_dir):
    import pandas as pd
    from enso_wind_response import _cmor_daily, _era5_5deg
    from enso_model_flux_inputs import _se_neff
    yd, lat5, lon5, fy = _cmor_daily(y_run)
    shape = (lat5.size, lon5.size)
    ex, rw = np.load(ex_y), np.load(rw_y)
    lat, lon = rw["lat"], rw["lon"]
    assert np.allclose(lat, ex["lat"]) and np.allclose(lon, ex["lon"])
    assert list(rw["day"]) == list(range(DAY0, DAY1 + 2))
    M = _overlap_matrix(lat, lon, lat5, lon5)
    st = np.load(os.path.join(era5_dir, "static.npz"))
    elat, elon = st["lat"], st["lon"]
    lsm5 = _era5_5deg(st["lsm"].astype(float), elat, elon, lat5, lon5)
    ocean = np.isfinite(lsm5) & (lsm5 < 0.5) & _box(lat5, lon5, _REGION)
    print(f"# arm Y {y_run}; CMOR {fy}; days {DAY0}-{DAY1} (Dec 12-30); "
          f"ERA5 Dec 1991-2000 same days; {int(ocean.sum())} ocean 5-deg cells in {_REGION}")

    # ---- control: held SST through both maps vs the run's own CMOR tos
    tos = yd["tos"].mean(0)
    d = np.abs(_to5(ex["sst"], M, shape) - tos)[ocean]
    print(f"  control SST->5deg (overlap) vs CMOR tos: max {d.max():.3f} K, mean {d.mean():.3f} K")

    # ---- ERA5 per year, same days
    yrs = _years()
    E = {}
    for y in yrs:
        f = np.load(os.path.join(era5_dir, f"era5_dec{y}.npz"))
        g = np.load(os.path.join(era5_dir, f"era5_dec{y}_extra.npz"))
        h = np.load(os.path.join(era5_dir, _ERA5_Q.format(y=y)))
        t = pd.to_datetime(f["time"], unit="s")
        rec = {k: [] for k in ("pr", "sst", "lhf", "psl", "u10")}
        for d in range(12, 12 + DAY1 - DAY0 + 1):
            s = pd.Timestamp(f"{y}-12-{d:02d} 00:00")
            k = (t > s) & (t <= s + pd.Timedelta("1D"))
            assert k.sum() == 4, (y, d)
            rec["pr"].append(g["total_precipitation_6hr"][k].sum(0) * 1e3)
            rec["sst"].append(f["sea_surface_temperature"][k].mean(0))
            rec["lhf"].append(-f["mean_surface_latent_heat_flux"][k].mean(0))
            rec["psl"].append(g["mean_sea_level_pressure"][k].mean(0) * 1e-2)
            rec["u10"].append(f["10m_u_component_of_wind"][k].mean(0))
        th = pd.to_datetime(h["time"], unit="s")
        assert th[0] == pd.Timestamp(f"{y}-12-12") and len(th) == DAY1 - DAY0 + 2, y
        mid = lambda a: 0.5 * (a[:-1] + a[1:])  # noqa: E731  day d = mean of 00Z d and d+1
        rec["cwv"] = mid(h["cwv"])
        rec["w500"] = mid(h["w500"])
        for i, lev in enumerate(h["level"]):
            rec[f"q{lev}"] = mid(h["q"][:, i])
        E[y] = {k: _era5_5deg(np.asarray(v), elat, elon, lat5, lon5) for k, v in rec.items()}
    clim = {k: np.mean([E[y][k] for y in yrs], 0) for k in E[yrs[0]]}

    mid = lambda a: 0.5 * (a[:-1] + a[1:])  # noqa: E731
    Y = {"pr": yd["pr"] * 86400.0, "sst": np.broadcast_to(_to5(ex["sst"], M, shape), yd["pr"].shape),
         "lhf": yd["hfls"]}
    for k in ("cwv", "q925", "q1000", "w500"):
        Y[k] = _to5(mid(rw[k]), M, shape)

    # ---- (a) SST and (d) reference, box summaries
    print("## box means, Dec 12-30: model Y | ERA5 clim | ERA5 w/o 1997 | ERA5 median-year")
    for bn, b in (("Nino3.4", _NINO34), ("west 120-160E", _WEST), ("east 240-280E", (-5, 5, 240, 280))):
        for k, u in (("sst", "K"), ("pr", "mm/day"), ("cwv", "mm"), ("q925", "g/kg"), ("q1000", "g/kg"),
                     ("lhf", "W/m2"), ("w500", "Pa/s")):
            sc = 1e3 if k.startswith("q") else 1.0
            per = np.array([_bm(E[y][k], lat5, lon5, b, ocean).mean() for y in yrs]) * sc
            ym = _bm(Y[k], lat5, lon5, b, ocean).mean() * sc
            print(f"  {bn:14s} {k:6s} {ym:9.3f} | {per.mean():9.3f} | {np.delete(per, yrs.index(1997)).mean():9.3f}"
                  f" | {np.median(per):9.3f} {u}")
    from legoesm import constants
    pe = lambda d, b: _bm(d["pr"] - d["lhf"] * 86400 / constants.L_v, lat5, lon5, b, ocean).mean()  # noqa: E731
    for bn, b in (("Nino3.4", _NINO34), ("west 120-160E", _WEST)):
        print(f"  {bn:14s} P-E    {pe(Y, b):9.3f} | {np.mean([pe(E[y], b) for y in yrs]):9.3f} mm/day")
    ew = lambda a: (_bm(a, lat5, lon5, (-5, 5, 240, 280), ocean) - _bm(a, lat5, lon5, _WEST, ocean)).mean()  # noqa: E731
    per = np.array([ew(E[y]["psl"]) for y in yrs])
    print(f"  SLP east(240-280E)-west(120-160E) {ew(yd['psl'] * 1e-2):9.3f} | {per.mean():9.3f} | "
          f"{np.delete(per, yrs.index(1997)).mean():9.3f} | {np.median(per):9.3f} hPa")
    per = np.array([_bm(E[y]["u10"], lat5, lon5, _NINO34, ocean).mean() for y in yrs])
    print(f"  ERA5 Nino3.4 u10 by year {np.round(per, 2).tolist()} m/s; clim {per.mean():.2f} "
          f"w/o 1997 {np.delete(per, yrs.index(1997)).mean():.2f} median {np.median(per):.2f}")
    per = np.array([_bm(E[y]["pr"], lat5, lon5, _NINO34, ocean).mean() for y in yrs])
    print(f"  ERA5 Nino3.4 rain by year {np.round(per, 2).tolist()} mm/day")
    climx = {k: np.mean([E[y][k] for y in yrs if y != 1997], 0) for k in ("pr", "cwv")}
    print("## equatorial 5S-5N, model Y vs ERA5 clim: lon SST_Y SST_E pr_Y pr_E pr_E(w/o 1997) "
          "cwv_Y cwv_E w500_Y w500_E  (model w500 = checkpoint omga; all-zero means not stored)")
    row = (lat5 >= -5) & (lat5 <= 5)
    for j in np.flatnonzero((lon5 >= 120) & (lon5 <= 280)):
        m = row & ocean[:, j]
        if not m.any():
            continue
        f = lambda a: float(np.mean(np.asarray(a).mean(0)[m, j]))  # noqa: E731
        print(f"  {lon5[j]:5.1f} {f(Y['sst']):7.2f} {f(clim['sst']):7.2f} {f(Y['pr']):6.2f} {f(clim['pr']):6.2f}"
              f" {f(climx['pr']):6.2f}"
              f" {f(Y['cwv']):6.1f} {f(clim['cwv']):6.1f} {f(Y['w500']):7.3f} {f(clim['w500']):7.3f}")

    # ---- (b) pickup and (c) supply, region ocean cells
    flat = lambda a: np.asarray(a)[:, ocean]  # noqa: E731
    cat = lambda k: np.concatenate([flat(E[y][k]) for y in yrs], 0)  # noqa: E731
    late = slice(9, None)   # model days 21-30: CWV still drying from the El Nino start before that
    for title, xk, yk, bins, sc in (("rain vs CWV, model days 21-30 only", "cwv", "pr", _CWV_BINS, 1.0),
                                    ("CWV vs SST, model days 21-30 only", "sst", "cwv", _SST_BINS, 1.0)):
        rows = _binned(flat(Y[xk])[late], flat(Y[yk])[late] * sc, bins, cat(xk), cat(yk) * sc)
        print(f"## {title}: bin | model n mean se | ERA5 n mean se")
        for r in rows:
            print(f"  {r[0]:6.1f}-{r[1]:6.1f} | {r[2]:5d} {r[3]:8.3f} {r[4]:7.3f} | {r[5]:6d} {r[6]:8.3f} {r[7]:7.3f}")
    for title, xk, yk, bins, sc in (("rain vs CWV (b)", "cwv", "pr", _CWV_BINS, 1.0),
                                    ("CWV vs SST (c)", "sst", "cwv", _SST_BINS, 1.0),
                                    ("q925 vs SST (c)", "sst", "q925", _SST_BINS, 1e3),
                                    ("rain vs SST", "sst", "pr", _SST_BINS, 1.0),
                                    ("w500 vs SST (e)", "sst", "w500", _SST_BINS, 1.0)):
        xe = cat(xk)
        rows = _binned(flat(Y[xk]), flat(Y[yk]) * sc, bins, xe, cat(yk) * sc)
        print(f"## {title}: bin | model n mean se | ERA5 n mean se (bins with >= {_MIN_COUNT} in both)")
        for r in rows:
            print(f"  {r[0]:6.1f}-{r[1]:6.1f} | {r[2]:5d} {r[3]:8.3f} {r[4]:7.3f} | {r[5]:6d} {r[6]:8.3f} {r[7]:7.3f}")

    # ---- spin-up
    print("## spin-up, model Y: days 12-20 | 21-30")
    s_ew = _bm(yd["psl"] * 1e-2, lat5, lon5, (-5, 5, 240, 280), ocean) - _bm(yd["psl"] * 1e-2, lat5, lon5, _WEST, ocean)
    print(f"  SLP east-west {s_ew[:9].mean():8.3f} | {s_ew[9:].mean():8.3f} hPa")
    for bn, b in (("135-140E", (-5, 5, 135, 140)), ("145-200E", (-5, 5, 145, 200))):
        s = _bm(Y["pr"], lat5, lon5, b, ocean)
        ex97 = np.mean([_bm(E[y]["pr"], lat5, lon5, b, ocean).mean() for y in yrs if y != 1997])
        print(f"  rain {bn} {s[:9].mean():8.3f} | {s[9:].mean():8.3f}  (ERA5 w/o 1997 {ex97:.3f}) mm/day")
    for bn, b in (("Nino3.4", _NINO34), ("west", _WEST)):
        for k in ("pr", "cwv", "w500"):
            s = _bm(Y[k], lat5, lon5, b, ocean)
            print(f"  {bn:8s} {k:5s} {s[:9].mean():8.3f} | {s[9:].mean():8.3f}")
    s = _bm(Y["pr"], lat5, lon5, _NINO34, ocean)
    print(f"  Nino3.4 rain mean +- SE (N_eff): {'{:.3f} +- {:.3f}'.format(*_se_neff(s)[:2])} mm/day")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"fetch": fetch, "extract": extract, "analyze": analyze}[cmd](*a)
