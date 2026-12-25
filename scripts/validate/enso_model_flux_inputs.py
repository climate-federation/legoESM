"""Does the MODEL's own El Nino surface state reproduce its latent heat anomaly,
and which input carries the deficit relative to ERA5?

Companion to ``enso_bulk_flux_anomaly.py`` (ERA5 inputs through the same law).
Here the inputs are the duo C24 AMIP pair's daily checkpoints: arm X = Dec-1997
SST held fixed, arm Y = Dec 1991-2000 climatological SST held fixed, same
1997-12-01 ERA5 start, same deck, same sea ice.

  extract RUN_DIR SST_NC OUT.npz   (CPU job) lowest-level u, v (the lane's own
        order-4 column view of the D-grid winds), T, q_v, p_s, lowest full-level
        pressure and height (hybrid A/B of the checkpoint, shared hydrostatic
        heights), held-SST on the columns (the AMIP loader's own regridder),
        and the model's held latent heat flux, per checkpoint day.
  validate OUT.npz                 law(model inputs) vs the model's held flux
        over open-ocean Nino3.4 columns, for each candidate formulation.
  score X.npz Y.npz ERA5_DIR VARIANT   anomaly X-Y on days DAY0..DAY1 and the
        swap split (wind / SST / air humidity+temperature), next to the ERA5
        split from the same Decembers' fields at 00 UTC.

The model's flux is the one held from the last physics step (computed up to one
physics step before the checkpoint), so reproduction is a tolerance, not an
identity; the tolerance is printed, never assumed.
"""
import glob
import os
import sys

import numpy as np

_NINO34 = (-5.0, 5.0, 190.0, 240.0)
DAY0, DAY1 = 345.0, 364.0   # absolute model days = simulated days 11..30 from Dec 1 (day 334)


def _col_model(ck):
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import FV3DuoColumnModel
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import (FV3DuoConfig,
                                                                FV3DuoDynamicsModel)
    from legoesm.grids.factory import create_fv3_duo_grid
    grid = create_fv3_duo_grid(int(ck["_resolution"]), ng=3)
    km = int(ck["_km"])
    eta = {5: "analytic", 10: "analytic", 32: "cam6_l32"}[km]   # component_factory's map
    dyn = FV3DuoDynamicsModel(grid, FV3DuoConfig(km=km, hydrostatic=True, eta=eta))
    nq = int(ck["_nq"])
    # names only label slots; the probe reads q_v from the column view (trc_q_v)
    names = ("q_v", "q_c", "q_r", "q_i", "q_s", "q_g") + tuple(f"p{i}" for i in range(nq - 6))
    return FV3DuoColumnModel(dyn, tracer_names=names)


def _bundle(ck):
    st = {k[6:]: ck[k] for k in ck.files if k.startswith("state_")}
    pr = {k[6:]: ck[k] for k in ck.files if k.startswith("press_")}
    q = [ck[f"q_{i}"] for i in range(int(ck["_nq"]))]
    nh = {k[3:]: ck[k] for k in ck.files if k.startswith("nh_")} or None
    return {"state": st, "press": pr, "q": q, "omga": ck["omga"], "nh": nh}


def extract(run_dir, sst_nc, out):
    import types

    import xarray as xr
    from legoesm import constants
    from legoesm.atmosphere.physics._shared import compute_heights_from_sigma
    from legoesm.grids.regridding import regrid_monthly_latlon_to_grid
    files = sorted(glob.glob(os.path.join(run_dir, "checkpoint_day_*.npz")))
    assert files, run_dir
    shas = {str(np.load(f)["_git_sha"]) for f in files}
    assert len(shas) == 1, f"checkpoints from several commits {shas}"
    col = None
    rec = {k: [] for k in ("day", "u", "v", "T", "q", "ps", "p_low", "z_low", "z_low_moist",
                           "lhf", "u_colview_err")}
    for f in files:
        ck = np.load(f, allow_pickle=False)
        if col is None:
            col = _col_model(ck)
            lat = np.degrees(np.asarray(col.mesh.latCell))
            lon = np.degrees(np.asarray(col.mesh.lonCell)) % 360.0
            area = np.asarray(col.mesh.areaCell)
            ds = xr.open_dataset(sst_nc, decode_times=False)
            assert ds["tosbcs"].shape[0] == 1 and np.all(np.diff(ds["lon"].values) > 0) \
                and np.isfinite(ds["tosbcs"].values).all(), "one-record, sorted, finite SST"
            g = types.SimpleNamespace(grid_lat=np.radians(lat), grid_lon=np.radians(lon))
            sst = regrid_monthly_latlon_to_grid(ds["tosbcs"].values, ds["lat"].values,
                                                ds["lon"].values, g)[0] + constants.T_freeze
        state, _ = col.column_view(_bundle(ck))
        ua, va = np.asarray(state.u.data), np.asarray(state.v.data)
        # the checkpoint's column-view u is the same order-4 cell wind: control
        rec["u_colview_err"].append(float(np.max(np.abs(ua - ck["u"]))))
        A, B = ck["meta_vgrid"]
        p_half = A[None, :] * constants.p_ref + B[None, :] * ck["p_s"][:, None]
        p_full = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
        T = ck["T"]
        z_full, z_half = compute_heights_from_sigma(T, p_half)
        zm_full, zm_half = compute_heights_from_sigma(T, p_half, q_v=ck["trc_q_v"])
        rec["z_low_moist"].append(np.asarray(zm_full)[:, -1] - np.asarray(zm_half)[:, -1])
        rec["day"].append(float(ck["_day"]))
        rec["u"].append(ua[:, -1]); rec["v"].append(va[:, -1])
        rec["T"].append(T[:, -1]); rec["q"].append(ck["trc_q_v"][:, -1])
        rec["ps"].append(ck["p_s"]); rec["p_low"].append(p_full[:, -1])
        rec["z_low"].append(np.asarray(z_full)[:, -1] - np.asarray(z_half)[:, -1])
        rec["lhf"].append(ck["sfc_lag_lhflx"])
    assert np.array_equal(rec["day"], np.arange(rec["day"][0], rec["day"][0] + len(files))), \
        f"non-contiguous checkpoint days {rec['day']}"
    np.savez(out, lat=lat, lon=lon, area=area, sst=sst, git_sha=shas.pop(),
             **{k: np.asarray(v) for k, v in rec.items()})
    print(f"extract {run_dir}: {len(files)} days {rec['day'][0]}..{rec['day'][-1]}; "
          f"max |colview u - ckpt u| {max(rec['u_colview_err']):.3e} m/s")


VARIANTS = {  # (q_sfc: saline at p_s | fresh at the lowest full level, z_ref at model level, moist z/rho)
    "saline_zlow_moist": ("saline_ps", True, True),   # turbulence/integration.py CLUBB path, saline on
    "fresh_zlow_moist": ("fresh_plow", True, True),   # same path, saline switch off
    "saline_zlow_dry": ("saline_ps", True, False),
    "saline_10m_moist": ("saline_ps", False, True),   # negative control: 10 m reference
}


def law(u, v, T, q, ps, p_low, z_low, z_low_moist, sst, variant):
    """LHF up [W/m2], |U| at the lowest level, from the production ocean law."""
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.atmosphere.physics.turbulence.config import SurfaceLayerConfig
    from legoesm.atmosphere.physics.turbulence.surface_layer import (
        surface_fluxes_at_lowest_level)
    from legoesm.core.bulk_flux import ocean_surface_q_sat
    from legoesm.thermo import (mixing_ratio_to_specific_humidity,
                                saturation_specific_humidity)
    qform, zlow_on, moist = VARIANTS[variant]
    cfg = SurfaceLayerConfig(bulk_scheme="large_yeager_cesm", ocean_q_sfc_saline=True,
                             z_ref_model_level=zlow_on)
    if qform == "saline_ps":
        q_sfc = constants.q_sat_saline_fraction * mixing_ratio_to_specific_humidity(
            ocean_surface_q_sat(sst, ps, thermo_convention=cfg.thermo_convention,
                                bulk_scheme=cfg.bulk_scheme))
    else:
        q_sfc = saturation_specific_humidity(sst, p_low)
    if moist:   # _shared.compute_rho with q_v, heights with q_v (CLUBB path)
        from legoesm.atmosphere.physics._shared import compute_rho
        rho, z_low = np.asarray(compute_rho(T, p_low, q_v=q)), z_low_moist
    else:
        rho = p_low / (constants.R_d * T)
    out = surface_fluxes_at_lowest_level(
        jnp.asarray(u), jnp.asarray(v), jnp.asarray(T), jnp.asarray(q), jnp.asarray(sst),
        jnp.asarray(q_sfc), jnp.asarray(rho), cfg, jnp.asarray(z_low))
    return np.asarray(out[3])


def _box(d):
    la, lo = d["lat"], d["lon"]
    return ((la >= _NINO34[0]) & (la <= _NINO34[1]) & (lo >= _NINO34[2])
            & (lo <= _NINO34[3]))


_AIR = ("T", "q", "ps", "p_low", "z_low", "z_low_moist")


def _flux_all(d, variant, **swap):
    g = {k: swap.get(k, d[k]) for k in _AIR + ("u", "v")}
    sst = swap.get("sst", d["sst"])
    return np.stack([law(g["u"][i], g["v"][i], g["T"][i], g["q"][i], g["ps"][i],
                         g["p_low"][i], g["z_low"][i], g["z_low_moist"][i], sst, variant)
                     for i in range(len(d["day"]))])


def validate(path):
    d = dict(np.load(path))
    m = _box(d)
    w = d["area"][m]
    ref = d["lhf"][:, m]
    print(f"validate {path}: {int(m.sum())} Nino3.4 columns x {len(d['day'])} days; "
          f"model held LHF box mean {np.average(ref.mean(0), weights=w):.2f} W/m2")
    for v in VARIANTS:
        f = _flux_all(d, v)[:, m]
        bias = np.average((f - ref).mean(0), weights=w)
        rel = np.sqrt(np.average(((f - ref) ** 2).mean(0), weights=w)) / np.average(
            ref.mean(0), weights=w)
        print(f"  {v:15s} box-mean bias {bias:7.2f} W/m2  rel rms {rel:6.3f}")


def _sel(d):
    k = (d["day"] >= DAY0) & (d["day"] <= DAY1)
    assert np.array_equal(d["day"][k], np.arange(DAY0, DAY1 + 1)), f"days {d['day']}"
    return {**d, **{n: d[n][k] for n in ("day", "u", "v", "lhf") + _AIR}}


_GROUPS3 = {"wind": ("u", "v"), "sst": ("sst",), "air": _AIR}
_GROUPS2 = {"wind": ("u", "v"), "sea-air": ("sst",) + _AIR}


def shapley(f, names):
    """Exact Shapley split of f(all) - f(empty) over named input groups; f(frozenset) -> value."""
    from itertools import combinations
    from math import factorial
    n, cache = len(names), {}

    def val(S):
        if S not in cache:
            cache[S] = f(S)
        return cache[S]
    out = {}
    for g in names:
        rest = [h for h in names if h != g]
        out[g] = sum(factorial(r) * factorial(n - r - 1) / factorial(n)
                     * (val(frozenset(S) | {g}) - val(frozenset(S)))
                     for r in range(n) for S in combinations(rest, r))
    return out, val(frozenset(names)) - val(frozenset())


def _se_neff(series):
    """(mean, SE) of a daily series with lag-1 autocorrelation N_eff = N(1-r1)/(1+r1)."""
    a = np.asarray(series, float)
    n = len(a)
    r1 = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if a.std() > 0 else 0.0
    rc = min(max(r1, 0.0), 0.95)   # conservative: negative r1 never shrinks the SE
    neff = n * (1 - rc) / (1 + rc)
    return a.mean(), a.std(ddof=1) / np.sqrt(neff), r1


def score(px, py, era5_dir, variant):
    x, y = _sel(dict(np.load(px))), _sel(dict(np.load(py)))
    assert all(np.array_equal(x[n], y[n]) for n in ("lat", "lon", "area", "day"))
    m = _box(x)
    w = x["area"][m]
    daily = lambda F: (np.asarray(F)[:, m] * w).sum(1) / w.sum()  # noqa: E731  per-day box mean
    bm = lambda a: float(np.average(np.asarray(a).mean(0)[m] if np.ndim(a) == 2  # noqa: E731
                                    else np.asarray(a)[m], weights=w))
    print(f"# model days {DAY0:.0f}-{DAY1:.0f} (sim days 11-30 from 1997-12-01), daily 00 UTC "
          f"checkpoints, lowest model level (~{bm(y['z_low_moist']):.0f} m); variant {variant}; "
          f"Nino3.4 {int(m.sum())} cols area-weighted; Y = Dec 1991-2000 mean SST")
    held = daily(x["lhf"]) - daily(y["lhf"])
    mu, se, r1 = _se_neff(held)
    print(f"model held LHF anom {mu:7.2f} +- {se:5.2f} (1 SE, r1 {r1:.2f}); halves 11-20 "
          f"{held[:10].mean():7.2f} 21-30 {held[10:].mean():7.2f} W/m2")
    err = (daily(_flux_all(x, variant)) - daily(x["lhf"])) - (
        daily(_flux_all(y, variant)) - daily(y["lhf"]))
    mu, se, _ = _se_neff(err)
    print(f"instrument on the ANOMALY: (law - held)_X - (law - held)_Y {mu:6.2f} +- {se:4.2f} W/m2")
    assert str(x["git_sha"]) == str(y["git_sha"]), "arms from different commits"
    for groups in (_GROUPS3, _GROUPS2):
        f = lambda S: daily(_flux_all(y, variant, **{n: x[n] for g in S  # noqa: E731
                                                       for n in groups[g]}))
        sh, tot = shapley(f, list(groups))
        mu, se, _ = _se_neff(tot)
        txt = " ".join(f"{g} {_se_neff(v)[0]:7.2f}+-{_se_neff(v)[1]:4.2f} "
                       f"(halves {v[:10].mean():6.2f}/{v[10:].mean():6.2f})" for g, v in sh.items())
        print(f"model law anom {mu:7.2f} +- {se:5.2f} | Shapley {txt} W/m2")
    spd = lambda d: np.hypot(d["u"], d["v"])  # noqa: E731
    print(f"model anoms: SST {bm(x['sst'][None]) - bm(y['sst'][None]):6.3f} K  |U_low| "
          f"{bm(spd(x)) - bm(spd(y)):6.3f} m/s  u_low {bm(x['u']) - bm(y['u']):6.3f}  "
          f"q_low {1e3 * (bm(x['q']) - bm(y['q'])):6.3f} g/kg  T_low "
          f"{bm(x['T']) - bm(y['T']):6.3f} K")
    era5(era5_dir)


def era5(era5_dir):
    """ERA5 Dec-1997 minus Dec 1991-2000 over Nino3.4 at 00 UTC Dec 12-31, same splits.

    ERA5 inputs are 10 m wind and 2 m T/dewpoint (the stored levels), the model's
    are its lowest full level: anomalies and split terms are compared, never
    swapped across sources.  ERA5's mean-rate flux at stamp t covers the hour
    before t.  SE = spread of the ten (1997 - year) pairs / sqrt(10)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import pandas as pd

    import enso_bulk_flux_anomaly as e
    from legoesm.thermo import saturation_specific_humidity
    st = np.load(os.path.join(era5_dir, "static.npz"))
    lat, lon = st["lat"], st["lon"]
    yrs = list(e._YEARS)
    d = {yy: e.load_year(era5_dir, yy) for yy in yrs}
    # the model window: 00 UTC Dec 12..Dec 31 (model days 345..364), from each cache's own times
    ks = {}
    for yy in yrs:
        t = pd.to_datetime(d[yy]["time"], unit="s")   # cache stores epoch seconds
        ks[yy] = np.asarray((t.hour == 0) & (t.month == 12) & (t.day >= 12) & (t.year == yy))
        want = pd.date_range(f"{yy}-12-12 00:00", f"{yy}-12-31 00:00", freq="1D")
        assert np.array_equal(t[ks[yy]], want), (yy, t[ks[yy]])
    assert len({tuple(np.flatnonzero(v)) for v in ks.values()}) == 1, "stamp layout differs"
    k = ks[1997]
    ref = list(e._REF_YEARS)
    ocean = st["lsm"] < 0.5
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    w = np.where(ocean & (la >= _NINO34[0]) & (la <= _NINO34[1]) & (lo >= _NINO34[2])
                 & (lo <= _NINO34[3]), np.cos(np.deg2rad(lat))[:, None], 0.0)
    inb = w > 0

    def bm(a):
        """Box mean of (..., lat, lon): scalar for a map, per-stamp series for a stack."""
        a = np.asarray(a)[..., inb]
        assert np.isfinite(a).all(), "non-finite value inside the Nino3.4 box"
        return (a * w[inb]).sum(-1) / w[inb].sum()

    def run(wy, sy, ay):
        a, s, t = d[wy], d[sy], d[ay]
        sst = np.where(ocean, s["sea_surface_temperature"][k], 300.0)
        lhf, _ = e.model_fluxes(a["10m_u_component_of_wind"][k], a["10m_v_component_of_wind"][k],
                                t["2m_temperature"][k], t["2m_dewpoint_temperature"][k],
                                sst, t["surface_pressure"][k])
        return bm(lhf)           # per-stamp box mean (20,)

    # SE from the daily anomaly series (same N_eff method as the model), not across years
    pm = lambda series: "{:7.2f}+-{:4.2f}".format(*_se_neff(series)[:2])  # noqa: E731
    obs = np.mean([bm(-d[1997]["mean_surface_latent_heat_flux"][k])
                   - bm(-d[yy]["mean_surface_latent_heat_flux"][k]) for yy in ref], 0)
    print(f"ERA5 00 UTC Dec 12-31 (1997 minus mean of {ref}): ERA5 own LHF anom {pm(obs)} W/m2")
    for groups in (("wind", "sst", "air"), ("wind", "sea-air")):
        per = []
        for yy in ref:
            pick = lambda S, g: 1997 if g in S else yy  # noqa: E731
            if len(groups) == 3:
                f = lambda S: run(pick(S, "wind"), pick(S, "sst"), pick(S, "air"))  # noqa: E731
            else:
                f = lambda S: run(pick(S, "wind"), pick(S, "sea-air"), pick(S, "sea-air"))  # noqa: E731
            per.append(shapley(f, list(groups)))
        tot = np.mean([p[1] for p in per], 0)
        txt = " ".join(f"{g} {pm(np.mean([p[0][g] for p in per], 0))}" for g in groups)
        print(f"ERA5 law anom {pm(tot)} | Shapley {txt} W/m2")
    clim = lambda key: np.mean([d[yy][key][k].mean(0) for yy in ref], 0)  # noqa: E731
    sp = lambda yy: np.hypot(d[yy]["10m_u_component_of_wind"][k],  # noqa: E731
                             d[yy]["10m_v_component_of_wind"][k]).mean(0)
    q2 = lambda yy: saturation_specific_humidity(d[yy]["2m_dewpoint_temperature"][k],  # noqa: E731
                                                 d[yy]["surface_pressure"][k]).mean(0)
    an = lambda key: float(bm(d[1997][key][k].mean(0) - clim(key)))  # noqa: E731
    print(f"ERA5 anoms: SST {an('sea_surface_temperature'):6.3f} K  |U10| "
          f"{float(bm(sp(1997) - np.mean([sp(yy) for yy in ref], 0))):6.3f} m/s  u10 "
          f"{an('10m_u_component_of_wind'):6.3f}  q2 "
          f"{1e3 * float(bm(q2(1997) - np.mean([q2(yy) for yy in ref], 0))):6.3f} g/kg  T2 "
          f"{an('2m_temperature'):6.3f} K")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"extract": extract, "validate": validate, "score": score, "era5": era5}[cmd](*a)
