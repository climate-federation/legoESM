#!/usr/bin/env python
"""Synthetic EC "twin": legoESM land at a FLUXNET site -> true flux components.

For the flux-partitioning study: drive the offline land model
(``run_ec_site.run_site``, prognostic) with a site's FLUXNET FULLSET half-hourly
met (pandas pickle) and write the model's TRUE GPP / Reco / transpiration /
soil evaporation / interception evaporation on the pickle's own time index.

Steps (one site per call):
  1. ``build_driver``: pickle met (+ ``lw_<SITE>.pkl`` LW_IN_F) + DifferBESS
     raw site inputs (HiQ LAI, MCD43A3 albedo, monthly CI, BESSRad diffuse
     fraction, emissivity) -> a driver NetCDF the ``ec_site`` reader consumes.
     The first 365 days are prepended once (time shifted back) as soil spin-up.
  2. ``run_site`` (prognostic soil, canopy interception on) -> fluxes + ET
     partition + carbon inputs (top soil T, root-zone beta).
  3. DifferLand carbon, driven offline by the model's GPP / soil T / beta
     (carbon does not feed back on the land fluxes here: LAI is prescribed):
     semi-analytic spin-up on the first year (Xia et al. 2012), then one pass
     over the record -> Reco = Ra + Rh (minus unmet NPP deficit, so the
     carbon model's own NEE == Reco - GPP).
  4. ``<out>/lego_<SITE>.pkl``.

    python scripts/run/run_ec_twin.py --site US-MOz --pkl-dir <flux_partition>/data
"""
from __future__ import annotations

import argparse
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "validate"))

from legoesm import constants  # noqa: E402
from legoesm.land.forcing.solar import cos_solar_zenith  # noqa: E402
from legoesm.land.carbon.carbon_cycle import (  # noqa: E402
    init_carbon_state, step_carbon_differland)
from legoesm.land.carbon.spinup import run_semi_analytic_spinup  # noqa: E402
from run_ec_site import run_site, _GC_PER_UMOL_CO2  # noqa: E402
from land_carbon_equilibrium import build_pixel_config  # noqa: E402

DIFFERBESS = "/burg-archive/glab/users/jf3423/DifferBESS/data/sitelevel"
# site: lat, lon, UTC offset [h], IGBP code (DifferBESS 0-based), CLIMATE code,
#       C4 fraction, canopy height [m], tower z_ref [m], CLM5 PFT, carbon biome.
# lat/lon/UTC: DifferBESS thermal_site_meta.csv; IGBP/CLIMATE/C4/height: the
# DifferBESS driver_v2 (US-MOz: no driver -> IGBP DBF, climate as DK-Sor, ETH
# canopy height); z_ref: DifferBESS measurement_height/*.csv.
SITES = {
    "US-MOz": (38.7441, -92.2000, -6, 3, 3, 0.0, 23.3, 30.0,
               "broadleaf_deciduous_temperate", "temperate_forest"),
    "DK-Sor": (55.4859, 11.6446, 1, 3, 3, 0.0, 27.76, 43.5,
               "broadleaf_deciduous_temperate", "temperate_forest"),
    "US-Wkg": (31.7365, -109.9419, -7, 9, 1, 0.6, 0.5, 6.4,
               "c4_grass", "grassland"),
    "US-Me6": (44.3233, -121.6078, -8, 0, 3, 0.0, 6.51, 14.2,
               "needleleaf_evergreen_temperate", "temperate_forest"),
    "CA-Gro": (48.2167, -82.1556, -5, 4, 3, 0.0, 18.23, 43.0,
               "broadleaf_deciduous_boreal", "boreal_forest"),
}
_SPY = 17520          # half-hourly steps per 365-day year
_DT = 1800.0


def _daily(path, col, idx, days):
    """Interpolate a dated CSV column linearly onto ``idx`` (ends held)."""
    s = pd.read_csv(path, parse_dates=["date"], index_col="date")[col].dropna()
    x = (s.index - idx[0]) / pd.Timedelta(days=1)
    return np.interp(days, x.to_numpy(float), s.to_numpy(float))


def build_driver(site: str, pkl_dir: str, out_nc: str) -> int:
    lat, lon, utc, igbp, clim, c4, hc = SITES[site][:7]
    d = pd.read_pickle(f"{pkl_dir}/{site}.pkl")
    # carbon spin-up repeats the first record year on a Jan-1 clock, and the
    # soil spin-up prepends one full year: require both to line up.
    if (d.index[0].dayofyear, d.index[0].hour, d.index[0].minute) != (1, 0, 0) \
            or len(d) < _SPY:
        raise ValueError(f"{site}: record must start Jan 1 00:00 and span >= 1 year")
    lw = pd.read_pickle(f"{pkl_dir}/lw_{site}.pkl").reindex(d.index)
    idx = d.index + pd.Timedelta(minutes=15)                 # step centre, local std time
    days = ((idx - idx[0]) / pd.Timedelta(days=1)).to_numpy(float)
    utc_h = (idx - pd.Timedelta(hours=utc))
    cosz = np.asarray(cos_solar_zenith(
        np.deg2rad(lat), np.deg2rad(lon), utc_h.dayofyear.to_numpy(float),
        (utc_h.hour + utc_h.minute / 60).to_numpy(float)))
    B = DIFFERBESS
    pdif = _daily(f"{B}/BESSRad/BESSRad_{site}.csv", "PARdiff_Daily_mean", idx, days)
    ptot = _daily(f"{B}/BESSRad/BESSRad_{site}.csv", "PAR_Daily_mean", idx, days)
    ci = pd.read_csv(f"{B}/CI/{site}_monthly_CI.csv", index_col="month").CI
    v = dict(
        TA=d.TA_F, SW_IN=d.SW_IN_F, LW_IN=lw.LW_IN_F, VPD=d.VPD_F, PA=d.PA_F,
        WS=d.WS_F, P=d.P_F, CO2=d.CO2_F_MDS, TS=d.TS_F_MDS_1, SWC=d.SWC_F_MDS_1,
        SZA=np.rad2deg(np.arccos(cosz)),
        LAI=_daily(f"{B}/HiQ_LAI/HiQ_LAI_{site}.csv", "LAI_mean", idx, days),
        CI=ci.reindex(idx.month).to_numpy(),
        BESS_PAR_DIFF_PAR_RATIO=np.clip(pdif / np.maximum(ptot, 1e-6), 0, 1),
        EMISSIVITY=_daily(f"{B}/emissivity/{site}_emissivity.csv", "emissivity", idx, days),
        # 30-day trailing mean air T (DifferBESS T_GROWTH window)
        T_GROWTH=d.TA_F.rolling("30D", min_periods=1).mean(),
        NEE=d.NEE_VUT_REF, H=d.H_F_MDS, GPP_DT=d.GPP_DT_VUT_REF, USTAR=d.USTAR,
        ET=d.LE_F_MDS * 86400.0 / constants.L_v,  # latent-ok: mm/day, follow-up: evaluate L(T) in run_ec_twin
    )
    for a in ("BSA_vis", "WSA_vis", "BSA_nir", "WSA_nir"):
        v[f"Albedo_{a}"] = _daily(f"{B}/MCD43A3/MCD43A3_{site}.csv",
                                  f"Albedo_{a}_mean", idx, days)
    df = pd.DataFrame({k: np.asarray(x, float) for k, x in v.items()}, index=idx)
    # soil spin-up: prepend the first year once, shifted back one record-year
    spin = df.iloc[:_SPY].copy()
    spin.index = spin.index - _SPY * pd.Timedelta(seconds=_DT)
    df = pd.concat([spin, df])
    ds = xr.Dataset({k: ("time", df[k].to_numpy()) for k in df},
                    coords={"time": df.index.to_numpy()})
    for k, x in dict(LAT=lat, LONG=lon, IGBP=igbp, CLIMATE=clim, C4=c4,
                     CANOPY_HEIGHT=hc).items():
        ds[k] = ("time", np.full(len(df), float(x)))
    ds.attrs["site"] = site
    ds.to_netcdf(out_nc)
    return _SPY


def run_carbon(site: str, mod: xr.Dataset, drv: xr.Dataset, n_spin: int,
               lat: float):
    """Offline DifferLand on the model's GPP / top-soil T / beta -> (Ra, Rh)."""
    pft, biome = SITES[site][8:10]
    cfg = build_pixel_config(pft, "loam", False, 10, 2.0, biome).carbon
    n = mod.sizes["time"]
    gpp = jnp.asarray(np.nan_to_num(mod.gpp_mod.values) * _GC_PER_UMOL_CO2)
    xs = tuple(jnp.asarray(a, dtype=jnp.float64) for a in (
        drv.SW_IN.values[n_spin:].clip(0), mod.t_soil0.values,
        drv.CO2.values[n_spin:], mod.beta_soil.values,
        np.nan_to_num(drv.P.values[n_spin:]).clip(0) / _DT, gpp))
    t = pd.DatetimeIndex(drv.time.values[n_spin:])
    doy = jnp.asarray((t.dayofyear - 1 + (t.hour + t.minute / 60) / 24).to_numpy(float))
    latr = jnp.asarray([np.deg2rad(lat)])

    def cstep(carbon, f, doy_t):
        sw, T, co2, beta, pr, g = (a[None] for a in f)
        new, _flux, diag = step_carbon_differland(
            carbon, sw, T, co2, beta, latr, doy_t, pr, cfg, _DT,
            gpp_override=g, return_diagnostics=True)
        return new, diag

    def forcing_fn(doy_t, hour):   # repeating first model year
        i = jnp.floor(doy_t * 48.0 + 1e-6).astype(int) % _SPY
        return tuple(a[i] for a in xs)

    def step_fn(state, carbon, f, doy_t):
        new, diag = cstep(carbon, f, doy_t)
        return state, new, diag

    _s, c_eq, annual, _f = jax.jit(lambda c0: run_semi_analytic_spinup(
        step_fn, jnp.zeros(1), c0, forcing_fn, n_spinup=30, n_verify=2,
        steps_per_year=_SPY, dt=_DT, cwd_humification_eff=cfg.cwd_humification_eff,
        f_active_to_slow=cfg.f_active_to_slow,
        f_slow_to_passive=cfg.f_slow_to_passive))(init_carbon_state((1,), cfg))
    print(f"  carbon spin-up verify NEE [gC/m2/yr]: "
          f"{np.asarray(annual['nee_model']).ravel()}")

    def scan_body(c, x):
        f, dy = x
        c, diag = cstep(c, f, dy)
        return c, (diag.r_auto - diag.unmet_npp_deficit, diag.r_het)
    _c, (ra, rh) = jax.jit(lambda c: jax.lax.scan(scan_body, c, (xs, doy)))(c_eq)
    to_umol = 1.0 / 86400.0 / _GC_PER_UMOL_CO2           # gC/m2/day -> umol/m2/s
    return np.asarray(ra).ravel() * to_umol, np.asarray(rh).ravel() * to_umol


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--site", required=True, choices=sorted(SITES))
    ap.add_argument("--pkl-dir", required=True)
    ap.add_argument("--work", default="diagnostics/ec_twin")
    ap.add_argument("--canopy", default="two_leaf", choices=["two_leaf"])  # CLM-ML: no wet-leaf split
    a = ap.parse_args()
    s = a.site
    os.makedirs(a.work, exist_ok=True)
    nc = os.path.join(a.work, f"{s}_twin_driver.nc")
    n_spin = build_driver(s, a.pkl_dir, nc)
    run_site(nc, "prognostic", a.work, chunk=8760, start_step=n_spin,
             spinup_steps=n_spin, z_ref=SITES[s][7], interception=True,
             canopy=a.canopy)
    tag = "prognostic" if a.canopy == "two_leaf" else f"prognostic_{a.canopy}"
    mod = xr.open_dataset(os.path.join(a.work, f"{s}_ec_{tag}.nc"))
    drv = xr.open_dataset(nc)
    ra, rh = run_carbon(s, mod, drv, n_spin, SITES[s][0])
    obs = pd.read_pickle(f"{a.pkl_dir}/{s}.pkl")
    out = pd.DataFrame(index=obs.index)
    out["GPP_true"] = mod.gpp_mod.values
    out["RECO_true"] = ra + rh
    out["RA_true"], out["RH_true"] = ra, rh
    out["LET_true"] = mod.le_tr.values
    out["LEE_true"] = mod.le_soil.values
    out["LEI_true"] = mod.le_int.values
    out["NEE_sim"] = out.RECO_true - out.GPP_true
    out["LE_sim"] = out.LET_true + out.LEE_true + out.LEI_true
    out["SWC"] = mod.swc_mod.values * 100.0                  # top ~5 cm, %
    out["TS"] = mod.ts_mod.values - constants.T_freeze       # top ~5 cm, degC
    out["LAI"] = drv.LAI.values[n_spin:]
    out.attrs.update(site=s, canopy=a.canopy, model="legoESM-land")
    pkl = f"{a.pkl_dir}/lego_{s}.pkl"
    out.to_pickle(pkl)
    print(f"  -> {pkl}\n{out.describe().T[['mean', 'min', 'max']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
