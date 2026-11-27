"""Offline CAM6 Zhang-McFarlane on the normal-December arm's saved columns.

Arm Y of the Dec-1997 fixed-SST pair (Dec 1991-2000 mean SST).  The production
deep-convection call (``zhang_mcfarlane_convection`` with the run's resolved
``zm_*`` config, physics dt, carried pblh / cloud fraction, column land
fraction, reference interfaces) is re-run on each daily checkpoint of days
354..363 (Dec 21-30), equatorial Pacific columns.

  run RUN_DIR LAND_MASK OUT.npz [ARM ...]   offline ZM, one arm per config change
  report OUT.npz RW_Y.npz                   box summaries + rain vs CWV

Instrument control: the checkpoint carries the ZM surface rain of the LAST
physics call (``physstate_conv_precip``); that call saw the pre-physics state,
the checkpoint holds the post-step state, so the control is statistical
(box means and column correlation over the window), not bitwise.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DAYS = range(354, 364)                     # Dec 21..30, model days 21-30
_REGION = (-15.0, 15.0, 120.0, 280.0)
_BOXES = {"west 135-140E": (-5.0, 5.0, 135.0, 140.0),
          "east 145-200E": (-5.0, 5.0, 145.0, 200.0),
          "east 145-170E": (-5.0, 5.0, 145.0, 170.0),
          "east 170-200E": (-5.0, 5.0, 170.0, 200.0)}
_CWV_BINS = np.arange(30.0, 72.0, 2.0)

# one config field per arm, value from the votes recorded in the commit
ARMS = {
    "base": {},
    "A_capelmt0": {"capelmt": 0.0},
    "A_capelmt35": {"capelmt": 35.0},
    "A_capelmt70": {"capelmt": 70.0},
    "B_dmpdz_half": {"dmpdz": -0.5e-3},
    "C_tau1800": {"tau": 1800.0},
    "D_num_cin5": {"num_cin": 5},
    "E_tiedke1": {"tiedke_add": 1.0},
    "F_tpert1": {"parcel_tpert": 1.0},
    "G_c0ocn": {"c0_ocn": 0.045},
    "H_ke_half": {"ke": 2.5e-6},
    "I_no_cldfrac": {},          # cld_frac=None -> 0: MORE rain evaporation (bound, expected sign -)
}


def _zm_config(run_dir):
    from legoesm.atmosphere.physics.convection.config import ZhangMcFarlaneConfig
    c = json.load(open(os.path.join(run_dir, "experiment_config.json")))
    return ZhangMcFarlaneConfig(
        c0_lnd=c["zm_c0_lnd"], c0_ocn=c["zm_c0_ocn"], ke=c["zm_ke"], dmpdz=c["zm_dmpdz"],
        tau=c["zm_tau"], capelmt=c["zm_capelmt"],
        detrain_phase_width_K=c["zm_detrain_phase_width_K"],
        detrain_number_width_kgkg_s=c["zm_detrain_number_width_kgkg_s"],
        trigger_width_J_kg=c["zm_trigger_width_J_kg"],
        transport_cloud_tracers=False, enable_cmt=False), c


def run(run_dir, land_mask, out, *arms):
    import jax.numpy as jnp
    from enso_model_flux_inputs import _col_model
    from legoesm import constants
    from legoesm.atmosphere.physics.convection.zhang_mcfarlane import zhang_mcfarlane_convection
    from legoesm.grids.topography import load_land_fraction, snap_land_fraction_roundoff
    import jax
    # one compile per arm (eager op-by-op exhausted LLVM memory on the node)
    zm_jit = jax.jit(zhang_mcfarlane_convection, static_argnums=(7, 8))
    cfg0, c = _zm_config(run_dir)
    dt_phys = float(c["dycore"]["dt"]) * int(c["physics_update_steps"])
    arms = arms or tuple(ARMS)
    print(f"# ZM config {cfg0}; physics dt {dt_phys} s; arms {arms}")
    rec, col, sel = {}, None, None
    for d in DAYS:
        ck = np.load(os.path.join(run_dir, f"checkpoint_day_{d:04d}.npz"), allow_pickle=False)
        assert str(ck["physstate_meta_conv_scheme"]) == "zhang_mcfarlane"
        if col is None:
            col = _col_model(ck)
            lat = np.degrees(np.asarray(col.mesh.latCell))
            lon = np.degrees(np.asarray(col.mesh.lonCell)) % 360.0
            sel = (lat >= _REGION[0] - 5) & (lat <= _REGION[1] + 5) \
                & (lon >= _REGION[2] - 5) & (lon <= _REGION[3] + 5)
            lf = np.asarray(snap_land_fraction_roundoff(
                load_land_fraction(col.mesh, land_mask))).reshape(-1)
            sig = col.sigma_coord
            pref = np.asarray(sig.pressure_at_half(jnp.asarray(constants.p_ref)))
        ps = jnp.asarray(ck["p_s"][sel])
        p_full = np.asarray(sig.pressure_at_full(ps))
        p_half = np.asarray(sig.pressure_at_half(ps))
        A, B = ck["meta_vgrid"]
        assert np.allclose(p_half, A[None] * constants.p_ref + B[None] * ck["p_s"][sel][:, None]), \
            "coordinate protocol vs checkpoint A/B"
        T, q = ck["T"][sel], ck["trc_q_v"][sel]
        dp = np.diff(p_half, axis=1)
        r = rec.setdefault("ck", {k: [] for k in ("day", "cwv", "q850", "model_prc", "pblh", "model_trig")})
        r["day"].append(d)
        r["cwv"].append((q * dp).sum(1) / constants.g)
        bl = p_full >= _P_SPLIT_PA
        r["q850"].append((q * dp * bl).sum(1) / (dp * bl).sum(1))
        r["model_prc"].append(ck["physstate_conv_precip"][sel])
        r["pblh"].append(ck["physstate_pblh"][sel])
        r["model_trig"].append((np.abs(ck["physstate_conv_mass_flux_up"][sel]) > 0).any(1).astype(float))
        for a in arms:
            cfg = cfg0._replace(**ARMS[a])
            o, _ = zm_jit(
                jnp.asarray(T), jnp.asarray(q), jnp.asarray(p_full), jnp.asarray(p_half),
                jnp.zeros_like(T), jnp.zeros_like(T), jnp.zeros_like(T), dt_phys, cfg,
                land_frac=jnp.asarray(lf[sel]),
                cld_frac=None if a == "I_no_cldfrac" else jnp.asarray(ck["physstate_cloud_fraction"][sel]),
                pblh=jnp.asarray(ck["physstate_pblh"][sel]), pref_edge=jnp.asarray(pref))
            from legoesm.atmosphere.physics.convection.integration import _convective_surface_precip
            p = np.asarray(_convective_surface_precip(o.dq_r_conv_dt, jnp.asarray(p_half), True))
            ra = rec.setdefault(a, {k: [] for k in ("prc", "cape", "trig")})
            ra["prc"].append(p)
            ra["cape"].append(np.asarray(o.cape))
            ra["trig"].append(np.asarray(o.convective_mask))
        print(f"  day {d} done", flush=True)
    flat = {f"{a}__{k}": np.asarray(v) for a, r in rec.items() for k, v in r.items()}
    np.savez(out, lat=lat[sel], lon=lon[sel], land=lf[sel], arms=np.asarray(arms), capelmt=cfg0.capelmt,
             git_sha=str(ck["_git_sha"]), **flat)
    print(f"saved {out}")


def report(*npz):
    """box summaries per arm (ocean columns, land fraction 0); rain in mm/day."""
    S = 86400.0
    for f in npz:
        z = np.load(f)
        lat, lon, ocean = z["lat"], z["lon"], z["land"] == 0.0
        print(f"# {f} sha {z['git_sha']} days {z['ck__day'][0]}..{z['ck__day'][-1]}")
        mp, cwv = z["ck__model_prc"] * S, z["ck__cwv"]
        for bn, b in _BOXES.items():
            m = (lat >= b[0]) & (lat <= b[1]) & (lon >= b[2]) & (lon <= b[3]) & ocean
            assert m.any(), bn
            print(f"## {bn}: {int(m.sum())} ocean columns; CWV {cwv[:, m].mean():.1f} mm; "
                  f"pblh {z['ck__pblh'][:, m].mean():.0f} m")
            print(f"  checkpoint (last physics call): ZM rain {mp[:, m].mean():8.3f}  "
                  f"trigger frac (mass flux>0) {z['ck__model_trig'][:, m].mean():5.2f}")
            tb = z["base__trig"][:, m] > 0.5
            pb = z["base__prc"][:, m] * S
            for a in z["arms"]:
                p = z[f"{a}__prc"] * S
                cp = z[f"{a}__cape"][:, m]
                r = np.corrcoef(p[:, m].ravel(), mp[:, m].ravel())[0, 1]
                from scipy.stats import spearmanr
                rs = spearmanr(p[:, m].ravel(), mp[:, m].ravel())[0]
                t = z[f"{a}__trig"][:, m] > 0.5
                both = t & tb
                print(f"  {a:14s} rain {p[:, m].mean():7.3f} (/ckpt {p[:, m].mean() / mp[:, m].mean():5.2f},"
                      f" r {r:4.2f}, rho {rs:4.2f}) trig {t.mean():4.2f} newly {(t & ~tb).mean():4.2f}"
                      f" lost {(~t & tb).mean():4.2f} | rain in both-trig {p[:, m][both].mean() if both.any() else np.nan:7.2f}"
                      f" vs base {pb[both].mean() if both.any() else np.nan:7.2f} | CAPE {cp.mean():6.1f}"
                      f" P(CAPE=0) {(cp <= 0).mean():4.2f} P(0<CAPE<70) {((cp > 0) & (cp < 70)).mean():4.2f}")
        reg = (np.abs(lat) <= 15) & ocean
        print("## rain vs CWV, 15S-15N 120-280E ocean columns: bin | n | ckpt ZM | " + " | ".join(z["arms"]))
        for lo, hi in zip(_CWV_BINS[:-1], _CWV_BINS[1:]):
            k = (cwv >= lo) & (cwv < hi) & reg[None]
            if k.sum() < 10:
                continue
            row = " | ".join(f"{(z[f'{a}__prc'] * S)[k].mean():7.2f}" for a in z["arms"])
            print(f"  {lo:4.0f}-{hi:4.0f} | {int(k.sum()):5d} | {mp[k].mean():7.2f} | {row}")


# ------------------------------------------------------------ ERA5 columns
# Same ZM call on ERA5 normal-December columns (same calendar days, 00 UTC), to
# separate "model state less unstable than ERA5" from "ZM too stingy at a given
# state".  Two ERA5 sources (``ZM_ERA5_SET``): "wb13" = WB2 1.5 deg conservative,
# 13 pressure levels; "arco37" = ARCO 0.25 deg, 37 levels (cross-check, denser
# boundary layer).  Files keep ascending latitude.
_ERA5_SETS = {
    "wb13": ("gs://weatherbench2/datasets/era5/"
             "1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr",
             "era5_dec{y}_zm00.npz"),
    "arco37": ("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3",
               "era5_dec{y}_zm00_arco37.npz"),
}
_ERA5_SET = os.environ.get("ZM_ERA5_SET", "wb13")
_ERA5_BOX = ((-12.01, 12.01), (124.99, 210.01))
_P_SPLIT_PA = 85000.0          # sensitivity split; primary = the column's model PBL top


def fetch_era5(era5_dir):
    """T, q (all levels), surface pressure, boundary-layer height; Dec 21-30 00 UTC, 1991-2000."""
    import gcsfs
    import pandas as pd
    import xarray as xr
    store, pat = _ERA5_SETS[_ERA5_SET]
    ds = xr.open_zarr(gcsfs.GCSFileSystem(token="anon").get_mapper(store), chunks=None)
    lat = ds.latitude.values
    la = (lat >= _ERA5_BOX[0][0]) & (lat <= _ERA5_BOX[0][1])
    lo = (ds.longitude.values >= _ERA5_BOX[1][0]) & (ds.longitude.values <= _ERA5_BOX[1][1])
    nbytes = 0
    for y in range(1991, 2001):
        f = os.path.join(era5_dir, pat.format(y=y))
        if not os.path.exists(f):
            t = pd.date_range(f"{y}-12-21 00:00", f"{y}-12-30 00:00", freq="1D")
            b = ds.sel(time=t).isel(latitude=np.flatnonzero(la), longitude=np.flatnonzero(lo))
            b = b.sortby("latitude").sortby("level")
            out = {k: b[v].transpose("time", "level", "latitude", "longitude").values
                   for k, v in (("T", "temperature"), ("q", "specific_humidity"))}
            out.update({k: b[v].transpose("time", "latitude", "longitude").values
                        for k, v in (("ps", "surface_pressure"), ("blh", "boundary_layer_height"))})
            assert all(np.isfinite(v).all() for v in out.values()), y
            np.savez(f, time=t.values.astype("datetime64[s]").astype(np.int64), src=store,
                     level=b.level.values.astype(float), lat=b.latitude.values, lon=b.longitude.values, **out)
            print(f"# saved {f}", flush=True)
        nbytes += os.path.getsize(f)
    print(f"# ERA5 ZM inputs ({_ERA5_SET}) on disk: {nbytes / 1e6:.1f} MB")


def _col_weights(clat, clon, elat, elon):
    """(ncol, nlat*nlon) area-overlap weights, ERA5 cell -> model column (each 0.25 deg
    sample of a 1.5 deg cell goes to the nearest column centre; same rule as the
    rain-west model->5 deg map, ``enso_rain_west._overlap_matrix``)."""
    from enso_rain_west import _overlap_matrix
    M = _overlap_matrix(clat, clon, elat, elon)                  # rows = ERA5 cells, sum 1
    A = np.repeat(np.cos(np.radians(elat)), elon.size)[:, None]  # cell area weight
    W = (A * M).T
    return W / np.where(W.sum(1, keepdims=True) > 0, W.sum(1, keepdims=True), 1.0)


def _to_model_levels(fp, ps, sig, plev_hpa):
    """pressure levels (ascending) -> model full levels, the ERA5 IC builder's
    log-p interpolation (hold constant outside the source range)."""
    import jax.numpy as jnp
    from legoesm.training.vertical_interp import interp_pressure_to_sigma
    ps = jnp.asarray(ps)
    pf = sig.pressure_at_full(ps)
    return np.asarray(interp_pressure_to_sigma(jnp.asarray(fp), jnp.asarray(plev_hpa) * 100.0,
                                               ps, None, p_full=pf))


def _to_plev(f, p_full, plev_hpa):
    """model full levels -> the ERA5 levels (log-p, hold constant outside), per column."""
    lp, lq = np.log(p_full), np.log(np.asarray(plev_hpa) * 100.0)
    return np.stack([np.interp(lq, lp[i], f[i]) for i in range(f.shape[0])])


def era5(run_dir, land_mask, era5_dir, out):
    """ZM CAPE/rain on model columns (native and via the 13-level path), ERA5 columns,
    and one-at-a-time swaps of T/q, boundary layer / free troposphere."""
    import jax
    import jax.numpy as jnp
    from enso_model_flux_inputs import _col_model
    from legoesm import constants
    from legoesm.atmosphere.physics.convection.integration import _convective_surface_precip
    from legoesm.atmosphere.physics.convection.mass_flux import compute_column_geometry
    from legoesm.atmosphere.physics.convection.zhang_mcfarlane import zhang_mcfarlane_convection
    from legoesm.grids.topography import load_land_fraction, snap_land_fraction_roundoff
    zm_jit = jax.jit(zhang_mcfarlane_convection, static_argnums=(7, 8))
    cfg, c = _zm_config(run_dir)
    dt_phys = float(c["dycore"]["dt"]) * int(c["physics_update_steps"])
    E = {y: np.load(os.path.join(era5_dir, _ERA5_SETS[_ERA5_SET][1].format(y=y))) for y in range(1991, 2001)}
    elat, elon, plev = E[1991]["lat"], E[1991]["lon"], E[1991]["level"]
    assert (np.diff(plev) > 0).all()
    assert elat[0] < elat[-1], "ERA5 latitude must ascend"
    col = sel = W = None
    rec = {}

    def zm(T, q, ps, pblh):
        p_full = np.asarray(sig.pressure_at_full(jnp.asarray(ps)))
        p_half = np.asarray(sig.pressure_at_half(jnp.asarray(ps)))
        o, _ = zm_jit(jnp.asarray(T), jnp.asarray(q), jnp.asarray(p_full), jnp.asarray(p_half),
                      jnp.zeros_like(T), jnp.zeros_like(T), jnp.zeros_like(T), dt_phys, cfg,
                      land_frac=jnp.asarray(lf), cld_frac=None, pblh=jnp.asarray(pblh),
                      pref_edge=jnp.asarray(pref))
        p = np.asarray(_convective_surface_precip(o.dq_r_conv_dt, jnp.asarray(p_half), True))
        return np.asarray(o.cape), p * 86400.0

    def put(name, cape, prc):
        r = rec.setdefault(name, {"cape": [], "prc": []})
        r["cape"].append(cape)
        r["prc"].append(prc)

    for d in DAYS:
        ck = np.load(os.path.join(run_dir, f"checkpoint_day_{d:04d}.npz"), allow_pickle=False)
        if col is None:
            col = _col_model(ck)
            lat = np.degrees(np.asarray(col.mesh.latCell))
            lon = np.degrees(np.asarray(col.mesh.lonCell)) % 360.0
            sel = (np.abs(lat) <= 20) & (lon >= 115) & (lon <= 215)
            lf_all = np.asarray(snap_land_fraction_roundoff(load_land_fraction(col.mesh, land_mask))).reshape(-1)
            lf = lf_all[sel]
            sig = col.sigma_coord
            pref = np.asarray(sig.pressure_at_half(jnp.asarray(constants.p_ref)))
            W = _col_weights(lat[sel], lon[sel], elat, elon)
        ps, T, q = ck["p_s"][sel], ck["T"][sel], ck["trc_q_v"][sel]
        pblh = ck["physstate_pblh"][sel]
        pf = np.asarray(sig.pressure_at_full(jnp.asarray(ps)))
        ph = np.asarray(sig.pressure_at_half(jnp.asarray(ps)))
        put("model", *zm(T, q, ps, pblh))
        # instrument: model columns through the ERA5 path (same levels, IC interpolation)
        Tm, qm = (_to_model_levels(_to_plev(f, pf, plev), ps, sig, plev) for f in (T, q))
        # boundary layer: levels whose mid-point lies below the column's model PBL top
        z = np.asarray(compute_column_geometry(jnp.asarray(T), jnp.asarray(pf), jnp.asarray(ph),
                                               q_v=jnp.asarray(q))[2])
        splits = {"pbl": z <= pblh[:, None], "850": pf >= _P_SPLIT_PA}
        put("model_lev", *zm(Tm, qm, ps, pblh))
        # ERA5, same calendar day, each year; columns from 1.5 deg by area overlap
        i = d - DAYS[0]
        for y, e in E.items():
            flat2 = lambda a: a.reshape(a.shape[:-2] + (-1,))  # noqa: E731
            eps, eblh = flat2(e["ps"][i]) @ W.T, flat2(e["blh"][i]) @ W.T
            eT, eq = ((flat2(e[k][i]) @ W.T).T for k in ("T", "q"))   # (ncol, 13 levels)
            Te, qe = _to_model_levels(eT, eps, sig, plev), _to_model_levels(eq, eps, sig, plev)
            put(f"era5_{y}", *zm(Te, qe, eps, pblh))
            put(f"era5blh_{y}", *zm(Te, qe, eps, eblh))
            # swaps on the MODEL surface pressure (both profiles on the same levels)
            Tx, qx = _to_model_levels(eT, ps, sig, plev), _to_model_levels(eq, ps, sig, plev)
            put(f"era5ps_{y}", *zm(Tx, qx, ps, pblh))
            put(f"swap_Tall_{y}", *zm(Tx, qm, ps, pblh))
            put(f"swap_qall_{y}", *zm(Tm, qx, ps, pblh))
            for sn, bl in splits.items():
                for nm, TT, qq in (("Tbl", np.where(bl, Tx, Tm), qm), ("qbl", Tm, np.where(bl, qx, qm)),
                                   ("Tft", np.where(bl, Tm, Tx), qm), ("qft", Tm, np.where(bl, qm, qx))):
                    put(f"swap_{nm}{sn}_{y}", *zm(TT, qq, ps, pblh))
        print(f"  day {d} done", flush=True)
    flat = {f"{a}__{k}": np.asarray(v) for a, r in rec.items() for k, v in r.items()}
    np.savez(out, lat=lat[sel], lon=lon[sel], land=lf, elat=elat, elon=elon, days=np.asarray(list(DAYS)),
             p_split=_P_SPLIT_PA, era5_set=_ERA5_SET, plev=plev, git_sha=str(ck["_git_sha"]), **flat)
    print(f"saved {out}")


def era5_report(npz):
    """box means: dilute CAPE, P(CAPE > capelmt), mean closure excess max(CAPE - capelmt, 0),
    one-call ZM rain (zero cloud fraction).  ERA5 rows: mean over years (1997 excluded;
    included in brackets) and the spread of the per-year box means."""
    z = np.load(npz)
    lat, lon, ocean = z["lat"], z["lon"], z["land"] == 0.0
    cl = 70.0
    yrs_ex = [y for y in range(1991, 2001) if y != 1997]
    print(f"# {npz} ({z['era5_set']}, {len(z['plev'])} levels) sha {z['git_sha']} days "
          f"{z['days'][0]}..{z['days'][-1]} (Dec 21-30, 00 UTC); splits: model PBL top, "
          f"{z['p_split'] / 100:.0f} hPa; ERA5 ref = 1991-2000 excl. 1997 [incl.]; cloud fraction 0")
    boxes = {k: _BOXES[k] for k in ("west 135-140E", "east 145-170E", "east 170-200E")}
    sw = [f"swap_{n}" for n in ("Tall", "qall")] + [f"swap_{n}{s}" for s in ("pbl", "850")
                                                    for n in ("Tbl", "qbl", "Tft", "qft")]
    for bn, b in boxes.items():
        m = (lat >= b[0]) & (lat <= b[1]) & (lon >= b[2]) & (lon <= b[3]) & ocean
        # every box column's cell (C24, ~4 deg) lies wholly inside the fetched ERA5 box
        assert m.any() and (np.abs(lat[m]) <= z["elat"].max() - 5).all() \
            and (lon[m] >= z["elon"].min() + 5).all() and (lon[m] <= z["elon"].max() - 5).all(), bn
        print(f"## {bn}: {int(m.sum())} ocean columns x {len(z['days'])} days")
        print(f"  {'row':16s} {'CAPE':>7s} {'P>70':>5s} {'excess':>7s} {'ZM rain':>7s}")

        def stats(c, p):
            return c.mean(), (c > cl).mean(), np.maximum(c - cl, 0).mean(), p.mean()
        for n in ("model", "model_lev"):
            print(f"  {n:16s} " + " ".join(f"{v:7.2f}" for v in stats(z[f"{n}__cape"][:, m], z[f"{n}__prc"][:, m])))
        for n in ["era5", "era5blh", "era5ps"] + sw:
            ex = np.array([stats(z[f"{n}_{y}__cape"][:, m], z[f"{n}_{y}__prc"][:, m]) for y in yrs_ex])
            inc = np.array([stats(z[f"{n}_{y}__cape"][:, m], z[f"{n}_{y}__prc"][:, m]) for y in range(1991, 2001)])
            print(f"  {n:16s} " + " ".join(f"{v:7.2f}" for v in ex.mean(0))
                  + f"  [CAPE {inc.mean(0)[0]:6.1f}]  yr sd CAPE {ex[:, 0].std():5.1f}")


def pair_report(c_npz, t_npz):
    """T - C per box over identical days: one physics call per checkpoint, each arm
    at its own capelmt ("base") and both at the other arm's threshold; noise = SE of
    the daily box-mean T - C differences."""
    S = 86400.0
    c, t = np.load(c_npz), np.load(t_npz)
    assert float(c["capelmt"]) == 70.0 and float(t["capelmt"]) == 35.0
    assert (c["ck__day"] == t["ck__day"]).all() and (c["lat"] == t["lat"]).all() and (c["lon"] == t["lon"]).all()
    lat, lon, ocean = c["lat"], c["lon"], c["land"] == 0.0
    print(f"# C {c_npz} sha {c['git_sha']}; T {t_npz} sha {t['git_sha']}; days {c['ck__day'][0]}..{c['ck__day'][-1]}")
    for bn in ("west 135-140E", "east 145-170E", "east 170-200E", "east 145-200E"):
        b = _BOXES[bn]
        m = (lat >= b[0]) & (lat <= b[1]) & (lon >= b[2]) & (lon <= b[3]) & ocean
        print(f"## {bn}: {int(m.sum())} ocean columns   {'C':>8s} {'T':>8s} {'T-C':>8s} {'2SE':>7s}")

        def row(name, xc, xt):
            dc, dt_ = xc[:, m].mean(1), xt[:, m].mean(1)
            d = dt_ - dc
            print(f"  {name:28s} {dc.mean():8.2f} {dt_.mean():8.2f} {d.mean():8.2f} {2 * d.std(ddof=1) / np.sqrt(d.size):7.2f}")
        row("CAPE (own threshold)", c["base__cape"], t["base__cape"])
        row("excess (own threshold)", np.maximum(c["base__cape"] - c["capelmt"], 0),
            np.maximum(t["base__cape"] - t["capelmt"], 0))
        row("ZM rain ckpt, own thr", c["ck__model_prc"] * S, t["ck__model_prc"] * S)
        row("ZM rain offline, own thr", c["base__prc"] * S, t["base__prc"] * S)
        row("ZM rain offline, thr 35", c["A_capelmt35__prc"] * S, t["base__prc"] * S)
        row("ZM rain offline, thr 70", c["base__prc"] * S, t["A_capelmt70__prc"] * S)
        row("CWV mm", c["ck__cwv"], t["ck__cwv"])
        row("q p>=850 hPa g/kg", c["ck__q850"] * 1e3, t["ck__q850"] * 1e3)
        row("pblh m", c["ck__pblh"], t["ck__pblh"])
        for a, z in (("C", c), ("T", t)):
            print(f"  instrument {a}: offline/ckpt rain {z['base__prc'][:, m].mean() / z['ck__model_prc'][:, m].mean():5.2f}")


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"run": run, "report": report, "fetch_era5": fetch_era5, "era5": era5,
     "era5_report": era5_report, "pair_report": pair_report}[cmd](*a)
