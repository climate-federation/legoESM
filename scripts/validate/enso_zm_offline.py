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
        r = rec.setdefault("ck", {k: [] for k in ("day", "cwv", "model_prc", "pblh", "model_trig")})
        r["day"].append(d)
        r["cwv"].append((q * dp).sum(1) / constants.g)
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
    np.savez(out, lat=lat[sel], lon=lon[sel], land=lf[sel], arms=np.asarray(arms),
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


if __name__ == "__main__":
    cmd, *a = sys.argv[1:]
    {"run": run, "report": report}[cmd](*a)
