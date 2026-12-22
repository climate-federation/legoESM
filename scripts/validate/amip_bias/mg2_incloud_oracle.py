#!/usr/bin/env python3
"""Oracle gate: Morrison ``warm_rain_incloud`` vs a transcription of CAM6 MG2,
on real model columns.

Whole columns (so the precip-fraction inheritance runs over real vertical
structure) are read from a checkpoint: T, q_v, q_c, q_r, q_i, rho from the
hybrid levels, and the CLUBB cloud fraction carry (``physstate_cloud_fraction``)
as MG2's lcldm.  The applied autoconversion / accretion of
``morrison_microphysics(..., cloud_fraction=cf)`` (``publish_qc_budget``, a
1e-3 s step so the donor clamp cannot bind) must equal the MG2 in-cloud
transcription below at the hard limit to rtol 1e-12, for both warm-rain laws
and several specified droplet numbers. Also
reported: cf=1 vs the switch-off path (autoconversion and accretion must be
bitwise on real states within the documented domain), and the
grid-mean/in-cloud rate ratio.

KNOWN DIFFERENCE: MG2 resets specified droplet number at hard size limits.
The differentiable default rounds these limits in log space. Setting
mg2_drop_early_reset_log_width=0 recovers the hard reset. The synthetic
checkpoint test records the smooth gaps by column, vapour, law and number.

    mg2_incloud_oracle.py <checkpoint.npz> [--ncol 64]
"""
from __future__ import annotations

import argparse
import math
import subprocess
from pathlib import Path

import numpy as np

NC_CM3 = (30.0, 100.0, 300.0)
MINCLD, QSMALL, ICSMALL = 1.0e-4, 1.0e-18, 1.0e-8


def _var_coef(relvar, a):
    r = min(max(relvar, 0.001), 10.0)          # clubb_intr.F90:2425 clip
    return math.gamma(r + a) / math.gamma(r) / r ** a


def mg2_size_bounded_ncic(qcic, ncic, rho):
    """size_dist_param_liq (micro_mg_utils.F90:432-472, size_dist_param_basic
    :478-513): MG2 resets ncic [#/kg] so the mean diameter of the gamma PSD
    stays in [2, 50] um (and mean mass >= 1e-20 kg) before autoconversion.
    Ported in the kk2000_cam6 kernel (oracle audit 2026-10-19), so the MG2
    law below applies it too."""
    if not qcic > QSMALL:
        return ncic
    pgam = 1.0 - 0.7 * math.exp(-0.008 * 1.0e-6 * ncic * rho)
    pgam = max(1.0 / pgam ** 2 - 1.0, 2.0)
    shape = math.pi / 6.0 * 1000.0 * (pgam + 1) * (pgam + 2) * (pgam + 3)
    lo, hi = (pgam + 1.0) / 50.0e-6, (pgam + 1.0) / 2.0e-6
    ncic = min(ncic, qcic / 1.0e-20)
    lam = (shape * ncic / qcic) ** (1.0 / 3.0)
    if lam < lo:
        ncic = lo ** 3 * qcic / shape
    elif lam > hi:
        ncic = hi ** 3 * qcic / shape
    return ncic


def mg2_oracle(qc, qr, qi, nc_vol, cf, rho, *, law, relvar=10.0,
               accre_enhan=1.0, predict_nc=False):
    """Grid-mean prc, pra [kg/kg/s] and nprc1 [#/m3/s], MG2 line by line.

    ``law="mg2"`` is size_dist_param_liq + kk2000_liq_autoconversion and
    accrete_cloud_water_rain WITH var_coef(relvar, 1.15); ``law="sam"`` swaps
    in the SAM M2005 KK2000 mass law (1350 qc^2.47 Nc^-1.79, no icsmall gate,
    no droplet-number reset) and the SAM accretion (no var_coef) inside the
    SAME MG2 in-cloud wrapper."""
    ncol, nlev = qc.shape
    prc = np.zeros_like(qc)
    pra = np.zeros_like(qc)
    nprc1 = np.zeros_like(qc)
    for i in range(ncol):
        lcldm = [max(cf[i, k], MINCLD) for k in range(nlev)]
        precip_frac = list(lcldm)                 # precip_frac = cldm
        for k in range(nlev):
            if k != 0 and qc[i, k] < QSMALL and qi[i, k] < QSMALL:
                precip_frac[k] = precip_frac[k - 1]
            if qc[i, k] >= QSMALL:
                qcic = min(qc[i, k] / lcldm[k], 5.0e-3)
                nc_kg = nc_vol[i, k] / rho[i, k]
                ncic = max(nc_kg / lcldm[k], 0.0) if predict_nc else nc_kg
            else:
                qcic, ncic = 0.0, 0.0
            qric = min(qr[i, k] / precip_frac[k], 0.01)
            if qric < QSMALL:
                qric = 0.0
            if law == "mg2":
                ncic = mg2_size_bounded_ncic(qcic, ncic, rho[i, k])
                p = (_var_coef(relvar, 2.47) * 0.01 * 1350.0 * qcic ** 2.47
                     * (ncic * 1.0e-6 * rho[i, k]) ** (-1.1)
                     if qcic >= ICSMALL else 0.0)
                vc = _var_coef(relvar, 1.15)
            else:
                p = (1350.0 * qcic ** 2.47 * (ncic * 1.0e-6 * rho[i, k]) ** (-1.79)
                     if qcic > 0.0 else 0.0)
                vc = 1.0
            a = (accre_enhan * vc * 67.0 * (qcic * qric) ** 1.15
                 if (qric >= QSMALL and qcic >= QSMALL) else 0.0)
            prc[i, k] = p * lcldm[k]
            pra[i, k] = a * lcldm[k]
            nprc1[i, k] = (p * ncic / qcic * lcldm[k] * rho[i, k]
                           if qcic > 0.0 else 0.0)
    return prc, pra, nprc1


def _columns():
    """Two columns, level 0 = top.  Covers: lcldm floor (cf 1e-6), in-cloud
    cap (qc/cf > 5e-3), qric cap, sub-qsmall water, qcic in (0, icsmall)
    (col 1 lev 3: the MG2 law is gated, the SAM law is not), qric in
    (0, qsmall) under cloud (col 1 lev 8: accretion gated), cloud-free gaps
    that inherit the precip fraction from above, and a gap with ice that
    breaks the inheritance."""
    cf = np.array([
        [0.3, 1e-6, 0.05, 0.6, 0.0, 0.0, 0.25, 0.0, 1.0, 0.0],
        [0.8, 0.8, 0.02, 1.0, 0.0, 0.5, 0.9, 0.0, 1.0, 0.4]])
    qc = np.array([
        [2e-4, 3e-7, 1e-3, 4e-4, 0.0, 1e-19, 3e-4, 0.0, 6e-4, 5e-9],
        [6e-4, 3e-4, 2e-5, 5e-10, 0.0, 2e-4, 1e-3, 0.0, 4e-4, 1e-4]])
    qi = np.zeros_like(qc)
    qi[0, 7] = 1e-6                                   # breaks inheritance
    qr = np.array([
        [1e-6, 2e-6, 4e-5, 1e-4, 2e-4, 1e-4, 3e-4, 2e-4, 5e-4, 4e-4],
        [0.0, 1e-5, 3e-4, 2e-4, 1e-4, 2e-4, 3e-4, 4e-4, 1e-20, 3e-4]])
    rho = np.linspace(0.5, 1.2, 10)[None, :].repeat(2, 0)
    return cf, qc, qr, qi, rho


def synthetic_checkpoint(tmp_path):
    cf, qc, qr, qi, _ = _columns()
    # raw columns (hold sub-qsmall water, outside the bitwise domain) plus the
    # same columns cleaned into it, so both probe branches run
    qcc = np.where(qc < QSMALL, 0.0, np.minimum(qc, 5e-3))
    qrc = np.where(qr < QSMALL, 0.0, qr)
    cf, qi = np.concatenate([cf, cf, cf[::-1]]), np.concatenate([qi, qi, qi[::-1]])
    qc = np.concatenate([qc, qcc, qcc[::-1]])
    qr = np.concatenate([qr, qrc, qrc[::-1]])
    nlev = qc.shape[1]
    sig = np.linspace(0.0, 1.0, nlev + 1)
    path = tmp_path / "ckpt.npz"
    np.savez(path, T=np.full(qc.shape, 280.0), p_s=np.full(qc.shape[0], 1.0e5),
             meta_vgrid=np.stack([0.02 * (1 - sig), sig]),
             trc_q_v=np.full(qc.shape, 5e-3), trc_q_c=qc, trc_q_r=qr,
             trc_q_i=qi, physstate_cloud_fraction=cf)
    return path


def load_columns(path, ncol):
    from legoesm import constants
    z = np.load(path, allow_pickle=True)
    T = np.asarray(z["T"], dtype=np.float64)
    ps = np.asarray(z["p_s"], dtype=np.float64)
    vg = np.asarray(z["meta_vgrid"], dtype=np.float64)
    ph = vg[0][None, :] * constants.p_ref + vg[1][None, :] * ps[:, None]
    p = 0.5 * (ph[:, 1:] + ph[:, :-1])
    get = {k: np.asarray(z[k], dtype=np.float64)
           for k in ("trc_q_v", "trc_q_c", "trc_q_r", "trc_q_i",
                     "physstate_cloud_fraction")}
    qv = get["trc_q_v"]
    rho = p / (constants.R_d * T * (1.0 + (constants.R_v / constants.R_d - 1.0) * qv))
    for k, v in get.items():
        if v.shape != T.shape or not np.isfinite(v).all():
            raise SystemExit(f"FATAL: {k} shape {v.shape} vs {T.shape} or non-finite")
    cf = get["physstate_cloud_fraction"]
    if not ((cf >= 0) & (cf <= 1)).all():
        raise SystemExit(f"FATAL: cloud fraction outside [0,1]: {cf.min()}..{cf.max()}")
    # cloudiest-and-rainiest columns first, then a deterministic stride
    score = (get["trc_q_c"] > 1e-6).sum(1) + (get["trc_q_r"] > 1e-6).sum(1)
    order = np.argsort(-score, kind="stable")
    pick = np.unique(np.concatenate([order[: ncol // 2],
                                     np.linspace(0, T.shape[0] - 1, ncol - ncol // 2).astype(int)]))
    return tuple(x[pick] for x in (T, qv, get["trc_q_c"], get["trc_q_r"],
                                   get["trc_q_i"], cf, rho, p, ph))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--ncol", type=int, default=64)
    a = ap.parse_args(argv)
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    root = Path(__file__).resolve().parents[3]
    from legoesm.atmosphere.physics.microphysics.config import MorrisonConfig
    from legoesm.atmosphere.physics.microphysics.morrison import morrison_microphysics
    from legoesm.atmosphere.physics.microphysics.output import HydrometeorState
    sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    print(f"git {sha}; checkpoint {a.checkpoint}; ncol {a.ncol}")
    T, qv, qc, qr, qi, alst, rho, p, ph = load_columns(a.checkpoint, a.ncol)
    # CAM6 ast = max(alst, aist) (clubb_intr.F90:2575; MG2 liqcldf = ast,
    # micro_mg_cam.F90:1810).  aist from the cldfrc2m port on the stored
    # state, default cam6 ramps (the production deck sets none).  The
    # checkpoint has no latitudes: aist is evaluated at the two extreme
    # analytic tropopauses (lat 0 -> 100 hPa, lat 90 -> 250 hPa) and cells
    # where they differ are dropped from the gate (counted).  The CLUBB top
    # cut (clubb_intr.F90:2535) uses the CLUBBConfig defaults, like the ramps.
    from legoesm.atmosphere.physics.clouds.cloud_fraction import cam6_ice_stratus_fraction
    from legoesm.atmosphere.physics.clouds.config import CloudConfig
    from legoesm.atmosphere.physics.turbulence.clubb import CLUBBConfig
    cc = CloudConfig(scheme="cam6_clubb")
    ccl = CLUBBConfig()
    ai = [np.asarray(cam6_ice_stratus_fraction(
        jnp.asarray(qv), jnp.asarray(T), jnp.asarray(p), jnp.asarray(np.maximum(qi, 0.0)),
        jnp.full(T.shape[0], la), cc, jnp.asarray(ph[:, :-1]),
        trop_cloud_top_press=ccl.trop_cloud_top_press,
        trop_cloud_taper_lnp_width=ccl.trop_cloud_taper_lnp_width))
        for la in (0.0, np.pi / 2)]
    lat_free = ai[0] == ai[1]
    aist = ai[0]
    cf = np.maximum(np.clip(alst, 0.0, 1.0), aist)
    ice_wins = (aist > alst) & (qc >= 1e-6)
    print(f"ast = max(alst, aist): ice fraction wins in {int(ice_wins.sum())} cells with "
          f"qc >= 1e-6 (median aist-alst there "
          f"{np.median((aist - alst)[ice_wins]) if ice_wins.any() else 0:.3f}); "
          f"latitude-dependent cells dropped: {int((~lat_free).sum())}")
    from legoesm import constants
    dz = (ph[:, 1:] - ph[:, :-1]) / (rho * constants.g)
    print(f"{T.shape[0]} columns x {T.shape[1]} levels; cloudy cells (qc>=1e-18) "
          f"{int((qc >= 1e-18).sum())}; cf in cloud median "
          f"{np.median(cf[qc >= 1e-6]):.2f}; rainy cells {int((qr >= 1e-18).sum())}")

    def run(cfg, cfv, nc, qv_in=qv):
        z = jnp.zeros(T.shape)
        f = dict(q_c=qc, q_r=qr, q_i=qi, N_r=np.full(T.shape, 1e5))
        hyd = HydrometeorState(**{k: jnp.asarray(f[k]) if k in f else z
                                  for k in HydrometeorState._fields})
        kw = {} if cfv is None else {"cloud_fraction": jnp.asarray(cfv)}
        return morrison_microphysics(
            jnp.asarray(T), jnp.asarray(qv_in), hyd, jnp.asarray(p), jnp.asarray(ph),
            jnp.asarray(rho), jnp.asarray(dz), 1.0e-3,
            MorrisonConfig(Nc_0=nc * 1e6, publish_qc_budget=True, **cfg), **kw)

    smooth_gaps = {}
    worst = 0.0
    # Two vapour states: the stored one, and 0.05 kg/kg (supersaturated
    # everywhere) so saturation adjustment adds no cloud-evaporation sink and
    # the clamp stops hiding cells.  Warm-rain kernels do not read q_v.
    cases = [(qn, qvi, sch, law, nc)
             for qn, qvi in (("real-qv", qv), ("supersat", np.full(T.shape, 0.05)))
             for sch, law in (("kk2000_cam6", "mg2"), ("kk2000", "sam"))
             for nc in NC_CM3]
    for qv_name, qv_in, scheme, law, nc in cases:
        cfg = dict(warm_rain_scheme=scheme, warm_rain_incloud=True)
        b = run(dict(cfg, mg2_drop_early_reset_log_width=0.0), cf, nc, qv_in).qc_budget
        prc, pra, _ = mg2_oracle(qc, qr, qi, np.full(T.shape, nc * 1e6), cf, rho, law=law)
        # the q_c donor clamp scales every sink where their sum empties the
        # cell within the step (on real, sub-saturated cloud the
        # saturation-adjustment evaporation does): gate only cells where
        # it cannot bind, i.e. applied sinks x dt < q_c; count the rest.
        sinks = sum(np.minimum(np.asarray(v), 0.0) for v in b.values())
        # donor_clamp_scale = min(1, q_c / max(sink dt, 1e-15)): exactly 1
        # only if q_c >= 1e-15 as well.  Under warm_rain_incloud the q_c
        # limiter is MG2's, which leaves (1 - omsm) = 1e-5 of q_c when it
        # binds (micro_mg2_0.F90:1574), so a bound cell applies q_c*(1-1e-5).
        free = ((-sinks * 1.0e-3 < np.clip(qc, 0, None) * (1 - 1e-5) * (1 - 1e-9))
                & (qc >= 1e-15) & lat_free)
        ref = np.stack([prc, pra])[:, free]

        def gaps(budget):
            ours = np.stack([-np.asarray(budget[k]) for k in ("autoconversion", "accretion")])[:, free]
            if not np.isfinite(ours).all():
                raise SystemExit("FATAL: non-finite rate")
            return np.abs(ours - ref) / np.where(ref != 0, np.abs(ref), 1)

        rel = gaps(b)
        smooth = gaps(run(cfg, cf, nc, qv_in).qc_budget)
        # Compare exactly the same eligible levels in both arms.
        columns = np.nonzero(free)[0]
        smooth_gaps[qv_name, scheme, nc] = [
            smooth[:, columns == i].max(axis=1).tolist() for i in np.unique(columns)
        ]
        clamped = int(((prc > 0) | (pra > 0))[~free].sum())
        gated = (f"gated prc {int((prc > 0)[free].sum())} pra {int((pra > 0)[free].sum())}"
                 f" (ice-wins {int((ice_wins & free & (prc > 0)).sum())})")
        worst = max(worst, float(rel.max()))
        g, g_a, _ = mg2_oracle(qc, qr, qi, np.full(T.shape, nc * 1e6),
                               np.ones_like(cf), rho, law=law)
        m = (qc >= 1e-6) & (cf > 0.01) & (cf < 0.99)
        print(f"{qv_name} {scheme:12s} Nc {nc:5.0f}/cm3: hard max rel diff prc {rel[0].max():.2e} "
              f"pra {rel[1].max():.2e}; smooth prc {smooth[0].max():.2e} "
              f"pra {smooth[1].max():.2e}; active cells prc {int((prc > 0).sum())} "
              f"pra {int((pra > 0).sum())}, {gated}, clamp-bound {clamped}; "
              "grid-mean/in-cloud (oracle, 0.01<cf<0.99, qc>=1e-6) autoconv median "
              f"{np.median(g[m] / prc[m]):.3f}, accretion "
              f"{np.median(g_a[m & (pra > 0)] / pra[m & (pra > 0)]):.3f}")
    # REPORTED: MG2's size_dist_param_liq resets ncic to keep the mean
    # droplet diameter in [2, 50] um before autoconversion (ported in the
    # kk2000_cam6 kernel and in the transcription since 2026-10-19; it acts
    # at cf = 1 too).  How often and how much, on these cells, MG2 law,
    # relvar 10:
    lc = np.maximum(cf, 1e-4)
    cells = (qc >= 1e-6)
    for nc in NC_CM3:
        for name, qcic in (("in-cloud", np.minimum(qc / lc, 5e-3)),
                           ("grid-mean", np.minimum(qc, 5e-3))):
            q, r = qcic[cells], rho[cells]
            n0 = nc * 1e6 / r
            n1 = np.array([mg2_size_bounded_ncic(a, b, c) for a, b, c in zip(q, n0, r)])
            f = (n1 / n0) ** -1.1                   # prc ratio, bounded / unbounded
            bind = n1 != n0
            print(f"size bound, {name:9s} Nc {nc:5.0f}/cm3: binds in {bind.mean():.1%} of "
                  f"{bind.size} cells (qc>=1e-6); prc x{np.median(f[bind]) if bind.any() else 1:.3f} "
                  f"median where it binds, min x{f.min():.3f}")
    # cf = 1 bitwise vs the switch-off path for the autoconversion and
    # accretion rates, on columns inside the documented domain (q_c in {0} U
    # [1e-18, 5e-3], q_r in {0} U [1e-18, 0.01)).  The other outputs differ by
    # design: the switch is also the CAM6 MG2 rain mode (clear-air rain
    # evaporation, post-source rain sedimentation, MG2 limiters).
    out_dom = (((qc < 1e-18) & (qc != 0)) | (qc > 5e-3)
               | ((qr < 1e-18) & (qr != 0)) | (qr >= 0.01))
    keep = ~out_dom.any(1)
    bit = bool(keep.any())
    for scheme in ("kk2000", "kk2000_cam6"):
        # supersaturated vapour: no cloud-evaporation sink, so neither arm's
        # q_c limiter binds at dt = 1e-3 s (the two limiter forms differ by
        # MG2's omsm when they bind)
        qv_ss = np.full(T.shape, 0.05)
        on = run(dict(warm_rain_scheme=scheme, warm_rain_incloud=True),
                 np.ones_like(cf), 100.0, qv_ss)
        off = run(dict(warm_rain_scheme=scheme), None, 100.0, qv_ss)
        for k in ("autoconversion", "accretion"):
            x = np.asarray(on.qc_budget[k])[keep]
            y = np.asarray(off.qc_budget[k])[keep]
            bit &= bool(np.array_equal(x, y))
    print(f"cf=1 vs switch off: {'BITWISE' if bit else 'DIFFERS'} on {int(keep.sum())} of "
          f"{keep.size} columns (the rest hold q_c/q_r outside the documented domain)")
    ok = worst <= 1e-12 and bit
    print(("ORACLE PASS" if ok else "ORACLE FAIL")
          + f": worst relative difference {worst:.2e} (tol 1e-12)")
    if not ok:
        raise SystemExit(1)
    return smooth_gaps


if __name__ == "__main__":
    main()
