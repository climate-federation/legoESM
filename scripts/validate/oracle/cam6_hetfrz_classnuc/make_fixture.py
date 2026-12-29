"""Oracle fixture for CAM6 CMIP6 classical-nucleation droplet freezing (``cam6_hetfrz_classnuc``): runs the
cesm-jax translation of CAM ``hetfrz_classnuc_cam.F90::hetfrz_classnuc_cam_calc`` / ``get_aer_num`` and
``hetfrz_classnuc.F90`` (unmodified code; byte-identical Fortran in cam_cesm2_1_rel_05 and CESM 2.2.2) on random
points, with the module state hetfrz_classnuc_cam_init sets read from the CMIP6 MAM4 physprops files (asserted equal
to legoESM's sha256-pinned copies) and legoESM's physical constants substituted for CAM's (vote 22 B22; CAM's own
recorded in meta).  Constituents handed in directly (interstitial; cloud-borne = ratio x interstitial).

    python make_fixture.py --cesm-jax <checkout> --physprops <dir> --cam6-aerosol-dir <dir> --out <npz>
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys

import numpy as np

MASS = ("so4_a1", "bc_a1", "pom_a1", "soa_a1", "dst_a1", "ncl_a1", "dst_a3", "ncl_a3", "so4_a3", "bc_a4", "pom_a4")
NUM_LOG10 = {"num_a1": (7.0, 10.5), "num_a3": (3.0, 7.0), "num_a4": (6.0, 9.5)}   # [1/kg]
DT = 600.0          # CAM6 dtime 1800 s / cld_macmic_num_steps 3
RATIO = 1.0         # cloud-borne / interstitial (vote 20 B5)
DECK_T_W, DECK_REL_W = 0.1, 0.01   # morrison_hetfrz_T_width_K / _rel_width of the arm deck (vote 20 B7)
GROUPS = ("tlo", "thi", "timm", "mincld", "qccap", "ncpos", "ncfloor", "r3min", "dst1n", "bcn")
N_GROUP = 10        # points per group, each in the band of one RULE 5 switch


def targeted(r, C, HETFRZ_FIELDS, MG2_MINCLD):
    """N_GROUP points per switch of GROUPS: a random in-window base with one input set inside its smooth band."""
    m = N_GROUP * len(GROUPS)
    T = r.uniform(240.0, 262.0, m)
    p = r.uniform(4.0e4, 8.0e4, m)
    ast = r.uniform(0.3, 1.0, m)
    qc = 10.0 ** r.uniform(-5.0, -3.5, m)
    nc = 10.0 ** r.uniform(7.0, 8.5, m)
    aer = {k: 10.0 ** r.uniform(*NUM_LOG10.get(k, (-12.0, -8.0)), m) for k in HETFRZ_FIELDS}
    u = r.uniform(-1.5, 1.5, m)
    g = np.repeat(np.arange(len(GROUPS)), N_GROUP)
    sel = lambda name: g == GROUPS.index(name)  # noqa: E731
    T = np.where(sel("tlo"), 235.15 + DECK_T_W * r.uniform(-1.2, 0.3, m), T)
    T = np.where(sel("thi"), 269.15 + DECK_T_W * r.uniform(-0.3, 1.2, m), T)
    T = np.where(sel("timm"), 263.15 + DECK_T_W * r.uniform(-0.3, 1.2, m), T)
    rho = p / (C.R_d * T)
    ast = np.where(sel("mincld"), MG2_MINCLD * (1.0 + DECK_REL_W * u), ast)
    qc = np.where(sel("qccap"), 5.0e-3 * ast * (1.0 + DECK_REL_W * u), qc)
    nc = np.where(sel("ncpos"), ast * (1.0e6 / rho) * DECK_REL_W * r.uniform(0.0, 1.2, m), nc)
    nc = np.where(sel("ncfloor"), ast * (1.0e6 / rho) * (1.0 + DECK_REL_W * u), nc)
    con1 = 1.0 / math.pow(1.333 * math.pi, 0.333)
    nc = np.where(sel("r3min"), ast * 1.0e8, nc)
    qc = np.where(sel("r3min"), ast * C.rho_water * 1.0e8 * (4.0e-6 * (1.0 + DECK_REL_W * u) / con1) ** (1.0 / 0.333),
                  qc)
    aer["dst_a1"] = np.where(sel("dst1n"), 1.0e-3 * 1.0e6 / (rho * 3.484e15) * (1.0 + DECK_REL_W * u), aer["dst_a1"])
    aer["bc_a1"] = np.where(sel("bcn"), 1.0e-3 * 1.0e6 / (rho * 4.669152e17) * (1.0 + DECK_REL_W * u), aer["bc_a1"])
    aer["bc_a4"] = np.where(sel("bcn"), 0.0, aer["bc_a4"])
    return T, p, ast, qc, nc, aer, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cesm-jax", required=True, help="cesm-jax tree with its inputdata (rad_constituents reads it)")
    ap.add_argument("--cesm-jax-git", help="git checkout the tree was copied from (sha recorded); default --cesm-jax")
    ap.add_argument("--physprops", required=True)
    ap.add_argument("--cam6-aerosol-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    import jax
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp
    import netCDF4
    sys.path.insert(0, a.cesm_jax)
    from cesm_jax.cam.physics import hetfrz_classnuc as HF
    from cesm_jax.cam.physics import hetfrz_classnuc_cam as HC
    from cesm_jax.cam.physics import wv_saturation as WS
    from cesm_jax.cam.utils import physconst as pc

    from legoesm import constants as C
    from legoesm.atmosphere.physics.microphysics._warm_rain import MG2_MINCLD
    from legoesm.atmosphere.physics.microphysics.cam6_hetfrz_classnuc import (HETFRZ_FIELDS, cam6_hetfrz_rates,
                                                                              hetfrz_props)
    from legoesm.atmosphere.physics.microphysics.cam6_modal_aerosol import load_cam6_mode_props
    from legoesm.thermo import (saturation_vapor_pressure_goff_gratch,
                                saturation_vapor_pressure_ice_goff_gratch)

    sig = lambda f: float(netCDF4.Dataset(f"{a.physprops}/{f}")["sigmag"][...])  # noqa: E731
    den = lambda f: float(netCDF4.Dataset(f"{a.physprops}/{f}")["density"][...])  # noqa: E731
    cam_props = dict(
        alnsg_accum=math.log(sig("mam4_mode1_rrtmg_aeronetdust_sig1.6_dgnh.48_c140304.nc")),
        alnsg_coarse=math.log(sig("mam4_mode3_rrtmg_aeronetdust_sig1.2_dgnl.40_c150219.nc")),
        alnsg_pcarbon=math.log(sig("mam4_mode4_rrtmg_c130628.nc")),
        specdens_dust=den("dust_aeronet_rrtmg_c141106.nc"), specdens_so4=den("sulfate_rrtmg_c080918.nc"),
        specdens_bc=den("bcpho_rrtmg_c100508.nc"), specdens_soa=den("ocphi_rrtmg_c100508.nc"),
        specdens_pom=den("ocpho_rrtmg_c130709.nc"))
    props = hetfrz_props(load_cam6_mode_props(a.cam6_aerosol_dir))
    assert props._asdict() == cam_props, (props, cam_props)

    # hetfrz_classnuc_cam_init module state; legoESM's constants for CAM's (vote 22 B22)
    HC.mincld = MG2_MINCLD
    HC.cldliq_idx, HC.numliq_idx = 0, 1
    HC.alnsg_mode_accum, HC.alnsg_mode_coarse, HC.alnsg_mode_pcarbon = (
        props.alnsg_accum, props.alnsg_coarse, props.alnsg_pcarbon)
    HC.specdens_dust, HC.specdens_so4, HC.specdens_bc = props.specdens_dust, props.specdens_so4, props.specdens_bc
    HC.specdens_soa, HC.specdens_pom = props.specdens_soa, props.specdens_pom
    HC.rair, HC.rhoh2o = C.R_d, C.rho_water
    HC._fields = lambda phase, state, pbuf: state["aer_" + phase]
    HF.hetfrz_classnuc_init(C.R_d, C.c_pd, C.R_v, C.rho_water, C.M_water * 1.0e3, C.T_freeze, math.pi)
    assert list(HC.IDX) == [k.replace("_a1", "_accum").replace("_a3", "_coarse").replace("_a4", "_pcarbon")
                            for k in HETFRZ_FIELDS], HC.IDX

    r = np.random.default_rng(7)
    n = a.n
    T = np.where(r.uniform(size=n) < 0.15, r.uniform(225.0, 280.0, n), r.uniform(235.2, 269.1, n))
    p = r.uniform(2.0e4, 1.0e5, n)
    u = r.uniform(size=n)
    ast = np.where(u < 0.1, 0.0, np.where(u < 0.2, 10.0 ** r.uniform(-6.0, -4.0, n), r.uniform(0.01, 1.0, n)))
    qc = np.where(r.uniform(size=n) < 0.05, 0.0, 10.0 ** r.uniform(-8.0, -2.3, n))
    nc = np.where(r.uniform(size=n) < 0.05, 0.0, 10.0 ** r.uniform(5.0, 9.5, n))
    aer = {}
    for k in HETFRZ_FIELDS:
        lo, hi = NUM_LOG10.get(k, (-13.0, -7.0))
        aer[k] = np.where(r.uniform(size=n) < (0.05 if k in NUM_LOG10 else 0.08), 0.0, 10.0 ** r.uniform(lo, hi, n))
    Tg, pg, astg, qcg, ncg, aerg, group = targeted(r, C, HETFRZ_FIELDS, MG2_MINCLD)
    group = np.concatenate([np.full(n, -1), group])          # -1 = random point
    T, p, ast, qc, nc = (np.concatenate(x) for x in ((T, Tg), (p, pg), (ast, astg), (qc, qcg), (nc, ncg)))
    aer = {k: np.concatenate([aer[k], aerg[k]]) for k in HETFRZ_FIELDS}
    # svp: CAM's Goff-Gratch (cesm-jax, CAM constants) against legoESM's transcription
    tt = jnp.asarray(T)
    svp_rel = float(max(np.abs(np.asarray(WS.svp_water(tt)) / np.asarray(saturation_vapor_pressure_goff_gratch(tt)) - 1).max(),
                        np.abs(np.asarray(WS.svp_ice(tt)) / np.asarray(saturation_vapor_pressure_ice_goff_gratch(tt)) - 1).max()))
    col = lambda x: jnp.asarray(x)[:, None]  # noqa: E731
    A = jnp.stack([col(aer[k]) for k in HETFRZ_FIELDS])
    state = {"t": col(T), "pmid": col(p), "q": jnp.stack([col(qc), col(nc)], -1), "aer_a": A}
    frz = [np.asarray(x)[:, 0] for x in HC.hetfrz_classnuc_cam_calc(state, DT, {"AST": col(ast)}, RATIO * A)]
    # RULE 5 recorded gaps: legoESM at the deck widths on every point (the test asserts them per case)
    deck = [np.asarray(x)[:, 0] for x in cam6_hetfrz_rates(
        col(T), col(p), col(qc), col(nc), col(ast), {k: col(v) for k, v in aer.items()}, RATIO, props, DT, 0,
        DECK_T_W, DECK_REL_W)]
    rho = p / (C.R_d * T)
    num = HC.get_aer_num(jnp.asarray(np.stack([aer[k] for k in HETFRZ_FIELDS])) * rho,
                         RATIO * jnp.asarray(np.stack([aer[k] for k in HETFRZ_FIELDS])) * rho, jnp.asarray(rho))
    sha = subprocess.run(["git", "-c", "safe.directory=*", "-C", a.cesm_jax_git or a.cesm_jax, "rev-parse", "HEAD"],
                         capture_output=True, text=True).stdout.strip()
    import hashlib
    src = {m.__name__: hashlib.sha256(open(m.__file__, "rb").read()).hexdigest() for m in (HF, HC, WS)}
    lego = subprocess.run(["git", "-c", "safe.directory=*", "-C", str(__import__("pathlib").Path(__file__).parent),
                           "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = dict(cesm_jax=sha, cesm_jax_sources_sha256=src, legoesm_deck_gaps=lego, deck_widths=[DECK_T_W, DECK_REL_W], groups=GROUPS,
                dt=DT, ratio=RATIO, svp_goffgratch_max_rel=svp_rel, props=cam_props,
                cam_constants=dict(rair=pc.rair, cpair=pc.cpair, rh2o=pc.rh2o, rhoh2o=pc.rhoh2o, mwh2o=pc.mwh2o,
                                   tmelt=pc.tmelt))
    np.savez_compressed(a.out, meta=json.dumps(meta), T=T, p=p, ast=ast, q_c=qc, n_c=nc,
                        **{f"aer_{k}": v for k, v in aer.items()}, frzimm=frz[0], frzcnt=frz[1], frzdep=frz[2],
                        deck_frzimm=deck[0], deck_frzcnt=deck[1], deck_frzdep=deck[2], group=group,
                        **{f"num_{k}": np.asarray(v) for k, v in num.items()})
    print(json.dumps(meta))
    print("points", T.size, *(f"{k}>0 {int((v > 0).sum())}" for k, v in zip(("imm", "cnt", "dep"), frz)))
    for k, o, d in zip(("imm", "cnt", "dep"), frz, deck):
        gap = np.abs(d - o) > 1e-6 * np.abs(o) + 1e-30
        print(k, "deck != hard at", int(gap.sum()), "points; per group",
              {gname: int(gap[group == i].sum()) for i, gname in enumerate(GROUPS)}, "random", int(gap[group < 0].sum()))


if __name__ == "__main__":
    main()
