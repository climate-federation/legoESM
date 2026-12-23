"""Fixtures for the ICON cloud-cover oracle (vote V7): synthetic columns built to put
cells on both sides of every threshold of cldcov_koe / cover_cosmo / cloud_cover_simple,
plus exact ties on direct-input thresholds (qc = 0, qi = 1e-7, qc + qi = zcldlim), and one
variant per config switch.  Arrays [ncol, nlev], level 0 = model top, Fortran order on
the way into the oracle.  Deterministic (numpy default_rng(seed))."""
import numpy as np

from legoesm import constants

NCOL, NLEV = 32, 14
RD_ICON, G_ICON = 287.04, 9.80665


def _sat_ref(t, p):
    """Rough liquid saturation specific humidity, ONLY to place qv around saturation
    (the oracle computes its own)."""
    es = 610.78 * np.exp(17.269 * (t - 273.15) / (t - 35.86))
    return 0.622 * es / (p - 0.378 * es)


def base_columns(seed=0):
    rng = np.random.default_rng(seed)
    n, L = NCOL, NLEV
    # half-level pressures top -> surface; surface pressure varies per column
    ps = rng.uniform(85000.0, 103000.0, n)
    # two thin bottom layers: the level above the lowest has sigma ~0.955 (cover_cosmo's
    # non-bottom stability arm, vote Y5)
    eta = np.concatenate([np.linspace(0.08, 0.94, L - 1), [0.97, 1.0]])
    ph = ps[:, None] * eta[None, :]
    p = 0.5 * (ph[:, :-1] + ph[:, 1:])
    tsfc = rng.uniform(250.0, 305.0, n)
    t = tsfc[:, None] * (p / ps[:, None]) ** 0.19
    t = np.maximum(t, 200.0) + rng.normal(0.0, 1.5, (n, L))
    # inversions near the surface in some columns (anvil / stability branches)
    inv = rng.random(n) < 0.4
    t[inv, -3] += rng.uniform(0.5, 4.0, inv.sum())
    rho = p / (RD_ICON * t)
    dz = (ph[:, 1:] - ph[:, :-1]) / (rho * G_ICON)
    zf = np.cumsum(dz[:, ::-1], axis=1)[:, ::-1] - 0.5 * dz
    pgeo = zf * G_ICON
    qs_ref = _sat_ref(t, p)
    rh = rng.uniform(0.3, 1.15, (n, L))
    qv = rh * qs_ref
    qc = np.where(rng.random((n, L)) < 0.45, rng.uniform(0.0, 4e-4, (n, L)), 0.0)
    qi = np.where(rng.random((n, L)) < 0.45, 10.0 ** rng.uniform(-10, -3.5, (n, L)), 0.0)
    qs = np.where(rng.random((n, L)) < 0.4, 10.0 ** rng.uniform(-8, -3.5, (n, L)), 0.0)
    qni = np.where(rng.random((n, L)) < 0.5, 10.0 ** rng.uniform(2, 6, (n, L)), 0.0)
    rcld = rng.uniform(0.0, 3e-4, (n, L + 1)) * (rng.random((n, L + 1)) < 0.8)
    # exact ties on direct inputs
    qc[0, :] = 0.0
    qi[1, 3] = 1.0e-7
    qc[1, 4], qi[1, 4] = 0.0, 1.0e-8
    qc[2, 5], qi[2, 5] = 5.0e-9, 5.0e-9
    return dict(ps=ps, ph=ph, p=p, t=t, rho=rho, dz=dz, pgeo=pgeo, qv=qv, qc=qc, qi=qi, qs=qs,
                qni=qni, rcld=rcld, rng=rng)


def koe_arrays(seed=0):
    b = base_columns(seed)
    rng = b["rng"]
    n, L = NCOL, NLEV
    ktype = rng.integers(0, 4, n).astype(np.int32)
    conv = ktype > 0
    mfude = np.where(conv[:, None] & (rng.random((n, L)) < 0.5), rng.uniform(0, 5e-3, (n, L)), 0.0)
    plu = np.where(conv[:, None], rng.uniform(0, 2e-3, (n, L)), 0.0)
    rhoc = np.where(conv[:, None], rng.normal(0, 2e-7, (n, L)), 0.0)
    a = dict(
        tt=b["t"], pp=b["p"], pgeo=b["pgeo"], deltaz=b["dz"], rho=b["rho"], rcld=b["rcld"],
        cloud_num=rng.uniform(20e6, 250e6, n), ktype=ktype, fac_ccqc=rng.uniform(0.8, 1.2, n),
        pmfude_rate=mfude, plu=plu, pcore=np.zeros((n, L)), peis=rng.uniform(-2.0, 12.0, n),
        rhoc_tend=rhoc, kcinv=rng.integers(L - 6, L + 1, n).astype(np.int32),
        tfac=np.clip((b["t"] - 238.15) / 35.0, 0.0, 1.0), qv=b["qv"], qc=b["qc"], qi=b["qi"],
        qs=b["qs"], qni=b["qni"],
        qc_sgs=rng.uniform(0, 1e-4, (n, L)), ttend_clcov=np.full((n, L), -7.0),
        cc_tot=np.full((n, L), -1.0), qv_tot=np.full((n, L), -2.0), qc_tot=np.full((n, L), -3.0),
        qi_tot=np.full((n, L), -4.0), qx_conv=np.full((n, L), -5.0),
        lstrato=np.zeros(n, np.int32))
    return a


def cosmo_arrays(seed=1):
    b = base_columns(seed)
    rng = b["rng"]
    n, L = NCOL, NLEV
    ldcum = (rng.random(n) < 0.6).astype(np.int32)
    kctop = rng.integers(2, L - 3, n).astype(np.int32)
    kcbot = np.minimum(kctop + rng.integers(1, 6, n), L).astype(np.int32)
    kctop[3] = -1                                     # kctop <= 0 with ldcum
    ldcum[3] = 1
    t_g = b["t"][:, -1] + rng.uniform(-4.0, 6.0, n)
    # columns 4-7: surface theta jump zdthdz_sfc = -off K, inside / at the edge of the
    # 0.1 K temperature band (approximate: numpy pow, not the oracle's)
    rdocp = RD_ICON / constants.c_pd
    for c, off in zip((4, 5, 6, 7), (0.02, 0.05, 0.08, 0.15)):
        t_g[c] = (b["t"][c, -1] / (1.0e-5 * b["p"][c, -1]) ** rdocp + off) * (1.0e-5 * b["ps"][c]) ** rdocp
    return dict(t=b["t"], ps=b["ps"], pp=b["p"], pgeo=b["pgeo"], qv=b["qv"], qc=b["qc"], qi=b["qi"],
                rcld=b["rcld"], t_g=t_g,
                llandmask=(rng.random(n) < 0.5).astype(np.int32), ldcum=ldcum, kcbot=kcbot,
                kctop=kctop, clc_sgs=np.full((n, L), -1.0), clc_con=np.full((n, L), -2.0),
                zwv=np.full((n, L), -3.0), zclc=np.full((n, L), -4.0), zclwc=np.full((n, L), -5.0),
                zciwc=np.full((n, L), -6.0))


# cldcov_koe variants: (name, config overrides, call options); one change each vs base
KOE_BASE_OPTS = dict(kidia=1, kfdia=NCOL, kstart=1, linit=0, reinit=0, dtime=60.0, itype_satpres=1)
KOE_VARIANTS = [
    ("koe_base", {}, {}),
    ("koe_linit", {}, dict(linit=1)),
    ("koe_no_sgs_cond", dict(lsgs_cond=False), {}),
    ("koe_no_addsnow", dict(l_addsnow=False), {}),
    ("koe_turb_clc2", dict(icpl_turb_clc=2), {}),
    ("koe_ice_diag2", dict(itype_icecloud_diag=2), {}),
    ("koe_outputs", dict(loutput_strato=True, loutput_qnx=True), {}),
    ("koe_strato", dict(tune_sc_eis=4.0, loutput_strato=True), {}),
    ("koe_shallow_cu", dict(tune_cu_alfa=0.5), {}),
    ("koe_sgsclifac", dict(tune_sgsclifac=1.0, tune_box_liq_sfc_fac=0.5), {}),
    ("koe_perturbed", dict(tune_box_liq=0.06, tune_thicklayfac=0.006, tune_box_liq_asy=3.5,
                           allow_overcast=0.8), {}),
    ("koe_reinit", {}, dict(reinit=1)),
    ("koe_tau", dict(tune_tau_shallow=1200.0, tune_tau_mid=1800.0, tune_tau_deep=2400.0), {}),
    ("koe_satpres_ifs", dict(itype_satpres=2), dict(itype_satpres=2)),
    ("koe_subdomain", {}, dict(kidia=3, kfdia=NCOL - 2, kstart=4)),
]
# re-init values (cldcov_koe_init first_init=.FALSE.; the wrapper also sets
# tune_sgsclifac = -1 in the re-init input, which must not be copied)
KOE_REINIT_VALUES = (0.055, 3.2, 0.0045)

COSMO_BASE_OPTS = dict(istartrad=1, iendparrad=NCOL, kstart=1, itype_satpres=1)
COSMO_VARIANTS = [
    ("cosmo_base", {}),
    ("cosmo_subdomain", dict(istartrad=4, iendparrad=NCOL - 3, kstart=3)),
    ("cosmo_satpres_ifs", dict(itype_satpres=2)),
]

SIMPLE_VARIANTS = [
    ("simple_off", dict(inwp_cldcover=0, kidia=1, kfdia=NCOL, kstart=1)),
    ("simple_gridscale", dict(inwp_cldcover=5, kidia=1, kfdia=NCOL, kstart=1)),
    ("simple_subdomain", dict(inwp_cldcover=5, kidia=2, kfdia=NCOL - 1, kstart=5)),
]
