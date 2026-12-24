"""Fixtures for the compiled ICON oracle of cloud_diag (mo_cloud_diag.f90) and
calculate_fsd_mod (mo_fsd.f90).  Design voted in RULES.md (A2-A16, B1-B4, C1-C2, D1-D8).

Arrays [ncol, nlev] with level 0 = model top (rcld [ncol, nlev + 1]; ps and the
stratocumulus flag [ncol]), Fortran order on the way into the oracle.  Deterministic
(numpy default_rng(seed)).  Nothing here is the oracle: the saturation curve below
only PLACES the humidity inputs, and the census only COUNTS on which side of each
MIN/MAX a cell lies (gfortran 10.2 -O0 compiles MIN/MAX without a branch, so gcov
cannot see their arms).
"""
import importlib.util
import json
from pathlib import Path

import numpy as np

from legoesm import constants

HERE = Path(__file__).resolve().parent
CLOUD_COVER = HERE.parent / "cloud_cover"
_spec = importlib.util.spec_from_file_location("icon_cloud_cover_fixtures", CLOUD_COVER / "fixtures.py")
_cc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cc)          # pressure / temperature columns reused (vote A13)

NCOL, NLEV = _cc.NCOL, _cc.NLEV        # 32 x 14

# ICON values (mo_granules_phys.f90:15-39), folded as gfortran folds the PARAMETERs
RD, RV, TMELT = constants.R_d_icon, constants.R_v, constants.T_freeze
RDV = RD / RV                          # rdv = rd / rv
O_M_RDV = 1.0 - RD / RV                # o_m_rdv = 1._wp - rd/rv (mo_physical_constants.f90:149)
ALVDCP = constants.L_v_icon / constants.c_pd
C1ES = 610.78                          # c1es, both coefficient sets
ZSIG_MAX = 1.0e-3                      # mo_cloud_diag.f90:130
ZCLDLIM = 1.0e-8                       # mo_atm_phy_nwp_config.f90:256 (PARAMETER)
CLC_DIAG, Q_CRIT = 0.5, 1.6            # mo_turbdiff_config.f90:244-245 defaults
SIG_TIE = 2.0 ** -10                   # rcld of the Gaussian tie cells: a power of two, so dq / sig is exact
SENTINEL = dict(clc=-1.0, clwc=-3.0, fsd=-9.0)   # pre-fill of the output buffers (vote A5)
TIE_COL = 0                            # cloud_diag column holding the exact-tie cells


def qs_at_tmelt(pres):
    """spec_humi(sat_pres_water(tmelt), pres) in the oracle's own IEEE operations.  At
    T = tmelt the EXP argument is exactly 0, so e_s = c1es * EXP(0) = c1es exactly and
    only one multiplication, one product-difference and one division remain
    (mo_thdyn_functions.f90:103, :138).  Used to place dq = qv - qs exactly (vote A6)."""
    return RDV * C1ES / (pres - O_M_RDV * C1ES)


_SATPRES = {1: (17.269, 35.86), 2: (17.502, 32.19)}    # c3les, c4les of init_satpres_coeffs(1 | 2)
PRECLIP_MARGIN = 1.0e-9                # census: "strictly outside [0, 1]" for the approximate cover argument


def _qs_ref(t, p, itype_satpres=1):
    """Approximate liquid saturation specific humidity (numpy exp, not the oracle's): ONLY
    to place qv around saturation and to count strict clipping in the census."""
    c3les, c4les = _SATPRES[itype_satpres]
    es = C1ES * np.exp(c3les * (t - TMELT) / (t - c4les))
    return RDV * es / (p - O_M_RDV * es)


def _exact_dq_cell(target, p_start):
    """First whole-pascal pressure >= p_start at which qv = qs + target is a double
    with qv - qs == target exactly; returns (p, qv)."""
    for j in range(4000):
        p = p_start + float(j)
        qs = qs_at_tmelt(p)
        qv = qs + target
        if qv - qs == target:
            return p, qv
    raise RuntimeError(f"no exact cell for dq = {target!r} from {p_start}")


# tie groups of TIE_COL: (name, first level, rcld, target dq); three cells each: qv one ulp
# below the tie, the tie, one ulp above.  Targets for the DEFAULT (clc_diag, q_crit).
ZQ_MAX = Q_CRIT * (1.0 / CLC_DIAG - 1.0)          # mo_cloud_diag.f90:161
TIE_GROUPS = [
    ("sig0_dq0", 0, 0.0, 0.0),                      # sig <= 0 branch, SIGN(1, dq) at dq = 0
    ("gauss_dq0", 3, SIG_TIE, 0.0),                 # Gaussian branch, q = 0
    ("gauss_q_lower", 6, SIG_TIE, -Q_CRIT * SIG_TIE),   # q = -q_crit  (IF q <= -q_crit)
    ("gauss_q_upper", 9, SIG_TIE, ZQ_MAX * SIG_TIE),    # q = zq_max   (ELSEIF q >= zq_max)
]


def cd_arrays(split=False, seed=11):
    """cloud_diag inputs.  split: non-zero base-state pressure p0 with pp = p - p0
    (vote A4); otherwise p0 = 0 and pp is the full pressure, as ICON calls it."""
    b = _cc.base_columns(seed)
    rng = np.random.default_rng(seed + 1000)
    n, L = NCOL, NLEV
    t, ps, p, qc = b["t"].copy(), b["ps"].copy(), b["p"].copy(), b["qc"].copy()

    # rcld (vote A7): exact 0, small negatives, below the cap, above the cap, exactly the cap
    u = rng.random((n, L + 1))
    rcld = 10.0 ** rng.uniform(-6.0, -3.0, (n, L + 1))
    rcld = np.where(u < 0.20, 0.0, rcld)
    rcld = np.where((u >= 0.20) & (u < 0.27), -(10.0 ** rng.uniform(-6.0, -4.0, (n, L + 1))), rcld)
    rcld = np.where((u >= 0.27) & (u < 0.42), rng.uniform(ZSIG_MAX, 5.0 * ZSIG_MAX, (n, L + 1)), rcld)
    rcld = np.where((u >= 0.42) & (u < 0.47), ZSIG_MAX, rcld)

    # humidity: 60 % of the cells within +-4 capped standard deviations of saturation
    # (all three liquid-water arms and both cover clips), the rest by relative humidity
    # 0.3 .. 1.4 (both clips of the RH branch)
    qs_ref = _qs_ref(t - ALVDCP * qc, p)
    sig = np.clip(rcld[:, :L], 1.0e-6, ZSIG_MAX)
    near = rng.random((n, L)) < 0.6
    qv = np.where(near, qs_ref + rng.uniform(-4.0, 4.0, (n, L)) * sig,
                  rng.uniform(0.3, 1.4, (n, L)) * qs_ref) - qc
    qv = np.maximum(qv, 1.0e-7)

    # exact-tie cells (votes A6, B2): T = tmelt, qc = 0, whole-pascal pressures
    c = TIE_COL
    ps[c] = 104000.0
    for _, k0, rc, target in TIE_GROUPS:
        p_tie, qv_tie = _exact_dq_cell(target, 99000.0 + 300.0 * k0)
        for k, q in zip(range(k0, k0 + 3), (np.nextafter(qv_tie, 0.0), qv_tie, np.nextafter(qv_tie, 1.0))):
            t[c, k], qc[c, k], p[c, k], rcld[c, k], qv[c, k] = TMELT, 0.0, p_tie, rc, q

    if split:
        p0 = np.floor(p / 1000.0) * 1000.0
        pp = p - p0
        assert np.array_equal((p0 + pp)[c, :12], p[c, :12])     # whole pascals: the tie cells survive
    else:
        p0, pp = np.zeros((n, L)), p
    return dict(t=t, qv=qv, qc=qc, pp=pp, p0=p0, rcld=rcld, ps=ps,
                clc=np.full((n, L), SENTINEL["clc"]), clwc=np.full((n, L), SENTINEL["clwc"]))


def cd_tie_inputs_ok(a):
    """numpy replica of dq on the tie cells: [(group, dq below, dq tie, dq above, target)]."""
    rows = []
    for name, k0, _, target in TIE_GROUPS:
        pres = (a["p0"] + a["pp"])[TIE_COL, k0:k0 + 3]
        dq = (a["qc"] + a["qv"])[TIE_COL, k0:k0 + 3] - qs_at_tmelt(pres)
        rows.append((name, float(dq[0]), float(dq[1]), float(dq[2]), target))
    return rows


def _seq_sum(qc, qi):
    """(s + qc) + qi level after level, as mo_fsd.f90:136 accumulates qsum_col."""
    s = 0.0
    for a, b in zip(qc, qi):
        s = s + a + b
    return s


def fsd_arrays(seed=21):
    """calculate_fsd_mod inputs with cells on both sides of every threshold and exact
    ties on the direct-input thresholds (vote A13)."""
    rng = np.random.default_rng(seed)
    n, L = NCOL, NLEV

    def pick(p_zero, lo, hi):          # exact zeros or log-uniform
        return np.where(rng.random((n, L)) < p_zero, 0.0, 10.0 ** rng.uniform(lo, hi, (n, L)))

    qc_tot = pick(0.35, -9.5, -2.5)
    qi_tot = pick(0.35, -9.5, -3.0)
    qv_tot = 10.0 ** rng.uniform(-6.0, -1.4, (n, L))            # up to 40 g/kg (cap 30 g/kg)
    qv = np.where(rng.random((n, L)) < 0.1, 0.0, qv_tot * rng.uniform(0.9, 1.1, (n, L)))
    qi = np.where(rng.random((n, L)) < 0.3, 0.0, qi_tot * rng.uniform(0.2, 1.0, (n, L)))
    u = rng.random((n, L))
    cc = rng.uniform(0.1, 0.95, (n, L))
    cc = np.where(u < 0.12, 0.0, cc)
    cc = np.where((u >= 0.12) & (u < 0.22), rng.uniform(0.0, 0.001, (n, L)), cc)
    cc = np.where((u >= 0.22) & (u < 0.37), rng.uniform(0.001, 0.1, (n, L)), cc)
    cc = np.where((u >= 0.67) & (u < 0.87), rng.uniform(0.95, 1.0, (n, L)), cc)
    cc = np.where(u >= 0.87, 1.0, cc)
    qx_conv = pick(0.5, -8.0, -2.5)
    deltaz = 10.0 ** rng.uniform(-0.5, 3.6, (n, L))             # 0.3 m .. 4 km (clips at 1 m and 500 m)
    strato = (rng.random(n) < 0.25).astype(np.int32)
    strato[1:4] = 0

    # column 1: cloud-cover ties, mixed phase so that both FSD branches are entered
    cc[1, 0:6] = (0.001, 0.1, 0.95, np.nextafter(0.001, 1.0), np.nextafter(0.1, 0.0), np.nextafter(0.95, 1.0))
    qc_tot[1, 0:6], qi_tot[1, 0:6] = 1.0e-4, 1.0e-5
    # column 2: condensate ties
    qc_tot[2, 0:5] = (ZCLDLIM, 0.0, 0.5 * ZCLDLIM, np.nextafter(ZCLDLIM, 1.0), 0.0)
    qi_tot[2, 0:5] = (0.0, ZCLDLIM, 0.5 * ZCLDLIM, 0.0, np.nextafter(ZCLDLIM, 1.0))
    assert qc_tot[2, 2] + qi_tot[2, 2] == ZCLDLIM
    cc[2, 0:5] = 0.5
    # column 3: almost clear column: convective condensate above the column sum (ratio > 1)
    qc_tot[3, :], qi_tot[3, :] = 0.0, 0.0
    qc_tot[3, 5], qi_tot[3, 9] = 2.0e-8, 3.0e-8
    qx_conv[3, :] = 1.0e-6
    cc[3, 5], cc[3, 9] = 0.4, 0.97
    # columns 5-7 (vote C1): every level ice-cloudy, condensate growing by 4.5 decades downward,
    # redrawn until the top-down column sum (mo_fsd.f90:136) and the bottom-up one differ by at
    # least 2 ulp; qx_conv is 5-90 % of the column sum, so the detrainment ratio is of order one
    # in every cell and the order of the sum can reach fsd
    for c in (5, 6, 7):
        for _ in range(200):
            qi_tot[c] = 10.0 ** np.linspace(-7.5, -3.0, L) * rng.uniform(0.5, 1.5, L)
            qc_tot[c] = qi_tot[c] * rng.uniform(0.2, 3.0, L)
            down = _seq_sum(qc_tot[c], qi_tot[c])
            if abs(down - _seq_sum(qc_tot[c, ::-1], qi_tot[c, ::-1])) >= 2.0 * np.spacing(down):
                break
        else:
            raise RuntimeError("no order-sensitive column found")
        qx_conv[c] = down * rng.uniform(0.05, 0.9, L)
        cc[c] = rng.uniform(0.01, 0.9, L)
        strato[c] = 0
    return dict(deltaz=deltaz, qv=qv, qi=qi, cc_tot=cc, qv_tot=qv_tot, qc_tot=qc_tot, qi_tot=qi_tot,
                qx_conv=qx_conv, stratocumulus=strato, fsd=np.full((n, L), SENTINEL["fsd"]))


def fsd_flipped_arrays():
    """fsd_base inputs with the level order reversed.  Every cell keeps its own inputs;
    only qsum_col is accumulated in the opposite order, so the cells whose fsd differs from
    fsd_base (levels reversed back) show the accumulation order reaching the output (C1)."""
    return {k: (v[:, ::-1].copy() if v.ndim == 2 else v) for k, v in fsd_arrays().items()}


def fsd_chain_arrays(koe_fixture):
    """calculate_fsd_mod inputs from a banked compiled cldcov_koe oracle call (vote A11).
    SYNTHETIC chain, not an ICON run: qv_tot is rebuilt as mo_nwp_cldcov_interface.f90:550
    and the sanity checks :553-566 that ICON applies before the FSD call are NOT applied."""
    z = np.load(CLOUD_COVER / "banked" / "fixtures" / f"{koe_fixture}.npz")
    cfg = json.loads((CLOUD_COVER / "banked" / "fixtures" / "meta.json").read_text())[koe_fixture]["config"]
    assert cfg["loutput_strato"]
    qv_tot = z["in_qv"] + z["in_qc"] + z["in_qi"] - z["out_qc_tot"] - z["out_qi_tot"]
    # without loutput_qnx cldcov_koe does not write qx_conv; ICON's interface zero-initialises it (:179)
    qx_conv = z["out_qx_conv"] if cfg.get("loutput_qnx") else np.zeros_like(z["in_qv"])
    return dict(deltaz=z["in_deltaz"], qv=z["in_qv"], qi=z["in_qi"], cc_tot=z["out_cc_tot"], qv_tot=qv_tot,
                qc_tot=z["out_qc_tot"], qi_tot=z["out_qi_tot"], qx_conv=qx_conv,
                stratocumulus=z["out_lstrato"].astype(np.int32),
                fsd=np.full(z["in_qv"].shape, SENTINEL["fsd"]))


# cloud_diag variants: one change each from the base (1-based inclusive Fortran indices)
CD_BASE = dict(itype_wcld=2, itype_satpres=1, clc_diag=CLC_DIAG, q_crit=Q_CRIT, iis=1, iie=NCOL, iks=1,
               ike=NLEV, split=False)
_SUB = dict(iis=3, iie=NCOL - 2, iks=4)
CD_VARIANTS = [
    ("cd_gauss_base", {}),
    ("cd_gauss_qcrit_low", dict(q_crit=0.6)),            # ends of the ensemble range q_crit +- 1
    ("cd_gauss_qcrit_high", dict(q_crit=2.6)),           #   (mo_ensemble_pert_nml.f90:371)
    ("cd_gauss_clc075", dict(clc_diag=0.75)),
    ("cd_gauss_satpres_ifs", dict(itype_satpres=2)),
    ("cd_gauss_subdomain", _SUB),
    ("cd_gauss_split_pressure", dict(split=True)),
    ("cd_rh_base", dict(itype_wcld=1)),
    ("cd_rh_clc075", dict(itype_wcld=1, clc_diag=0.75)),
    ("cd_rh_satpres_ifs", dict(itype_wcld=1, itype_satpres=2)),
    ("cd_rh_subdomain", dict(itype_wcld=1, **_SUB)),
    ("cd_rh_split_pressure", dict(itype_wcld=1, split=True)),
]

# calculate_fsd_mod variants; base = ICON defaults (mo_radiation_nml.f90:319-320)
FSD_BASE = dict(kidia=1, kfdia=NCOL, kstart=1, lcalculate_ice_fsd=1, fsd_background=1.0, fsd_gridlen=80.0,
                zcldlim=ZCLDLIM, source="synthetic", flip=False)
_FSUB = dict(kidia=3, kfdia=NCOL - 2, kstart=4)
FSD_VARIANTS = [
    ("fsd_base", {}),
    ("fsd_no_ice", dict(lcalculate_ice_fsd=0)),
    ("fsd_subdomain", _FSUB),
    ("fsd_subdomain_bg4", dict(fsd_background=4.0, **_FSUB)),   # unclipped background above kstart (B1)
    ("fsd_bg075", dict(fsd_background=0.75)),
    ("fsd_bg4", dict(fsd_background=4.0)),                      # reaches the upper clip 3.575
    ("fsd_gridlen13", dict(fsd_gridlen=13.0)),
    ("fsd_gridlen2", dict(fsd_gridlen=2.0)),
    ("fsd_flipped", dict(flip=True)),                           # fsd_base with the levels reversed (C1)
    ("fsd_chain_koe_outputs", dict(source="koe_outputs")),
    ("fsd_chain_koe_strato", dict(source="koe_strato")),
]


def _sides(x, thr):
    return dict(below=int((x < thr).sum()), tie=int((x == thr).sum()), above=int((x > thr).sum()))


def _strict_sides(x):
    """Cells whose APPROXIMATE cover argument lies outside [0, 1] by more than the margin:
    clipped for certain, not an exact tie at the bound."""
    return dict(below=int((x < -PRECLIP_MARGIN).sum()), above=int((x > 1.0 + PRECLIP_MARGIN).sum()))


def cd_census(a, out, o):
    """Cells on each side of every MIN/MAX of cloud_diag, inside the assigned region.  The
    'approximate argument' rows repeat the cover argument x of mo_cloud_diag.f90:188-189 /
    :216-217 with numpy's exp, only to tell a strict clip from a tie at the bound."""
    reg = (slice(o["iis"] - 1, o["iie"]), slice(o["iks"] - 1, o["ike"]))
    rcld, clc = a["rcld"][:, :NLEV][reg], out["clc"][reg]
    pres, qt = (a["p0"] + a["pp"])[reg], (a["qc"] + a["qv"])[reg]
    qs = _qs_ref(a["t"][reg] - ALVDCP * a["qc"][reg], pres, o["itype_satpres"])
    if o["itype_wcld"] == 1:
        zs = pres / a["ps"][reg[0], None]
        uc = 0.95 - 0.8 * zs * (1.0 - zs) * (1.0 + np.sqrt(3.0) * (zs - 0.5))
        return {"188 MAX(0,MIN(1,x))**2, from clc": _clip_sides(clc, 0.0, 1.0),
                "188 strict clip, approximate argument": _strict_sides(o["clc_diag"] * ((qt / qs - uc) / (1.0 - uc)))}
    pos = rcld > 0.0
    q = (qt - qs)[pos] / np.minimum(ZSIG_MAX, rcld[pos])
    return {"206 MIN(zsig_max,rcld)": _sides(rcld, ZSIG_MAX), "211 rcld vs 0": _sides(rcld, 0.0),
            "216 MIN(1,MAX(0,x)), from clc where rcld > 0": _clip_sides(clc[pos], 0.0, 1.0),
            "216 strict clip, approximate argument": _strict_sides(o["clc_diag"] * (1.0 + q / o["q_crit"]))}


def _clip_sides(x, lo, hi):
    """From a clipped OUTPUT: at_lo / at_hi cannot tell an exact tie from an overshoot."""
    return dict(at_lo=int((x == lo).sum()), inside=int(((x > lo) & (x < hi)).sum()), at_hi=int((x == hi).sum()))


def fsd_qsum_col(a, o):
    """qsum_col as mo_fsd.f90:133-139 accumulates it: top-down from kstart, (s + qc) + qi."""
    s = np.zeros(a["qc_tot"].shape[0])
    for k in range(o["kstart"] - 1, a["qc_tot"].shape[1]):
        s = s + a["qc_tot"][:, k] + a["qi_tot"][:, k]
    return s


def fsd_census(a, out, o):
    """Cells on each side of every MIN/MAX of calculate_fsd_mod, inside kidia:kfdia, kstart:klev.
    A MIN/MAX that reaches fsd only through the liquid (ice) branch is counted in its cells."""
    reg = (slice(o["kidia"] - 1, o["kfdia"]), slice(o["kstart"] - 1, None))
    g = {k: a[k][reg] for k in ("deltaz", "qv", "qi", "cc_tot", "qv_tot", "qc_tot", "qi_tot", "qx_conv")}
    cloudy = g["qc_tot"] + g["qi_tot"] > o["zcldlim"]
    liq = g["qc_tot"] > o["zcldlim"]
    ice = (g["qi_tot"] > o["zcldlim"]) & bool(o["lcalculate_ice_fsd"])
    qsum = fsd_qsum_col(a, o)
    # final clip, strict by construction: a cloudy cell entering neither branch gets
    # 0*bg + 0*bg = 0 < 0.1; a clear cell keeps the background, strict if it is above 3.575
    no_branch = cloudy & ~liq & ~ice
    cen = {"178 MIN(total water g/kg,30), liquid cells": _sides(
               ((g["qv_tot"] + g["qc_tot"] + g["qi_tot"]) * 1000.0)[liq], 30.0),
           "194 MAX(cc_tot,0.1), liquid cells": _sides(g["cc_tot"][liq], 0.1),
           "256 MIN(MAX(0.1,fsd),3.575), from fsd": _clip_sides(out["fsd"][reg], 0.1, 3.575),
           "256 strict clip, from inputs": dict(
               below=int(no_branch.sum()), above=int((~cloudy).sum()) if o["fsd_background"] > 3.575 else 0)}
    if o["lcalculate_ice_fsd"]:
        x = ((g["qv"] + g["qi"]) * 1000.0)[ice]
        z = (g["deltaz"] * 0.001)[ice]
        ratio_num = g["qx_conv"][cloudy]
        ratio_den = np.broadcast_to(qsum[reg[0], None], cloudy.shape)[cloudy]
        s_rev = np.zeros_like(qsum)
        for k in range(a["qc_tot"].shape[1] - 1, o["kstart"] - 2, -1):
            s_rev = s_rev + a["qc_tot"][:, k] + a["qi_tot"][:, k]
        s_np = (a["qc_tot"] + a["qi_tot"])[:, o["kstart"] - 1:].sum(axis=1)
        cen.update({
            "154 MIN(1,ratio), ratio = (qx_conv/qsum_col)**0.4, ice cells": _sides(
                ratio_num[ice[cloudy]], ratio_den[ice[cloudy]]),
            "152 sign of qx_conv/qsum_col (below: negative base of **0.4, NaN, excluded)": _sides(
                ratio_num / ratio_den, 0.0),
            "220 min((qv+qi) g/kg,30), ice cells": _sides(x, 30.0),
            "220 max(.,1e-5), ice cells": _sides(x, 0.00001),
            "222 min(dz km,0.5), ice cells": _sides(z, 0.5),
            "222 max(.,0.001), ice cells": _sides(z, 0.001),
            "136 qsum_col: columns where top-down differs from bottom-up": dict(
                cells=int((qsum != s_rev)[reg[0]].sum())),
            "136 qsum_col: columns where top-down differs from numpy sum": dict(
                cells=int((qsum != s_np)[reg[0]].sum())),
        })
    return cen
