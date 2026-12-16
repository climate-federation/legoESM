"""ICON COSMO turbulence (inwp_turb=icosmo; Raschendorfer): port of ICON
release-2026.10-public 7de853356c ``turb_utilities.f90`` under the ForTress strategy
(CLAUDE.md RULE 6).  Oracle: the compiled Fortran in
``.physics-validator/icon_oracle/turbdiff``; decisions (votes V1-V25) and translation
rules in its ``RULES.md``.  The callers are ``icon_turb_transfer`` (turbtran) and, later,
the turbdiff/vertdiff ports.

Hard form only so far (bitwise stage); RULE 5 smoothing of the traced-state switches
follows.  Only the branches taken by ICON's default ``turbdiff_config`` (the oracle's
configuration) are ported (vote V22): ``icldm_tran = itype_wcld = 2``,
``imode_stadlim = 2``, ``imode_stbcalc = 1``, ``imode_tran = 0``, ``lcpfluc = lexpcor =
ltmpcor = .FALSE.``, ``a_stab = 0``, ``lporous = .FALSE.`` (a PARAMETER in ICON).

Arrays are per level: every routine works elementwise on columns, ``(ncol,)`` (vote
V21); a level index is the caller's.  Expressions keep the Fortran operation order
(left-to-right, ``x**2`` as ``x*x``, ``MAX``/``MIN`` with gfortran's NaN rule,
``icon_switches.fmax``/``fmin``, vote V24).

Bitwise scope: identical bytes to the gfortran 10.2 -O0 -ffp-contract=off oracle with
glibc exp/log/pow and XLA capped at SSE4_2 with algsimp off; the default
jnp.exp/log/power path is not bitwise (observed once on Ginsburg, not a bound: zexner
1.1e-16, zpsat_w 9.1e-13 Pa on the banked helper inputs).  ``_exp``/``_log``/``_pow``
are module hooks so the bitwise test can swap in glibc's functions.
"""
from typing import NamedTuple

import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax, fmin

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON COSMO turbulence utilities (turb_utilities.f90): Exner function, saturation "
        "over water, turb_setup closure constants, init_basic_atmo_turb, "
        "adjust_satur_equil with the statistical cloud scheme turb_cloud, and "
        "solve_turb_budgets (prognostic TKE and stability functions), as called by "
        "turbtran.  Hard form; ICON default configuration branches."
    ),
    "inputs": {"t/tet": "K", "prs/ps": "Pa", "qv/qc/q_h2o/q_liq": "kg/kg (specific)",
               "tke": "m/s (ICON tvs = sqrt(2 TKE))", "tls": "m", "fm2/fh2": "1/s^2",
               "dt_tke": "s"},
    "outputs": {"tkvm/tkvh": "m^2/s (or m when divided by tke)", "tke": "m/s",
                "rcld": "1 (cloud cover, then saturation-deficit std dev [kg/kg])",
                "dens": "kg/m^3", "g_tet/g_h2o": "m/s^2 per K / per kg/kg"},
    "sign_convention": "Level arrays; no fluxes here (turbtran's fluxes are positive downward).",
    "conserves": ["none"],
    "differentiable": False,  # turb_cloud/solve_turb_budgets: NaN gradients until RULE 5 (F5)
    "reference": "ICON release-2026.10-public 7de853356c turb_utilities.f90",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_turb_utilities.py and "
        "test_icon_turb_transfer.py -- bitwise vs the compiled oracle (gfortran 10.2 -O0) "
        "on banked inputs, glibc exp/log/pow hooks, XLA ISA capped at SSE4_2, algsimp off."
    ),
}

__param_spec__ = {
    "IconTurbConfig": {
        "scheme_key": "atm.turb.IconTurbConfig",
        "excluded": {
            "akt": "ICON default; tiers/bounds voted at wiring (V26)",
            "a_heat": "ICON default; tiers/bounds voted at wiring (V26)",
            "a_mom": "ICON default; tiers/bounds voted at wiring (V26)",
            "d_heat": "ICON default; tiers/bounds voted at wiring (V26)",
            "d_mom": "ICON default; tiers/bounds voted at wiring (V26)",
            "epsi": "ICON default; tiers/bounds voted at wiring (V26)",
            "frcsecu": "ICON default; tiers/bounds voted at wiring (V26)",
            "tkesecu": "ICON default; tiers/bounds voted at wiring (V26)",
            "stbsecu": "ICON default; tiers/bounds voted at wiring (V26)",
            "prfsecu": "ICON default; tiers/bounds voted at wiring (V26)",
            "tkesmot": "ICON default; tiers/bounds voted at wiring (V26)",
            "vel_min": "ICON default; tiers/bounds voted at wiring (V26)",
            "len_min": "ICON default; tiers/bounds voted at wiring (V26)",
            "tur_len": "ICON default; tiers/bounds voted at wiring (V26)",
            "rlam_heat": "ICON default; tiers/bounds voted at wiring (V26)",
            "rat_lam": "ICON default; tiers/bounds voted at wiring (V26)",
            "rat_sea": "ICON default; tiers/bounds voted at wiring (V26)",
            "rat_glac": "ICON default; tiers/bounds voted at wiring (V26)",
            "alpha0": "ICON default; tiers/bounds voted at wiring (V26)",
            "alpha0_max": "ICON default; tiers/bounds voted at wiring (V26)",
            "alpha0_pert": "ICON default; tiers/bounds voted at wiring (V26)",
            "alpha1": "ICON default; tiers/bounds voted at wiring (V26)",
            "z0_ice": "ICON default; tiers/bounds voted at wiring (V26)",
            "z0m_dia": "ICON default; tiers/bounds voted at wiring (V26)",
            "clc_diag": "ICON default; tiers/bounds voted at wiring (V26)",
            "q_crit": "ICON default; tiers/bounds voted at wiring (V26)",
            "c_scld": "ICON default; tiers/bounds voted at wiring (V26)",
        },
        "params": {},
    },
}

# --- ICON physical constants (mo_granules_phys.f90, mo_physical_constants.f90) ---
_RD = constants.R_d_icon
_RV = constants.R_v
_CPD = constants.c_pd
_TMELT = constants.T_freeze
_P0REF = constants.p0ref_icon
_GRAV = constants.g_icon
_RDOCP = _RD / _CPD             # rd_o_cpd
_RDV = _RD / _RV                # rdv
_RVD_M_O = _RV / _RD - 1.0      # vtmpc1
_LHOCP = constants.L_v_icon / _CPD  # alvdcp
CON_M = constants.nu_air        # con_m [m^2/s]
CON_H = constants.kappa_h_icon  # con_h [m^2/s]

# --- saturation vapour pressure over water, itype_satpres_coeffs=1 (COSMO/DWD) ---
# --- init_satpres_coeffs, mo_granules_phys.f90:96-120 ---
_B1 = 610.78                    # c1es [Pa]
_B2W = 17.269                   # c3les
_B4W = 35.86                    # c4les [K]
_B234W = _B2W * (_TMELT - _B4W)  # c5les [K]

# --- turb_cloud PARAMETERs (turb_utilities.f90) ---
_RSIG_MAX = 0.05
# --- Mellor-Yamada closure coefficient (turb_setup: d_3 = 9 a_h) ---
_D3_FAC = 9.0
_Z1D3 = 1.0 / 3.0

_exp = jnp.exp
_log = jnp.log
_pow = jnp.power


class IconTurbConfig(NamedTuple):
    """The float fields of ICON's ``t_turbdiff_config`` read on the ported path, with
    ``load_turbdiff_config`` defaults (vote V16; checked against the oracle's dump)."""

    # --- closure (Mellor-Yamada level 2.5, mo_turbdiff_config.f90:222-230) ---
    akt: float = 0.4            # von Karman constant
    a_heat: float = 0.74
    a_mom: float = 0.92
    d_heat: float = 10.1
    d_mom: float = 16.6
    # --- security limits and smoothing ---
    epsi: float = 1.0e-6
    frcsecu: float = 1.0
    tkesecu: float = 1.0
    stbsecu: float = 0.01
    prfsecu: float = 0.5
    tkesmot: float = 0.15
    vel_min: float = 0.01       # [m/s]
    len_min: float = 1.0e-6     # [m]
    tur_len: float = 500.0      # [m]
    # --- surface layer and roughness ---
    rlam_heat: float = 10.0
    rat_lam: float = 1.0
    rat_sea: float = 0.8
    rat_glac: float = 3.0
    alpha0: float = 0.0123
    alpha0_max: float = 0.0335
    alpha0_pert: float = 0.0
    alpha1: float = 0.75
    z0_ice: float = 0.001       # [m]
    z0m_dia: float = 0.2        # [m]
    # --- subgrid cloud ---
    clc_diag: float = 0.5
    q_crit: float = 1.6
    c_scld: float = 1.0


class Closure(NamedTuple):
    """turb_setup's module-state closure constants (turb_utilities.f90 turb_setup)."""

    d_m: object
    d_h: object
    a_m: object
    a_h: object
    b_m: object
    b_h: object
    d_1: object
    d_2: object
    d_3: object
    d_4: object
    d_5: object
    d_6: object
    rim: object
    a_3: object
    a_5: object
    a_6: object
    sh_0: object
    sm_0: object
    tet_g: object


def zbnd_val(val1, val2, dep1, dep2):
    """turb_utilities.f90 zbnd_val: depth-weighted boundary value."""
    return (val1 * dep2 + val2 * dep1) / (dep1 + dep2)


def zexner(zpres):
    """turb_utilities.f90 zexner: EXP(rdocp*LOG(zpres/p0ref))."""
    return _exp(_RDOCP * _log(zpres / _P0REF))


def zpsat_w(ztemp):
    """turb_utilities.f90 zpsat_w: saturation vapour pressure over water [Pa]."""
    return _B1 * _exp(_B2W * (ztemp - _TMELT) / (ztemp - _B4W))


def zqvap(zpvap, zpdry):
    """turb_utilities.f90 zqvap: specific humidity from vapour and dry-air pressure."""
    q = _RDV * zpvap
    return q / (zpdry + q)


def zdqsdt(ztemp, zqsat):
    """turb_utilities.f90 zdqsdt: d(qsat)/dT; gfortran lowers x**2 to x*x."""
    d = ztemp - _B4W
    return _B234W * (1.0 - zqsat) * zqsat / (d * d)


def closure(cfg):
    """turb_setup: closure constants derived from a_heat, a_mom, d_heat, d_mom."""
    a_h, a_m, d_h, d_m = cfg.a_heat, cfg.a_mom, cfg.d_heat, cfg.d_mom
    c_tke = _pow(d_m, _Z1D3)
    c_m = 1.0 - 1.0 / (a_m * c_tke) - 6.0 * a_m / d_m
    c_h = 0.0
    b_m = 1.0 - c_m
    b_h = 1.0 - c_h
    d_1 = 1.0 / a_h
    d_2 = 1.0 / a_m
    d_3 = _D3_FAC * a_h
    d_4 = 6.0 * a_m
    d_5 = 3.0 * (d_h + d_4)
    d_6 = d_3 + 3.0 * d_4
    rim = 1.0 / (1.0 + (d_m - d_4) / d_5)
    return Closure(d_m=d_m, d_h=d_h, a_m=a_m, a_h=a_h, b_m=b_m, b_h=b_h, d_1=d_1, d_2=d_2,
                   d_3=d_3, d_4=d_4, d_5=d_5, d_6=d_6, rim=rim,
                   a_3=d_3 / (d_2 * d_m), a_5=d_5 / (d_1 * d_m), a_6=d_6 / (d_2 * d_m),
                   sh_0=(b_h - d_4 / d_m) / d_1, sm_0=(b_m - d_4 / d_m) / d_2,
                   tet_g=_GRAV / _CPD)


def init_basic_atmo_turb(cfg, cl, tur_len, frm, frh, *, lextinit, k_is_km):
    """init_basic_atmo_turb for one level k with km = MAX(k, khi) (ltkeinp = ltkeadapt = F,
    no tvt).

    Returns (tkvm, tkvh, tke_nvor) at level k.  ``k_is_km``: k == km (MAX with vel_min).
    """
    neutral = frh >= (1.0 - cl.rim) * frm
    fakt = jnp.where(neutral, 1.0 / cl.rim - 1.0, frh / (frm - frh))
    tkvm = tur_len * (cl.sm_0 - (cl.a_6 + cl.a_3) * fakt)
    tkvh = jnp.where(neutral, tkvm, tur_len * (cl.sh_0 - cl.a_5 * fakt))
    val1 = tkvm * frm
    val2 = tkvh * frh
    wert = fmax(val1 - val2, cl.rim * val1)
    tke = jnp.sqrt(cfg.d_mom * tur_len * wert)
    if k_is_km:
        tke = fmax(cfg.vel_min, tke)
    if lextinit:
        tkvm = tkvm * tke
        tkvh = tkvh * tke
        tkvm = fmax(CON_M, tkvm)
        tkvh = fmax(CON_H, tkvh)
    return tkvm, tkvh, tke


def turb_cloud(cfg, prs, t, qv, rcld):
    """turb_cloud, icldtyp = itype_wcld = 2, imode_stadlim = 2, qc absent (qt=qv, tl=t).

    Returns (rcld, clwc): cloud cover and liquid water [kg/kg].
    """
    zclc0 = fmin(cfg.clc_diag, 1.0 - cfg.epsi)
    zq_max = cfg.q_crit * (1.0 / zclc0 - 1.0)
    zq_inv = 1.0 / (zq_max + cfg.q_crit)
    pdry = (1.0 - qv) / (1.0 + _RVD_M_O * qv) * prs
    qs = zqvap(zpsat_w(t), pdry)
    gam = 1.0 / (1.0 + _LHOCP * zdqsdt(t, qs))
    dq = qv - qs
    sig = fmin(_RSIG_MAX * qs, rcld)
    qs = fmin(qv, sig * zq_max)
    q = jnp.where(sig <= 0.0, jnp.where(dq <= 0.0, -cfg.q_crit, zq_max), dq / sig)
    sig = fmin(1.0, fmax(0.0, (q + cfg.q_crit) * zq_inv))
    clwc = gam * jnp.where(q >= zq_max, dq, qs) * (sig * sig)
    return sig, clwc


def adjust_satur_equil_tran(cfg, *, prs, psf, t, qv, qc, t_up, qv_up, exner, fip, rcld):
    """adjust_satur_equil as turbtran's first call: one level k_st = k_en = ke1,
    lcalrho=T, lcalepr=F, lcaltdv=T, lpotinp=F, ladjout=F, icldmod=2, fip present,
    r_cpd present (lcpfluc=F).  ``t_up``/``qv_up``: tet_liq/q_h2o at k-1 (they are
    already liquid-water conserved there; ICON aliases t with tet_liq and qv with q_h2o).

    Returns tet_liq, q_h2o, q_liq, rcld, dens, qst_t, g_tet, g_h2o at the level.
    """
    q_h2o = qv + qc
    tet_liq = t - _LHOCP * qc
    q_h2o = qv_up * (1.0 - fip) + q_h2o * fip
    tet_liq = exner * t_up * (1.0 - fip) + tet_liq * fip
    rcld, q_liq = turb_cloud(cfg, prs, tet_liq, q_h2o, rcld)
    temp = tet_liq + _LHOCP * q_liq
    qvap = q_h2o - q_liq
    virt = 1.0 / (1.0 + _RVD_M_O * qvap - q_liq)
    rprs = virt * prs
    dens = rprs / (_RD * temp)
    tet_liq = tet_liq / exner
    pdry = (1.0 - qvap) * rprs
    qst_t = zdqsdt(temp, zqvap(zpsat_w(temp), pdry))
    rcld = cfg.c_scld * rcld / (1.0 + rcld * (cfg.c_scld - 1.0))
    mcor = rcld * (_LHOCP / temp - (1.0 + _RVD_M_O) * virt) / (1.0 + qst_t * _LHOCP)
    g_h2o = _GRAV * (_RVD_M_O * virt + mcor)
    g_tet = _GRAV * (exner / temp - mcor * exner * qst_t)
    return tet_liq, q_h2o, q_liq, rcld, dens, qst_t, g_tet, g_h2o


def adjust_satur_equil_2m(cfg, *, prs, t, qv, rcld):
    """adjust_satur_equil as turbtran's 2 m call: one level, lcalrho=F, lcalepr=T,
    lcaltdv=F, lpotinp=T, ladjout=T, icldmod=2, qc/fip/r_cpd/dens absent; t, qv alias
    tet_liq, q_h2o.  Returns (temp, qvap) = (t_2m, qv_2m) and the updated exner."""
    exner = zexner(prs)
    tet_liq = exner * t
    rcld, q_liq = turb_cloud(cfg, prs, tet_liq, qv, rcld)
    return tet_liq + _LHOCP * q_liq, qv - q_liq, exner


def solve_turb_budgets_sfc(cfg, cl, *, last_iter, fm2, fh2, lsm, lsh, tls,
                           velmin, tke_nvor, exner, qst_t, grd_tet_l, grd_h2o_g, grd_liq):
    """solve_turb_budgets for one level (k_st = k_en = k_sf) as turbtran calls it:
    ltkeinp = F, imode_stke = imode_tran = 0, imode_vel_min = 2 with velmin, lssintact = lupfrclim =
    lpres_edr = lcircterm = F, lactcnv = laddcnv = T, ft2 = fm2, no avt/fcd (tvs_0 =
    tke(:,:,nvor)), CPU (lzacc = F).  ``last_iter``: it_s == it_end.

    Returns tke(ntur), lsm, lsh, and, on the last iteration, rcld and the grd vap/tet
    components (vap == h2o_g and tet == tet_l in ICON, so they replace those two).
    """
    r_b_m = 1.0 / cl.b_m
    a_1, a_2 = cl.a_h, cl.a_m
    gam0 = cfg.stbsecu / cl.d_m + (1.0 - cfg.stbsecu) * cl.b_m / cl.d_4
    wert = cl.d_4 * gam0
    bb1 = (cl.b_h - wert) * a_1
    bb2 = (cl.b_m - wert) * a_2
    a3 = cl.d_3 * gam0 * a_2
    a5 = cl.d_5 * gam0 * a_1
    a6 = cl.d_6 * gam0 * a_2
    tvs_m = cfg.tkesecu * velmin

    l_dis = tls * cl.d_m
    l_frc = tls * cl.d_4 * r_b_m
    val1 = lsm * fm2
    val2 = lsh * fh2
    frc = fmax(val1 - val2, cfg.frcsecu * cl.rim * val1)
    tvs_u = jnp.sqrt(l_dis * fmax(frc, 0.0))
    w1 = cfg.tkesmot
    w2 = 1.0 - cfg.tkesmot
    q2 = jnp.sqrt(l_frc * fmax(frc, 0.0))
    tke = fmax(tvs_m, cfg.tkesecu * q2, w1 * tke_nvor + w2 * tvs_u)

    q = tls / tke
    tim2 = q * q
    stable_branch = fh2 >= 0.0            # imode_stbcorr = 1
    gh = fh2 * tim2
    gm = fm2 * tim2
    a11 = cl.d_1 + (cl.d_5 - cl.d_4) * gh
    a12 = cl.d_4 * gm
    a21 = (cl.d_6 - cl.d_4) * gh
    a22 = cl.d_2 + cl.d_3 * gh + cl.d_4 * gm
    det = a11 * a22 - a12 * a21
    sh_s = cl.b_h * a22 - cl.b_m * a12
    sm_s = cl.b_m * a11 - cl.b_h * a21
    solved = stable_branch & (det > 0.0) & (sh_s > 0.0) & (sm_s > 0.0)
    rdet = 1.0 / det
    # lcorr = .TRUE. unless the matrix branch solved (MERGE(..., .FALSE., imode_stbcorr==2));
    # alt_gama = (imode_stbcorr == 1 .AND. .NOT.ltkeinp) = .TRUE.
    gama = fmin(gam0, frc * tim2 / tls)
    wert = cl.d_4 * gama
    bb1 = (cl.b_h - wert) * a_1
    bb2 = (cl.b_m - wert) * a_2
    a3 = cl.d_3 * gama * a_2
    a5 = cl.d_5 * gama * a_1
    a6 = cl.d_6 * gama * a_2
    v1 = (fm2 * bb2 + (a5 - a3 + bb1) * fh2) / (2.0 * bb1)
    v2 = v1 + jnp.sqrt(v1 * v1 - (a6 + bb2) * fh2 * fm2 / bb1)
    fakt = fh2 / (v2 - fh2)
    sh_c = bb1 - a5 * fakt
    sm_c = sh_c * (bb2 - a6 * fakt) / (bb1 - (a5 - a3) * fakt)
    sh = jnp.where(solved, sh_s * rdet, sh_c)
    sm = jnp.where(solved, sm_s * rdet, sm_c)
    lsh = tls * sh
    lsm = tls * sm

    if not last_iter:
        return tke, lsm, lsh, None, None, None
    rcld = jnp.sqrt(tls * lsh * cl.d_h) * jnp.abs(exner * qst_t * grd_tet_l - grd_h2o_g)
    grd_vap = grd_h2o_g - grd_liq
    grd_tet = grd_tet_l + grd_liq * _LHOCP / exner
    return tke, lsm, lsh, rcld, grd_vap, grd_tet
