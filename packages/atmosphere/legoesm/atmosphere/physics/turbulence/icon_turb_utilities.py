"""ICON COSMO turbulence (inwp_turb=icosmo; Raschendorfer): port of ICON
release-2026.10-public 7de853356c ``turb_utilities.f90`` under the ForTress strategy
(CLAUDE.md RULE 6).  Oracle: the compiled Fortran in
``.physics-validator/icon_oracle/turbdiff``; decisions (votes V1-V25) and translation
rules in its ``RULES.md``.  The callers are ``icon_turb_transfer`` (turbtran) and, later,
the turbdiff/vertdiff ports.

RULE 5 (votes S1-S8): every MIN/MAX/IF on traced state here goes through
``icon_switches.Switches`` built from three width fields of :class:`IconTurbConfig`
(``limiter_rel_width``, ``positive_part_rel_width``, ``comparison_rel_width``, default
0.01); all three at 0 (:data:`ICON_TURB_HARD_LIMIT`) is the literal hard form, bitwise with
the oracle (on the six banked calls x 10 columns, glibc exp/log/pow hooks, XLA SSE4_2
without algsimp, gfortran 10.2 -O0 -ffp-contract=off; vote R16).
The one hard traced IF kept is in ``icon_turb_transfer`` (dew point, vote R13).
Selections on configuration or geometry alone stay exact (S2), as does
the Lipschitz ``ABS`` in the surface rcld (S6).  Two-formula selections are blended and
their singular unselected branch is evaluated through ``Switches.safe`` (S4), so the
smooth default has finite gradients.

Only the branches taken by ICON's default ``turbdiff_config`` (the oracle's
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

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    and_,
    fmax,
    fmin,
    if_,
    not_,
)
from legoesm.core.smooth import validate_smoothing_width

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
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c turb_utilities.f90",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_turb_utilities.py and "
        "test_icon_turb_transfer.py -- bitwise vs the compiled oracle "
        "(gfortran 10.2 -O0 -ffp-contract=off) "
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
            "pat_len": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "a_hshr": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "c_diff": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "tkhmin": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "tkmmin": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "tkhmin_strat": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "tkmmin_strat": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "impl_s": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "impl_t": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "vel_max": "ICON default; tiers/bounds voted at wiring (V26, T4)",
            "frcsmot": "static ICON forcing-smoothing configuration",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (S1)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (S1)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (S1)",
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
_B1 = 610.78                    # c1es [Pa]; satcurve-ok: ICON-bitwise oracle fidelity (turbdiff RULES.md)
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
    # --- turbdiff (mo_turbdiff_config.f90; vote T4) ---
    pat_len: float = 100.0      # [m] subscale surface-pattern length (circulation term)
    a_hshr: float = 1.0         # separated horizontal shear production
    c_diff: float = 0.2         # TKE diffusion (incl. turbulent pressure transport)
    tkhmin: float = 0.75        # [m^2/s] minimal diffusion coefficient, scalars
    tkmmin: float = 0.75        # [m^2/s] minimal diffusion coefficient, momentum
    tkhmin_strat: float = 0.75  # [m^2/s] stratospheric minimum, scalars
    tkmmin_strat: float = 4.0   # [m^2/s] stratospheric minimum, momentum
    impl_s: float = 1.2         # implicit weight near the surface
    impl_t: float = 0.75        # implicit weight near the model top
    vel_max: float = 30.0       # [m/s] maximal velocity scale (dissipation)
    frcsmot: float = 0.0        # vertical smoothing of TKE forcing, active when positive
    # --- turbdiff selectors and switches: only these values are ported (vote T1) ---
    imode_tkesso: int = 1
    imode_shshear: int = 2
    imode_tkediff: int = 2
    imode_tkvmini: int = 2
    imode_adshear: int = 2
    imode_turb: int = 1
    icldm_turb: int = 2
    ltkesso: bool = True
    ltkecon: bool = False
    ltkeshs: bool = True
    ltkenst: bool = True
    loutshs: bool = True
    lcirflx: bool = False
    # --- RULE 5 smoothing widths (votes S1, S3, S7); 0 = ICON's hard switch ---
    limiter_rel_width: float = 0.01        # MIN/MAX of traced operands: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(0, x): C1 band width*(sum |terms| of x)
    comparison_rel_width: float = 0.01     # a > b / sign tests: C1 step over width*(|a|+|b|)
    imode_frcsmot: int = 2      # 1: global; 2: tropical mask after initialisation


WIDTH_FIELDS = ("limiter_rel_width", "positive_part_rel_width", "comparison_rel_width")
ICON_TURB_HARD_LIMIT = {k: 0.0 for k in WIDTH_FIELDS}


def switches(cfg):
    """The RULE 5 switches of ``cfg`` (static), widths validated."""
    w = {k: getattr(cfg, k) for k in WIDTH_FIELDS}
    for k, v in w.items():
        validate_smoothing_width(f"IconTurbConfig.{k}", v)
    return Switches(w)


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
    sw = switches(cfg)
    frm_n = (1.0 - cl.rim) * frm
    # a >= b as 1 - step(b - a): exactly 1 on the tie, the hard side (step_rel convention)
    neutral = sw.le("comparison_rel_width", frh >= frm_n, frm_n - frh,
                    jnp.abs(frh) + jnp.abs(frm_n))
    fakt = if_(neutral, 1.0 / cl.rim - 1.0, frh / sw.safe(frm - frh, not_(neutral)))
    tkvm = tur_len * (cl.sm_0 - (cl.a_6 + cl.a_3) * fakt)
    tkvh = if_(neutral, tkvm, tur_len * (cl.sh_0 - cl.a_5 * fakt))
    val1 = tkvm * frm
    val2 = tkvh * frh
    wert = sw.max(val1 - val2, cl.rim * val1)
    tke = jnp.sqrt(cfg.d_mom * tur_len * wert)
    if k_is_km:
        tke = sw.max(cfg.vel_min, tke)
    if lextinit:
        tkvm = tkvm * tke
        tkvh = tkvh * tke
        tkvm = sw.max(CON_M, tkvm)
        tkvh = sw.max(CON_H, tkvh)
    return tkvm, tkvh, tke


def turb_cloud(cfg, prs, t, qv, rcld):
    """turb_cloud, icldtyp = itype_wcld = 2, imode_stadlim = 2, qc absent (qt=qv, tl=t).

    Returns (rcld, clwc): cloud cover and liquid water [kg/kg].
    """
    sw = switches(cfg)
    zclc0 = fmin(cfg.clc_diag, 1.0 - cfg.epsi)            # configuration only (S2)
    zq_max = cfg.q_crit * (1.0 / zclc0 - 1.0)
    zq_inv = 1.0 / (zq_max + cfg.q_crit)
    pdry = (1.0 - qv) / (1.0 + _RVD_M_O * qv) * prs
    qs = zqvap(zpsat_w(t), pdry)
    gam = 1.0 / (1.0 + _LHOCP * zdqsdt(t, qs))
    dq = qv - qs
    sig_s = jnp.abs(_RSIG_MAX * qs)     # scale of sig <= 0: sig's own cap (vote R1, not S3's sum)
    dq_s = jnp.abs(qv) + jnp.abs(qs)    # sign-test scale (S3)
    sig = sw.min(_RSIG_MAX * qs, rcld)
    qs = sw.min(qv, sig * zq_max)
    no_sig = sw.le("comparison_rel_width", sig <= 0.0, sig, sig_s)
    dry = sw.le("comparison_rel_width", dq <= 0.0, dq, dq_s)
    q = if_(no_sig, if_(dry, -cfg.q_crit, zq_max), dq / sw.safe(sig, not_(no_sig)))
    x = (q + cfg.q_crit) * zq_inv
    sig = sw.min(1.0, sw.pos(fmax(0.0, x), x, (jnp.abs(q) + cfg.q_crit) * zq_inv))
    big_q = sw.le("comparison_rel_width", q >= zq_max, zq_max - q, jnp.abs(q) + jnp.abs(zq_max))
    clwc = gam * if_(big_q, dq, qs) * (sig * sig)
    return sig, clwc


def adjust_satur_equil(cfg, *, prs, t, qv, qc, exner, rcld, up=None):
    """adjust_satur_equil with lcaltdv=T, lpotinp=F, ladjout=F, icldmod=2, qc and r_cpd
    present (lcpfluc=F, so r_cpd = 1): turbtran's surface-level call and turbdiff's two
    calls (vote T3).  ``exner`` is given (lcalepr=F) or the caller's zexner(prs)
    (lcalepr=T); dens is returned whatever lcalrho (callers with lcalrho=F drop it).
    ``up``: None, or (t_up, qv_up, fip) for the fip blend at k_en, where t_up/qv_up are
    tet_liq/q_h2o at k_en - 1 (already liquid-water conserved there; ICON aliases t with
    tet_liq and qv with q_h2o).

    Returns tet_liq, q_h2o, q_liq, rcld, dens, qst_t, g_tet, g_h2o.
    """
    q_h2o = qv + qc
    tet_liq = t - _LHOCP * qc
    if up is not None:
        t_up, qv_up, fip = up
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


def solve_turb_budgets(cfg, cl, *, last_iter, fm2, fh2, fh2_scale, lsm, lsh, tls,
                       velmin, tke_nvor, exner, qst_t, grd_tet_l, grd_h2o_g, grd_liq,
                       stke=None, laddcnv=True):
    """solve_turb_budgets over levels k_st..k_en (elementwise, any array shape) with
    ltkeinp = F, lssintact = lupfrclim = F, lactcnv = T, ft2 = fm2, no avt and no
    roughness layer (lporous = F), CPU (lzacc = F).  ``last_iter``: it_s == it_end.
    ``velmin``: imode_vel_min = 2 per column, or cfg.vel_min (imode_vel_min = 1).
    ``stke``: None for imode_stke = 0 (turbtran, imode_tran = 0), or (dt_tke, fr_tke,
    tvt) for imode_stke = 1 (turbdiff, imode_turb = 1).  ``laddcnv``: turbtran T,
    turbdiff F (ltmpcor = lcpfluc = F).  The circulation term and the dissipation of the
    same routine are :func:`circulation_term` and :func:`dissipation` (levels k_st..k_sf).

    ``fh2_scale``: sum of |terms| fh2 is built from (the scale of its sign test, S3).

    Returns tke(ntur), lsm, lsh, and, on the last iteration, rcld and the grd vap/tet
    components (vap == h2o_g and tet == tet_l in ICON, so they replace those two).
    """
    sw = switches(cfg)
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
    frc = sw.max(val1 - val2, cfg.frcsecu * cl.rim * val1)
    frc_p = sw.pos(fmax(frc, 0.0), frc, jnp.abs(val1) + jnp.abs(val2))
    if stke is None:
        tvs_u = jnp.sqrt(l_dis * frc_p)
    else:
        dt_tke, fr_tke, tvt = stke
        q1 = l_dis * fr_tke
        x = tke_nvor + tvt * dt_tke
        q2 = sw.pos(fmax(0.0, x), x, jnp.abs(tke_nvor) + jnp.abs(tvt * dt_tke)) + frc * dt_tke
        tvs_u = q1 * (jnp.sqrt(1.0 + 4.0 * q2 / q1) - 1.0) * 0.5
    w1 = cfg.tkesmot
    w2 = 1.0 - cfg.tkesmot
    q2 = jnp.sqrt(l_frc * frc_p)
    tke = sw.max(sw.max(tvs_m, cfg.tkesecu * q2), w1 * tke_nvor + w2 * tvs_u)

    q = tls / tke
    tim2 = q * q
    gh = fh2 * tim2
    gm = fm2 * tim2
    a11 = cl.d_1 + (cl.d_5 - cl.d_4) * gh
    a12 = cl.d_4 * gm
    a21 = (cl.d_6 - cl.d_4) * gh
    a22 = cl.d_2 + cl.d_3 * gh + cl.d_4 * gm
    det = a11 * a22 - a12 * a21
    sh_s = cl.b_h * a22 - cl.b_m * a12
    sm_s = cl.b_m * a11 - cl.b_h * a21
    cmp = "comparison_rel_width"
    solved = and_(sw.le(cmp, fh2 >= 0.0, -fh2, fh2_scale),             # imode_stbcorr = 1
                  sw.gt(cmp, det > 0.0, det, jnp.abs(a11 * a22) + jnp.abs(a12 * a21)),
                  sw.gt(cmp, sh_s > 0.0, sh_s, jnp.abs(cl.b_h * a22) + jnp.abs(cl.b_m * a12)),
                  sw.gt(cmp, sm_s > 0.0, sm_s, jnp.abs(cl.b_m * a11) + jnp.abs(cl.b_h * a21)))
    corr = not_(solved)
    rdet = 1.0 / sw.safe(det, solved)
    # lcorr = .TRUE. unless the matrix branch solved (MERGE(..., .FALSE., imode_stbcorr==2));
    # alt_gama = (imode_stbcorr == 1 .AND. .NOT.ltkeinp) = .TRUE.
    gama = sw.min(gam0, frc * tim2 / tls)
    wert = cl.d_4 * gama
    bb1 = (cl.b_h - wert) * a_1
    bb2 = (cl.b_m - wert) * a_2
    a3 = cl.d_3 * gama * a_2
    a5 = cl.d_5 * gama * a_1
    a6 = cl.d_6 * gama * a_2
    v1 = (fm2 * bb2 + (a5 - a3 + bb1) * fh2) / (2.0 * bb1)
    v2 = v1 + jnp.sqrt(sw.safe(v1 * v1 - (a6 + bb2) * fh2 * fm2 / bb1, corr))
    fakt = fh2 / sw.safe(v2 - fh2, corr)
    sh_c = bb1 - a5 * fakt
    sm_c = sh_c * (bb2 - a6 * fakt) / sw.safe(bb1 - (a5 - a3) * fakt, corr)
    sh = if_(solved, sh_s * rdet, sh_c)
    sm = if_(solved, sm_s * rdet, sm_c)
    lsh = tls * sh
    lsm = tls * sm

    if not last_iter:
        return tke, lsm, lsh, None, None, None
    # ABS kept exact (S6: Lipschitz kink, no relative smoothing exists)
    rcld = jnp.sqrt(tls * lsh * cl.d_h) * jnp.abs(exner * qst_t * grd_tet_l - grd_h2o_g)
    if not laddcnv:
        return tke, lsm, lsh, rcld, None, None
    grd_vap = grd_h2o_g - grd_liq
    grd_tet = grd_tet_l + grd_liq * _LHOCP / exner
    return tke, lsm, lsh, rcld, grd_vap, grd_tet


def circulation_term(cfg, rcld, tls, l_pat, l_hori, fh2, grd0, dens):
    """solve_turb_budgets' lcircterm block (levels k_st..k_sf, last iteration): the raw
    circulation term l_coh fh2 that replaces grd(:,:,0) (turbdiff's half-level pressure).
    ``rcld``: cloud cover before the budget update.  RULE 5: SQRT with a zero
    subgradient at fakt = 0 (rcld 0 or 1, vote U1), MAX under the limiter (S7),
    SIGN(1,f)*MIN(|f|,1) as copysign(1,f) times a limiter MIN (vote U3), ABS exact (S6)."""
    sw = switches(cfg)
    fakt = 1.0 - 2.0 * jnp.abs(rcld - 0.5)
    l_coh = sw.max(l_pat, sw.sqrt(fakt * tls * l_hori))
    fakt = fh2 * grd0 / (dens * (_GRAV * _GRAV))
    l_coh = l_coh * jnp.copysign(1.0, fakt) * sw.min(jnp.abs(fakt), 1.0)
    return l_coh * fh2


def dissipation(cfg, cl, tke, tls):
    """solve_turb_budgets' ediss (lpres_edr, no roughness layer), levels k_st..k_sf, as
    MIN(tke, vel_max)**3/(d_m tls): on the ported layout tke(nvor) and tke(ntur) are one
    array, so ICON's MIN(tke(nvor), tke(ntur), vel_max) is this exactly (vote U2)."""
    m = switches(cfg).min(tke, cfg.vel_max)
    return m * m * m / (cl.d_m * tls)


def vert_smooth(cur_tend, disc_mom, vertsmot, *, k_tp, k_sf, smotfac=None,
                luse_mask=None, magnitude=False):
    """ICON's mass-weighted forcing smoother (turb_utilities.f90:3091).

    Operates on the supplied columns, with ICON's level bounds k_tp and k_sf.
    Each neighbour is read from the original profile, as in ICON's saved levels.
    For the S3 sign-test scale, pass the original term magnitudes and use the
    absolute multiplier of each term (the physical mask and factor are nonnegative).
    """
    factor = vertsmot
    if smotfac is not None and luse_mask is not False:
        factor = vertsmot * smotfac[:, None]
    edge = 1.0 - factor
    interior = 1.0 - 2.0 * factor
    if magnitude:
        edge, interior = jnp.abs(edge), jnp.abs(interior)

    first, last = k_tp, k_sf - 2
    top = slice(first, first + 1)
    below_top = slice(first + 1, first + 2)
    bottom = slice(last, last + 1)
    above_bottom = slice(last - 1, last)
    mid = slice(first + 1, last)
    prev = slice(first, last - 1)
    nxt = slice(first + 2, last + 1)
    upper = edge * cur_tend[:, top] + (
        factor * cur_tend[:, below_top] * disc_mom[:, below_top] / disc_mom[:, top])
    if first == last:
        # ICON executes both endpoint assignments and reuses the saved top tendency.
        lower = edge * upper + (
            factor * cur_tend[:, top] * disc_mom[:, above_bottom] / disc_mom[:, top])
        return cur_tend.at[:, top].set(lower)
    middle = interior * cur_tend[:, mid] + factor * (
        cur_tend[:, prev] * disc_mom[:, prev] + cur_tend[:, nxt] * disc_mom[:, nxt]
    ) / disc_mom[:, mid]
    lower = edge * cur_tend[:, bottom] + (
        factor * cur_tend[:, above_bottom] * disc_mom[:, above_bottom] / disc_mom[:, bottom])
    return cur_tend.at[:, first:last + 1].set(jnp.concatenate((upper, middle, lower), axis=1))


def bound_level_interp(ml, dep):
    """bound_level_interp with depth and auxil present, k_st = 2, k_en = ke: half-level
    values at Fortran k = 2..ke (``ml``/``dep``: (ncol, ke) full levels; returns (ncol,
    ke - 1)).  The descending loop reads ml(k-1) before it is overwritten, so in-place
    calls (ml aliasing bl) are this same expression."""
    aux = dep[:, :-1] / (dep[:, :-1] + dep[:, 1:])
    return ml[:, 1:] * aux + ml[:, :-1] * (1.0 - aux)


def implicit_weights(cfg, ke, k1500m):
    """tdc%impl_weight (mo_nwp_phy_init.f90:1537-1554), Fortran k = 1..ke1."""
    if not isinstance(k1500m, int):
        levels = jnp.arange(1, ke + 2)
        dtype = jnp.result_type(cfg.impl_t, cfg.impl_s)
        offset = jnp.maximum(levels - k1500m, 0).astype(dtype)
        extent = jnp.maximum(ke - k1500m, 1).astype(dtype)
        weights = cfg.impl_t + (cfg.impl_s - cfg.impl_t) * offset / extent
        return jnp.where(levels <= ke, weights, cfg.impl_s)
    w = [cfg.impl_t] * k1500m
    w += [cfg.impl_t + (cfg.impl_s - cfg.impl_t) * (jk - k1500m) / float(ke - k1500m)
          for jk in range(k1500m + 1, ke + 1)]
    return jnp.asarray(w + [cfg.impl_s])


def _scan_levels(f, init, xs, reverse=False):
    """lax.scan over the level axis (axis 1) of each array in ``xs``."""
    _, ys = jax.lax.scan(f, init, tuple(jnp.moveaxis(x, 1, 0) for x in xs), reverse=reverse)
    return jax.tree.map(lambda y: jnp.moveaxis(y, 0, 1), ys)


def prep_impl_vert_diff(disc, expl, impl_weight, k_tp=1, lsflucond=False):
    """prep_impl_vert_diff with k_sf = ke1, ldynimpwt = lprecondi = F; ``k_tp`` (Fortran)
    and ``lsflucond`` static.  Arrays (ncol, ke1) indexed p = k - 1, so t = k_tp is the
    p of the top level k_tp + 1; m = 2 for a surface-flux condition, else 1.  disc is read
    at p = t..ke-1; expl is weighted into impl at p = t+1..ke+1-m and reduced by it at
    p = t+1..ke-1 (expl at p = ke, the whole surface momentum, is returned unreduced for
    the solve).  Returns (expl, impl, invs_mom,
    invs_fac): expl reduced at p = t+1..ke-1, impl at p = t+1..ke+1-m, invs_mom at
    p = t..ke-1, invs_fac at p = t+1..ke-1 (other slots zero).  A flux condition needs two
    levels below the top (ICON reads an unset inverse otherwise)."""
    ke = disc.shape[1] - 1
    t = k_tp
    m = 2 if lsflucond else 1
    if lsflucond and t > ke - 2:
        raise ValueError(f"prep_impl_vert_diff with lsflucond needs k_tp <= ke - 2; got {t}")
    hi = ke + 2 - m
    impl = jnp.zeros_like(expl).at[:, t + 1:hi].set(expl[:, t + 1:hi] * impl_weight[t + 1:hi])
    expl = expl.at[:, t + 1:ke].set(expl[:, t + 1:ke] - impl[:, t + 1:ke])
    inv1 = 1.0 / (disc[:, t] + impl[:, t + 1])

    def step(inv_prev, x):
        d, i0, i1 = x
        fac = inv_prev * i0
        inv = 1.0 / (d + i1 + i0 * (1.0 - fac))
        return inv, (inv, fac)

    n = ke + 1 - m
    inv, fac = _scan_levels(step, inv1, (disc[:, t + 1:n], impl[:, t + 1:n], impl[:, t + 2:n + 1]))
    invs_mom = jnp.zeros_like(disc).at[:, t].set(inv1).at[:, t + 1:n].set(inv)
    invs_fac = jnp.zeros_like(disc).at[:, t + 1:n].set(fac)
    if lsflucond:   # Fortran k = k_sf - 1 without the k_sf coupling
        f = invs_mom[:, ke - 2] * impl[:, ke - 1]
        invs_fac = invs_fac.at[:, ke - 1].set(f)
        invs_mom = invs_mom.at[:, ke - 1].set(1.0 / (disc[:, ke - 1] + impl[:, ke - 1] * (1.0 - f)))
    return expl, impl, invs_mom, invs_fac


def calc_impl_vert_diff(disc, expl, impl, invs_mom, invs_fac, cur, k_tp=1, lsflucond=False):
    """calc_impl_vert_diff with itndcon = 0 (old = rhs = cur), lprecondi = leff_flux = F,
    k_sf = ke1; ``k_tp``/``lsflucond`` and indices as :func:`prep_impl_vert_diff`.
    Returns (upd, eff): upd at p = t..ke-1 and the eff_flux ICON leaves in its argument at
    p = t..ke (zero below t, where ICON leaves the argument unchanged)."""
    ke = disc.shape[1] - 1
    t = k_tp
    eff = jnp.zeros_like(cur).at[:, t + 1:].set(expl[:, t + 1:] * (cur[:, t + 1:] - cur[:, t:ke]))
    if not lsflucond:
        eff = eff.at[:, ke].add(impl[:, ke] * cur[:, ke - 1])
    e1 = disc[:, t] * cur[:, t] + eff[:, t + 1]
    eff = eff.at[:, t + 1:ke].set(disc[:, t + 1:ke] * cur[:, t + 1:ke] + eff[:, t + 2:ke + 1]
                                  - eff[:, t + 1:ke])
    eff = eff.at[:, t].set(e1)
    u1 = eff[:, t] * invs_mom[:, t]

    def fwd(u_prev, x):
        e, i, v = x
        u = (e + i * u_prev) * v
        return u, u

    up = _scan_levels(fwd, u1, (eff[:, t + 1:ke], impl[:, t + 1:ke], invs_mom[:, t + 1:ke]))
    upd = jnp.zeros_like(cur).at[:, t].set(u1).at[:, t + 1:ke].set(up)

    def bwd(u_next, x):
        u, f = x
        u = u + f * u_next
        return u, u

    dn = _scan_levels(bwd, upd[:, ke - 1], (upd[:, t:ke - 1], invs_fac[:, t + 1:ke]), reverse=True)
    return upd.at[:, t:ke - 1].set(dn), eff
