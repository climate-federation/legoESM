"""ICON gscp_ice cloudice2mom and its dust-free driver entry.

KNOWN DIFFERENCE
ICON forces ice_nucleation=1 when either dust argument is absent. The port
always takes that arm, with the prescribed vertical dust profile. The CPU
make_normalized entries are identity (R14). The atmospheric bridge wraps the
kernel in the repository GSAM liquid adjustment, as in the one-moment port.
The raw driver entry recovers the hard switches with all five widths at zero.
On the real-input fixture the maximum normalized per-column changes for the
isolated defaults are 1.0 (presence_width), 3.56e-4 (temperature_width_K),
1.67e-2 (limiter_rel_width), 2.79e-3 (positive_part_rel_width), and 4.97e-2
(comparison_rel_width). See the banked per-column gaps and the ForTress audit
in .physics-validator/icon_oracle/cloudice2mom/port/RULES.md.

Within the smooth bands a process can remain partially active, and warming
and cooling branches can overlap. The production update shares donor capacity
at those overlaps, carries small sedimentation fluxes through the interfaces,
and preserves nonnegative activated nuclei. Crystal number can change through
nucleation, collection, and the size bounds. Hard-mode clipping and the flux
cutoffs reproduce ICON's water residual where those paths engage.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import smooth_max_c1, smooth_min_c1, stable_div
from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam
from legoesm.atmosphere.physics.microphysics.icon_cloudice import (
    icon_cloudice_coefficients, icon_cloudice_snow_deposition,
    icon_cloudtop_reduction, icon_ice_sublimation,
    icon_snow_melt, icon_update_q,
)
from legoesm.atmosphere.physics.microphysics.icon_graupel import (
    icon_1mom_bounds, icon_1mom_call_coefficients, icon_1mom_column, icon_1mom_dtype,
    icon_1mom_update, icon_deposition_coefficients, icon_fall_speed, icon_first_fall_speed,
    icon_latent_heats, icon_rain_evaporation, icon_rain_sedimentation, icon_snow_sedimentation, icon_warm_rain,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS, and_, fmin, fmax, if_, min_tie_first, nonzero, not_, or_,
    switch_widths, tetens_vapor_pressure,
)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState, MicrophysicsOutput

__physics_contract__ = {
    "summary": "ICON two-moment cloud ice with implicit sedimentation of rain, snow and ice.",
    "inputs": {
        "dz": "m", "t": "K", "p": "Pa", "rho": "kg/m^3", "qv/qc/qi/qr/qs": "kg/kg",
        "qnc": "1/kg", "qni/ninact": "1/kg", "w": "m/s", "tropicsmask": "1", "zdt": "s",
    },
    "outputs": {
        "t": "K", "qv/qc/qi/qr/qs": "kg/kg", "qni/ninact": "1/kg",
        "prr_gsp/prs_gsp/pri_gsp": "kg/m^2/s", "qrsflux": "kg/m^2/s",
        "ddt_tend_t": "K/s", "ddt_tend_q*": "1/s",
    },
    "sign_convention": "Level zero is the top. Precipitation is positive down. "
                       "Condensation and deposition warm the air. The default column water "
                       "budget includes all three surface fluxes. The hard oracle reproduces clipping residuals.",
    "conserves": ["mass"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c gscp_ice.f90 and gscp_data.f90",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_cloudice2mom.py",
}

__param_spec__ = {
    "IconCloudice2momConfig": {
        "scheme_key": "atm.micro.IconCloudice2momConfig",
        "excluded": {
            "tune_zceff_min": "ICON namelist coefficient, using the graupel parameter classification",
            "tune_v0snow": "ICON namelist coefficient, using the graupel parameter classification",
            "tune_zcsg": "gscp_data initialization coefficient used by igscp=2",
            "tune_zvz0i": "ICON namelist coefficient, using the graupel parameter classification",
            "tune_mu_rain": "ICON namelist coefficient, using the graupel parameter classification",
            "tune_icesedi_exp": "ICON namelist coefficient, using the graupel parameter classification",
            "tune_rain_n0_factor": "ICON namelist coefficient, using the graupel parameter classification",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22); units of the tested quantity: kg/kg (mixing ratios), kg/m^3 (q*rho), kg/m^2/s (fluxes)",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote 2026-12-14 D22)",
            "tune_dice_conv": "mean crystal mass getter coefficient for convective ice",
            "qi0": "ICON driver namelist input (mo_nwp_phy_nml); tiers/bounds pending, as the tune_* fields (vote V42 Q4)",
            "qc0": "ICON cloudice_run input used by the inactive Kessler autoconversion arm",
            "gsam_satadj_excess_sharpness": "numerics: smooth-switch sharpness (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
            "gsam_satadj_qc_floor_sharpness": "numerics: smooth-switch sharpness (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
            "gsam_satadj_p_min_width_pa": "numerics: smooth-switch width (RULE 5), MorrisonConfig's field and value (user 2026-10-21)",
        },
        "params": {},
    },
}


# gscp_ice.f90:123-160, 1781-1904 and gscp_data.f90:122,215-258.
_DUST_FIT = (286.0, 0.017, 256.7, 0.080, 200.75)
_DUST_UTLS, _DUST_PBL = 1.0e4, 5.0e6
_DUST_P_EXP, _DUST_P_REF = 3.0e-4, 550.0e2
_DUST_DIAMETER, _DUST_SIGMA = 5.0e-7, 2.50
_NUC_EXP_LIMIT = 30.0
_NUC_SUPERSAT = 1.01
_INAS_T_MIN, _INAS_T_MAX = 190.0, 260.0
_INAS_MIN, _INAS_MAX = 1.0e5, 1.0e15
_IMMERSION_MIN, _IMMERSION_A, _IMMERSION_B = 235.0, 151.548, 0.521
_ICE_DIAMETER_MIN, _ICE_DIAMETER_MAX = 2.0e-6, 200.0e-6
_NUMBER_VELOCITY_RATIO, _NUCLEI_RELAXATION_S = 0.70, 900.0
_NI_HOM_MIN, _NI_HOM_MAX = 100.0e3, 5000.0e3
_R_0, _ALPHA_D = float.fromhex("0x1.0c6f7a0000000p-22"), 0.5  # noflag REAL(4) radius
# Unkinded ICON literals rounded to REAL(4) before promotion to REAL(wp).
_ONE_THIRD_R4 = float.fromhex("0x1.5555560000000p-2")
_FOUR_THIRDS_R4 = 4.0 * _ONE_THIRD_R4
_HOM_SCR_A = float.fromhex("0x1.2cac080000000p+1")
_HOM_SCR_B = 1.0 / 259.0
_HOM_CTAU_A, _HOM_CTAU_B = 0.004, 304.4
_RIME_MULT, _RIME_MIN, _RIME_MAX, _RIME_OPT = 3.5e8, 265.0, 270.0, 268.0
_ZXCMIN = 5.24e-13
_REDUCE_SUB, _SUB_P_REF = 0.2, 100.0e2
_STICK_WARM, _STICK_MIDDLE = -10.0, -15.0
_STICK_A, _STICK_B, _STICK_C = -0.01, 0.24, 0.3
_STICK_D, _STICK_E = -0.08, 0.64
_STICK_F, _STICK_G, _STICK_H, _STICK_I = 0.10, 20.0, 0.14, 0.15
_STICK_FLOOR, _SEDI_LAT_EXP, _SEDI_LAT_MIN = 1.0e-2, 0.2, 0.2
_TROPICS_FULL_DEG, _TROPICS_ZERO_DEG = 25.0, 30.0

ICON_CLOUDICE2MOM_HARD_LIMIT = dict.fromkeys(SWITCH_WIDTH_FIELDS, 0.0)
_exp = jnp.exp  # Oracle test hooks for glibc transcendental operations.
_atan = jnp.arctan
_cos = jnp.cos


class IconCloudice2momConfig(NamedTuple):
    """ICON tuning-namelist inputs of ``microphysics_1mom_init`` (igscp = 3).
    Defaults = ICON 2026.10 namelist defaults (mo_nwp_tuning_nml.f90,
    mo_nwp_phy_nml.f90)."""
    tune_zceff_min: float = 0.01       # minimum ice sticking efficiency [1]
    tune_v0snow: float = -1.0          # snow fall-speed factor; <= 0 -> cloudice default
    tune_zcsg: float = 0.5             # cloud-graupel riming efficiency [1]
    tune_zvz0i: float = 1.25           # cloud-ice fall-speed factor [m/s]
    tune_mu_rain: float = 0.0          # rain DSD shape parameter [1]
    tune_icesedi_exp: float = 0.30     # density-correction exponent, ice sedimentation [1]
    tune_rain_n0_factor: float = 1.0   # rain N0 factor [1]
    tune_dice_conv: float = 100.0e-6   # convective ice crystal diameter [m], gscp_data.f90
    itype_satpres: int = 1             # 1 = DWD/COSMO, 2 = IFS Tetens coefficients
    # RULE 5 smoothing widths of the scheme's switches on model state (votes
    # D11-D13 in port/RULES.md; KNOWN DIFFERENCE in the module docstring).
    # 0 = ICON's hard form (ICON_CLOUDICE2MOM_HARD_LIMIT).
    presence_width: float = 1.0e-9      # q > floor tests: C1 step over floor .. floor + this [tested quantity: kg/kg, kg/m^3, kg/m^2/s]
    temperature_width_K: float = 0.1       # T thresholds: C1 step over this many K [K]
    limiter_rel_width: float = 0.01        # MIN/MAX limiters: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(0, x) clips: C1 band width*(sum |terms| of x)
    comparison_rel_width: float = 0.01     # a > b / sign tests: C1 step over width*(|a|+|b|)
    # cloudice2mom_run arguments ICON's NWP driver passes,
    # used by icon_cloudice_microphysics only; defaults = ICON namelist defaults (vote V42 Q3/Q4).
    qi0: float = 0.0                       # cloud-ice threshold of ice autoconversion [kg/kg]
    qc0: float = 0.0                       # cloud-water threshold of autoconversion [kg/kg]
    ithermo_water: int = 0                 # 0 = constant latent heats (mo_nwp_phy_nml)
    # False = c_pd as in the repository adjustment, True = c_vd as in ICON NWP.
    l_cv: bool = False
    # The repo saturation adjustment run before and after cloudice (user 2026-12-15:
    # _warm_rain.saturation_adjustment_gsam; vote V42 Q1/Q2): MorrisonConfig's fields,
    # names and user-approved (2026-10-21) defaults.  Hard limit = inf, inf, 0.
    gsam_satadj_excess_sharpness: float = 1.0e4   # saturation step, on (q_t - q_s)/q_sat [-]
    gsam_satadj_qc_floor_sharpness: float = 1.0e4  # positivity, on T1 - T_l [1/K]
    gsam_satadj_p_min_width_pa: float = 100.0     # on/off, p >= 5000 Pa gate width [Pa]


class IconCloudice2momFields(NamedTuple):
    """The arrays of ``cloudice2mom_run`` ([ncol, nlev], level 0 = top; ``qnc`` and
    the ``pr*_gsp`` are [ncol]). INTENT(IN): dz, p, rho."""
    dz: jax.Array
    t: jax.Array
    p: jax.Array
    rho: jax.Array
    qv: jax.Array
    qc: jax.Array
    qi: jax.Array
    qr: jax.Array
    qs: jax.Array
    qnc: jax.Array
    qni: jax.Array
    ninact: jax.Array
    w: jax.Array
    tropicsmask: jax.Array
    prr_gsp: jax.Array
    prs_gsp: jax.Array
    pri_gsp: jax.Array
    qrsflux: jax.Array
    ddt_tend_t: jax.Array
    ddt_tend_qv: jax.Array
    ddt_tend_qc: jax.Array
    ddt_tend_qi: jax.Array
    ddt_tend_qr: jax.Array
    ddt_tend_qs: jax.Array



# Self-collection moments from setup_ice_selfcollection(gscp_data::ice2mom).
# These immutable moments use the same particle in every igscp=3 initialization.
# The oracle exports these values independently and the fixture gate checks the bits.
_SC_DELTA_Q, _SC_THETA_Q = 4.412194543378102, 0.10370887971887499
_SC_DELTA_N, _SC_THETA_N = 3.609414662930117, 0.08228435776063492
_ICE_A_VEL = 41.9
_ICE_B_VEL, _ICE_S_VEL = float.fromhex("0x1.0a3d700000000p-2"), float.fromhex("0x1.99999a0000000p-3")
_ICE_NUMBER_FLOOR = 1.0e-6
_INAS_EXP_GUARD = 64.0
_HOM_ERFC_COEFF = 9.0


def icon_cloudice2mom_coefficients(config: IconCloudice2momConfig) -> dict[str, float]:
    """Initialize the fixed gscp_ice particle moments and shared coefficients."""
    c = icon_cloudice_coefficients(config, igscp=3)
    ma_w = constants.M_water_icon_nucleation / constants.N_A_icon
    c.update(
        zximin=c["zami"] * (_ICE_DIAMETER_MIN ** 3),
        zximax=c["zami"] * (_ICE_DIAMETER_MAX ** 3),
        # Fortran PARAMETER evaluated by gfortran at compile time.
        sfcdust=math.pi * math.exp(2.0 * math.log(_DUST_SIGMA)**2) * _DUST_DIAMETER**2,
        sc_delta_q=_SC_DELTA_Q, sc_theta_q=_SC_THETA_Q,
        sc_delta_n=_SC_DELTA_N, sc_theta_n=_SC_THETA_N,
        ice_a_vel=_ICE_A_VEL, ice_b_vel=_ICE_B_VEL, ice_s_vel=_ICE_S_VEL,
        ma_w=ma_w, svol=ma_w / constants.rho_ice_icon_nucleation,
    )
    return c


def icon_cloudice2mom_widths(config: IconCloudice2momConfig) -> dict[str, float]:
    """Validate the static RULE 5 widths."""
    return switch_widths(config, "IconCloudice2momConfig")


def icon_tropics_mask(latitude_rad):
    """Static cell geometry, mo_nwp_phy_init.f90:424–431."""
    lat = jnp.abs(latitude_rad * (180.0 / math.pi))  # coeff-ok: radians to degrees
    return jnp.where(lat < _TROPICS_FULL_DEG, 1.0,
                     jnp.where(lat > _TROPICS_ZERO_DEG, 0.0,
                               (_TROPICS_ZERO_DEG - lat) / (_TROPICS_ZERO_DEG - _TROPICS_FULL_DEG)))


def make_normalized(value):
    """R14 identity for the CPU oracle. The OpenACC scheme fails at entry."""
    return value


def het_icenuc_inas_depo(sw, tk, ssi, active):
    """Ullrich INAS deposition, gscp_ice.f90:1781–1811."""
    width = sw.w["temperature_width_K"]
    if width:
        temp = smooth_min_c1(smooth_max_c1(tk, _INAS_T_MIN, width), _INAS_T_MAX, width)
    else:
        temp = fmin(fmax(tk, _INAS_T_MIN), _INAS_T_MAX)
    d1, d2, d3, d4, d5 = _DUST_FIT
    acotan = math.pi / 2.0 - _atan(d4 * (temp - d5))
    cost = _cos(d2 * (temp - d3))
    tfunc = (cost * cost) * acotan / math.pi
    sr = ssi - 1.0
    exponent = d1 * _exp(0.25 * jnp.log(sw.safe(sr, and_(active, sr > 0.0)))) * tfunc
    if sw.diff:
        # Beyond the INAS cap, the exponential has no effect. Keep the inactive
        # derivative finite even on very large supersaturations.
        exponent = fmin(exponent, _INAS_EXP_GUARD)
    return sw.max(sw.min(_exp(exponent), _INAS_MAX), _INAS_MIN)


def estick(sw, temp_c):
    """Connolly sticking efficiency, gscp_ice.f90:1833–1855."""
    warm = sw.tgt(temp_c >= _STICK_WARM, temp_c - _STICK_WARM)
    middle = sw.tgt(temp_c >= _STICK_MIDDLE, temp_c - _STICK_MIDDLE)
    molten = sw.tgt(temp_c >= 0.0, temp_c)
    cold_value = sw.max(_STICK_F * (temp_c + _STICK_G) + _STICK_H, _exp(_STICK_I * temp_c))
    middle_value = _STICK_D * (temp_c - _STICK_MIDDLE) + _STICK_E
    warm_value = sw.max(_STICK_A * (temp_c - _STICK_WARM) + _STICK_B, _exp(_STICK_C * temp_c))
    return if_(molten, 1.0, if_(warm, warm_value, if_(middle, middle_value, cold_value)))


def effi2mom(sw, c, temp, zmi, tropics):
    """Latitude- and size-dependent sticking efficiency."""
    large = sw.min(zmi / c["zximax"], 1.0)
    fac = sw.max(sw.max(1.0 - (1.0 - tropics), large), _STICK_FLOOR)
    return if_(sw.tgt(temp > c["zthn"], temp - c["zthn"]),
               estick(sw, temp - c["t0"]), c["zceff_min"] * fac)


def vice2mom(sw, c, zqi, zmi, rho_fac, tropics, active):
    """Size-dependent fall speed with an exact geographic latitude factor."""
    speed = c["zvz0i"] * _exp(c["zbvi"] * jnp.log(sw.safe(zqi, active)))
    size = sw.min(zmi / c["zximax"], 1.0)
    # The ICON MAX/MIN here operates only on the static geographic mask.
    exponent = fmin(fmax(_SEDI_LAT_EXP * (1.0 - tropics), 0.0), _SEDI_LAT_EXP)
    speed = speed * sw.max(_exp(exponent * jnp.log(size)), _SEDI_LAT_MIN)
    return speed * rho_fac


def _heterogeneous_nucleation(sw, c, tg, p, qv, zqvsi, ssi, llqc, niact, invrho):
    """INAS deposition with the in-cloud immersion override (gscp_ice:1002–1160)."""
    dust = sw.min(sw.max(_DUST_UTLS, _DUST_PBL * _exp(_DUST_P_EXP * (p - _DUST_P_REF))), _DUST_PBL)
    qv_threshold = _NUC_SUPERSAT * zqvsi
    depo = and_(sw.tgt(tg < c["zthet"], c["zthet"] - tg),
                sw.pres(qv > c["qv_nuc_min"], qv, c["qv_nuc_min"]),
                sw.cgt(qv > qv_threshold, qv, qv_threshold))
    zin = het_icenuc_inas_depo(sw, tg, ssi, depo)
    cloud = and_(llqc, sw.tle(tg <= c["t_hetnuc"], tg - c["t_hetnuc"]),
                 sw.tgt(tg > _IMMERSION_MIN, tg - _IMMERSION_MIN))

    def number(inas):
        available = dust * (1.0 - _exp(-sw.max(sw.min(inas * c["sfcdust"], _NUC_EXP_LIMIT), 0.0)))
        delta = available - niact
        return invrho * sw.pos(fmax(delta, 0.0), delta, jnp.abs(available) + jnp.abs(niact)) * c["zdtr"]

    clear_nuc = if_(depo, number(zin), 0.0)
    return if_(cloud, number(_exp(_IMMERSION_A - _IMMERSION_B * tg)), clear_nuc)


def _homogeneous_nucleation(sw, c, tg, p, rho, zlhs, qv_diff, ssi, zpsati, w, nig, zmi):
    """Kärcher–Lohmann homogeneous nucleation, gscp_ice.f90:1032–1075."""
    scr = _HOM_SCR_A - tg * _HOM_SCR_B
    wcr = 2.0 * sw.min(sw.max(jnp.sqrt(0.5 / rho), 1.0), 4.0) * w
    active = and_(sw.tgt(tg < c["zthn"], c["zthn"] - tg), sw.cgt(ssi > scr, ssi, scr),
                  sw.cgt(nig < _NI_HOM_MAX, _NI_HOM_MAX, nig))
    sphere = _FOUR_THIRDS_R4 * math.pi * constants.rho_ice_icon_nucleation
    zri = _exp(_ONE_THIRD_R4 * jnp.log(zmi / sphere))
    vth = jnp.sqrt(8.0 * constants.k_B_icon * tg / (math.pi * c["ma_w"]))  # coeff-ok: Maxwellian mean speed 8/pi
    flux = _ALPHA_D * vth / 4.0
    # These SI-scale ratios can have finite primal values and FP32 gradients
    # even when the squared denominator in the native quotient VJP underflows.
    nsat = stable_div(zpsati, constants.k_B_icon * tg)
    zdvtp = c["ccdvtp"] * _exp(c["dvtp_exp"] * jnp.log(tg)) / p
    a1 = (zlhs * constants.g_icon) / (c["cp_d"] * c["r_v"] * (tg * tg)) - constants.g_icon / (c["r_d"] * tg)
    a2 = stable_div(1.0, nsat)
    a3 = ((zlhs * zlhs) * constants.M_water_icon_nucleation * c["ma_w"]) / (c["cp_d"] * p * tg * constants.M_dry_icon_nucleation)
    b1 = flux * c["svol"] * nsat * (ssi - 1.0)
    b2 = flux / zdvtp
    ri_dot = b1 / (1.0 + b2 * zri)
    rik = (4.0 * math.pi) / c["svol"] * nig * (zri * zri) * ri_dot
    a_num, a_den = a2 + a3 * ssi, a1 * ssi
    wpre = a_num / sw.safe(a_den, active) * rik
    wpre = sw.pos(fmax(wpre, 0.0), wpre, jnp.abs(wcr) + jnp.abs(wpre))
    active = and_(active, sw.cgt(wcr > wpre, wcr, wpre))
    cool = constants.g_icon / c["cp_d"] * wcr
    ctau = tg * (_HOM_CTAU_A * tg - 2.0) + _HOM_CTAU_B
    tau = 1.0 / sw.safe(ctau * cool, active)
    delta = b2 * _R_0
    phi = stable_div(a1 * ssi, sw.safe(a_num, active)) * (wcr - wpre)
    dd = (1.0 + delta) * (1.0 + delta)
    kappa = 2.0 * b1 * b2 * tau / dd
    root = jnp.sqrt(sw.safe(kappa, and_(active, kappa > 0.0)))
    ren = 3.0 * root / (2.0 + jnp.sqrt(1.0 + _HOM_ERFC_COEFF * sw.safe(kappa, active) / math.pi))
    rimfc = 4.0 * math.pi * b1 / (b2 * b2) / c["svol"]
    rim = rimfc / (1.0 + delta) * ((delta * delta) - 1.0 + (1.0 + 0.5 * kappa * dd) * ren / root)
    nihom = stable_div(phi, sw.safe(rim, active))
    rihom = ((1.0 + 0.5 * root * ren) * (1.0 + delta) - 1.0) / b2
    mihom = sw.min(sw.max(sphere * ((rihom * rihom) * rihom), c["zximin"]), c["zximax"])
    shomn = sw.min(sw.max((1.0 / rho) * nihom, _NI_HOM_MIN), _NI_HOM_MAX) * c["zdtr"]
    shom = sw.min(mihom * shomn, qv_diff * c["zdtr"])
    return if_(active, shom, 0.0), if_(active, shomn, 0.0)


def _level(c, opts, sw, carry, x):
    """Active CPU branches of gscp_ice.f90:728–1688."""
    w, zero = if_, jnp.zeros_like(x["t"])
    t0, zqmin, zdt, zdtr = c["t0"], c["zqmin"], c["zdt"], c["zdtr"]
    first, last = x["first"], x["last"]
    conservative = sw.w["positive_part_rel_width"] > 0
    qrg, qsg, qvg, qcg, qig, nig, niact = (make_normalized(x[k]) for k in
                                            ("qr", "qs", "qv", "qc", "qi", "qni", "ninact"))
    tg, ppg, rhog, dz = x["t"], x["p"], x["rho"], x["dz"]
    tropics = x["tropicsmask"]
    zlhv, zlhs = icon_latent_heats(c, tg, opts["lvariable_lh"])

    # Sedimentation predictors and saturation.
    zmi = sw.max(sw.min(qig / (nig + c["zeps"]), c["zximax"]), c["zximin"])
    invrho = 1.0 / rhog
    hlp = jnp.log(c["zrho0"] * invrho)
    zrho1o2 = _exp(hlp * c["x1o2"])
    zrhofac_qi = _exp(hlp * c["icesedi_exp"])
    zqrk, zqsk, zqik, znik = qrg * rhog, qsg * rhog, qig * rhog, nig * rhog
    llqr = sw.pres(zqrk > zqmin, zqrk, zqmin)
    llqs = sw.pres(zqsk > zqmin, zqsk, zqmin)
    sedi_ice = and_(sw.pres(zqik > zqmin, zqik, zqmin), sw.pres(zqik > c["qi0"], zqik, c["qi0"]))
    zdtdh = 0.5 * zdt / dz
    zzar = zqrk / zdtdh + carry["zprvr"] + carry["zpkr"]
    zzas = zqsk / zdtdh + carry["zprvs"] + carry["zpks"]
    zzai = zqik / zdtdh + carry["zprvi"] + carry["zpki"]
    zzni = znik / zdtdh + carry["zprvin"] + carry["zpkin"]
    zn0s, zcrim, zcagg, zbsdep, zvz0s, zlnqsk, zpks = icon_snow_sedimentation(
        _exp, sw, c, tg, rhog, qsg, zqsk, llqs, zrho1o2, last, divide=stable_div)
    zvzs = icon_first_fall_speed(sw, llqs, carry["zvzs"], zlnqsk * c["ccswxp_ln1o2"])
    zpkr, zvzr = icon_rain_sedimentation(_exp, sw, c, zqrk, llqr, zrho1o2, last, carry["zvzr"])
    zvi = vice2mom(sw, c, zqik, zmi, zrhofac_qi, tropics, sedi_ice)
    zpki = w(sedi_ice, zqik * zvi, zero)
    zpkin = w(sedi_ice, znik * zvi * _NUMBER_VELOCITY_RATIO, zero)
    local_ice = zvi * c["zbvi_ln1o2"]
    first_ice = and_(sedi_ice, sw.le("comparison_rel_width", carry["zvzin"] == 0.0,
                                    carry["zvzin"], jnp.abs(local_ice * _NUMBER_VELOCITY_RATIO)))
    zvzi = w(first_ice, local_ice, carry["zvzi"])
    zvzin = w(first_ice, local_ice * _NUMBER_VELOCITY_RATIO, carry["zvzin"])
    zvzr = w(last, sw.max(zvzr, c["v_sedi_rain_min"]), zvzr)
    zvzs = w(last, sw.max(zvzs, c["v_sedi_snow_min"]), zvzs)
    zpsati = tetens_vapor_pressure(_exp, c["c1es"], c["c3ies"], c["c4ies"], t0, tg)
    zpsatw = tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], t0, tg)
    inv_rvt = 1.0 / (rhog * c["r_v"] * tg)
    zqvsi, zqvsw = zpsati * inv_rvt, zpsatw * inv_rvt
    zssi = rhog * qvg * c["r_v"] * tg / zpsati
    zpkr, zpks, zpki, zpkin = (min_tie_first(sw, zpkr, zzar), min_tie_first(sw, zpks, zzas),
                              min_tie_first(sw, zpki, zzai), min_tie_first(sw, zpkin, zzni))
    zzar, zzas, zzai, zzni = (zdtdh * (zzar - zpkr), zdtdh * (zzas - zpks),
                             zdtdh * (zzai - zpki), zdtdh * (zzni - zpkin))
    zimr, zims, zimi, zini = (1.0 / (1.0 + zvzr * zdtdh), 1.0 / (1.0 + zvzs * zdtdh),
                             1.0 / (1.0 + zvzi * zdtdh), 1.0 / (1.0 + zvzin * zdtdh))
    zqrk, zqsk, zqik = zzar * zimr, zzas * zims, zzai * zimi

    # Rain and snow moments, diffusion and heterogeneous/homogeneous nucleation.
    llqr = sw.pres(zqrk > zqmin, zqrk, zqmin)
    llqs = sw.pres(zqsk > zqmin, zqsk, zqmin)
    llqi, llqc = sw.pres(qig > zqmin, qig, zqmin), sw.pres(qcg > zqmin, qcg, zqmin)
    t_lt_trfrz = sw.tgt(tg < c["ztrfrz"], c["ztrfrz"] - tg)
    lnqrk = jnp.log(sw.safe(zqrk, llqr))
    icecloud = sw.pres(qig + qcg > zqmin, qig + qcg, zqmin)
    zeln7o8qrk = w(and_(llqr, icecloud), _exp(c["x7o8"] * lnqrk), zero)
    zeln7o4qrk = w(and_(llqr, t_lt_trfrz), _exp(c["x7o4"] * lnqrk), zero)
    zeln13o8qrk = w(and_(llqr, llqi), _exp(c["x13o8"] * lnqrk), zero)
    lnqsk = jnp.log(sw.safe(zqsk, llqs))
    zeln5o24qsk = w(llqs, _exp(c["x5o24"] * lnqsk), zero)
    zeln2o3qsk = w(llqs, _exp(c["x2o3"] * lnqsk), zero)
    frozen = or_(llqi, llqs)
    zcidep, zcslam, zcsdep = icon_deposition_coefficients(
        _exp, sw, c, tg, ppg, rhog, zqvsi, frozen, llqs, zn0s, zqsk)
    snucn = _heterogeneous_nucleation(sw, c, tg, ppg, qvg, zqvsi, zssi, llqc, niact, invrho)
    snuc = c["zmi0"] * snucn
    zqvsidiff = qvg - zqvsi
    zsvmax = zqvsidiff * zdtr
    shom, shomn = _homogeneous_nucleation(sw, c, tg, ppg, rhog, zlhs, zqvsidiff, zssi, zpsati, x["w"], nig, zmi)

    # Liquid cloud, riming, splintering and freezing.
    t_gt_thn = sw.tgt(tg > c["zthn"], tg - c["zthn"])
    warm_cloud = and_(llqc, t_gt_thn)
    sb = and_(warm_cloud, sw.pres(qcg > c["qc_sb_min"], qcg, c["qc_sb_min"]))
    scau, scac = icon_warm_rain(_exp, sw, c, qcg, qrg, x["qnc"], sb)
    exp_axp = _exp(c["ccsaxp"] * jnp.log(zcslam))
    srim = w(and_(warm_cloud, llqs), zcrim * exp_axp * qcg, zero)
    rime_lo = (tg - _RIME_MIN) / (_RIME_OPT - _RIME_MIN)
    rime_hi = (tg - _RIME_MAX) / (_RIME_OPT - _RIME_MAX)
    multn_raw = sw.max(0.0, sw.min(rime_lo, 1.0)) * sw.max(0.0, sw.min(rime_hi, 1.0)) * _RIME_MULT * srim
    smult = sw.min(multn_raw * c["zmi0"], srim)
    smultn = smult / c["zmi0"]
    srim = srim - smult
    t_ge_t0 = sw.tgt(tg >= t0, tg - t0)
    sshed, srim = w(t_ge_t0, srim, zero), w(t_ge_t0, zero, srim)
    zscmax = qcg * zdtr
    scfrz = w(and_(llqc, not_(t_gt_thn)), zscmax, zero)
    scfrzn = scfrz / sw.max(_ZXCMIN, sw.min(qcg / sw.safe(x["qnc"], llqc), c["zxstar"]))
    zscsum = scau + scac + srim + sshed + smult
    if sw.w["temperature_width_K"]:
        zscsum += scfrz
    den = sw.max(zscmax, zscsum)
    zcorr = stable_div(zscmax, sw.safe(den, den > 0.0))
    limit = nonzero(llqc) if sw.w["temperature_width_K"] else warm_cloud
    scau, scac, srim, sshed, smult = (w(limit, zcorr * v, v) for v in (scau, scac, srim, sshed, smult))
    if sw.w["temperature_width_K"]:
        scfrz, scfrzn, smultn = zcorr * scfrz, zcorr * scfrzn, zcorr * smultn
    srfrz_ic = c["zcrfrz1"] * (_exp(c["zcrfrz2"] * (c["ztrfrz"] - tg)) - 1.0) * zeln7o4qrk
    srfrz = w(and_(llqc, t_lt_trfrz, sw.cgt(qrg > c["qr_frz_fac"] * qcg, qrg, c["qr_frz_fac"] * qcg)),
              srfrz_ic, zero)
    dist, reduce_dep = icon_cloudtop_reduction(_exp, sw, c, carry, first, last, llqc, tg, dz)

    # Ice collection, deposition/sublimation and snow conversion.
    t_le_t0 = sw.tle(tg <= t0, tg - t0)
    cold = and_(frozen, t_le_t0)
    warm = and_(frozen, not_(t_le_t0))
    ci = and_(cold, llqi)
    znin = sw.max(sw.min(rhog * nig, c["znimax"]), _ICE_NUMBER_FLOOR)
    cold_mass = sw.max(sw.min(rhog * qig / znin, c["zximax"]), c["zximin"])
    zeff = effi2mom(sw, c, tg, cold_mass, tropics)
    zdi = _exp(c["x1o3"] * jnp.log(cold_mass / c["zami"]))
    zvi_coll = c["ice_a_vel"] * _exp(c["ice_b_vel"] * jnp.log(cold_mass)) * zrhofac_qi
    coll = (math.pi / 4.0) * nig * zdi * zdi * zeff * zdt
    collide = and_(cold, sw.pres(zqik > c["qi0"], zqik, c["qi0"]))
    sigma_sq = c["ice_s_vel"] * c["ice_s_vel"]
    siau = w(collide, coll * c["sc_delta_q"] * qig *
             jnp.sqrt(c["sc_theta_q"] * zvi_coll * zvi_coll + 2.0 * sigma_sq), zero)
    siaun = w(collide, coll * c["sc_delta_n"] * nig *
              jnp.sqrt(c["sc_theta_n"] * zvi_coll * zvi_coll + 2.0 * sigma_sq), zero)
    sagg = w(cold, zcagg * exp_axp * qig * zeff, zero)
    znid = rhog * qig / cold_mass
    sat_scale = jnp.abs(qvg) + jnp.abs(zqvsi)
    deposition_possible = or_(sw.cgt(cold_mass < c["zximax"], c["zximax"], cold_mass),
                              sw.cgt(qvg < zqvsi, zqvsi, qvg))
    kdep = zcidep * znid * _exp(c["dep_exp"] * jnp.log(cold_mass))
    sidep_c = w(and_(ci, deposition_possible), kdep * zqvsidiff, zero)
    zsimax = zzai * invrho * zdtr
    dep_pos = sw.gt("comparison_rel_width", sidep_c > 0.0, sidep_c, jnp.abs(kdep) * sat_scale)
    dep_neg = sw.gt("comparison_rel_width", sidep_c < 0.0, -sidep_c, jnp.abs(kdep) * sat_scale)
    zsvidep = w(dep_pos, sw.min(sidep_c * reduce_dep, zsvmax), zero)
    sub = and_(not_(dep_pos), dep_neg)
    sub_rate = sidep_c * sw.max(sw.min(_REDUCE_SUB * ppg / _SUB_P_REF, 1.0), _REDUCE_SUB)
    zsvisub = w(sub, -sw.max(sub_rate, zsvmax), zero)

    # At the bottom ICON spends the predictor ice flux before limiting sublimation.
    zzai, zpki, zsimax, zsvisub = icon_ice_sublimation(
        sw, last, sub, sub_rate, zsvmax, zsvisub, zsimax, zzai, zpki, rhog, dz, invrho, zdtr,
        conserve=conservative)
    zztau = c["sdau_fac"] * (_exp(c["sdau_exp"] * jnp.log(c["zmsmin"] / cold_mass)) - 1.0)
    sdau = w(ci, zsvidep / sw.max(zztau, c["zeps"]), zero)
    sicri = w(cold, c["zcicri"] * qig * zeln7o8qrk, zero)
    qs_dep = sw.pres(qsg > c["qs_dep_min"], qsg, c["qs_dep_min"])
    srcri = w(and_(cold, qs_dep), c["zcrcri"] * (qig / cold_mass) * zeln13o8qrk, zero)
    ssdep = icon_cloudice_snow_deposition(
        _exp, sw, c, zbsdep, zcslam, zcsdep, zqvsidiff, sat_scale, reduce_dep, zsvmax, zsvidep, cold, qs_dep)
    simelt = w(warm, zsimax, zero)
    ice_available = zsimax - simelt if sw.w["temperature_width_K"] else zsimax
    zsisum = siau + sdau + sagg + sicri + zsvisub
    den = sw.max(ice_available, zsisum)
    zcorr = w(sw.gt("comparison_rel_width", ice_available > 0.0, ice_available, jnp.abs(ice_available)),
              stable_div(ice_available, sw.safe(den, den > 0.0)), 0.0)
    sidep = zsvidep - zcorr * zsvisub
    sdau, siau, sagg, sicri, siaun = (zcorr * v for v in (sdau, siau, sagg, sicri, siaun))

    # Melting, below-cloud rain evaporation, and rain/snow availability.
    ssmelt = icon_snow_melt(sw, c, tg, qvg, rhog, zeln5o24qsk, zeln2o3qsk, warm)
    l6 = and_(llqr, sw.gt("comparison_rel_width", qvg + qcg <= zqvsw, zqvsw - (qvg + qcg),
                           jnp.abs(qvg + qcg) + jnp.abs(zqvsw)))
    sev = icon_rain_evaporation(_exp, sw, c, c["zbev0"], c["zcev0"], lnqrk, tg, qvg, zqvsw, l6)
    srfrz = w(and_(l6, t_lt_trfrz), srfrz_ic, srfrz)
    zsrmax, zssmax = zzar * invrho * zdtr, zzas * invrho * zdtr
    zsrsum = sev + srfrz + srcri
    den = sw.max(zsrmax, zsrsum)
    zcorr = w(sw.gt("comparison_rel_width", zsrsum > 0.0, zsrsum,
                    jnp.abs(sev) + jnp.abs(srfrz) + jnp.abs(srcri)),
              stable_div(zsrmax, sw.safe(den, den > 0.0)), 1.0)
    sev, srfrz, srcri = zcorr * sev, zcorr * srfrz, zcorr * srcri
    ssmelt = sw.min(ssmelt, zssmax)
    snow_available = zssmax - ssmelt if sw.w["temperature_width_K"] else zssmax
    sub_snow = True if sw.diff else ssdep < 0.0
    ssdep = w(sub_snow, sw.max(ssdep, -snow_available), ssdep)

    if conservative:
        # In ICON the three ice nucleation/deposition pathways have independent
        # caps. Reserve vapour once and use the same factor on mass and numbers.
        vapour = qvg * zdtr + sev
        ice_sink = snuc + shom
        net_sink = sidep + ssdep + ice_sink
        den = sw.max(vapour, net_sink)
        fraction = w(den > 0.0, stable_div(vapour, sw.safe(den, den > 0.0)), 1.0)
        sidep, ssdep = fraction * sidep, fraction * ssdep
        snuc, shom, snucn, shomn = (fraction * v for v in (snuc, shom, snucn, shomn))

    # Species budgets, implicit sedimentation, and latent heat.
    zqvt = sev - sidep - ssdep - snuc - shom
    zqct = simelt - scau - scfrz - scac - sshed - srim - smult
    zqit = snuc + shom + scfrz - simelt - sicri + sidep - sdau - sagg - siau + smult
    zqrt = scau + sshed + scac + ssmelt - sev - srcri - srfrz
    zqst = siau + sdau + sagg - ssmelt + sicri + srcri + srim + ssdep + srfrz
    mass = w(cold, cold_mass, zmi)
    znit = snucn + shomn + scfrzn + smultn - siaun - (sdau + sagg + sicri + simelt) / mass
    ztt = c["z_heat_cap_r"] * (zlhv * (zqct + zqrt) + zlhs * (zqit + zqst))
    if conservative:
        qig = (zzai * invrho + zqit * zdt) * zimi
        qrg = (zzar * invrho + zqrt * zdt) * zimr
        qsg = (zzas * invrho + zqst * zdt) * zims
        qv_out, qc_out = x["qv"] + zqvt * zdt, x["qc"] + zqct * zdt
    else:
        qig = icon_update_q(sw, zzai * invrho, zqit * zdt, zimi)
        qrg = icon_update_q(sw, zzar * invrho, zqrt * zdt, zimr)
        qsg = icon_update_q(sw, zzas * invrho, zqst * zdt, zims)
        qv_out = icon_update_q(sw, x["qv"], zqvt * zdt)
        qc_out = icon_update_q(sw, x["qc"], zqct * zdt)
    nig = icon_update_q(sw, zzni * invrho, znit * zdt, zini)
    niact = icon_update_q(sw, niact, (snucn - niact / _NUCLEI_RELAXATION_S) * zdt)

    # Layer exit. ICON zeroes small fluxes above the bottom; surface values
    # use the unthresholded fluxes, with distinct multiplication order.
    rain_flux, snow_flux = qrg * rhog * zvzr, qsg * rhog * zvzs
    ice_flux, number_flux = qig * rhog * zvzi, nig * rhog * zvzin
    zprvr = w(sw.pres(~(rain_flux <= zqmin), rain_flux, zqmin), rain_flux, zero)
    zprvs = w(sw.pres(~(snow_flux <= zqmin), snow_flux, zqmin), snow_flux, zero)
    ice_falls = sw.pres(~(ice_flux <= zqmin), ice_flux, zqmin)
    zprvi, zprvin = w(ice_falls, ice_flux, zero), w(ice_falls, number_flux, zero)
    if conservative:
        # The unthresholded implicit flux already left this layer. Pass all of
        # it to the next layer so the interface cancels in the column budget.
        zprvr, zprvs, zprvi, zprvin = rain_flux, snow_flux, ice_flux, number_flux
    nzvzr = icon_fall_speed(_exp, sw, c, qrg + x["qr_dn"], rhog, c["zvz0r0"], c["zvzxp"], zrho1o2)
    nzvzs = icon_fall_speed(_exp, sw, c, qsg + x["qs_dn"], rhog, zvz0s, c["ccswxp"], zrho1o2)
    qi_sum = qig + x["qi_dn"]
    ni_sum = nig + x["qni_dn"] + c["zeps"]
    at_interface = sw.pres(~(qi_sum <= c["qi0"]), qi_sum, c["qi0"])
    zmi_interface = sw.max(sw.min(qi_sum / ni_sum, c["zximax"]), c["zximin"])
    nzvzi = w(at_interface, vice2mom(sw, c, 0.5 * qi_sum * rhog, zmi_interface, zrhofac_qi, tropics, at_interface), zero)
    prr = 0.5 * (rain_flux + zpkr)
    prs = 0.5 * (rhog * qsg * zvzs + zpks)
    pri = 0.5 * (rhog * qig * zvzi + zpki)
    if opts["ldass_lhn"]:
        qrsflux = w(last, prr + prs, 0.5 * (zprvr + zprvs + zprvi + zpkr + zpks + zpki))
    else:
        qrsflux = x["qrsflux"]
    out = dict(qr=qrg, qs=qsg, qi=qig, t=tg + ztt * zdt,
               qni=sw.max(sw.min(nig, qig / c["zximin"]), qig / c["zximax"]), ninact=niact,
               qv=qv_out, qc=qc_out,
               qrsflux=qrsflux, prr=prr, prs=prs, pri=pri)
    new = dict(zpkr=zpkr, zpks=zpks, zpki=zpki, zpkin=zpkin,
               zprvr=zprvr, zprvs=zprvs, zprvi=zprvi, zprvin=zprvin,
               zvzr=nzvzr, zvzs=nzvzs, zvzi=nzvzi, zvzin=nzvzi * _NUMBER_VELOCITY_RATIO,
               dist_cldtop=dist, zqvsw_up=zqvsw,
               qv_up=out["qv"], qc_up=out["qc"], qi_up=out["qi"], qs_up=out["qs"])
    return new, out


_CARRY = ("zpkr", "zpks", "zpki", "zpkin", "zprvr", "zprvs", "zprvi", "zprvin",
          "zvzr", "zvzs", "zvzi", "zvzin", "dist_cldtop", "zqvsw_up", "qv_up", "qc_up", "qi_up", "qs_up")
_SURFACE = (("prr", "prr_gsp"), ("prs", "prs_gsp"), ("pri", "pri_gsp"))
_STATE = ("t", "qv", "qc", "qi", "qr", "qs", "qni", "ninact")


def cloudice2mom_run(fields: IconCloudice2momFields, coefs: dict, *, zdt, qi0, qc0,
                     iv_start: int, iv_end: int, k_start: int, l_cv: bool,
                     ldass_lhn: bool, ldiag_ttend: bool, ldiag_qtend: bool,
                     ithermo_water: int, widths: dict) -> IconCloudice2momFields:
    """ICON driver entry with zero-based active bounds and no external dust."""
    f = fields
    sw, _, nlev = icon_1mom_bounds(f, widths, iv_start, iv_end, k_start, "cloudice2mom_run")
    icon_1mom_dtype(f, "cloudice2mom_run")
    if iv_start >= iv_end:
        return f
    cs, ks = slice(iv_start, iv_end), slice(k_start, None)
    if k_start == nlev:
        return f._replace(**{name: getattr(f, name).at[cs].set(0.0) for _, name in _SURFACE})
    c = icon_1mom_call_coefficients(f.t.dtype, coefs, zdt, qi0, qc0, l_cv)
    opts = dict(lvariable_lh=ithermo_water != 0, ldass_lhn=bool(ldass_lhn))
    col = {k: getattr(f, k)[cs, ks] for k in _STATE + ("p", "rho", "dz", "w", "qrsflux")}
    for key in ("qnc", "tropicsmask"):
        col[key] = jnp.broadcast_to(getattr(f, key)[cs, None], col["t"].shape)
    out = jax.vmap(lambda cl: icon_1mom_column(_level, _CARRY, ("qr", "qs", "qi", "qni"), c, opts, sw, cl))(col)
    return icon_1mom_update(f, out, cs, ks, c, sw, ldass_lhn, ldiag_ttend, ldiag_qtend, _STATE, _SURFACE)


def icon_cloudice2mom_microphysics(
    T: jax.Array, q_v: jax.Array, hydrometeors: HydrometeorState,
    p_full: jax.Array, p_half: jax.Array, rho: jax.Array, dz: jax.Array, dt: float,
    config: IconCloudice2momConfig = IconCloudice2momConfig(), *,
    w: jax.Array, tropicsmask: jax.Array, n_inact: jax.Array,
) -> MicrophysicsOutput:
    """Bridge the ICON driver to the atmospheric microphysics contract."""
    del p_half
    dz, p_full, rho, w, tropicsmask = (jnp.asarray(x, T.dtype) for x in (dz, p_full, rho, w, tropicsmask))
    sat = dict(excess_sharpness=config.gsam_satadj_excess_sharpness,
               qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
               p_min_width_pa=config.gsam_satadj_p_min_width_pa)
    t1, qv1, qc1 = saturation_adjustment_gsam(T, q_v, hydrometeors.q_c, p_full, **sat)
    ncol = T.shape[0]
    z2, z1 = jnp.zeros_like(T), jnp.zeros((ncol,), T.dtype)
    coefs = icon_cloudice2mom_coefficients(config)
    f = IconCloudice2momFields(
        dz=dz, t=t1, p=p_full, rho=rho, qv=qv1, qc=qc1, qi=hydrometeors.q_i,
        qr=hydrometeors.q_r, qs=hydrometeors.q_s, qnc=jnp.full((ncol,), coefs["cloud_num"], T.dtype),
        qni=hydrometeors.N_i, ninact=n_inact, w=w, tropicsmask=tropicsmask,
        prr_gsp=z1, prs_gsp=z1, pri_gsp=z1, qrsflux=z2, ddt_tend_t=z2, ddt_tend_qv=z2,
        ddt_tend_qc=z2, ddt_tend_qi=z2, ddt_tend_qr=z2, ddt_tend_qs=z2)
    g = cloudice2mom_run(f, coefs, zdt=dt, qi0=config.qi0, qc0=config.qc0,
                         iv_start=0, iv_end=ncol, k_start=0, l_cv=config.l_cv, ldass_lhn=False,
                         ldiag_ttend=False, ldiag_qtend=False, ithermo_water=config.ithermo_water,
                         widths=icon_cloudice2mom_widths(config))
    t2, qv2, qc2 = saturation_adjustment_gsam(g.t, g.qv, g.qc, p_full, **sat)
    frozen = g.prs_gsp + g.pri_gsp
    return MicrophysicsOutput(
        dT_dt=(t2 - T) / dt, dq_v_dt=(qv2 - q_v) / dt, dq_c_dt=(qc2 - hydrometeors.q_c) / dt,
        dq_r_dt=(g.qr - hydrometeors.q_r) / dt, dq_i_dt=(g.qi - hydrometeors.q_i) / dt,
        dq_s_dt=(g.qs - hydrometeors.q_s) / dt, dq_g_dt=z2, dN_c_dt=z2, dN_r_dt=z2,
        dN_i_dt=(g.qni - hydrometeors.N_i) / dt, dn_inact_dt=(g.ninact - n_inact) / dt,
        precipitation=g.prr_gsp + frozen, precip_frozen=frozen,
    )
