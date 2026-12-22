"""ICON NWP one-moment cloud ice (release 2026.10, gscp_cloudice.f90).

The column scan follows the compiled non-OpenACC, k-outer oracle. Level 0
is the top. Coefficients are converted to the working dtype and must be
provided as JIT arguments for bitwise comparison. See the cloudice oracle's
port/RULES.md for the compiler and XLA settings, test fixtures, and source
branches.

KNOWN DIFFERENCE
ICON uses sharp hydrometeor-presence, temperature, min/max limiter,
positive-part and state-comparison switches. The default applies the same
band-limited C1 transitions as ICON graupel. The fields presence_width,
temperature_width_K, limiter_rel_width, positive_part_rel_width and
comparison_rel_width recover their respective sharp switches at zero.

The gap metric is the largest absolute output change per column, scaled
by the hard-limit maximum of each output array in its fixture. Maxima
across the bank are 0.446 (presence), 0.597 (temperature), 0.0290 (rate
limiters), 0.0251 (positive part) and 0.0430 (comparisons). The gap with all
widths at default peaks at 0.597. ICON clips negative updates to zero.
The smooth positive part also shaves small positive updates, leaving a
column water residual. The all-default residual peaks at 1.15e-2 kg/m²
per step on the base synthetic fixture and 5.09e-10 kg/m² on the real driver
fixture. The updated mixing ratios stay nonnegative in both.
The smooth temperature band makes melting and cold sinks share the available
cloud ice.

At the hard limit, CPU XLA flushes subnormal values that ICON preserves.
The real driver fixture has 117 bit differences at those magnitudes, with
a maximum absolute difference of 2.318e-309 (translation rule R16).
The selectable scheme uses the repository GSAM saturation adjustment
before and after cloudice.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.atmosphere.physics.microphysics._warm_rain import saturation_adjustment_gsam
from legoesm.atmosphere.physics.microphysics.icon_graupel import (
    icon_1mom_bounds,
    icon_1mom_call_coefficients,
    icon_1mom_coefficients,
    icon_1mom_column,
    icon_1mom_dtype,
    icon_1mom_update,
    icon_crystal_mass,
    icon_deposition_coefficients,
    icon_fall_speed,
    icon_first_fall_speed,
    icon_latent_heats,
    icon_rain_evaporation,
    icon_rain_sedimentation,
    icon_snow_sedimentation,
    icon_warm_rain,
    snow_dep_cap,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS,
    and_,
    clip_q,
    fmax,
    fmin,
    if_,
    min_tie_first,
    nonzero,
    not_,
    or_,
    switch_widths,
    tetens_vapor_pressure,
)
from legoesm.atmosphere.physics.microphysics.output import HydrometeorState, MicrophysicsOutput

__physics_contract__ = {
    "summary": "ICON one-moment cloud ice with implicit sedimentation of rain, snow and ice.",
    "inputs": {
        "dz": "m", "t": "K", "p": "Pa", "rho": "kg/m^3", "qv/qc/qi/qr/qs": "kg/kg",
        "qnc": "1/kg", "zninc": "1/m^3", "zdt": "s",
    },
    "outputs": {
        "t": "K", "qv/qc/qi/qr/qs": "kg/kg",
        "prr_gsp/prs_gsp/pri_gsp": "kg/m^2/s", "qrsflux": "kg/m^2/s",
        "ddt_tend_t": "K/s", "ddt_tend_q*": "1/s",
    },
    "sign_convention": "Level zero is the top. Precipitation is positive down. "
                       "Condensation and deposition warm the air. The surface water "
                       "budget includes cloud-ice precipitation and a clipping residual.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c gscp_cloudice.f90 and gscp_data.f90",
    "idealized_test": "tests/atmosphere/microphysics/unit/test_icon_cloudice.py",
}

__param_spec__ = {
    "IconCloudiceConfig": {
        "scheme_key": "atm.micro.IconCloudiceConfig",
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


# gscp_data.f90:145-147 (cloudice snow melting), :185-186 (exponents).
# coeff-ok: ICON cloudice snow melt fit and moment exponents.
_ICON_ZCSMEL, _ICON_ZBSMEL, _ICON_ZASMEL = 1.48e-4, 20.32, 2.43e3
_ICON_X2O3, _ICON_X5O24 = 2.0 / 3.0, 5.0 / 24.0
ICON_CLOUDICE_HARD_LIMIT = dict.fromkeys(SWITCH_WIDTH_FIELDS, 0.0)

_exp = jnp.exp  # Oracle comparison replaces this hook with glibc exp.


class IconCloudiceConfig(NamedTuple):
    """ICON tuning-namelist inputs of ``microphysics_1mom_init`` (igscp = 1).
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
    # 0 = ICON's hard form (ICON_CLOUDICE_HARD_LIMIT).
    presence_width: float = 1.0e-9      # q > floor tests: C1 step over floor .. floor + this [tested quantity: kg/kg, kg/m^3, kg/m^2/s]
    temperature_width_K: float = 0.1       # T thresholds: C1 step over this many K [K]
    limiter_rel_width: float = 0.01        # MIN/MAX limiters: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01  # MAX(0, x) clips: C1 band width*(sum |terms| of x)
    comparison_rel_width: float = 0.01     # a > b / sign tests: C1 step over width*(|a|+|b|)
    # cloudice_run arguments ICON's NWP driver passes,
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


class IconCloudiceFields(NamedTuple):
    """The arrays of ``cloudice_run`` ([ncol, nlev], level 0 = top; ``qnc`` and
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
    zninc: jax.Array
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



def icon_cloudice_coefficients(config: IconCloudiceConfig, *, igscp: int = 1) -> dict[str, float]:
    """ICON shared cloud-ice initialization (igscp 1 or 3)."""
    return dict(icon_1mom_coefficients(config, igscp=igscp), zcsmel=_ICON_ZCSMEL,
                zbsmel=_ICON_ZBSMEL, zasmel=_ICON_ZASMEL, x2o3=_ICON_X2O3, x5o24=_ICON_X5O24)


def icon_cloudice_widths(config: IconCloudiceConfig) -> dict[str, float]:
    """Validate and return the five static switch widths."""
    return switch_widths(config, "IconCloudiceConfig")


def _level(c, opts, sw, carry, x):
    """One ICON cloudice vertical iteration, gscp_cloudice.f90:632-1312."""
    w = if_
    t0, zqmin, zdt, zdtr = c["t0"], c["zqmin"], c["zdt"], c["zdtr"]
    first, last = x["first"], x["last"]
    qrg, qsg, qvg, qcg, qig = x["qr"], x["qs"], x["qv"], x["qc"], x["qi"]
    tg, ppg, rhog, dz = x["t"], x["p"], x["rho"], x["dz"]
    zero = jnp.zeros_like(tg)
    zlhv, zlhs = icon_latent_heats(c, tg, opts["lvariable_lh"])

    # 2.1-2.3: sedimentation predictors and saturation.
    z1orhog = 1.0 / rhog
    hlp = jnp.log(c["zrho0"] * z1orhog)
    zrho1o2 = _exp(hlp * c["x1o2"])
    zrhofac_qi = _exp(hlp * c["icesedi_exp"])
    zqrk, zqsk, zqik = qrg * rhog, qsg * rhog, qig * rhog
    llqr = sw.pres(zqrk > zqmin, zqrk, zqmin)
    llqs = sw.pres(zqsk > zqmin, zqsk, zqmin)
    llqi = sw.pres(zqik > zqmin, zqik, zqmin)
    zdtdh = 0.5 * zdt / dz
    zzar = zqrk / zdtdh + carry["zprvr"] + carry["zpkr"]
    zzas = zqsk / zdtdh + carry["zprvs"] + carry["zpks"]
    zzai = zqik / zdtdh + carry["zprvi"] + carry["zpki"]
    zn0s, zcrim, zcagg, zbsdep, zvz0s, zlnqsk, zpks = icon_snow_sedimentation(
        _exp, sw, c, tg, rhog, qsg, zqsk, llqs, zrho1o2, last)
    zvzs = icon_first_fall_speed(sw, llqs, carry["zvzs"], zlnqsk * c["ccswxp_ln1o2"])
    zpkr, zvzr = icon_rain_sedimentation(_exp, sw, c, zqrk, llqr, zrho1o2, last, carry["zvzr"])
    zlnqik = c["zvz0i"] * _exp(c["zbvi"] * jnp.log(sw.safe(zqik, llqi))) * zrhofac_qi
    zpki = w(llqi, zqik * zlnqik, zero)
    zvzi = icon_first_fall_speed(sw, llqi, carry["zvzi"], zlnqik * c["zbvi_ln1o2"])
    zvzr = w(last, sw.max(zvzr, c["v_sedi_rain_min"]), zvzr)
    zvzs = w(last, sw.max(zvzs, c["v_sedi_snow_min"]), zvzs)
    inv_rvt = 1.0 / (rhog * c["r_v"] * tg)
    zqvsi = tetens_vapor_pressure(_exp, c["c1es"], c["c3ies"], c["c4ies"], t0, tg) * inv_rvt
    zqvsw = tetens_vapor_pressure(_exp, c["c1es"], c["c3les"], c["c4les"], t0, tg) * inv_rvt
    zpkr, zpks, zpki = (min_tie_first(sw, zpkr, zzar), min_tie_first(sw, zpks, zzas),
                        min_tie_first(sw, zpki, zzai))
    zzar, zzas, zzai = zdtdh * (zzar - zpkr), zdtdh * (zzas - zpks), zdtdh * (zzai - zpki)
    zimr, zims, zimi = (1.0 / (1.0 + zvzr * zdtdh), 1.0 / (1.0 + zvzs * zdtdh),
                       1.0 / (1.0 + zvzi * zdtdh))
    zqrk, zqsk, zqik = zzar * zimr, zzas * zims, zzai * zimi

    # 2.4-2.7: rain and snow moments and diffusion coefficients.
    llqr = sw.pres(zqrk > zqmin, zqrk, zqmin)
    llqs = sw.pres(zqsk > zqmin, zqsk, zqmin)
    llqc = sw.pres(qcg > zqmin, qcg, zqmin)
    llqi = sw.pres(qig > zqmin, qig, zqmin)
    qi_pred = sw.pres(zqik > zqmin, zqik, zqmin)
    icg = sw.pres((qig + qcg) > zqmin, qig + qcg, zqmin)
    t_lt_trfrz = sw.tgt(tg < c["ztrfrz"], c["ztrfrz"] - tg)
    lnqrk = jnp.log(sw.safe(zqrk, llqr))
    zeln7o8qrk = w(and_(llqr, icg), _exp(c["x7o8"] * lnqrk), zero)
    zeln7o4qrk = w(and_(llqr, t_lt_trfrz), _exp(c["x7o4"] * lnqrk), zero)
    zeln13o8qrk = w(and_(llqr, llqi), _exp(c["x13o8"] * lnqrk), zero)
    lnqsk = jnp.log(sw.safe(zqsk, llqs))
    zeln5o24qsk = w(llqs, _exp(c["x5o24"] * lnqsk), zero)
    zeln2o3qsk = w(llqs, _exp(c["x2o3"] * lnqsk), zero)
    l27 = or_(qi_pred, llqs)
    zcidep, zcslam, zcsdep = icon_deposition_coefficients(
        _exp, sw, c, tg, ppg, rhog, zqvsi, l27, llqs, zn0s, zqsk)

    # 2.8 and 3: nucleation, liquid cloud, and in-cloud freezing.
    no_ice = not_(sw.pres(~(qig <= 0.0), qig, 0.0))
    l28 = and_(sw.tgt(tg < c["zthet"], c["zthet"] - tg),
               sw.pres(qvg > c["qv_nuc_min"], qvg, c["qv_nuc_min"]),
               no_ice, sw.cgt(qvg > zqvsi, qvg, zqvsi))
    znin = sw.min(x["zninc"], c["znimax"])
    snuc_val = c["zmi0"] * z1orhog * znin * zdtr
    snuc = w(l28, snuc_val, zero)
    t_gt_thn = sw.tgt(tg > c["zthn"], tg - c["zthn"])
    warm3 = and_(llqc, t_gt_thn)
    sb = and_(warm3, sw.pres(qcg > c["qc_sb_min"], qcg, c["qc_sb_min"]))
    scau, scac = icon_warm_rain(_exp, sw, c, qcg, qrg, x["qnc"], sb)
    exp_axp = _exp(c["ccsaxp"] * jnp.log(zcslam))
    srim = w(and_(warm3, llqs), zcrim * exp_axp * qcg, zero)
    t_ge_t0 = sw.tgt(tg >= t0, tg - t0)
    sshed, srim = w(t_ge_t0, srim, zero), w(t_ge_t0, zero, srim)
    zscmax = qcg * zdtr
    scfrz = w(and_(llqc, not_(t_gt_thn)), zscmax, zero)
    zscsum = scau + scac + srim + sshed
    if sw.diff:
        zscsum += scfrz
    den = sw.max(zscmax, zscsum)
    ok = and_(den > 0.0, nonzero(llqc))
    zcorr = w(ok, zscmax / sw.safe(den, ok), 1.0) if sw.diff else zscmax / den
    lim3 = True if sw.diff else warm3
    scau, scac = w(lim3, zcorr * scau, scau), w(lim3, zcorr * scac, scac)
    srim, sshed = w(lim3, zcorr * srim, srim), w(lim3, zcorr * sshed, sshed)
    if sw.diff:
        scfrz *= zcorr
    snuc = w(and_(llqc, sw.tle(tg <= c["t_hetnuc"], tg - c["t_hetnuc"]), no_ice), snuc_val, snuc)
    srfrz_ic = c["zcrfrz1"] * (_exp(c["zcrfrz2"] * (c["ztrfrz"] - tg)) - 1.0) * zeln7o4qrk
    srfrz = w(and_(llqc, t_lt_trfrz, sw.cgt(qrg > c["qr_frz_fac"] * qcg, qrg, c["qr_frz_fac"] * qcg)),
              srfrz_ic, zero)

    dist, reduce_dep = icon_cloudtop_reduction(_exp, sw, c, carry, first, last, llqc, tg, dz)

    # 4: ice and snow deposition, sublimation, aggregation, and autoconversion.
    t_le_t0 = sw.tle(tg <= t0, tg - t0)
    cold = and_(l27, t_le_t0)
    ci = and_(cold, llqi)
    zqvsidiff = qvg - zqvsi
    sat_i = jnp.abs(qvg) + jnp.abs(zqvsi)
    zsvmax = zqvsidiff * zdtr
    zeff = sw.min(_exp(c["stick_exp"] * (tg - t0)), 1.0)
    zeff = sw.max(sw.max(zeff, c["zceff_min"]), c["zceff_fac"] * (tg - c["tmin_iceautoconv"]))
    zmi = icon_crystal_mass(sw, c, rhog, qig, znin)
    sagg = w(cold, zcagg * exp_axp * qig * zeff, zero)
    siau = w(cold, c["zciau"] * sw.pos(fmax(qig - c["qi0"], 0.0), qig - c["qi0"],
                                       jnp.abs(qig) + jnp.abs(c["qi0"])) * zeff, zero)
    znid = rhog * qig / zmi
    kdep = zcidep * znid * _exp(c["dep_exp"] * jnp.log(zmi))
    sidep_c = w(ci, kdep * zqvsidiff, zero)
    zsimax = zzai * z1orhog * zdtr
    dep_pos = sw.gt("comparison_rel_width", sidep_c > 0.0, sidep_c, jnp.abs(kdep) * sat_i)
    dep_neg = sw.gt("comparison_rel_width", sidep_c < 0.0, -sidep_c, jnp.abs(kdep) * sat_i)
    zsvidep = w(dep_pos, sw.min(sidep_c * reduce_dep, zsvmax), zero)
    sub = and_(not_(dep_pos), dep_neg)
    zsvisub = w(sub, -sw.max(sidep_c, zsvmax), zero)

    # At the surface ICON consumes the predictor ice flux before limiting
    # sublimation. Apply the same gate to the flux and the available ice.
    zzai, zpki, zsimax, zsvisub = icon_ice_sublimation(
        sw, last, sub, sidep_c, zsvmax, zsvisub, zsimax, zzai, zpki, rhog, dz, z1orhog, zdtr)
    zztau = c["sdau_fac"] * (_exp(c["sdau_exp"] * jnp.log(c["zmsmin"] / zmi)) - 1.0)
    sdau = w(ci, zsvidep / sw.max(zztau, c["zeps"]), zero)
    sicri = w(cold, c["zcicri"] * qig * zeln7o8qrk, zero)
    qs_dep = sw.pres(qsg > c["qs_dep_min"], qsg, c["qs_dep_min"])
    srcri = w(and_(cold, qs_dep), c["zcrcri"] * (qig / zmi) * zeln13o8qrk, zero)
    ssdep = icon_cloudice_snow_deposition(
        _exp, sw, c, zbsdep, zcslam, zcsdep, zqvsidiff, sat_i, reduce_dep, zsvmax, zsvidep, cold, qs_dep)
    warm = and_(l27, not_(t_le_t0))
    simelt = w(warm, zsimax, zero)
    # The two temperature arms are exclusive in ICON. In the smooth band,
    # reserve the melt amount before allocating the remaining ice to cold sinks.
    ice_available = zsimax - simelt if sw.w["temperature_width_K"] > 0 else zsimax
    zsisum = siau + sdau + sagg + sicri + zsvisub
    den = sw.max(ice_available, zsisum)
    zcorr = w(sw.gt("comparison_rel_width", ice_available > 0.0, ice_available, jnp.abs(ice_available)),
              ice_available / sw.safe(den, den > 0.0), 0.0)
    sidep = zsvidep - zcorr * zsvisub
    sdau, siau, sagg, sicri = zcorr * sdau, zcorr * siau, zcorr * sagg, zcorr * sicri

    # 5-6: melting, rain evaporation and below-cloud freezing.
    ssmelt = icon_snow_melt(sw, c, tg, qvg, rhog, zeln5o24qsk, zeln2o3qsk, warm)
    l6 = and_(llqr, sw.gt("comparison_rel_width", qvg + qcg <= zqvsw, zqvsw - (qvg + qcg),
                           jnp.abs(qvg + qcg) + jnp.abs(zqvsw)))
    sev = icon_rain_evaporation(_exp, sw, c, c["zbev0"], c["zcev0"], lnqrk, tg, qvg, zqvsw, l6)
    srfrz = w(and_(l6, t_lt_trfrz), srfrz_ic, srfrz)

    # 7-8: species budgets, implicit sedimentation, and latent heating.
    zsrmax = zzar * z1orhog * zdtr
    zssmax = zzas * z1orhog * zdtr
    zsrsum = sev + srfrz + srcri
    den = sw.max(zsrmax, zsrsum)
    zcorr = w(sw.gt("comparison_rel_width", zsrsum > 0.0, zsrsum,
                    jnp.abs(sev) + jnp.abs(srfrz) + jnp.abs(srcri)),
              zsrmax / sw.safe(den, den > 0.0), 1.0)
    sev, srfrz, srcri = zcorr * sev, zcorr * srfrz, zcorr * srcri
    ssmelt = sw.min(ssmelt, zssmax)
    sub_snow = True if sw.diff else ssdep < 0.0
    ssdep = w(sub_snow, sw.max(ssdep, -zssmax), ssdep)
    zqvt = sev - sidep - ssdep - snuc
    zqct = simelt - scau - scfrz - scac - sshed - srim
    zqit = snuc + scfrz - simelt - sicri + sidep - sdau - sagg - siau
    zqrt = scau + sshed + scac + ssmelt - sev - srcri - srfrz
    zqst = siau + sdau + sagg - ssmelt + sicri + srcri + srim + ssdep + srfrz
    ztt = c["z_heat_cap_r"] * (zlhv * (zqct + zqrt) + zlhs * (zqit + zqst))
    qig = icon_update_q(sw, zzai * z1orhog, zqit * zdt, zimi)
    qrg = icon_update_q(sw, zzar * z1orhog, zqrt * zdt, zimr)
    qsg = icon_update_q(sw, zzas * z1orhog, zqst * zdt, zims)

    # 10: layer exit fluxes and surface precipitation (including cloud ice).
    zprvr, zprvs, zprvi = qrg * rhog * zvzr, qsg * rhog * zvzs, qig * rhog * zvzi
    nzvzr = icon_fall_speed(_exp, sw, c, qrg + x["qr_dn"], rhog, c["zvz0r0"], c["zvzxp"], zrho1o2)
    nzvzs = icon_fall_speed(_exp, sw, c, qsg + x["qs_dn"], rhog, zvz0s, c["ccswxp"], zrho1o2)
    nzvzi = icon_fall_speed(_exp, sw, c, qig + x["qi_dn"], rhog, c["zvz0i"], c["zbvi"], zrhofac_qi)
    prr = 0.5 * (zprvr + zpkr)
    prs = 0.5 * (rhog * qsg * zvzs + zpks)
    pri = 0.5 * (rhog * qig * zvzi + zpki)
    if opts["ldass_lhn"]:
        qrsflux = w(last, prr + prs, 0.5 * (zprvr + zprvs + zprvi + zpkr + zpks + zpki))
    else:
        qrsflux = x["qrsflux"]
    out = dict(qr=qrg, qs=qsg, qi=qig, t=tg + ztt * zdt,
               qv=icon_update_q(sw, qvg, zqvt * zdt), qc=icon_update_q(sw, qcg, zqct * zdt),
               qrsflux=qrsflux, prr=prr, prs=prs, pri=pri)
    new = dict(zpkr=zpkr, zpks=zpks, zpki=zpki,
               zprvr=zprvr, zprvs=zprvs, zprvi=zprvi,
               zvzr=nzvzr, zvzs=nzvzs, zvzi=nzvzi,
               dist_cldtop=dist, zqvsw_up=zqvsw,
               qv_up=out["qv"], qc_up=out["qc"], qi_up=out["qi"], qs_up=out["qs"])
    return new, out


def icon_ice_sublimation(sw, last, sub, sub_rate, zsvmax, zsvisub, zsimax,
                         zzai, zpki, rhog, dz, z1orhog, zdtr, *, conserve=False):
    """Use ice predictor flux at the bottom before limiting sublimation."""
    w, zero = if_, jnp.zeros_like(zzai)
    excess = zsvisub - zsimax
    borrow = and_(last, sub, sw.cgt(zsvisub > zsimax, zsvisub, zsimax))
    flux = zpki - 2.0 * excess * rhog * dz
    sub_after = zsvisub + 0.5 * sw.min(0.0, flux / (rhog * dz))
    zpki_after = sw.pos(fmax(0.0, flux), flux, jnp.abs(zpki) + jnp.abs(2.0 * excess * rhog * dz))
    if conserve:
        # Credit exactly the flux taken from the predictor, including the
        # fraction suppressed by the positive-part transition.
        spent = w(borrow, zpki - zpki_after, zero)
        zzai = zzai + (0.5 / (zdtr * dz)) * spent
        zsimax = zzai * z1orhog * zdtr
        sub_after = sw.min(zsvisub, zsimax)
    else:
        zzai = w(borrow, sub_after / (z1orhog * zdtr), zzai)
        zsimax = w(borrow, sub_after, zsimax)
    zpki = w(borrow, zpki_after, zpki)
    limited_sub = -sw.max(sw.max(sub_rate, zsvmax), -zsimax)
    zsvisub = w(sub, w(last, w(borrow, sub_after, zsvisub), limited_sub), zero)
    return zzai, zpki, zsimax, zsvisub


def icon_cloudtop_reduction(exp, sw, c, carry, first, last, llqc, tg, dz):
    """Forbes cloud-top reduction used by both ICON cloud-ice kernels."""
    t0, zqmin, w, zero = c["t0"], c["zqmin"], if_, jnp.zeros_like(tg)
    l_red = and_(llqc, ~first, ~last)
    znin_top = sw.min(c["cooper_a"] * exp(c["cooper_b"] * (t0 - tg)), c["znimax"])
    fnuc = sw.min(znin_top / c["znimix"], 1.0)
    qcgk_1 = carry["qi_up"] + carry["qs_up"]
    top = and_(sw.cgt(carry["qv_up"] + carry["qc_up"] < carry["zqvsw_up"],
                      carry["zqvsw_up"], carry["qv_up"] + carry["qc_up"]),
               not_(sw.pres(~(qcgk_1 < zqmin), qcgk_1, zqmin)))
    dist = w(l_red, w(top, zero, carry["dist_cldtop"] + dz), carry["dist_cldtop"])
    reduce_dep = sw.min(fnuc + (1.0 - fnuc) * (c["reduce_dep_ref"] + dist / c["dist_cldtop_ref"]), 1.0)
    reduce_dep = w(l_red, reduce_dep, 1.0)
    return dist, reduce_dep


def icon_cloudice_snow_deposition(exp, sw, c, zbsdep, zcslam, zcsdep, zqvsidiff,
                                  sat_scale, reduce_dep, zsvmax, zsvidep, cold, qs_dep):
    """Shared cloud-ice snow deposition and its vapour cap."""
    w, zero = if_, jnp.zeros_like(zqvsidiff)
    zxfac = 1.0 + zbsdep * exp(c["ccsdxp"] * jnp.log(zcslam))
    yl = zcslam + c["zeps"]
    ssdep = zcsdep * zxfac * zqvsidiff / (yl * yl)
    ssd_scale = jnp.abs(zcsdep * zxfac / (yl * yl)) * sat_scale
    ssdep = w(sw.gt("comparison_rel_width", ssdep > 0.0, ssdep, ssd_scale), ssdep * reduce_dep, ssdep)
    ssdep = snow_dep_cap(sw, ssdep, zsvmax, zsvidep)
    ssdep = w(cold, w(not_(qs_dep), -sw.pos(-fmin(ssdep, 0.0), -ssdep, ssd_scale), ssdep), zero)
    return ssdep


def icon_snow_melt(sw, c, tg, qvg, rhog, zeln5o24qsk, zeln2o3qsk, warm):
    """ICON snow melting in the warm branch."""
    t0, w, zero = c["t0"], if_, jnp.zeros_like(tg)
    zqvsw0 = c["zpvsw0"] / (rhog * c["r_v"] * t0)
    zx1 = (tg - t0) + c["zasmel"] * (qvg - zqvsw0)
    zx2 = 1.0 + c["zbsmel"] * zeln5o24qsk
    melt = c["zcsmel"] * zx1 * zx2 * zeln2o3qsk
    melt_scale = jnp.abs(c["zcsmel"] * zx2 * zeln2o3qsk) * (
        jnp.abs(tg - t0) + jnp.abs(c["zasmel"]) * (jnp.abs(qvg) + jnp.abs(zqvsw0)))
    ssmelt = w(warm, sw.pos(fmax(melt, 0.0), melt, melt_scale), zero)
    return ssmelt


def icon_update_q(sw, old, change, sediment=1.0):
    updated = (old + change) * sediment
    return clip_q(sw, fmax(0.0, updated), updated, (jnp.abs(old) + jnp.abs(change)) * sediment)


_CARRY = ("zpkr", "zpks", "zpki", "zprvr", "zprvs", "zprvi", "zvzr", "zvzs", "zvzi",
          "dist_cldtop", "zqvsw_up", "qv_up", "qc_up", "qi_up", "qs_up")
_SURFACE = (("prr", "prr_gsp"), ("prs", "prs_gsp"), ("pri", "pri_gsp"))
_STATE = ("t", "qv", "qc", "qi", "qr", "qs")


def icon_cloudice(fields: IconCloudiceFields, coefs: dict, *, zdt, qi0, qc0, iv_start: int,
                  iv_end: int, k_start: int, l_cv: bool, ldass_lhn: bool,
                  ldiag_ttend: bool, ldiag_qtend: bool, ithermo_water: int,
                  widths: dict) -> IconCloudiceFields:
    """Run cloudice over zero-based columns [iv_start, iv_end) and levels k_start onward."""
    f = fields
    sw, _, nlev = icon_1mom_bounds(f, widths, iv_start, iv_end, k_start, "icon_cloudice")
    icon_1mom_dtype(f, "icon_cloudice")
    if iv_start >= iv_end:
        return f
    cs, ks = slice(iv_start, iv_end), slice(k_start, None)
    if k_start == nlev:
        return f._replace(**{name: getattr(f, name).at[cs].set(0.0) for _, name in _SURFACE})
    c = icon_1mom_call_coefficients(f.t.dtype, coefs, zdt, qi0, qc0, l_cv)
    opts = dict(lvariable_lh=ithermo_water != 0, ldass_lhn=bool(ldass_lhn))
    col = {k: getattr(f, k)[cs, ks] for k in _STATE + ("p", "rho", "dz", "zninc", "qrsflux")}
    col["qnc"] = jnp.broadcast_to(f.qnc[cs, None], col["t"].shape)
    out = jax.vmap(lambda cl: icon_1mom_column(_level, _CARRY, ("qr", "qs", "qi"), c, opts, sw, cl))(col)
    return icon_1mom_update(f, out, cs, ks, c, sw, ldass_lhn, ldiag_ttend, ldiag_qtend, _STATE, _SURFACE)


def icon_cloudice_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt: float,
    config: IconCloudiceConfig = IconCloudiceConfig(),
) -> MicrophysicsOutput:
    """Apply the repository GSAM adjustment before and after ICON cloudice."""
    del p_half
    dz, p_full, rho = (jnp.asarray(x, T.dtype) for x in (dz, p_full, rho))
    sat = dict(excess_sharpness=config.gsam_satadj_excess_sharpness,
               qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
               p_min_width_pa=config.gsam_satadj_p_min_width_pa)
    t1, qv1, qc1 = saturation_adjustment_gsam(T, q_v, hydrometeors.q_c, p_full, **sat)
    ncol = T.shape[0]
    z2, z1 = jnp.zeros_like(T), jnp.zeros((ncol,), T.dtype)
    coefs = icon_cloudice_coefficients(config)
    fields = IconCloudiceFields(
        dz=dz, t=t1, p=p_full, rho=rho, qv=qv1, qc=qc1, qi=hydrometeors.q_i,
        qr=hydrometeors.q_r, qs=hydrometeors.q_s,
        qnc=jnp.full((ncol,), coefs["cloud_num"], T.dtype),
        zninc=coefs["cooper_a"] * jnp.exp(coefs["cooper_b"] * (coefs["t0"] - t1)),
        prr_gsp=z1, prs_gsp=z1, pri_gsp=z1, qrsflux=z2,
        ddt_tend_t=z2, ddt_tend_qv=z2, ddt_tend_qc=z2, ddt_tend_qi=z2,
        ddt_tend_qr=z2, ddt_tend_qs=z2)
    g = icon_cloudice(fields, coefs, zdt=dt, qi0=config.qi0, qc0=config.qc0,
                      iv_start=0, iv_end=ncol, k_start=0, l_cv=config.l_cv, ldass_lhn=False,
                      ldiag_ttend=False, ldiag_qtend=False, ithermo_water=config.ithermo_water,
                      widths=icon_cloudice_widths(config))
    t2, qv2, qc2 = saturation_adjustment_gsam(g.t, g.qv, g.qc, p_full, **sat)
    frozen = g.prs_gsp + g.pri_gsp
    return MicrophysicsOutput(
        dT_dt=(t2 - T) / dt,
        dq_v_dt=(qv2 - q_v) / dt,
        dq_c_dt=(qc2 - hydrometeors.q_c) / dt,
        dq_r_dt=(g.qr - hydrometeors.q_r) / dt,
        dq_i_dt=(g.qi - hydrometeors.q_i) / dt,
        dq_s_dt=(g.qs - hydrometeors.q_s) / dt,
        dq_g_dt=z2, dN_c_dt=z2, dN_r_dt=z2, dN_i_dt=z2,
        precipitation=g.prr_gsp + frozen,
        precip_frozen=frozen,
    )
