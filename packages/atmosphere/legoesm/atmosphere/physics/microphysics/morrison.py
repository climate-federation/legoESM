"""Morrison double-moment ice+liquid microphysics.

Extends Seifert-Beheng warm-rain with ice-phase processes: nucleation
(Cooper 1986), depositional growth, Bergeron process, riming, snow
aggregation, and melting. Tracks cloud water, rain, ice, and snow.

All operations use smooth (differentiable) approximations.

Double-moment NUMBER-budget faithfulness vs the SAM M2005 oracle
(module_mp_graupel.f90) — status of the gaps from the fall-speed-audit
follow-up (m2005-double-moment-numberbudget-followup), 2026-07-17:

ADDRESSED
- Cooper nucleation target counts the TOTAL frozen number: the deficit is
  ``kc2 − (NI3D + NS3D + NG3D)`` (SAM :3396-3399).  With prognostic
  N_s/N_g the target subtracts them too; single-moment snow/graupel
  contribute zero (prior behavior, byte-identical).
- NPRCI (ice→snow autoconversion number, SAM :3323-3326): verified WIRED
  as ``dN_i_autoconv`` (= PRCI/CONS22 capped at N_i/dt) — an N_i sink and,
  under double-moment snow, an N_s source.  The gap was stale comments
  claiming it was dropped, not the code.
- NSMLTR/NGMLTR (SAM :2189-2203, :2211): melted snow-flake / graupel-
  particle number now becomes RAIN number (·rho for the per-volume N_r)
  instead of vanishing; single owner with the NSMLTS/NGMLTG sinks.
- Melt/freeze number-routing comments made to agree with the double-moment
  branches (freeze_N_to_graupel = SAM NNUCCR; dN_g_melt = NGMLTG).

SATURATION ADJUSTMENT (sam flavour, oracle port 2026-10-19)
- ``morrison_flavor="sam"`` runs gSAM's ``satadj_liquid`` (two-sided liquid
  adjustment, :func:`_warm_rain.saturation_adjustment_gsam`; its switches are
  smooth by default and exact at the hard limit, RULE 5) BEFORE the
  process rates, as gSAM's micro_proc does; every rate sees the adjusted
  state.  Oracle-pinned (adjustment points and the whole-call T, q_v of five
  warm columns) by tests/atmosphere/microphysics/unit/
  test_gsam_satadj_liquid_oracle.py.  The rest of the sam flavour is NOT YET
  FAITHFUL to M2005 as a whole: the departures below, no cloud-droplet
  settling, no small-amount removal, no number reset at clamped slopes, the
  smooth ice-phase switches, and Bigg rain freezing above -4 C.

KNOWN, DELIBERATE departures (documented where they occur)
- Sedimentation acts on the PRE-source pools: every species is sedimented
  from its input mixing ratio with the same-step in-column sinks RESERVED
  in the flux cap (``extra_sink``), so precipitation produced by this call's
  process rates cannot fall until the next call.  MG2 (micro_mg2_0.F90:2204)
  first applies the process tendencies (``dum = q + qtend*deltat``) and
  sediments the POST-source hydrometeors.  This is Morrison's inherited
  operator split; the MG2-style CFL sub-stepping
  (``MorrisonConfig.sed_cfl_substeps``) ports only the loop, not this order.
  EXCEPTION: under ``warm_rain_incloud`` (the CAM6 MG2 mode) RAIN mass and
  number sediment the post-source state as MG2 does; ice, snow and graupel
  keep the pre-source order.
- Default (no prognostic N_s/N_g): bulk q-power snow fall speed and the
  fixed-N0G Marshall-Palmer graupel closure — outside the SAM oracle
  scope, which is inherently two-moment (departure #5 of the fall-speed
  audit).

References
----------
- Morrison, H., Curry, J. A., & Khvorostyanov, V. I. (2005). A new
  double-moment microphysics parameterization. Part I: Description.
  J. Atmos. Sci., 62, 1665-1677.
"""

from __future__ import annotations

import functools
import math

import equinox as eqx
import jax
import jax.numpy as jnp
from legoesm.core.smooth import smoothstep_cubic
from legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice import PER_CM3, ge_ramp, le_ramp, mg2_ice_number_cap
from legoesm.atmosphere.physics.microphysics.cam6_hetfrz_classnuc import mg2_frozen_droplet_mass

from legoesm import constants
from legoesm.thermo import latent_heat_fusion, latent_heat_vaporization
from legoesm.thermo import saturation_specific_humidity as _saturation_specific_humidity
from legoesm.thermo import saturation_specific_humidity_goff_gratch as _qsat_water_goff_gratch
from legoesm.core.smooth import smooth_min, stable_div
from legoesm.thermo import saturation_specific_humidity_ice as _saturation_specific_humidity_ice
from legoesm.thermo import saturation_specific_humidity_ice_goff_gratch as _qsat_ice_goff_gratch
from legoesm.thermo import homogeneous_freezing_rh_factor as _homogeneous_freezing_rh_factor
from legoesm.thermo import (
    saturation_vapor_pressure_goff_gratch,
    saturation_vapor_pressure_ice_goff_gratch,
)
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    saturation_adjustment,
    saturation_adjustment_gsam,
    m2005_subsaturation_removal,
    effective_Nc,
    autoconversion_sb2001,
    autoconversion_kk2000,
    autoconversion_kk2000_cam6,
    KK2000_CAM6_QC_MAX,
    MG2_QRIC_MAX,
    MG2_QSMALL,
    mg2_absent_gradient_gate,
    mg2_number_floor,
    mg2_presence,
    mg2_frozen_rain_ice_fraction,
    mg2_size_bounded_nc,
    mg2_accrete_cloud_ice_snow,
    mg2_accrete_rain_snow,
    mg2_fall_speed_cap,
    mg2_rain_fall_speeds,
    mg2_cloud_sedimentation,
    mg2_instant_ice_melt_homog_freeze,
    mg2_droplet_number_readjust,
    mg2_phase_change_fraction,
    MG2_CAP_SHARPNESS,
    RAMP_WIDTH_PER_SHARPNESS,
    mg2_incloud_warm_rain_inputs,
    mg2_inprecip_rain,
    mg2_precip_frac,
    mg2_var_coef,
    self_collection_rain_mg2,
    rain_evaporation_mg2,
    accretion_sb2001,
    accretion_kk2000,
    self_collection_breakup,
    self_collection_breakup_sb2001,
    rain_freezing_bigg,
    rain_freezing_bigg_mg2,
    ice_autoconversion_mg2,
    mg2_ice_lambda_bounds,
    mg2_ice_sedimentation,
    mg2_ice_slope,
    mg2_limited_sink,
    mg2_qi_conservation_ratio,
    div_gated_tangent,
    mg2_snow_number_limiter,
    mg2_size_dist_liq,
    mg2_inprecip_snow,
    mg2_snow_slope,
    mg2_snow_fall_speeds,
    mg2_snow_self_aggregation,
    mg2_accrete_cloud_water_snow,
    mg2_secondary_ice_production,
    mg2_droplet_freezing,
    mg2_snow_vent_eps,
    mg2_bergeron_snow,
    mg2_ice_deposition_sublimation,
    mg2_deposition_limiter,
    mg2_snow_sublimation,
    mg2_instant_snow_melt,
    mg2_instant_widths,
    mg2_instant_rain_freeze,
    mg2_rain_size_dist,
    MG2_SNOWMELT_OFFSET_K,
    MG2_RAINFRZE_OFFSET_K,
    mg2_precip_sublimation_limiter,
    MG2_QSIC_MAX,
    snow_deposition_m2005,
    snow_riming_psacws,
    snow_melting_psmlt,
    snow_self_aggregation_nsagg,
    graupel_lamg,
    graupel_melting_pgmlt,
    graupel_riming_psacwg,
    graupel_deposition_prdg,
    graupel_rain_accretion_pracg,
    snow_to_graupel_pgsacw,
    rain_evaporation,
    rain_evaporation_m2005,
    safe_pow,
    donor_clamp_scale,
)
from legoesm.atmosphere.physics._shared import safe_divide
from legoesm.atmosphere.physics.microphysics.config import (
    CIRRUS_MIXED_PHASE_STANDINS,
    CIRRUS_NUMBER_CAPS,
    CIRRUS_NUCLEATION_SCHEMES,
    SED_CFL_SUBSTEPS_MAX_LIMIT,
    MorrisonConfig,
    resolve_unset_ice_snow_d_auto,
    resolve_warm_rain_scheme,
)
from legoesm.atmosphere.physics.microphysics.output import (
    HydrometeorState,
    MicrophysicsOutput,
    apply_sedimentation_poison,
    sedimentation_overflow_guard,
    sedimentation_tendency,
)


# --- fixed M2005 PSD / fall-speed / nucleation / transport constants ---
_RHO_FLOOR = 0.1                 # air-density floor in divisions [kg/m^3]
_FALL_RHO_EXP = 0.54             # (rho_su/rho)^0.54 fall-speed density correction (r/s/g)
_FALL_RHO_EXP_ICE = 0.35         # ice fall-speed density correction exponent
_VT_CAP_RAIN = 9.1               # rain fall-speed cap [m/s]
_VT_CAP_GRAUPEL = 20.0           # graupel fall-speed cap [m/s]
# Static cap on MG2-style sedimentation sub-steps per call: a loop bound for
# the fixed-shape AD-safe loop, not a tunable (MG2's count is unbounded).
# Required count = 1 + floor(max_k V dt/dz) with V INCLUDING the
# (rho_su/rho)^0.54 density multiplier the caps carry (dum ~0.94 in the
# surface layer, where dz is smallest).  ISA column (288 K surface), layer
# thickness from the coordinate tables (grids/vertical.py CAM6_L32_HYAI/HYBI:
# bottom interface hybi 0.9851 -> 1.49 kPa -> 126 m; an earlier "62 m" figure
# in this branch's history was an unverified guess):
#   CAM L32 (bottom layer 126 m), dt = 600 s (macmic N=3):
#       rain 9.1 m/s -> 41, graupel 20 m/s -> 90, snow/ice 1.2 m/s -> 6
#   CAM L32, dt = 1800 s (N=1 at the 1800 s cadence): rain 123, graupel 269
#   sigma-36 l30_trop_logstrat (bottom 281 m), dt = 112.5 s (production):
#       rain 4, graupel 8, snow/ice 1
# The count is sized from max(mass-, number-weighted) speed; in the default
# m2005_psd branch both carry the SAME caps (_VT_CAP_RAIN·dum,
# _VT_CAP_SNOW_ICE·dum, _VT_CAP_GRAUPEL·dum), so the numbers above bound it.
# The legacy bulk_qpower branch clips rain at _VT_CLIP_RAIN = 20 m/s without
# the density factor: 1 + 20·1800/126 = 286 at 1800 s (rain 96 at 600 s).
# A cold column (220 K surface) raises these ~13 % (CFL ~ T^-0.46).  256 holds
# every configured lane with >2x margin EXCEPT N=1 at 1800 s (graupel 269),
# which the required-count diagnostic / strict mode makes visible: when the
# cap binds the flux cap fires and the species falls slower than its terminal
# speed (mass conserved, transport wrong).  A NON-FINITE fall speed reports
# the int32 ceiling, so the strict gate fires on it too.
# ^ the DEFAULT of ``MorrisonConfig.sed_cfl_substeps_max``, which a deck sizes
# per lane; the loop cost is LINEAR in it (that field's comment has the
# measured milliseconds).  The hard ceiling of that field lives with the
# field, in ``microphysics.config.SED_CFL_SUBSTEPS_MAX_LIMIT``.
_SEDIMENTATION_SUBSTEPS_MAX = 256
_VT_CLIP_RAIN = 20.0             # rain fall-speed clip ceiling [m/s]
_VT_CLIP_FROZEN = 5.0            # snow/ice fall-speed clip ceiling [m/s]
_VT_CAP_SNOW_ICE = 1.2           # snow/ice-cap fall-speed factor [m/s]
_DV_PREFACTOR = 8.794e-5         # Hall-Pruppacher vapour diffusivity prefactor
_QSMALL = 1.0e-14                # SAM/M2005 negligible hydrometeor mass [kg/kg]
_DV_T_EXPONENT = 1.81
_COOPER_EXP_CAP = 80.0           # Cooper ice-nuclei exp argument cap
_NUC_T_THRESHOLD_K = 265.15      # heterogeneous ice-nucleation T threshold [K]
_NUC_RH_ICE_THRESHOLD = 1.08     # ice-nucleation RH_ice gate
_NUC_RH_LIQ_THRESHOLD = 0.999    # liquid-nucleation RH_liq gate
_MG2_OMSM = 1.0 - 1.0e-5           # MG2 limiter round-off margin omsm, micro_mg_utils.F90:117
# Gradient only: ice of which less than this fraction is left after the step is a small
# difference of two large numbers; it does not steer the ice number (end-of-step limits).
_ICE_LEFT_FRACTION = 0.1
_MG2_ACCRETION_VARCOEF_EXP = 1.15  # MG2 accrete_cloud_water_rain var_coef(relvar, 1.15), micro_mg_utils.F90:1317
# MG2 ice nucleation from naai (micro_mg2_0.F90:334, :1117-1118; microp_aero.F90:73)
_MG2_ICENUCT_OFFSET_K = 5.0        # icenuct = tmelt - 5
_MG2_ICENUC_RHI = 1.05             # relhum*esl/esi > 1.05
_MG2_MINCLD = 1.0e-4               # mincld
_CAM6_HETFRZ_T_MIN_K = 235.15      # hetfrz_classnuc_cam.F90:779 lower bound [K]
# MG2 hetfrz branch seed masses (micro_mg2_0.F90:177, :1448-1459; micro_mg_utils.F90:150)
_MG2_MI0_RADIUS_M = 1.0e-6          # mi0 = 4/3 pi rhoi (1 um)^3, deposition crystals

# MorrisonConfig fields with no counterpart in gSAM's satadj_liquid: under the
# sam flavour they must stay at their defaults (setting one raises).
_NO_GSAM_SATADJ_COUNTERPART = (
    "saturation_sharpness", "hard_saturation_adjustment",
    "hard_sat_adjust_threshold", "hard_sat_max_heating_K", "liquid_from_closure")


def _reject_fields_without_gsam_counterpart(config: MorrisonConfig) -> None:
    """Raise if a sam-flavour config sets a field gSAM's adjustment lacks."""
    bad = [f for f in _NO_GSAM_SATADJ_COUNTERPART
           if getattr(config, f) != MorrisonConfig._field_defaults[f]]
    if bad:
        raise ValueError(
            f"morrison_flavor='sam' runs gSAM's liquid saturation adjustment "
            f"(satadj_liquid), which has no counterpart for {bad}; leave them "
            f"at their defaults "
            f"({ {f: MorrisonConfig._field_defaults[f] for f in bad} }).")


# MorrisonConfig fields read only by the former "seifert_beheng" proxy rates;
# SB2001 as gSAM runs it has no counterpart for them.
_SB_PROXY_FIELDS = ("k_au", "x_star", "k_ac", "autoconversion_sharpness")


def _reject_sb_proxy_fields(config: MorrisonConfig) -> None:
    """Raise if ``warm_rain_scheme="seifert_beheng"`` sets a proxy coefficient."""
    bad = []
    for f in _SB_PROXY_FIELDS:
        try:    # a traced (trained) value is never "the default"
            differs = bool(getattr(config, f) != MorrisonConfig._field_defaults[f])
        except jax.errors.ConcretizationTypeError:
            differs = True
        if differs:
            bad.append(f)
    if bad:
        raise ValueError(
            "warm_rain_scheme='seifert_beheng' runs SB2001 as gSAM M2005 runs "
            f"it, which has no counterpart for {bad}; leave them at their "
            "defaults.")


def _gsam_small_removal(T, q_v, hyd, p_full, config):
    """:func:`_warm_rain.m2005_subsaturation_removal` on a HydrometeorState
    (liquid q_r, q_c; frozen q_i, q_s, q_g in gSAM's order); each removed
    species' number scales by ``1 - w`` (N_c is specified in sam, untouched)."""
    T, q_v, (q_r, q_c), (q_i, q_s, q_g), (w_r, _), (w_i, w_s, w_g) = (
        m2005_subsaturation_removal(
            T, q_v, _saturation_specific_humidity(T, p_full),
            _saturation_specific_humidity_ice(T, p_full),
            (hyd.q_r, hyd.q_c), (hyd.q_i, hyd.q_s, hyd.q_g),
            rh_sharpness=config.gsam_small_removal_rh_sharpness,
            q_sharpness=config.gsam_small_removal_q_sharpness))
    scale = lambda n, w: None if n is None else n * (1.0 - w)  # noqa: E731
    return T, q_v, hyd._replace(
        q_r=q_r, q_c=q_c, q_i=q_i, q_s=q_s, q_g=q_g, N_r=scale(hyd.N_r, w_r),
        N_i=scale(hyd.N_i, w_i), N_s=scale(hyd.N_s, w_s), N_g=scale(hyd.N_g, w_g))


def resolve_morrison_flavor(config: MorrisonConfig) -> MorrisonConfig:
    """Resolve ``morrison_flavor`` into the concrete parameter set.

    ``"sam"`` returns ``config`` unchanged (the SAM/gSAM M2005 defaults already
    in ``MorrisonConfig``). ``"mg"`` overrides the parameters where E3SM/CESM
    Morrison-Gettelman (micro_mg_utils.F90) differs from SAM:

    =====================  ============  =============
    field                  SAM           MG
    =====================  ============  =============
    ``lami_max``           1/1 µm        1/10 µm  (LAMMAXI; bounds ice number)
    ``snow_aggregation_eii`` 0.1         0.5      (eii; ice→snow & snow self-agg)
    ``rho_snow``           100 kg/m³     250      (rhosn)
    ``fall_b_i``           0.865         1.0      (bi)
    ``ice_to_snow_scheme`` m2005_autoconv mg_ferrier (180-s Ferrier prci; only
                           when unset, None: mg refuses another value)
    ``lamr_min``           1/2800 µm     1/500 µm (lam_bnd_rain, :169)
    ``rain_selfcoll_scheme`` sb2001      mg2      (Beheng -8 nr qr rho, :1359;
                                                  only replaces the sb2001
                                                  default, see below)
    ``ice_snow_d_auto``    250 µm        500 µm   (only when unset, None)
    =====================  ============  =============

    The rain rows are CAM6 MG2 (cam_cesm2_1_rel_60 micro_mg_utils.F90).
    An unset ``warm_rain_scheme`` resolves by flavour
    (``resolve_warm_rain_scheme``: mg -> ``kk2000_cam6``, sam -> ``kk2000``);
    an explicit one is kept.  Ice deposition (``m2005``) is unchanged.
    """
    config = resolve_unset_ice_snow_d_auto(config)
    config = config._replace(warm_rain_scheme=resolve_warm_rain_scheme(config))
    if config.morrison_flavor == "mg":
        if config.ice_to_snow_scheme not in (None, "mg_ferrier"):
            raise ValueError(
                f"ice_to_snow_scheme={config.ice_to_snow_scheme!r} under "
                "morrison_flavor='mg', which sets 'mg_ferrier'; leave it unset or "
                "select morrison_flavor='sam'.")
        # Self-collection: the mg set replaces the SAM DEFAULT ("sb2001") by
        # MG2's Beheng form; any other selection ("legacy", "mg2", or a typo
        # that the dispatcher must reject) is left as the caller set it.
        selfcoll = ("mg2" if config.rain_selfcoll_scheme == "sb2001"
                    else config.rain_selfcoll_scheme)
        return config._replace(
            lami_max=1.0 / 10.0e-6,  # coeff-ok: max ice slope (1/10um)
            snow_aggregation_eii=0.5,
            rho_snow=250.0,  # coeff-ok: snow bulk density default [kg/m^3]
            fall_b_i=1.0,
            ice_to_snow_scheme="mg_ferrier",
            lamr_min=1.0 / 500.0e-6,  # coeff-ok: MG2 lam_bnd_rain(1), micro_mg_utils.F90:169
            rain_selfcoll_scheme=selfcoll,
        )
    elif config.morrison_flavor == "sam":
        if config.ice_to_snow_scheme is None:
            return config._replace(ice_to_snow_scheme="m2005_autoconv")
        return config
    raise ValueError(
        f"Unknown morrison_flavor: {config.morrison_flavor!r}; "
        f"choose 'mg' (global default) or 'sam' (CRM)."
    )


def _cam6_ice_choices(config: MorrisonConfig) -> tuple:
    """(ok, message) pairs: the ice choices CAM6 MG2 mode's ported CAM ice
    processes stand in for (user decisions 2026-10-21 7a, 11a; S10.6b 2a)."""
    return (
        (config.ice_to_snow_scheme == "mg_ferrier", 'ice_to_snow_scheme="mg_ferrier"'),
        (config.wbf_scheme == "emergent", 'wbf_scheme="emergent"'),
        (config.ice_deposition_scheme == "m2005", 'ice_deposition_scheme="m2005"'),
    )


__physics_contract__ = {
    "summary": (
        "Morrison, Curry & Khvorostyanov (2005) double-moment ice+liquid "
        "microphysics: extends two-moment warm rain with ice nucleation, "
        "deposition/sublimation, riming, melting and snow, with mass+number "
        "prognostic and sedimentation to surface precipitation."
    ),
    "inputs": {
        "T": "K", "q_v": "kg/kg", "hydrometeors.q_c": "kg/kg",
        "hydrometeors.q_r": "kg/kg", "hydrometeors.q_i": "kg/kg",
        "hydrometeors.q_s": "kg/kg", "p_full": "Pa", "rho": "kg/m^3",
        "dz": "m", "dt": "s",
    },
    "outputs": {
        "dT_dt": "K/s", "dq_v_dt": "kg/kg/s", "dq_c_dt": "kg/kg/s",
        "dq_r_dt": "kg/kg/s", "dq_i_dt": "kg/kg/s", "dq_s_dt": "kg/kg/s",
        "dN_c_dt": "1/(m^3 s)", "dN_r_dt": "1/(m^3 s)", "dN_i_dt": "1/(kg s)",
        "precipitation": "kg/m^2/s",
    },
    "sign_convention": (
        "z up; surface at [:, -1]. Latent heating dT_dt uses L_v (vapour<->"
        "liquid), L_s (vapour<->ice deposition/sublimation) and L_f (freezing/"
        "melting), consistent with each phase-change rate. Water is "
        "redistributed among vapour/cloud/rain/ice/snow; SURFACE PRECIPITATION "
        "(rain+snow melt, >= 0) removes water, so column moisture is NOT "
        "conserved -- no contract-level conservation is claimed. Masses and "
        "numbers stay >= 0."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": "Morrison, Curry & Khvorostyanov (2005), J. Atmos. Sci. 62, 1665-1677",
    "idealized_test": (
        "tests/unit/test_physics_microphysics.py + tests/unit/"
        "test_rce_ice_microphysics.py — a cold supersaturated column nucleates "
        "ice with L_s heating; riming/melting move mass between phases; snow + "
        "rain reach the surface; all masses/numbers >= 0."
    ),
}


def mg2_qsfm(T, q_v, q_sat, qsatfac_ramp, freeze_ramp_K):
    """CAM6 MG2 ``qsfm`` from the ramp term of qsatfac.

    cldfrc2m.F90:1116-1117 ``qsatfac = max(min(qv/qs, 1), ramp)`` with ``qs``
    CAM's ``qsat_water``, the same curve as MG2's ``qvl`` (here ``q_sat``);
    micro_mg2_0.F90:880 ``qsfm = qsatfac``, applied only below tmelt
    (:911-928), so 1 at and above T_freeze.

    KNOWN DIFFERENCE (RULE 5): MG2's switch at T_freeze is a jump in qsfm
    wherever qsatfac < 1; here ``qsfm = 1 + s (qsatfac - 1)`` with ``s`` a C1
    smoothstep from 0 at T_freeze to 1 at ``T_freeze - freeze_ramp_K``
    (``MorrisonConfig.qsfm_freeze_ramp_K``, default 0.1 K); 0 = MG2's hard
    switch.  Only the 0.1 K just below freezing differs from MG2.
    """
    qsatfac = jnp.maximum(jnp.minimum(q_v / q_sat, 1.0), qsatfac_ramp)
    if freeze_ramp_K <= 0.0:
        return jnp.where(T >= constants.T_freeze, 1.0, qsatfac)
    s = smoothstep_cubic((constants.T_freeze - T) / freeze_ramp_K)
    return 1.0 + s * (qsatfac - 1.0)


def morrison_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt: float,
    config: MorrisonConfig = MorrisonConfig(),
    cloud_fraction: jax.Array | None = None,
    relvar: jax.Array | None = None,
    npccn: jax.Array | None = None,
    qsatfac_ramp: jax.Array | None = None,
    naai: jax.Array | None = None,
    nacon: jax.Array | None = None,
    hetfrz: tuple | None = None,
) -> MicrophysicsOutput:
    """Compute Morrison double-moment microphysics tendencies.

    Parameters
    ----------
    T, q_v, hydrometeors, p_full, p_half, rho, dz, dt, config
        Same interface as all microphysics backends.
    cloud_fraction
        Stratiform cloud fraction ``(ncol, nlev)`` (CLUBB's, MG2 ``liqcldf``);
        required by, and read only under, ``config.warm_rain_incloud``.
    relvar
        Per-cell CAM6 relative cloud-water variance ``(ncol, nlev)`` from CLUBB
        (``clubb_intr.F90:2425``), read only by ``warm_rain_scheme="kk2000_cam6"``;
        ``None`` uses the constant ``config.kk2000_cam6_relvar``.  Required under
        ``config.prognostic_droplet_number``.
    npccn
        CAM6 droplet-activation tendency ``(ncol, nlev)`` per VOLUME
        [1/(m^3 s)] (the caller converts CAM6 microp_aero's per-kg npccn with
        this call's ``rho``); required by, and accepted only under,
        ``config.prognostic_droplet_number``.
    qsatfac_ramp
        The ramp term ``(1 - aist)*rhmini + aist*rhmaxi`` of CAM6's sub-grid
        saturation factor ``(ncol, nlev)`` [1] (cldfrc2m.F90:1116-1117,
        ``CloudConfig.cam6_do_subgrid_growth``).  MG2 mode only.  The scheme
        completes it into qsfm with :func:`mg2_qsfm` on its own liquid curve;
        below T_freeze qsfm scales the liquid and ice saturation humidity
        every MG2 kernel reads, exactly as micro_mg2_0.F90:922-927 scales
        qvl/qvi (rain evaporation, snow sublimation, Bergeron, ice
        deposition/sublimation and its limiter).  None = qsfm = 1.
    naai
        CAM6 activated ice number ``(ncol, nlev)`` [1/kg] (nucleate_ice_cam_calc,
        :func:`legoesm.atmosphere.physics.microphysics.cam6_nucleate_ice.cam6_naai`);
        required by, and accepted only under, ``config.cirrus_nucleation ==
        "cam6_liu_penner"``.
    nacon
        CAM bulk-aerosol contact nuclei ``(4, ncol, nlev)`` [1/m^3]: the dust
        number of bins 1-4 with bin 1 zero (microp_aero.F90 bulk branch), for
        MG2 contact freezing; required by, and accepted only under,
        ``config.cirrus_mixed_phase_standin == "cam6_bulk"``.
    hetfrz
        CAM6 CMIP6 classical-nucleation freezing rates ``(frzimm, frzcnt,
        frzdep)``, each ``(ncol, nlev)`` [1/cm^3/s]
        (:func:`legoesm.atmosphere.physics.microphysics.cam6_hetfrz_classnuc.cam6_hetfrz_rates`);
        required by, and accepted only under,
        ``config.cirrus_mixed_phase_standin == "cam6_hetfrz"``.

    Returns
    -------
    MicrophysicsOutput
    """
    # Resolve the SAM/MG flavor into concrete parameters (static Python branch
    # on the config string — no traced control flow).
    config = resolve_morrison_flavor(config)
    # Gradient only, forward bitwise: here, so that every grid's wrapper has it.
    # Each field is keyed on the mass of its species: N_g and qgl (liquid on graupel) on q_g;
    # the aerosol numbers belong to no species.
    hydrometeors = hydrometeors._replace(**{
        k: mg2_absent_gradient_gate(
            v, getattr(hydrometeors, "q_" + k.replace("_", "")[1]), mg2_number_floor(k))
        for k, v in hydrometeors._asdict().items() if v is not None and k not in ("nwfa", "nifa")})
    ncol, nlev = T.shape
    _prog_nc = bool(getattr(config, "prognostic_droplet_number", False))
    # RULE 5 widths of MG2's early droplet size reset (micro_mg2_0.F90:1296),
    # every call site, both droplet-number paths; 0 = MG2's hard clip.
    _early_reset_w = dict(number_cap_log_width=config.mg2_drop_early_reset_log_width,
                          slope_log_width=config.mg2_drop_early_reset_log_width)
    # Droplet-number budget publication (``MicrophysicsOutput.nc_budget``):
    # the same static switch as ``qc_budget``, MG2 prognostic number only.
    _nc_pub = _prog_nc and bool(getattr(config, "publish_qc_budget", False))
    # CAM6 MG2 with a SPECIFIED droplet number (nccons=.true.) still sediments
    # cloud water (micro_mg2_0.F90:2056-2377), its fall speeds taken from the
    # constant number (:2074-2076).  Static config; checked at start-up.
    _sed_spec = bool(getattr(config, "specified_nc_droplet_sedimentation", False))
    if _sed_spec:
        _bad = [msg for ok, msg in (
            (config.warm_rain_incloud, "warm_rain_incloud=True"),
            (not _prog_nc, "prognostic_droplet_number=False"),
            (not getattr(config, "predict_Nc", False), "predict_Nc=False"),
        ) if not ok]
        if _bad:
            raise ValueError("MorrisonConfig.specified_nc_droplet_sedimentation=True "
                             "needs " + ", ".join(_bad) + ".")
    if _prog_nc:
        # Start-up guards (static config; user decisions 2026-10-19 2a, Q-I/10a,
        # Q-B 3a, 18a; 2026-10-20 Q4): CAM6 MG2 droplet number lives only on the MG2 warm-rain
        # path and replaces both other droplet-number modes.
        _bad = [msg for ok, msg in (
            (config.warm_rain_incloud, "warm_rain_incloud=True"),
            (config.warm_rain_scheme == "kk2000_cam6", 'warm_rain_scheme="kk2000_cam6"'),
            (not getattr(config, "predict_Nc", False), "predict_Nc=False"),
            (not getattr(config, "nc_from_aerosol", False), "nc_from_aerosol=False"),
            (config.liquid_from_closure, "liquid_from_closure=True"),
            (relvar is not None and jnp.shape(relvar) == T.shape,
             f"CLUBB's per-cell relvar passed as relvar= with shape {T.shape}"),
            (npccn is not None and jnp.shape(npccn) == T.shape,
             f"the activation tendency passed as npccn= with shape {T.shape}"),
            (hydrometeors.N_s is not None,
             "a prognostic snow number (MG2's instant snow melt, user decision 1a)"),
        ) + _cam6_ice_choices(config) if not ok]
        if _bad:
            raise ValueError("MorrisonConfig.prognostic_droplet_number=True needs "
                             + ", ".join(_bad) + ".")
    elif npccn is not None:
        # user decision 2026-10-20: inputs the switch-off path never reads are refused
        raise ValueError("npccn= is read only under "
                         "MorrisonConfig.prognostic_droplet_number=True.")
    _cirrus = getattr(config, "cirrus_nucleation", "fixed")
    if _cirrus not in CIRRUS_NUCLEATION_SCHEMES:
        raise ValueError(f"MorrisonConfig.cirrus_nucleation={_cirrus!r}; choose one of "
                         f"{CIRRUS_NUCLEATION_SCHEMES}.")
    _cirrus_lp = _cirrus == "cam6_liu_penner"
    _standin = getattr(config, "cirrus_mixed_phase_standin", "cooper")
    if _standin not in CIRRUS_MIXED_PHASE_STANDINS:
        raise ValueError(f"MorrisonConfig.cirrus_mixed_phase_standin={_standin!r}; choose one "
                         f"of {CIRRUS_MIXED_PHASE_STANDINS}.")
    _ni_cap = getattr(config, "cirrus_number_cap", "none")
    if _ni_cap not in CIRRUS_NUMBER_CAPS:
        raise ValueError(f"MorrisonConfig.cirrus_number_cap={_ni_cap!r}; choose one "
                         f"of {CIRRUS_NUMBER_CAPS}.")
    if _ni_cap != "none" and not _cirrus_lp:
        raise ValueError('MorrisonConfig.cirrus_number_cap is read only under '
                         'cirrus_nucleation="cam6_liu_penner".')
    if _standin != "cooper" and not _cirrus_lp:
        raise ValueError('MorrisonConfig.cirrus_mixed_phase_standin is read only under '
                         'cirrus_nucleation="cam6_liu_penner".')
    _bulk_frz = _standin == "cam6_bulk"
    if _bulk_frz:
        _bad = [msg for ok, msg in (
            (_prog_nc, "prognostic_droplet_number=True"),
            (bool(config.warm_rain_incloud) and hydrometeors.N_s is not None,
             "the MG2 snow mode (warm_rain_incloud=True, prognostic snow number)"),
            (config.warm_rain_scheme == "kk2000_cam6", 'warm_rain_scheme="kk2000_cam6"'),
            (nacon is not None and jnp.shape(nacon) == (4,) + T.shape,
             f"the contact nuclei passed as nacon= with shape {(4,) + T.shape}"),
        ) if not ok]
        if _bad:
            raise ValueError('MorrisonConfig.cirrus_mixed_phase_standin="cam6_bulk" needs '
                             + ", ".join(_bad) + ".")
    elif nacon is not None:
        raise ValueError('nacon= is read only under MorrisonConfig.cirrus_mixed_phase_standin='
                         '"cam6_bulk".')
    _hetfrz = _standin == "cam6_hetfrz"
    if _hetfrz:
        _bad = [msg for ok, msg in (
            (_prog_nc, "prognostic_droplet_number=True"),
            (bool(config.warm_rain_incloud) and hydrometeors.N_s is not None,
             "the MG2 snow mode (warm_rain_incloud=True, prognostic snow number)"),
            (config.warm_rain_scheme == "kk2000_cam6", 'warm_rain_scheme="kk2000_cam6"'),
            (hetfrz is not None and len(hetfrz) == 3
             and all(jnp.shape(x) == T.shape for x in hetfrz),
             f"the CNT rates passed as hetfrz=(frzimm, frzcnt, frzdep), each of shape {T.shape}"),
        ) if not ok]
        if _bad:
            raise ValueError('MorrisonConfig.cirrus_mixed_phase_standin="cam6_hetfrz" needs '
                             + ", ".join(_bad) + ".")
    elif hetfrz is not None:
        raise ValueError('hetfrz= is read only under MorrisonConfig.cirrus_mixed_phase_standin='
                         '"cam6_hetfrz".')
    if _cirrus_lp:
        _bad = [msg for ok, msg in (
            (config.homogeneous_ice_nucleation, "homogeneous_ice_nucleation=True"),
            (config.warm_rain_incloud, "warm_rain_incloud=True (MG2's ice cloud fraction)"),
            (cloud_fraction is not None, "the cloud fraction passed as cloud_fraction="),
            (naai is not None and jnp.shape(naai) == T.shape,
             f"the activated ice number passed as naai= with shape {T.shape}"),
        ) if not ok]
        if _bad:
            raise ValueError('MorrisonConfig.cirrus_nucleation="cam6_liu_penner" needs '
                             + ", ".join(_bad) + ".")
    elif naai is not None:
        raise ValueError('naai= is read only under MorrisonConfig.cirrus_nucleation='
                         '"cam6_liu_penner".')
    # sam flavour: gSAM's micro_proc puts the state on the liquid saturation
    # curve (satadj_liquid, condensing OR evaporating cloud) BEFORE the M2005
    # process rates (microphysics.f90:743), so every rate below sees the
    # adjusted state and the scheme's own smooth condensation is off.  The
    # adjustment increment is added to the returned tendencies at the end.
    gsam_satadj = config.morrison_flavor == "sam"
    q_g_entry, N_g_entry = hydrometeors.q_g, hydrometeors.N_g
    if gsam_satadj:
        _reject_fields_without_gsam_counterpart(config)
        T_in, q_v_in, q_c_in, hyd0 = T, q_v, hydrometeors.q_c, hydrometeors
        T, q_v, q_c_adj = saturation_adjustment_gsam(
            T, q_v, hydrometeors.q_c, p_full,
            excess_sharpness=config.gsam_satadj_excess_sharpness,
            qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
            p_min_width_pa=config.gsam_satadj_p_min_width_pa)
        hydrometeors = hydrometeors._replace(q_c=q_c_adj)
        hyd_in = hydrometeors
        T_sa, q_v_sa = T, q_v
        # then gSAM M2005's sub-saturation small-condensate removal
        # (module_mp_graupel.f90:1453-1488), on the adjusted state.
        T, q_v, hydrometeors = _gsam_small_removal(
            T, q_v, hydrometeors, p_full, config)
    q_c = hydrometeors.q_c
    q_r = hydrometeors.q_r
    q_i = hydrometeors.q_i
    q_s = hydrometeors.q_s
    q_g = hydrometeors.q_g
    N_c = hydrometeors.N_c
    N_r = hydrometeors.N_r
    N_i = hydrometeors.N_i
    # Optional prognostic snow number [1/kg] (per-mass). None ⇒ single-moment
    # snow (bulk fall speed, no snow-number budget); an array ⇒ double-moment
    # snow (PSD slope LAMS, PSD fall speed UMS/UNS, snow-number budget).
    N_s = hydrometeors.N_s
    snow_double_moment = N_s is not None
    # Optional prognostic graupel number [1/kg] (per-mass). None ⇒ single-moment
    # graupel (fixed intercept N0G); an array ⇒ double-moment graupel (PSD slope
    # LAMG from N_g, number budget). Requires do_graupel.
    N_g = hydrometeors.N_g
    graupel_double_moment = (N_g is not None) and config.do_graupel
    N_g_arg = N_g if graupel_double_moment else None
    # CAM6 MG2 two-moment SNOW: the CAM6 MG2 mode (warm_rain_incloud) with a
    # prognostic snow number.  Snow then follows micro_mg2_0 (cam_cesm2_1_rel_60
    # a03b84b7): in-precip PSD, riming accrete_cloud_water_snow, Bergeron onto
    # snow, clear-air sublimation, self-aggregation, instantaneous melting above
    # T_freeze + 2 K (before the processes and after sedimentation), the MG2
    # snow mass/number limiters, post-source sedimentation at the MG2 fall
    # speeds and the final number re-adjustment.  MG2 has no graupel, no SAM
    # PSMLT/NSUBS/PGSACW and its Cooper-like nucleation does not count snow, so
    # those SAM double-moment pieces stay off in this mode.
    snow_number_limiter_skipped = None
    mg2_snow = bool(config.warm_rain_incloud) and snow_double_moment
    if qsatfac_ramp is not None and not (
            mg2_snow and jnp.shape(qsatfac_ramp) == T.shape):
        raise ValueError(
            "qsatfac_ramp= (CAM6 do_subgrid_growth) is read only in MG2 mode "
            "(warm_rain_incloud=True with a prognostic snow number) and needs "
            f"shape {T.shape}; got mg2_snow={mg2_snow}, shape "
            f"{jnp.shape(qsatfac_ramp)}.")
    # MG2 has no graupel; in MG2 mode do_graupel still selects it (user decision
    # 2026-10-21 item 14a): with do_graupel=False frozen rain follows MG2
    # (snow, or cloud ice), with do_graupel=True the graupel paths stay on.
    mg2_route = mg2_snow and not config.do_graupel
    # CAM6 mode runs the ported CAM ice processes; a configured ice choice they
    # would override is refused, droplet-number switch on or off (user
    # decision 2026-10-24, 2b, superseding 2026-10-22 2a's silent replacement).
    if mg2_snow and not _prog_nc:
        _bad = [msg for ok, msg in _cam6_ice_choices(config) if not ok]
        if _bad:
            raise ValueError("CAM6 MG2 mode (warm_rain_incloud=True with a prognostic "
                             "snow number) needs " + ", ".join(_bad) + ".")
    _ice_to_snow = config.ice_to_snow_scheme
    if mg2_snow:
        # micro_mg2_0.F90:1147-1169: snow above T_freeze + 2 K melts to rain
        # INSTANTANEOUSLY on the state every process then sees (T itself is
        # left alone; the cooling goes into the tendency).  The originals are
        # kept so the final tendencies are relative to the input state
        # (MG2's "re-apply snow melting", :2024-2040).
        q_s0, N_s0, q_r0, N_r0 = q_s, N_s, q_r, N_r
        if config.do_snow_melting:
            minstsm, ninstsm = mg2_instant_snow_melt(T, q_s, N_s, mg2_instant_widths(config)[0])
        else:
            minstsm = ninstsm = jnp.zeros_like(q_s)
        # MG2 enters only cells above snowmelt with snow (micro_mg2_0.F90:
        # 1149-1150); its max(., 0) touches those cells alone, so a slightly
        # negative pool elsewhere is left as it is.
        _fired = (T > constants.T_freeze + MG2_SNOWMELT_OFFSET_K) & (q_s > 0.0)
        q_s = jnp.where(_fired, jnp.maximum(q_s - minstsm, 0.0), q_s)
        N_s = jnp.where(_fired, jnp.maximum(N_s - ninstsm, 0.0), N_s)
        q_r = jnp.where(_fired, jnp.maximum(q_r + minstsm, 0.0), q_r)
        N_r = jnp.where(_fired, jnp.maximum(N_r + ninstsm * rho, 0.0), N_r)   # per volume
        # micro_mg2_0.F90:1182-1212, after the snow melt above: rain below
        # rainfrze = T_freeze - 40 K freezes INSTANTANEOUSLY, heat-limited so it
        # cannot warm the air above rainfrze, all of it to snow, on the input
        # temperature (the heating goes into the tendency, below).  Same
        # switch-on width and fixed threshold as the post-sedimentation freezing.
        minstrf, ninstrf = mg2_instant_rain_freeze(T, q_r, N_r / rho, mg2_instant_widths(config)[1])
        _frz_fired = (T < constants.T_freeze - MG2_RAINFRZE_OFFSET_K) & (q_r > 0.0)
        _q_r_prefrz = q_r
        q_r = jnp.where(_frz_fired, jnp.maximum(q_r - minstrf, 0.0), q_r)
        N_r = jnp.where(_frz_fired, jnp.maximum(N_r - ninstrf * rho, 0.0), N_r)   # per volume
        q_s = jnp.where(_frz_fired, jnp.maximum(q_s + minstrf, 0.0), q_s)
        N_s = jnp.where(_frz_fired, jnp.maximum(N_s + ninstrf, 0.0), N_s)
        # the rain loss, which all goes to snow (MG2 has no ice branch here)
        _prefrz = jnp.where(_frz_fired, _q_r_prefrz - q_r, 0.0)
    sharpness = config.saturation_sharpness
    # Saturation curves: the CAM6 MG2 mode uses MG2's own qsat_water/qsat_ice,
    # CAM's Goff-Gratch (micro_mg2_0.F90:113-115, :909-916); other modes keep
    # the shared Tetens / Clausius-Clapeyron curves.  Static Python gate.
    if config.warm_rain_incloud:
        qsat_water_fn = functools.partial(_qsat_water_goff_gratch,
                                          cap_sharpness=config.cam_qsat_cap_sharpness)
        qsat_ice_fn = functools.partial(_qsat_ice_goff_gratch,
                                        cap_sharpness=config.cam_qsat_cap_sharpness)
    else:
        qsat_water_fn = _saturation_specific_humidity
        qsat_ice_fn = _saturation_specific_humidity_ice

    if _prog_nc:
        # MG2 activation pre-apply (micro_mg2_0.F90:1088-1095): every rate and
        # the number limiter see nc + npccn*dt where there is cloud water; the
        # tendency re-applies npccn everywhere at the end (:2019-2022).
        _on = mg2_presence(q_c, config.mg2_presence_ramp_top)
        N_c_act = _on * jnp.maximum(N_c + npccn * dt, 0.0) + (1.0 - _on) * N_c
        # MG2 ncic = max(nc/lcldm, 0) (micro_mg2_0.F90:1224-1236): the raw
        # prognostic number, no Nc_0 fallback.
        N_c_eff = jnp.maximum(N_c_act, 0.0)
    else:
        N_c_eff = effective_Nc(
            N_c, config.Nc_0,
            predict_Nc=getattr(config, "predict_Nc", False),
            nc_specified_field=getattr(config, "nc_from_aerosol", False),
        )

    # === WARM RAIN (shared Seifert-Beheng helpers) ===
    # Pass ``q_c`` so the evaporation branch (negative ``condensation``)
    # is donor-clamped: evaporation cannot drive ``q_c`` below zero in
    # subsaturated clear air.  See _warm_rain.saturation_adjustment.
    condensation, q_sat = saturation_adjustment(
        T, q_v, p_full, dt, sharpness, q_c=q_c,
        hard_adjust=config.hard_saturation_adjustment,
        hard_threshold=config.hard_sat_adjust_threshold,
        hard_max_heating_K=config.hard_sat_max_heating_K,
        sat_fn=qsat_water_fn,
        l_v=latent_heat_vaporization(constants.T_freeze),  # = L_v, the host's heating
    )
    # CAM6 arrangement: when the turbulence closure already diagnosed this
    # layer's cloud liquid and handed it to the host, MG2 carries NO
    # vapour<->liquid saturation adjustment at all: the only qctend writes in
    # micro_mg2_0.F90 are the process sinks, droplet sedimentation, ice melt
    # (:2634), homogeneous freezing (:2680) and the residual supersaturation
    # removal (:2688-2730), which micro_mg_cam.F90:668-672 switches off under
    # CLUBB (allow_sed_supersat=.false.).  So BOTH branches go: the positive
    # (condensation) branch and the negative (cloud-water evaporation) branch
    # (user decision 2026-10-19, oracle audit tier 1).  The negative branch
    # existed only through the smoothing tail (exactly 0 at the hard limit)
    # and, at the production saturation_sharpness, removed up to 29 % of q_c
    # per 600 s step.  NOTE: with ``wbf_scheme="emergent"`` that branch was
    # also this scheme's only in-microphysics WBF liquid sink; under
    # liquid_from_closure the liquid response to ice deposition now comes only
    # from the closure's next liquid diagnosis (or an explicit wbf_scheme).
    #
    # ``q_sat`` is untouched -- rain evaporation, the sub-grid cloud-fraction
    # closure and the ice branch all still read it.  Static Python gate on a
    # config bool, the documented feature-gating exception to ``jnp.where``.
    if config.liquid_from_closure or gsam_satadj:
        condensation = jnp.zeros_like(condensation)
    # Sub-grid in-cloud closure (Morrison & Gettelman 2008): evaluate the
    # warm-rain rates on the IN-CLOUD water q_c/cf and scale back by cf, so the
    # non-linear KK2000/SB rates see the (higher) in-cloud concentration rather
    # than the grid-mean.  cf is the Sundqvist √-form from the local RH, floored
    # for AD/numeric safety.  When disabled, cf_eff=1 ⇒ identity (grid-mean).
    N_c_ic = N_c_eff
    if config.warm_rain_incloud:
        # CAM6 MG2: warm-rain rates on the IN-CLOUD state from the closure's
        # cloud fraction, scaled back by lcldm (mg2_incloud_warm_rain_inputs).
        if cloud_fraction is None:
            raise ValueError(
                "MorrisonConfig.warm_rain_incloud=True needs the stratiform "
                "cloud fraction (CLUBB's) passed as cloud_fraction; this call "
                "path supplies none.")
        if config.subgrid_autoconversion:
            raise ValueError(
                "warm_rain_incloud and subgrid_autoconversion are two cloud-"
                "fraction sources for the same in-cloud closure; enable one.")
        # MG2 precipitation fraction ('in_cloud' method under CLUBB).
        precip_frac = mg2_precip_frac(cloud_fraction, q_c, q_i)
        q_c_ic, q_r_ic, N_c_ic, cf_eff = mg2_incloud_warm_rain_inputs(
            q_c, q_r, N_c_eff, cloud_fraction,
            rescale_nc=getattr(config, "predict_Nc", False) or _prog_nc,
            precip_frac=precip_frac)
    elif getattr(config, "subgrid_autoconversion", False):
        RH = q_v / jnp.maximum(q_sat, 1.0e-10)
        arg = (1.0 - RH) / max(1.0 - config.subgrid_rh_crit, 1.0e-6)
        arg_safe = jnp.where(arg > 0.0, arg, 1.0)
        cf_sg = jnp.where(arg > 0.0, 1.0 - jnp.sqrt(arg_safe), 1.0)
        cf_eff = jnp.clip(cf_sg, config.subgrid_cf_min, 1.0)
        q_c_ic = q_c / cf_eff
        q_r_ic = q_r / cf_eff
    else:
        cf_eff = jnp.ones_like(q_c)
        q_c_ic = q_c / cf_eff
        q_r_ic = q_r / cf_eff
    if not config.warm_rain_incloud:
        # No cloud fraction on these paths: MG2's in-precip quantities reduce
        # to the grid mean (precip_frac = cldm = 1).
        precip_frac = jnp.ones_like(q_c)
    else:
        # MG2 in-cloud ice (qiic, micro_mg2_0.F90:1238-1249; icldm = lcldm here)
        q_iic = jnp.where(q_i >= MG2_QSMALL,
                          jnp.minimum(q_i / cf_eff, KK2000_CAM6_QC_MAX), 0.0)
    if mg2_snow:
        # MG2 in-precip snow, provisional fall speeds and the snow
        # diffusion/ventilation eps shared by Bergeron and sublimation.
        q_sic, N_sic, lams_ic, n0s_ic = mg2_inprecip_snow(
            q_s, N_s, precip_frac, config)
        _, uns_ic = mg2_snow_fall_speeds(lams_ic, rho, config)
        eps_s, mu_air = mg2_snow_vent_eps(n0s_ic, lams_ic, T, p_full, rho,
                                          config)
    # Warm-rain autoconversion + accretion (law resolved above). KK2000 is the SAM
    # M2005 oracle scheme; Seifert-Beheng retained for back-compat.
    if config.warm_rain_scheme == "kk2000":
        dq_c_au, dN_r_au, x_c = autoconversion_kk2000(
            q_c_ic, N_c_ic, rho, dt, fact=config.autocon_fact)
        dq_c_au = dq_c_au * cf_eff
        dN_r_au = dN_r_au * cf_eff
        dq_c_ac = accretion_kk2000(
            q_c_ic, q_r_ic, fact=config.accre_enhan_fact) * cf_eff
    elif config.warm_rain_scheme == "kk2000_cam6":
        _relvar = config.kk2000_cam6_relvar if relvar is None else relvar
        # CAM6 MG2 autoconversion law.  Accretion is KK2000 on the same
        # 5e-3-capped in-cloud water CAM6 uses for every liquid process
        # (micro_mg2_0.F90:1226) times MG2's sub-grid variance factor
        # accre_enhan*var_coef(relvar, 1.15) (accrete_cloud_water_rain,
        # micro_mg_utils.F90:1316-1328).
        # Under prognostic_droplet_number: no 1 m^-3 number floor (exact CAM6, Q-I).
        if _prog_nc:
            # MG2's ONE droplet-number size reset (size_dist_param_liq,
            # micro_mg2_0.F90:1296), shared by autoconversion and every
            # droplet-number sink below.
            # The shape (pgam, lamc) comes from the PRE-reset number, as MG2
            # keeps it (:1296); riming reads it below.
            # RULE 5: both size limits rounded by mg2_drop_early_reset_log_width
            # (0 = MG2's hard clip).  KNOWN DIFFERENCE (#2216): the port moves
            # the number (and lamc) of cells within a few widths of a bound
            # (in ln lambda) inward too; the 2 um / qcic/1e-20 limits hold for
            # every width, 50 um is passed by at most
            # w*ln(1 + 25**(-1/w)) in ln D (see mg2_droplet_number_readjust).
            # Measured at the default 0.01 on the prognostic-number oracle
            # fixtures (x64, every other switch hard): the whole-call droplet
            # tendency moves by up to 1.9e-5 of the column's largest MG2
            # droplet tendency; per-column table GAP in tests/atmosphere/
            # microphysics/unit/test_morrison_mg2_drop_early_reset_smooth.py.
            N_c_ic, _pgam_c, _lamc_c = mg2_size_dist_liq(
                q_c_ic, N_c_ic, rho, **_early_reset_w)
        # Specified droplet number (production): the same MG2 reset, inside
        # the autoconversion, with the same RULE 5 width (#2216, user
        # 2026-11-01).  KNOWN DIFFERENCE: as above.  Measured at the default
        # 0.01 (x64): on the specified-number oracle fixtures, every other
        # switch hard, the whole-call quantities move by <= 7.5e-15 of the
        # column's largest MG2 value and the MG2 kernel points' autoconversion
        # rate by up to 1.0e-8 relative (50 um side); per-case tables GAP and
        # POINT_GAP in tests/atmosphere/microphysics/unit/
        # test_morrison_mg2_specnc_reset_smooth.py.  On production-deck
        # states (one step, jan1979_main1027_ncaero days 10/20/30, mass-
        # weighted global and 40-65S means) autoconversion and snow riming
        # move by <= 2e-6 relative and the rain-number tendency by <= 2e-4.
        dq_c_au, dN_r_au, x_c = autoconversion_kk2000_cam6(
            q_c_ic, N_c_ic, rho, _relvar,
            fact=config.autocon_fact, nc_floor=not _prog_nc,
            size_reset=not _prog_nc, **_early_reset_w)
        dq_c_au = dq_c_au * cf_eff
        dN_r_au = dN_r_au * cf_eff
        dq_c_ac = accretion_kk2000(
            jnp.minimum(q_c_ic, KK2000_CAM6_QC_MAX), q_r_ic,
            fact=config.accre_enhan_fact * mg2_var_coef(
                _relvar, _MG2_ACCRETION_VARCOEF_EXP,
                q_c.dtype)) * cf_eff
    elif config.warm_rain_scheme in ("seifert_beheng", "seifert_beheng_sb2001"):
        # "seifert_beheng" was a simplified proxy (k_au*q_c^2 onset sigmoid,
        # bilinear k_ac accretion); the scheme of that name IS SB2001 as gSAM
        # M2005 runs it, so both names run the same law and the proxy's
        # coefficients (no gSAM counterpart) must stay at their defaults.
        if config.warm_rain_scheme == "seifert_beheng":
            _reject_sb_proxy_fields(config)
        # Seifert & Beheng (2001) as gSAM M2005 runs it (IRAIN=1,
        # module_mp_graupel.f90:1830-1844, :1955-1962): rate gates, droplet
        # shape nu DIAGNOSED from N_c and the droplet-slope clamp on N_c
        # (gSAM default dofix_pgam=.false.), see ``autoconversion_sb2001``.
        # Oracle-pinned by tests/atmosphere/microphysics/unit/
        # test_sb2001_warm_rain_oracle.py at predict_Nc=False (gSAM default).
        # NOTE the subgrid enhancement is NOT the same across the laws: with
        # the droplet number held at the grid-mean (not rescaled by cf), the
        # q_c^4 autoconversion gets a cf^-3 enhancement vs cf^-1 for accretion
        # — moot at the default ``subgrid_autoconversion=False`` (cf_eff=1).
        # NOT YET FAITHFUL under predict_Nc=True: gSAM's SB2001 cloud-NUMBER
        # sinks (NPRC = 2·PRC/x_*, NPRA) are not applied — the generic
        # ``-dq_c_au·rho/x_c`` sink below is used instead.
        dq_c_au, dN_r_au, x_c = autoconversion_sb2001(
            q_c_ic, q_r_ic, N_c_ic, rho,
            ramp_top=config.sb2001_autoconv_ramp_top,
        )
        dq_c_au = dq_c_au * cf_eff
        dN_r_au = dN_r_au * cf_eff
        dq_c_ac = accretion_sb2001(
            q_c_ic, q_r_ic, rho,
            qr_ramp_top=config.sb2001_accretion_qr_ramp_top,
            qc_ramp_top=config.sb2001_accretion_qc_ramp_top,
        ) * cf_eff
    else:
        raise ValueError(
            f"Unknown warm_rain_scheme: {config.warm_rain_scheme!r}; choose "
            f"'kk2000' (SAM M2005 default), 'kk2000_cam6' (CAM6 MG2), or "
            f"'seifert_beheng' / 'seifert_beheng_sb2001' (both SB2001 as gSAM "
            f"M2005 runs it)."
        )
    # Rain self-collection + breakup. "sb2001" (SAM NRAGG) self-collects
    # ~5580× faster than the legacy k_sc=1e-3 sigmoid form, so rain coalesces
    # to the SB equilibrium drop size (feeds the PSD fall speed + evaporation).
    # CAM6 MG2 in-precip rain (qric, size-adjusted nric, lamr, n0r): feeds the
    # MG2 self-collection and, under warm_rain_incloud, the MG2 evaporation.
    q_ric, N_ric, lamr_ic, n0r_ic = mg2_inprecip_rain(
        q_r, N_r, rho, precip_frac, config.lamr_min, config.lamr_max)
    if config.rain_selfcoll_scheme == "mg2":
        # Beheng (1994) on in-precip values, times precip_frac (MG2; the
        # morrison_flavor="mg" default).
        dN_r_selfcoll = self_collection_rain_mg2(q_ric, N_ric, rho, precip_frac)
    elif config.rain_selfcoll_scheme == "sb2001":
        dN_r_selfcoll = self_collection_breakup_sb2001(
            N_r, q_r, rho, config, dt=dt)
    elif config.rain_selfcoll_scheme == "legacy":
        dN_r_sc, dN_r_br = self_collection_breakup(
            N_r, q_r, rho, config.k_sc, config.breakup_sharpness, config.D_eq,
        )
        dN_r_selfcoll = dN_r_sc + dN_r_br
    else:
        raise ValueError(
            f"Unknown rain_selfcoll_scheme: {config.rain_selfcoll_scheme!r}. "
            f"Expected 'mg2' (CAM6 MG2 Beheng, the mg-flavour default), "
            f"'sb2001' (SAM NRAGG) or 'legacy'."
        )
    # CAM6 MG2 sub-grid saturation (micro_mg2_0.F90:880, 922-927): below
    # tmelt qvl (and qvi, below) are scaled by qsfm = qsatfac; at and above
    # tmelt qsfm is not applied.  q_sat_mg2 is the liquid saturation every
    # MG2 kernel reads; without qsatfac_ramp it is q_sat itself (qsfm = 1).
    if qsatfac_ramp is not None:
        _qsfm = mg2_qsfm(T, q_v, q_sat, qsatfac_ramp, config.qsfm_freeze_ramp_K)
        q_sat_mg2 = q_sat * _qsfm
    else:
        _qsfm = None
        q_sat_mg2 = q_sat
    if config.rain_evap_scheme == "m2005" and config.warm_rain_incloud:
        # CAM6 MG2: the same diffusion+ventilation core, but rain evaporates
        # only in the precipitating CLEAR air (precip_frac - lcldm) against
        # the clear-air humidity, on the in-precip PSD
        # (evaporate_sublimate_precip, micro_mg_utils.F90:1422-1536).
        evaporation = rain_evaporation_mg2(
            q_v, q_sat_mg2, T, p_full, rho, q_ric, lamr_ic, n0r_ic, cf_eff,
            precip_frac, q_c_ic, q_iic, config)
    elif config.rain_evap_scheme == "m2005":
        evaporation = rain_evaporation_m2005(
            q_v, q_r, N_r, q_sat, T, p_full, rho, config, dt=dt)
    elif config.rain_evap_scheme == "bulk":
        evaporation = rain_evaporation(q_v, q_r, q_sat, config.evap_coeff, dt=dt)
    else:
        raise ValueError(
            f"Unknown rain_evap_scheme: {config.rain_evap_scheme!r}. "
            f"Expected 'm2005' (SAM PRE, default) or 'bulk' (legacy)."
        )

    # === ICE PHASE ===
    T_freeze = constants.T_freeze
    # f_ice transitions around ``cooper_T_act`` (≈ 265 K by default), NOT
    # ``T_freeze`` (273.15 K).  Cooper (1986) IN observations start at
    # ~ −5 °C; primary nucleation is parameterised to switch on a few K
    # below freezing, not at the melting point.  At T ≪ cooper_T_act
    # ``f_ice → 1`` (cold nucleation fully active); at T ≫ cooper_T_act
    # ``f_ice → 0`` (warm columns: every ice source gated off).
    f_ice = jax.nn.sigmoid(config.ice_sigmoid_sharpness * (config.cooper_T_act - T))

    # 1. Ice nucleation — Cooper (1986) as in SAM M2005 INUC=0
    #    (module_mp_graupel.f90:3387-3398).
    # Target number kc2 = min(N_i0·exp(cooper_a·(T_f−T)), N_i_nuc_max)/ρ
    # (canonical Cooper 0.005 L⁻¹ = N_i0=5 m⁻³ base; cap 500 L⁻¹).
    q_sat_i = qsat_ice_fn(T, p_full)
    if mg2_snow:
        # MG2 ice saturation: equal to liquid saturation at and above
        # T_freeze (micro_mg2_0.F90:911-914), for the snow and ice kernels;
        # below T_freeze scaled by qsfm (:922-923) when qsatfac_ramp is given, else
        # qsfm = 1 (upstream legoESM choice bc696df77e).
        q_sat_i_mg2 = jnp.where(T >= T_freeze, q_sat, q_sat_i)
        if _qsfm is not None:
            q_sat_i_mg2 = q_sat_i_mg2 * _qsfm
    # DEPOSITION target only. IFS/SAM homogeneous-freezing allowance: pristine
    # air below 235 K may hold ice supersaturation up to rh_homo (gSAM
    # cloud.f90), withdrawn where cloud ice is already present at scheme entry (the cloud.f90 qci gate; see thermo.homogeneous_freezing_rh_factor). The NUCLEATION gates below
    # (rh_ice, s_hom) keep using plain q_sat_i -- raising their denominator
    # would suppress the crystal formation the allowance is about.
    q_sat_i_dep = q_sat_i * _homogeneous_freezing_rh_factor(
        T, q_i, enabled=config.homogeneous_ice_supersaturation,
    )
    N_i_target = jnp.minimum(
        config.N_i0 * jnp.exp(
            jnp.minimum(config.cooper_a * jnp.maximum(T_freeze - T, 0.0), _COOPER_EXP_CAP)
        ),
        config.N_i_nuc_max,
    ) / jnp.clip(rho, _RHO_FLOOR)
    # SAM compares kc2 to the TOTAL frozen number NI3D+NS3D+NG3D
    # (module_mp_graupel.f90:3396-3399): nucleation only tops the column up
    # to the Cooper target COUNTING crystals already held as snow/graupel.
    # With prognostic N_s/N_g (double-moment) subtract them too — otherwise
    # a column whose snow/graupel number already satisfies the target keeps
    # nucleating cloud ice (and its MI0 mass source), a spurious ice source
    # (codex iter-9, resolved now that double-moment snow/graupel exist).
    # Single-moment snow/graupel carry no number and contribute zero — the
    # prior behavior, byte-identical.  N_i stays UNclipped (exact old AD
    # path); N_s/N_g are clipped at 0 so a transient negative number can
    # never INFLATE nucleation.  All three are per-mass [1/kg], matching
    # the /rho-converted target.
    # SUPERSATURATION GATE (the M6 fix): SAM fires deposition-nucleation
    # only where (RH_liq ≥ 0.999 AND T ≤ 265.15 K) OR RH_ice ≥ 1.08 — NOT
    # in any cold air. The previous code used only the f_ice temperature
    # gate, nucleating ice even in subsaturated cold layers (spurious ice).
    # Smooth sigmoid surrogates for the hard SAM thresholds keep AD clean.
    rh_liq = q_v / jnp.clip(q_sat, 1.0e-12)
    rh_ice = q_v / jnp.clip(q_sat_i, 1.0e-12)
    gate_liq = (
        jax.nn.sigmoid(config.nuc_rh_sharpness * (rh_liq - _NUC_RH_LIQ_THRESHOLD))
        * jax.nn.sigmoid(config.nuc_T_sharpness * (_NUC_T_THRESHOLD_K - T))
    )
    gate_ice = jax.nn.sigmoid(config.nuc_rh_sharpness * (rh_ice - _NUC_RH_ICE_THRESHOLD))
    nuc_gate = jnp.maximum(gate_liq, gate_ice)
    N_frozen = N_i
    if snow_double_moment and not mg2_snow:   # MG2 nnuccd counts ice only (:1121)
        N_frozen = N_frozen + jnp.clip(N_s, 0.0)
    if graupel_double_moment:
        N_frozen = N_frozen + jnp.clip(N_g, 0.0)
    dN_i_nuc = (
        jnp.clip(N_i_target - N_frozen, 0.0) / jnp.clip(dt, 1.0) * nuc_gate
    )
    if _cirrus_lp:
        # Cooper stands in for CAM6's mixed-phase hetfrz_classnuc, which acts only
        # for 235.15 K < T < 269.15 K (hetfrz_classnuc_cam.F90:779); below, CAM6's
        # cirrus ice comes from naai alone (block 1b).
        dN_i_nuc = dN_i_nuc * ge_ramp(T, _CAM6_HETFRZ_T_MIN_K, config.cirrus_T_width_K,
                                      strict=True)
        if _standin != "cooper":
            # Cooper off ("none"; "cam6_bulk": CAM's bulk-aerosol configuration,
            # whose mixed-phase deposition nucleation is the Meyers term in naai
            # and whose droplet freezing is MG2's, block 4b below).  Static gate.
            dN_i_nuc = jnp.zeros_like(dN_i_nuc)
    # Mass source: each new crystal starts at MI0 = 4/3·π·ρ_ci·r³ (SAM
    # MNUCCD = NNUCCD·MI0), so freshly-nucleated ice carries mass rather
    # than relying solely on subsequent deposition.
    mi0 = (
        4.0 / 3.0 * jnp.pi * config.rho_cloud_ice
        * config.ice_nuc_radius ** 3
    )
    dq_i_nuc = dN_i_nuc * mi0

    # 1b. Homogeneous ice nucleation (Koop 2000 / Kärcher-Lohmann 2002) — OPT-IN.
    # SAM's Cooper-only ice (≤500/L) leaves NOTHING to cap cirrus ice-super-
    # saturation, so violent convective outflow can pile q_v to RH_ice ≫ 100 %
    # faster than the N_i^⅔·q_i^⅓ deposition bootstraps. Real cirrus homogeneous
    # freezing of aqueous haze bursts a high crystal number once RH_ice exceeds
    # the homogeneous threshold S_hom(T); the fresh crystals (+ seed mass) feed
    # the EXISTING M2005 deposition below (N_i / q_i boosts), which then deposits
    # the excess vapour and pins RH_ice near S_hom. Folded into dN_i_nuc/dq_i_nuc
    # AFTER §2 so every downstream budget (vapour sink, ice mass/number, L_s
    # heat, donor clamps) accounts for it once, consistently.
    if config.homogeneous_ice_nucleation:
        s_hom = jnp.clip(
            config.koop_s_hom_a - config.koop_s_hom_b * T,
            config.koop_s_hom_min, config.koop_s_hom_max,
        )
        # Two smooth gates: (i) ice supersaturation past the homogeneous
        # threshold RH_ice ≥ S_hom; (ii) COLD temperature T ≤ hom_freeze_T_max
        # (homogeneous freezing of aqueous haze is a deep-cold-cirrus process,
        # T ≲ −38 °C — do NOT reuse f_ice, which stays ≈1 up to ~260 K and would
        # let it fire far too warm).
        hom_gate = (
            jax.nn.sigmoid(config.hom_ice_nuc_sharpness * (rh_ice - s_hom))
            * jax.nn.sigmoid(
                config.hom_freeze_T_sharpness * (config.hom_freeze_T_max - T))
        )
        n_hom_target = config.hom_ice_nuc_N / jnp.clip(rho, _RHO_FLOOR)  # per-mass
        if _cirrus_lp:
            # CAM6 MG2 (micro_mg2_0.F90:1117-1129): where naai > 0, T < tmelt - 5
            # and relhum*esl/esi > 1.05, the grid-mean target is naai*icldm with
            # icldm = max(ast, mincld) (:869).  RULE 5: the T and humidity
            # switches are one-sided ramps (MorrisonConfig.cirrus_T_width_K /
            # cirrus_rel_width, 0 = MG2's hard switches); naai > 0 is dropped,
            # the target naai*icldm is 0 there.  KNOWN DIFFERENCES: Cooper's crystals of this step
            # are counted as already present (legoESM keeps Cooper as the stand-in
            # for CAM6's hetfrz_classnuc), and MG2's nimax cap is not applied.
            _esl = saturation_vapor_pressure_goff_gratch(T)
            _esi = saturation_vapor_pressure_ice_goff_gratch(T)
            # relhum = q/qvl on the qsfm-scaled qvl (:933, :1109-1112)
            hom_gate = (
                le_ramp(T, T_freeze - _MG2_ICENUCT_OFFSET_K, config.cirrus_T_width_K,
                        strict=True)
                * ge_ramp(q_v / jnp.clip(q_sat_mg2, 1.0e-12) * _esl / _esi,
                          _MG2_ICENUC_RHI, config.cirrus_rel_width, _MG2_ICENUC_RHI,
                          strict=True))
            n_hom_target = naai * jnp.maximum(cloud_fraction, _MG2_MINCLD)
            # MG2 nimax (:1124, :1133): the target inside the gate, 0 outside
            _nimax = hom_gate * n_hom_target
        # Top up to n_hom_target counting the COOPER crystals nucleated in this
        # SAME step (dN_i_nuc*dt), not just the pre-existing N_i.  Cooper's
        # ``gate_ice`` opens at RH_ice >= 1.08, which is ALWAYS satisfied when the
        # homogeneous gate (RH_ice >= S_hom ~ 1.47) is open, so both sources fire
        # together: subtracting only N_i summed the two targets and landed N_i at
        # ~1.5x hom_ice_nuc_N (measured 4.419e6 = 2.948e6 + 1.474e6 /kg at
        # 228 K/222 hPa).  Same "count what is already there" logic as Cooper's
        # own N_frozen subtraction at :372-376.
        dN_i_hom = (
            jnp.clip(
                n_hom_target - jnp.clip(N_i, 0.0) - dN_i_nuc * jnp.clip(dt, 1.0),
                0.0,
            )
            / jnp.clip(dt, 1.0) * hom_gate
        )
        dq_i_hom = dN_i_hom * mi0
        # The gate product is never exactly zero, so warm air receives ~1e-126
        # crystals/kg; EPSI's N^(2/3) then has a ~1e41 derivative there and the
        # CAM macro/micro sub-cycle compounds it into an fp64 overflow in the
        # parameter gradient. Drop sub-QSMALL nucleation at the source so every
        # downstream budget sees the same zero (owner 2026-09-30).
        _hom_real = dq_i_hom * dt >= _QSMALL
        dN_i_hom = jnp.where(_hom_real, dN_i_hom, 0.0)
        dq_i_hom = jnp.where(_hom_real, dq_i_hom, 0.0)
        # MG2's nnuccd [1/kg/s, grid] as the immersion-freezing limit reads it
        # (micro_mg2_0.F90:1120 then :1549): before the vapour limiter (vote V7).
        _nnuccd = dN_i_hom
    else:
        dN_i_hom = jnp.zeros_like(N_i)
        dq_i_hom = jnp.zeros_like(q_v)

    # 2. Depositional growth + sublimation (SAM M2005 PRD/EPRD,
    #    module_mp_graupel.f90:3427-3514). q_sat_i computed above (§1).
    q_i_eff = jnp.maximum(jnp.clip(q_i, 0.0), config.q_i_min_growth)
    # Crystals + seed mass freshly produced by homogeneous nucleation (§1b) are
    # available to deposit vapour THIS step (homogeneous freezing + diffusional
    # growth are near-instantaneous vs dt) — boost the EPSI number/mass so the
    # cap engages without a one-step lag. Python static-bool gate (config field,
    # NOT traced) so the default-OFF path is the ORIGINAL operation graph,
    # byte-identical to the SAM-faithful Cooper-only deposition.
    if config.homogeneous_ice_nucleation:
        N_i_dep = jnp.clip(N_i, 0.0) + dN_i_hom * dt
        q_i_dep_eff = jnp.maximum(q_i_eff + dq_i_hom * dt, config.q_i_min_growth)
    else:
        N_i_dep = jnp.clip(N_i, 0.0)
        q_i_dep_eff = q_i_eff
    # SAM PRCI ice→snow autoconversion (set inside the m2005 deposition block,
    # which provides DV/ABI/q_sat_i); 0 for the heuristic deposition path.
    ice_to_snow_m2005 = jnp.zeros_like(jnp.clip(q_i, 0.0))
    # M1b deposition size-split tail (cloud-ice depositional growth PAST DCS
    # that SAM routes to snow); 0 unless the m2005 block sets it.
    dep_to_snow_m1b = jnp.zeros_like(jnp.clip(q_i, 0.0))
    # Ice-PSD slope/intercept (LAMI/N0I) and the snow-autoconversion size
    # threshold DCS are PSD properties, independent of the deposition scheme,
    # but the ice->snow autoconversion (m2005_autoconv / mg_ferrier) needs
    # them.  Compute them unconditionally so aggregation works under ANY
    # ice_deposition_scheme — the "heuristic" deposition path leaves the m2005
    # block unexecuted, which previously left LAMI/N0I unbound and crashed the
    # mg_ferrier autoconversion (the morrison_flavor="mg" default pairs
    # mg_ferrier with — but does not force — m2005 deposition).
    cons12_cbrt = (config.rho_cloud_ice * jnp.pi) ** (1.0 / 3.0)
    dcs = config.ice_snow_d_auto
    # Cloud-ice slope bounds of the ice fall speed and of the final ice-number
    # limiter: the CAM6 MG2 mode uses MG2's ice_lambda_bounds 1/[2 dcs, 1 um]
    # (micro_mg_utils.F90:294; size_dist_param_basic(mg_ice_props) at
    # micro_mg2_0.F90:2089 and :2778), oracle row 26; other modes keep the
    # config's (flavour-resolved) bounds.
    if config.warm_rain_incloud:
        lami_lo, lami_hi = mg2_ice_lambda_bounds(dcs)
    else:
        lami_lo, lami_hi = config.lami_min, config.lami_max
    lami_ac = cons12_cbrt * safe_pow(
        stable_div(jnp.clip(N_i, 0.0), jnp.maximum(q_i_eff, 1.0e-20)), 1.0 / 3.0)
    n0i_ac = jnp.clip(N_i, 0.0) * lami_ac
    if mg2_snow:
        # CAM6 MG2 ice_deposition_sublimation on MG2's ice slope (S10.6, user
        # decisions 2026-10-21 1a, 5a, 9a: ice saturation without the
        # pristine-air allowance); its berg replaces the emergent Bergeron
        # below; limited in MG2's order after the q_c limiter.
        _vap_dep, _ice_sublim, _berg = mg2_ice_deposition_sublimation(
            q_v, q_i, N_i, cf_eff, T, p_full, rho, q_sat_mg2, q_sat_i_mg2,
            config.rho_cloud_ice, dcs, config.mg2_ice_slope_log_width,
            RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness,
            presence_top=config.mg2_presence_ramp_top,
            floor_rel_width=config.mg2_slope_floor_rel_width)
        dq_i_dep = _vap_dep + _ice_sublim
    elif config.ice_deposition_scheme == "m2005":
        # M2005-FORM bulk diffusional growth (gSAM EPSI/ABI/CONS12 structure;
        # legoESM applies its OWN q_sat_i, the ice_deposition_efficiency
        # multiplier, and the q_i floors/non-negative clips in place of gSAM's
        # pre-EPSI LAMI bounds / N0I-NI3D update — see test_m_prd_ice_deposition):
        #   PRD = EPSI·(q_v − q_sat_i)/ABI
        #   EPSI = 2π·N_i·ρ·DV/LAMI, LAMI = (CONS12·N_i/q_i)^(1/3)
        #        = (2π/CONS12^⅓)·ρ·DV·N_i^⅔·q_i^⅓   (the q_i^⅓·N_i^⅔ scaling)
        #   CONS12 = Γ(1+DI)·CI = RHOI·π   (DI=3, CI=RHOI·π/6; N_i [1/kg]).
        #   DV  = 8.794e-5·T^1.81/p           (vapour diffusivity [m²/s])
        #   ABI = 1 + (dq_sat_i/dT)·L_s/c_p   (psychrometric correction),
        #         dq_sat_i/dT = L_s·q_sat_i/(R_v·T²)   (Clausius–Clapeyron).
        # (q_v − q_sat_i) < 0 ⇒ SUBLIMATION (negative). Tuned by the
        # dimensionless ``ice_deposition_efficiency``.
        dv_vap = _DV_PREFACTOR * safe_pow(T, _DV_T_EXPONENT) / jnp.clip(p_full, 1.0)
        # Clausius-Clapeyron on the PLAIN ice curve: ABI is the psychrometric
        # correction for latent heating during deposition, a property of the
        # saturation curve itself. The rh_homo allowance shifts the TARGET the
        # vapour relaxes toward, not dq_sat/dT, and gSAM's M2005 likewise builds
        # ABI from the unscaled qvi (module_mp_graupel.f90).
        dqsidt = constants.L_s * q_sat_i / (constants.R_v * T ** 2)  # latent-ok: Morrison/MG2 oracle constant
        abi = 1.0 + dqsidt * constants.L_s / constants.c_pd  # latent-ok: Morrison/MG2 oracle constant
        epsi = (
            2.0 * jnp.pi / cons12_cbrt
            * rho * dv_vap
            * safe_pow(N_i_dep, 2.0 / 3.0)
            * safe_pow(q_i_dep_eff, 1.0 / 3.0)
        )
        dep_raw = (
            config.ice_deposition_efficiency * epsi
            * (q_v - q_sat_i_dep) / abi
        )
        # DEPOSITION (positive) + SUBLIMATION (negative) are BOTH governed
        # by ice supersaturation + existing ice, NOT Cooper activation
        # (SAM PRD/EPRD have no temperature gate). The growth term is NOT
        # multiplied by ``f_ice`` (iter-14, Codex iters 8/9/13): the
        # ``EPSI ∝ N_i^(2/3)`` factor already self-gates on ice presence
        # (N_i=0 ⇒ EPSI=0 ⇒ deposition=0), so f_ice was a REDUNDANT gate
        # that wrongly suppressed warm-mixed-phase (265–273 K) ice growth
        # and the emergent WBF there. Sublimation stays donor-clamped.
        dep_pos = jnp.maximum(dep_raw, 0.0)
        if config.homogeneous_ice_nucleation:
            # Stability backstop (ON-path only ⇒ OFF graph unchanged): the
            # homogeneous-boosted EPSI can make the explicit deposition stiff
            # (EPSI·dt/ABI → 1); cap the positive deposition at the available
            # ice supersaturation so q_v cannot OVERSHOOT below q_sat_i in one
            # step (which would flip to spurious sublimation / oscillation).
            # This is the analytic single-step relaxation limit, NOT a clip of a
            # physical quantity — deposition physically halts at saturation.
            dep_pos = jnp.minimum(
                dep_pos,
                jnp.maximum(q_v - q_sat_i, 0.0) / jnp.clip(dt, 1.0),
            )
        subl_neg = jnp.maximum(
            jnp.minimum(dep_raw, 0.0),
            -jnp.clip(q_i, 0.0) / jnp.clip(dt, 1.0),
        )
        if config.homogeneous_ice_nucleation:
            # SYMMETRIC partner of the dep_pos cap above (ON-path only => OFF
            # graph unchanged).  Sublimation physically halts at ice saturation
            # just as deposition does, so it cannot exceed the available vapour
            # DEFICIT (q_sat_i - q_v)/dt.  Without this the cap is one-sided and
            # the boosted-EPSI stiff regime becomes a 2-step limit cycle:
            # deposit the whole excess -> strongly ice-subsaturated -> sublimate
            # the fresh ice straight back (measured RH_ice 2.88 -> 0.27 -> 2.22
            # -> 0.61 ... at 228 K, dt=240 s), a spurious +/-1 K/step latent-
            # heating sawtooth.  The q_i donor clamp above bounds the OTHER side
            # (cannot sublimate more ice than exists); both bounds are needed.
            subl_neg = jnp.maximum(
                subl_neg,
                -jnp.maximum(q_sat_i - q_v, 0.0) / jnp.clip(dt, 1.0),
            )
        dq_i_dep = dep_pos + subl_neg
        # PRCI: ice→snow autoconversion — depositional growth of the cloud-ice
        # PSD across the snow-size threshold DCS (module_mp_graupel.f90:
        # 3322-3326). LAMI=(ρ_ci·π·N_i/q_i)^⅓, N0I=N_i·LAMI; with
        # CONS21=4/(DCS·ρ_ci), CONS22=π·ρ_ci·DCS³/6 (ρ_ci cancels):
        #   PRCI = CONS22·CONS21·(q_v−q_sat_i)₊·ρ·N0I·exp(−LAMI·DCS)·DV/ABI
        #        = (2π·DCS²/3)·ρ·N0I·exp(−LAMI·DCS)·DV·(q_v−q_sat_i)₊/ABI.
        # Only POSITIVE ice supersaturation grows ice across DCS into snow;
        # self-gates on N_i (N0I∝N_i ⇒ 0 when no ice). The NUMBER transfer
        # NPRCI = PRCI/CONS22 (capped at N_i/dt, SAM :3325-3326) IS wired:
        # it is ``dN_i_autoconv`` below — an N_i sink AND (double-moment
        # snow) an N_s source, exactly SAM's -NPRCI in NI3DTEN / +NPRCI in
        # NS3DTEN.  (An earlier comment here claimed it was dropped; that
        # predated double-moment snow and was stale, not the code.)
        ice_to_snow_m2005 = (
            (2.0 * jnp.pi / 3.0) * dcs ** 2 * rho * n0i_ac
            * jnp.exp(-lami_ac * dcs) * dv_vap
            * jnp.maximum(q_v - q_sat_i, 0.0) / abi
        )
        # SAM skips PRCI for QI < QSMALL (1e-14); the q_i_eff floor (1e-9) is
        # used only inside LAMI, so gate the autoconv on ACTUAL ice (codex
        # iter-20 D) — avoids converting trace/absent ice to snow.
        ice_to_snow_m2005 = jnp.where(
            jnp.clip(q_i, 0.0) > 1.0e-14, ice_to_snow_m2005, 0.0)
        # M1b deposition size-split (mp_graupel.f90:3466-3481): only the part
        # of the ice-PSD depositional growth BELOW DCS stays cloud ice; DUM =
        # 1−exp(−LAMI·DCS)(1+LAMI·DCS) is that below-DCS fraction. The TAIL
        # (1−DUM, ice grown PAST DCS) is added to SNOW when snow is present
        # (else stays cloud ice — no receiver). Only DEPOSITION (dep_pos) is
        # split; sublimation shrinks the in-place PSD. The tail is routed via
        # ``prds`` below, so the vapour-sink budget + latent heat + dq_s stay
        # consistent (prds≥0 whenever dep_pos>0 — same (q_v−q_sat_i) sign).
        dep_dum = 1.0 - jnp.exp(-lami_ac * dcs) * (1.0 + lami_ac * dcs)
        ice_dep_frac = jnp.where(jnp.clip(q_s, 0.0) > 1.0e-14, dep_dum, 1.0)
        if mg2_snow:
            # MG2 vap_dep is all cloud ice (qitend, micro_mg2_0.F90:1883-1886):
            # no size-split tail to snow.
            ice_dep_frac = jnp.ones_like(dep_dum)
        dep_to_snow_m1b = dep_pos * (1.0 - ice_dep_frac)
        dq_i_dep = dep_pos * ice_dep_frac + subl_neg
    elif config.ice_deposition_scheme == "heuristic":
        # Legacy deposition-only form (no sublimation): dep_coeff has units.
        S_i = q_v / jnp.clip(q_sat_i, 1e-10) - 1.0
        dq_i_dep = (
            config.dep_coeff
            * jnp.maximum(S_i, 0.0)
            * q_i_eff
            * safe_pow(N_i, 1.0 / 3.0)
            * f_ice
        )
    else:
        raise ValueError(
            f"Unknown ice_deposition_scheme: "
            f"{config.ice_deposition_scheme!r}; choose 'm2005' (SAM "
            f"M2005 diffusional growth) or 'heuristic' (legacy)."
        )

    # Fold homogeneous nucleation (§1b) into the Cooper nucleation source so the
    # vapour sink (−dq_i_nuc), ice mass (+dq_i_nuc), ice number (+dN_i_nuc), L_s
    # heat (+L_s·dq_i_nuc) and the vapour donor clamp all account for it ONCE.
    # The bulk of the supersaturation removal is the boosted deposition dq_i_dep
    # (via N_i_dep/q_i_dep_eff above); this seed term is the small MNUCCD mass.
    # Static-bool gate ⇒ default-OFF leaves dN_i_nuc/dq_i_nuc untouched.
    if config.homogeneous_ice_nucleation:
        dN_i_nuc = dN_i_nuc + dN_i_hom
        dq_i_nuc = dq_i_nuc + dq_i_hom

    # 3. Wegener-Bergeron-Findeisen: cloud water -> ice in the mixed phase.
    # SAM M2005 (faithful) has NO explicit Bergeron rate — WBF EMERGES from
    # the ice deposition above (PRD draws q_v toward ice saturation) plus the
    # saturation adjustment (evaporates cloud water as q_v drops below liquid
    # saturation). So the conversion is deposition-rate-limited, not forced.
    # The legacy "bergeron_heuristic" over-glaciates (~50× faster than the
    # deposition physics supports). M2, iter-13.
    if mg2_snow:
        bergeron = _berg * config.mg2_berg_eff_factor
    elif config.wbf_scheme == "emergent":
        bergeron = jnp.zeros_like(q_c)
    elif config.wbf_scheme == "bergeron_heuristic":
        # ``f_ice`` collapses the warm-column tail; the T window centres the
        # heuristic on the classic −15 °C WBF peak.
        berg_window = (
            jax.nn.sigmoid(config.melt_sharpness * (T_freeze - T))
            * jax.nn.sigmoid(
                config.melt_sharpness * (T - (config.T_center - config.T_width))
            )
        )
        bergeron = (
            config.bergeron_rate * jnp.clip(q_c, 0.0) * berg_window * f_ice
        )
    else:
        raise ValueError(
            f"Unknown wbf_scheme: {config.wbf_scheme!r}; choose 'emergent' "
            f"(SAM M2005, deposition-limited) or 'bergeron_heuristic'."
        )

    # 4. Riming: ice/snow collect cloud water (supercooled droplets freeze on).
    # CAM6 MG2 mode: MG2 has no cloud-ice riming (the qctend sinks of
    # micro_mg2_0.F90:1879-1881 are prc, pra, mnuccc, mnucct, msacwi, psacws,
    # bergs, berg), so the legacy heuristic is off (oracle row 29) under
    # warm_rain_incloud OR the MG2 snow path (user decision A5).  Static gate
    # on the config bools.
    if config.warm_rain_incloud or mg2_snow:
        riming_i = jnp.zeros_like(q_c)
    else:
        riming_i = (config.rime_coeff * jnp.clip(q_i, 0.0) * jnp.clip(q_c, 0.0)
                    * f_ice)
    # Snow riming: faithful SAM PSACWS (PSD collection) when double-moment;
    # else the crude bulk rate. dt=None ⇒ NO internal donor clamp — the shared
    # q_c donor clamp below caps it ONCE alongside the other q_c sinks (codex
    # iter-28 E: an internal clamp would double-clamp and distort the relative
    # allocation when PSACWS is much faster than autoconv/accretion). Warm-
    # temperature collection is omitted (pure cold-cloud riming; legoESM has no
    # wet-snow/graupel path — codex B); above 0 °C the snow melts anyway.
    if mg2_snow:
        if config.do_snow_riming:
            # MG2 accrete_cloud_water_snow on the in-cloud liquid with the
            # size_dist_param_liq droplet PSD (micro_mg2_0.F90:1302, :1485),
            # grid = psacws*lcldm (:1894).
            if _prog_nc:     # N_c_ic is already MG2's reset number (above)
                _nc_liq, _pgam, _lamc = N_c_ic, _pgam_c, _lamc_c
            else:
                # specified number: MG2's reset again, same RULE 5 width
                # (KNOWN DIFFERENCE at the autoconversion call above)
                _nc_liq, _pgam, _lamc = mg2_size_dist_liq(q_c_ic, N_c_ic, rho,
                                                          **_early_reset_w)
            riming_s = mg2_accrete_cloud_water_snow(
                T, rho, mu_air, uns_ic, q_c_ic, _nc_liq, q_sic, _pgam, _lamc,
                lams_ic, n0s_ic, config,
                RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness)[0] * cf_eff
        else:
            riming_s = jnp.zeros_like(q_c)
    elif snow_double_moment and config.do_snow_riming:
        riming_s = snow_riming_psacws(q_c, q_s, N_s, T, rho, config, dt=None)
    else:
        riming_s = (config.rime_coeff * jnp.clip(q_s, 0.0)
                    * jnp.clip(q_c, 0.0) * f_ice)
    if mg2_snow:
        # MG2 Hallett-Mossop splinter share of the snow riming (decisions
        # 2026-10-21 S10.5 2b, 4a).  riming_s stays the TOTAL cloud-water loss
        # (MG2 limits psacws + msacwi together); msacwi goes to cloud ice below.
        _, msacwi, nsacwi = mg2_secondary_ice_production(
            riming_s, T, MG2_CAP_SHARPNESS)

    # 4a. MG2 Bergeron onto snow (bergeron_process_snow, micro_mg2_0.F90:
    #     1527-1531): cloud liquid -> snow, grid = bergs*lcldm (:1894).
    if mg2_snow and config.do_snow_deposition:
        bergs = mg2_bergeron_snow(T, q_c_ic, q_sic, q_sat_mg2, q_sat_i_mg2, eps_s,
                                  RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness) * cf_eff * config.mg2_berg_eff_factor
    else:
        bergs = jnp.zeros_like(q_c)

    # 4a'. CAM6 bulk-aerosol droplet freezing (cirrus_mixed_phase_standin=
    #      "cam6_bulk", use_hetfrz_classnuc false, micro_mg2_0.F90:1540-1560):
    #      Bigg immersion + dust contact freezing of the in-cloud droplets (the
    #      size-reset ncic, pgam, lamc of MG2 :1296), immersion number limited so
    #      nnuccc*lcldm <= nnuccd ("runaway" limit, mass scaled with it).  Grid
    #      means: het_frz_c [kg/kg/s] liquid -> cloud ice (heat of fusion),
    #      het_frz_nc [1/m^3/s] droplets lost, het_frz_ni [1/kg/s] crystals made
    #      (contact only: MG2 adds no ice number for immersion, tmpfrz = 0).
    #      KNOWN DIFFERENCE (RULE 5): the runaway limit is the smooth minimum of
    #      mg2_qi_conservation_ratio at width cirrus_rel_width (0 = MG2's hard
    #      min; vote V6), and T < 269.15 K is bigg_cold_step (vote V3).
    if _bulk_frz:
        _mnuccc, _nnuccc, _mnucct, _nnucct = mg2_droplet_freezing(
            T, p_full, q_c_ic, N_c_ic / rho, _pgam_c, _lamc_c, _relvar, nacon, config)
        _imm = mg2_qi_conservation_ratio(
            _nnuccd * dt, jnp.zeros_like(_nnuccc), _nnuccc * cf_eff, dt, 1.0,
            width=config.cirrus_rel_width)
        het_frz_c = (_mnuccc * _imm + _mnucct) * cf_eff
        het_frz_nc = (_nnuccc * _imm + _nnucct) * cf_eff * rho
        het_frz_ni = _nnucct * cf_eff
    elif _hetfrz:
        # 4a''. CAM6 CMIP6 droplet freezing (cirrus_mixed_phase_standin="cam6_hetfrz",
        #      use_hetfrz_classnuc true, micro_mg2_0.F90:1445-1470): MG2 reads the
        #      classical-nucleation rates frzimm, frzcnt, frzdep [cm-3 s-1] of
        #      cam6_hetfrz_classnuc where qcic >= qsmall (mg2_presence: the MG2
        #      presence step, user 2026-10-22 1a): immersion- and contact-frozen droplets of
        #      mass mi0l = max(mi0l_min, qcic/max(ncic, 1e6/rho)) on the size-reset
        #      ncic (:1296), deposition crystals of mass mi0 (1 um) from vapour.  The
        #      immersion number joins ni (tmpfrz = nnuccc, :1745); no runaway limit.
        #      KNOWN DIFFERENCES: mi0l's two maxes are max_rel at hetfrz_rel_width
        #      (0 = MG2's); deposition joins the nucleation source (vapour sink, L_s,
        #      +ni), so it passes the vapour limiter that MG2 does not apply to
        #      mnudep (vote 20 B9; ~3e-19 cm-3 s-1 in the offline swap).
        _frzimm, _frzcnt, _frzdep = hetfrz
        _per_kg = mg2_presence(q_c_ic, config.mg2_presence_ramp_top) * PER_CM3 / rho
        _w = config.hetfrz_rel_width
        _mi0l = mg2_frozen_droplet_mass(q_c_ic, N_c_ic / rho, rho, _w)
        _nnuccc, _nnucct, _nnudep = _frzimm * _per_kg, _frzcnt * _per_kg, _frzdep * _per_kg
        het_frz_c = (_nnuccc + _nnucct) * _mi0l * cf_eff
        het_frz_nc = (_nnuccc + _nnucct) * cf_eff * rho
        het_frz_ni = (_nnuccc + _nnucct) * cf_eff
        dN_i_nuc = dN_i_nuc + _nnudep * cf_eff
        dq_i_nuc = dq_i_nuc + _nnudep * cf_eff * (
            4.0 / 3.0 * jnp.pi * config.rho_cloud_ice * _MG2_MI0_RADIUS_M ** 3)
    else:
        het_frz_c = het_frz_nc = het_frz_ni = jnp.zeros_like(q_c)

    # 4b. Graupel riming PSACWG: graupel collects supercooled cloud water and
    #     grows (q_c→q_g + L_f) — the primary graupel growth path. dt=None ⇒ the
    #     shared q_c donor clamp below caps it ONCE alongside the other q_c sinks
    #     (same no-double-clamp pattern as snow PSACWS, codex iter-28 E).
    if config.do_graupel and config.do_graupel_riming:
        riming_g = graupel_riming_psacwg(
            q_c, q_g, T, rho, config, dt=None, N_g=N_g_arg)
    else:
        riming_g = jnp.zeros_like(jnp.clip(q_c, 0.0))

    # 5. Ice → snow autoconversion. "m2005_autoconv" = SAM PRCI (deposition-
    #    driven across DCS, computed in the m2005 deposition block above);
    #    "heuristic" = legacy constant-rate. The downstream q_i donor clamp
    #    protects q_i regardless of the rate.
    if _ice_to_snow == "m2005_autoconv":
        aggregation = ice_to_snow_m2005
    elif _ice_to_snow == "mg_ferrier":
        # E3SM Morrison-Gettelman ice→snow autoconversion (micro_mg_utils.F90
        # ``ice_autoconversion``, Ferrier 1994): a FIXED 180-s timescale
        # conversion of the ice-PSD tail beyond D_cs — independent of
        # instantaneous supersaturation (unlike SAM PRCI). Reuses the LAMI/N0I
        # from the m2005 deposition block (MG flavor pairs mg_ferrier with
        # ice_deposition_scheme="m2005").
        #   d_rat = LAMI·DCS;  NPRCI = N0I/(LAMI·180)·exp(−d_rat);
        #   m_ip  = (ρ_ci·π/6)/LAMI³;
        #   PRCI  = m_ip·NPRCI·(((d_rat+3)·d_rat+6)·d_rat+6).
        # The product is algebraically PRCI = (ρ_ci π/6)·N0I/(180·LAMI⁴)·…;
        # with q_i = (ρ_ci π)·N0I/LAMI⁴ (Γ(4)=6 inverse-exponential PSD),
        # N0I/LAMI⁴ = q_i/(ρ_ci π) cancels the LAMI³/LAMI⁴ entirely:
        #   PRCI = (q_i/1080)·exp(−d_rat)·(((d_rat+3)d_rat+6)d_rat+6).
        # This avoids forming 1/LAMI³ (= 1/safe_pow(1e-30,3) = 1/1e-90, which
        # UNDERFLOWS float32 → Inf·0 = NaN when N_i→0; codex precision review),
        # is identical for N_i>0, and stays finite at LAMI=0 (→ q_i/180, the
        # bare 180-s timescale).
        # CAM6 MG2 mode: on MG2's own ice slope, held inside 1/[2 dcs, 1 um]
        # with the number re-adjusted (size_dist_param_basic, micro_mg2_0.F90:
        # 1333), from the in-cloud ice (capped at 5 g/kg), rates x icldm.
        # Other modes keep the unbounded grid-mean slope.
        if config.warm_rain_incloud:
            _ni_mg2, _lami_mg2 = mg2_ice_slope(
                q_iic, jnp.clip(N_i, 0.0) / cf_eff, config.rho_cloud_ice, dcs,
                log_width=config.mg2_ice_slope_log_width,
                floor_rel_width=config.mg2_slope_floor_rel_width)
            aggregation, nprci_ferrier = ice_autoconversion_mg2(
                q_iic, _ni_mg2, _lami_mg2, dcs, T, RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness)
            aggregation = aggregation * cf_eff
            nprci_ferrier = nprci_ferrier * cf_eff
        else:
            aggregation, nprci_ferrier = ice_autoconversion_mg2(
                q_i, N_i, lami_ac, dcs, T, RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness)
    elif _ice_to_snow == "heuristic":
        aggregation = config.agg_coeff * jnp.clip(q_i, 0.0) * f_ice
    else:
        raise ValueError(
            f"Unknown ice_to_snow_scheme: {config.ice_to_snow_scheme!r}. "
            f"Expected 'm2005_autoconv' (SAM PRCI, default), 'mg_ferrier' "
            f"(E3SM MG), or 'heuristic'."
        )

    # 5b. CAM6 MG2 accretion of cloud ice by snow (accrete_cloud_ice_snow,
    #     micro_mg2_0.F90:1514): in-cloud ice (MG2's slope-adjusted niic) on
    #     the in-precip snow PSD, grid = prai*icldm (:1885, :1894, :1959).  Ice
    #     mass moves to snow; the collected crystals are lost (nprai is an N_i
    #     sink only, snow number unchanged).  Static gate on the config.
    if mg2_snow and config.mg2_snow_accretes_ice:
        # (_ni_mg2: the CAM6 MG2 mode always runs ice_to_snow_scheme=
        # "mg_ferrier", refused otherwise at entry; test_needs_the_mg_ferrier_*)
        prai, nprai = mg2_accrete_cloud_ice_snow(
            T, rho, q_iic, _ni_mg2, q_sic, lams_ic, n0s_ic, config,
            RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness,
            config.mg2_presence_ramp_top)
        prai = prai * cf_eff
        nprai = nprai * cf_eff
    else:
        prai = nprai = jnp.zeros_like(q_i)
    # 5c. CAM6 MG2 accretion of rain by snow (accrete_rain_snow): in-precip rain
    #     on in-precip snow, grid = rate*precip_frac.  Rain mass freezes onto
    #     snow (+L_f); the collected drops leave the rain number (per volume
    #     here: x rho); no snow-number source.  Static gate on the config.
    if config.mg2_cam_inputs and not mg2_snow:
        raise ValueError("MorrisonConfig.mg2_cam_inputs=True is read only in the CAM6 MG2 "
                         "mode (warm_rain_incloud=True with a prognostic snow number).")
    if config.mg2_snow_accretes_rain and not mg2_snow:
        # inputs the switch-off path never reads are refused (user decision 2026-10-20)
        raise ValueError("MorrisonConfig.mg2_snow_accretes_rain=True is read only in the CAM6 MG2 "
                         "mode (warm_rain_incloud=True with a prognostic snow number).")
    if mg2_snow and config.mg2_snow_accretes_rain:
        pracs, npracs = mg2_accrete_rain_snow(
            T, rho, q_ric, q_sic, lamr_ic, n0r_ic / rho, lams_ic, n0s_ic, config,
            RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness,
            config.mg2_presence_ramp_top)
        pracs = pracs * precip_frac
        npracs = npracs * rho * precip_frac
    else:
        pracs = npracs = jnp.zeros_like(q_i)

    # 6. Melting near T_freeze: ice/snow -> rain (clipped to available mass)
    melt_frac = jax.nn.sigmoid(config.melt_sharpness * (T - T_freeze))
    melt_ice = jnp.minimum(
        config.melt_rate * jnp.clip(q_i, 0.0) * melt_frac,
        jnp.clip(q_i, 0.0) / jnp.maximum(dt, 1e-10),
    )
    if mg2_snow:
        # MG2 melts cloud ice instantly after sedimentation instead (below);
        # no melt rate, so no melted-crystal rain number either.
        melt_ice = jnp.zeros_like(melt_ice)
    # Snow melting: faithful SAM PSMLT (heat-balance-limited, PSD) when double-
    # moment; else the crude bulk rate. dt=dt applies PSMLT's sensible-heat cap
    # (can't over-cool below 0 °C, codex iter-29 D) + the mass donor clamp;
    # melt_snow is the SOLE q_s sink so the shared q_s clamp below is a no-op
    # (no double-clamp distortion). PSMLT melts faster well below the 0 °C
    # level and slower right at it (vs the bulk's constant rate).
    if mg2_snow:
        # MG2 has no kinetic snow melt: the instantaneous melts above
        # T_freeze + 2 K (start of the call and after sedimentation) are it.
        melt_snow = jnp.zeros_like(q_s)
    elif snow_double_moment and config.do_snow_melting:
        melt_snow = snow_melting_psmlt(q_s, N_s, T, p_full, rho, config, dt=dt)
    else:
        melt_snow = jnp.minimum(
            config.melt_rate * jnp.clip(q_s, 0.0) * melt_frac,
            jnp.clip(q_s, 0.0) / jnp.maximum(dt, 1e-10),
        )

    # 6b. Graupel melting PGMLT → rain (single-moment, heat-balance-limited) —
    #     the SAME ventilation form as snow PSMLT with the graupel PSD. dt
    #     applies the donor + sensible-heat caps; graupel's other sink is
    #     sublimation (PRDG), and the q_g donor clamp below limits their sum.
    #     Tropical graupel mostly melts before reaching the surface.
    if config.do_graupel and config.do_graupel_melting and mg2_snow:
        # Under the switch PGMLT's two hard caps (heat, all of the graupel) are
        # replaced by rounded ones (user decisions 2026-10-20 2b, 2026-10-21 b):
        # the raw rate, then smooth_min against q_g/dt here, the heat below.
        _rate_g = graupel_melting_pgmlt(q_g, T, p_full, rho, config, dt=None, N_g=N_g_arg)
        _has_g = _rate_g > 0.0
        _r_g = (jnp.clip(q_g, 0.0) / dt) / jnp.where(_has_g, _rate_g, 1.0)
        melt_graupel = jnp.where(_has_g, _rate_g * jnp.maximum(
            smooth_min(jnp.ones_like(_r_g), _r_g, MG2_CAP_SHARPNESS), 0.0), 0.0)
    elif config.do_graupel and config.do_graupel_melting:
        melt_graupel = graupel_melting_pgmlt(
            q_g, T, p_full, rho, config, dt=dt, N_g=N_g_arg)
    else:
        melt_graupel = jnp.zeros_like(jnp.clip(q_g, 0.0))

    # JOINT fusion heat limiter (codex iter-34 D): snow PSMLT + graupel PGMLT
    # each cap their OWN melt by the available above-freezing sensible heat, and
    # melt_ice has only a mass cap — but all three absorb L_f from the SAME
    # reservoir, so without a joint cap three species each melting near their
    # individual heat limit could cool the cell below 0 °C in one step. Scale
    # all three down proportionally so the SUM can't over-cool:
    #   (melt_ice+melt_snow+melt_graupel)·dt·L_f ≤ c_p·(T−T₀).
    total_melt = melt_ice + melt_snow + melt_graupel
    # MG2 mode: the temperature after the snow pre-melt cooling (user decision
    # 2026-10-20 4a)
    _T_cap = T - constants.L_f * minstsm / constants.c_pd if mg2_snow else T  # latent-ok: MG2 oracle constant (xlf)
    heat_avail = (constants.c_pd * jnp.maximum(_T_cap - constants.T_freeze, 0.0)
                  / (latent_heat_fusion(constants.T_freeze) * jnp.maximum(dt, 1.0e-12)))
    if mg2_snow:
        # Under the switch only graupel melts at a rate: melt_ice and
        # melt_snow are zeroed above (ice and snow melt instantly, MG2), so this
        # scale is graupel's.  Same smooth step (0 at 0 C, full after W) times
        # rounded heat cap as the instant melts (user decision 2026-10-21 b).
        melt_heat_scale = mg2_phase_change_fraction(
            _T_cap - constants.T_freeze, total_melt * dt,
            RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness, MG2_CAP_SHARPNESS)
    else:
        melt_heat_scale = jnp.where(
            total_melt > heat_avail,
            stable_div(heat_avail, jnp.maximum(total_melt, 1.0e-30)), 1.0)
    melt_ice = melt_ice * melt_heat_scale
    melt_snow = melt_snow * melt_heat_scale
    melt_graupel = melt_graupel * melt_heat_scale

    # 7. Bigg immersion freezing of SUPERCOOLED rain (releases L_f). Critical
    #    for the phase + buoyancy of cold convective updrafts, which otherwise
    #    carry liquid rain far above the freezing level. SAM freezes the dense
    #    frozen drops to GRAUPEL (do_graupel, the default, iter-34); the legacy
    #    do_graupel=False path routes them to snow instead.
    if config.rain_freeze_scheme == "bigg" and config.warm_rain_incloud:
        # CAM6 MG2 heterogeneous_rain_freezing on the in-precip rain; the MG2
        # rain mass/number limiters below bound it.
        freeze_rain, freeze_N_r = rain_freezing_bigg_mg2(
            q_ric, N_ric, lamr_ic, T, rho, precip_frac, config)
    elif config.rain_freeze_scheme == "bigg":
        freeze_rain, freeze_N_r = rain_freezing_bigg(
            q_r, N_r, T, rho, config, dt=dt)
    elif config.rain_freeze_scheme == "none":
        freeze_rain = jnp.zeros_like(jnp.clip(q_r, 0.0))
        freeze_N_r = jnp.zeros_like(freeze_rain)
    else:
        raise ValueError(
            f"Unknown rain_freeze_scheme: {config.rain_freeze_scheme!r}. "
            f"Expected 'bigg' (SAM Bigg 1953, default) or 'none'."
        )

    # Graupel rain accretion PRACG (cold branch): falling graupel sweeps up rain
    # which FREEZES onto it (q_r→q_g + L_f). dt=None ⇒ the shared rain donor
    # clamp below caps it ONCE with the other q_r sinks (no double-clamp).
    if config.do_graupel and config.do_graupel_rain_accretion:
        pracg = graupel_rain_accretion_pracg(q_r, N_r, q_g, T, rho, config,
                                             dt=None, N_g=N_g_arg)
    else:
        pracg = jnp.zeros_like(jnp.clip(q_r, 0.0))

    # === JOINT DONOR CLAMP for the non-sedimentation rain MASS sinks ===
    # Evaporation, Bigg freezing and PRACG are each individually clamped to
    # q_r/dt, but their SUM could still exceed it (codex iter-24 D). Rescale all
    # by a common factor so the combined non-sed removal ≤ q_r/dt; sedimentation
    # then accounts for the scaled sum via its extra_sink. Mass is conserved
    # (the matching q_v / q_s / q_g sources scale too).
    # CAM6 MG2 mode (warm_rain_incloud) replaces this with MG2's own rain
    # mass/number limiters below (after the q_c clamp, crediting the same-step
    # autoconversion+accretion source, with MG2's omsm factor).
    if not config.warm_rain_incloud:
        rain_nonsed_sink = evaporation + freeze_rain + pracg
        rain_scale = donor_clamp_scale(jnp.clip(q_r, 0.0), rain_nonsed_sink,
                                       dt)
        evaporation = evaporation * rain_scale
        freeze_rain = freeze_rain * rain_scale
        freeze_N_r = freeze_N_r * rain_scale
        pracg = pracg * rain_scale

    # === DONOR CLAMP for q_i sinks ===
    # q_i sinks sharing this explicit-Euler step: aggregation, melt_ice
    # (both also sources elsewhere, via riming_i / dq_r), AND ice
    # SUBLIMATION (the negative branch of dq_i_dep).  Without the joint
    # clamp the combined sinks · dt can exceed available q_i — each is
    # individually bounded but their SUM is not — sending q_i negative;
    # sublimation in particular could also overlap sedimentation below
    # (sed reserves up to q_i/dt independently).  Backport of the Thompson
    # fix.  Mass is conserved because each sink rate appears once in dq_i_dt
    # as a sink and once elsewhere as a source — a uniform rescale of both
    # pieces preserves the budget.  dq_i_dep's negative (sublimation) branch
    # is FINAL here: the later qv clamp only rescales its positive
    # (deposition) branch, so max(-dq_i_dep, 0) is the true sublimation sink.
    # CAM6 MG2 mode: aggregation + sublimation are limited by MG2's own
    # conservation of qi after the q_c limiter (below); melt_ice, which MG2
    # does not carry, keeps the donor clamp here on its own.
    ice_subl_sink = jnp.maximum(-dq_i_dep, 0.0)
    if config.warm_rain_incloud:
        qi_sink_total = melt_ice
    else:
        qi_sink_total = aggregation + melt_ice + ice_subl_sink
    qi_avail = jnp.clip(q_i, 0.0)
    qi_scale = donor_clamp_scale(qi_avail, qi_sink_total, dt)
    melt_ice = melt_ice * qi_scale
    if not config.warm_rain_incloud:
        aggregation = aggregation * qi_scale
        # Scale ONLY the sublimation (negative) branch of dq_i_dep; deposition
        # (positive, a q_i SOURCE) is unaffected.  The matching vapour source
        # (-dq_i_dep in dq_v_dt) and L_s heating read this same scaled value,
        # so mass + energy stay closed.
        dq_i_dep = jnp.where(dq_i_dep < 0.0, dq_i_dep * qi_scale, dq_i_dep)

    # Snow vapour deposition / sublimation PRDS must be known BEFORE the q_s
    # donor clamp so snow sublimation can be reserved against q_s jointly
    # with melt_snow (mirrors Thompson; the cloud-ice M1b tail is added so
    # the snow mass / latent-heat / vapour-sink budgets stay consistent).
    if mg2_snow:
        # MG2 snow sublimation in the precipitating clear air (<= 0), grid =
        # prds*precip_frac (micro_mg2_0.F90:1895); MG2 has no vapour
        # deposition onto snow (its snow growth from vapour is the Bergeron
        # term above, which draws on cloud liquid).
        prds = (mg2_snow_sublimation(
                    q_v, q_sat_mg2, q_sat_i_mg2, T, eps_s, q_sic, cf_eff,
                    precip_frac,
                    q_c_ic, q_iic) * precip_frac
                if config.do_snow_deposition else jnp.zeros_like(q_s))
    elif snow_double_moment and config.do_snow_deposition:
        prds = snow_deposition_m2005(
            q_v, q_s, N_s, q_sat_i, T, p_full, rho, config, dt=dt)
    else:
        prds = jnp.zeros_like(jnp.clip(q_s, 0.0))
    prds = prds + dep_to_snow_m1b

    # === DONOR CLAMP for q_s sinks ===
    # q_s sinks sharing this explicit step: melt_snow AND snow SUBLIMATION
    # (the negative branch of prds).  Each is individually q_s-limited but
    # their SUM (plus sedimentation, reserved separately below) can exceed
    # q_s/dt.  Backport of the Thompson joint clamp.
    # (CAM6 MG2 snow: MG2's own snow mass limiter, after the q_c limiter.)
    if not mg2_snow:
        snow_subl_sink = jnp.maximum(-prds, 0.0)
        qs_sink_total = melt_snow + snow_subl_sink
        qs_avail = jnp.clip(q_s, 0.0)
        qs_scale = donor_clamp_scale(qs_avail, qs_sink_total, dt)
        melt_snow = melt_snow * qs_scale
        # Scale only the sublimation (negative) branch of prds; deposition
        # (positive, a q_s SOURCE) is vapour-limited later by the qv clamp.
        prds = jnp.where(prds < 0.0, prds * qs_scale, prds)

    # === DONOR CLAMP for q_c sinks ===
    # Scale q_c-consuming processes (autoconversion, accretion, Bergeron,
    # riming) by a common factor so the total loss per timestep does not
    # exceed available q_c.  Without this clamp, default rates at dt = 1200s
    # in a mixed-phase column drive q_c negative on a single explicit step
    # (bergeron alone gives bergeron_rate * q_c * dt = 1.2 * q_c).  Mass is
    # conserved because each process's matching source term in dq_r/dq_i/dq_s
    # gets the same scale factor (the rates appear once as sinks in dq_c and
    # once as sources elsewhere, so a uniform rescale preserves the budget).
    #
    # Include the *evaporation* branch of saturation adjustment (negative
    # ``condensation``) in the q_c sink budget — otherwise a subsaturated
    # clear-air column with q_c just above zero can lose more q_c to
    # evaporation + accretion combined than is available, going negative
    # (Codex audit cycle 2: "subsaturated clear air can create negative
    # cloud water").  ``saturation_adjustment`` has already donor-clamped
    # ``-condensation`` against ``q_c`` in isolation; including it here
    # makes the joint budget consistent when other q_c sinks are active.
    cond_evap_sink = jnp.maximum(-condensation, 0.0)
    # Homogeneous freezing of cloud water below ≈−40 °C (SAM module_mp_graupel
    # .f90:4661-4669): all supercooled cloud water freezes to cloud ice, the
    # droplet number becomes ice number, and L_f is released. Smooth sigmoid
    # threshold for AD (SAM uses a hard T≤233.15 switch). The rain analog is
    # the steep Bigg rate (iter-24). Gated by ``do_homogeneous_freezing``.
    # Under prognostic_droplet_number MG2's instant homogeneous freezing runs
    # after sedimentation instead, whatever do_homogeneous_freezing says (user
    # decision 2026-10-20, 3b).
    if config.do_homogeneous_freezing and not mg2_snow:
        homo_frac = jax.nn.sigmoid(
            config.homogeneous_freeze_sharpness
            * (config.homogeneous_freeze_T - T))
        homo_freeze_c = (homo_frac * jnp.clip(q_c, 0.0)
                         / jnp.maximum(dt, 1.0e-10))
        # ICE-NUMBER source from homogeneous droplet freezing, as a RELAXATION
        # TOWARD THE DROPLET-NUMBER TARGET — NOT a per-step rate.
        #
        # The mass rate ``homo_freeze_c`` self-gates (∝ q_c → 0 in clear air).
        # The NUMBER, though, uses ``N_c_eff`` which under specified-Nc
        # (predict_Nc=False, or zero prognostic N_c) is the CONSTANT ``Nc_0``
        # (1e8 /m³). The original ``homo_frac·N_c_eff/ρ/dt`` form injected
        # ~Nc_0/ρ (≈1e8 /kg) ice crystals EVERY step into any cold cloudy
        # layer. Because specified N_c is never depleted, convective columns
        # that keep condensing trace q_c re-froze the full Nc_0 population each
        # step, so N_i accumulated without bound (~5e8 /kg per step) and
        # overflowed fp32 to NaN within ~5 steps of an RCEMIP restart — even
        # with a non-negativity floor and a LAMI cap (the cap's 1 µm ceiling
        # permits ~1e10 /kg, far above where the deposition/fall-speed terms
        # break down).
        #
        # Physically you can only freeze the droplets that EXIST: the ice
        # number contributed by homogeneous freezing approaches the droplet
        # concentration and then STOPS. Mirror the Cooper-nucleation
        # relaxation form (``clip(target − N_i, 0)/dt``) so the source
        # saturates at the per-mass droplet target instead of firing forever.
        # Gated on cloud presence (SAM's ``IF QC3D ≥ QSMALL``).
        # The droplet-number target is additionally capped at the ice-number
        # ceiling ``N_i_nuc_max`` (SAM 500 /L). The specified droplet number
        # (``Nc_0`` = 1e8 /m³, continental) is FAR above any realistic ice
        # crystal concentration; converting it wholesale gives N_i ~ 3e8 /kg,
        # which — though now bounded — still drives the deposition / fall-speed
        # terms past the fp32-stable range. Capping the FROZEN ice number at
        # the same physical ceiling Cooper nucleation already uses keeps N_i at
        # the proven-stable ~5e6 /kg scale.
        homo_target_N = jnp.minimum(
            jnp.clip(N_c_eff, 0.0), config.N_i_nuc_max
        ) / jnp.clip(rho, _RHO_FLOOR)
        # Count the crystals nucleated THIS step against the same ceiling.  In
        # cold cloudy air (T < homogeneous_freeze_T = 233 K with q_c > 0, so
        # RH_liq ~ 1 => RH_ice ~ 1.54 > S_hom(228 K) = 1.47) droplet freezing
        # and cirrus nucleation BOTH fire, and both relaxed toward their target
        # from the OLD N_i, stacking to ~1.5x the intended ice-number ceiling
        # (same double-count class as the Cooper/homogeneous one fixed at :414).
        # ``dN_i_nuc`` here already carries Cooper + homogeneous (folded at
        # :587).  ON-path only so the default graph is byte-identical; the same
        # correction is warranted for Cooper alone on the default path but that
        # is a compatibility-sensitive change for in-flight runs, deferred.
        if config.homogeneous_ice_nucleation:
            _homo_deficit = jnp.clip(
                homo_target_N - jnp.clip(N_i, 0.0)
                - dN_i_nuc * jnp.clip(dt, 1.0), 0.0)
        else:
            _homo_deficit = jnp.clip(homo_target_N - jnp.clip(N_i, 0.0), 0.0)
        homo_freeze_N = jnp.where(
            jnp.clip(q_c, 0.0) > 1.0e-14,
            homo_frac * _homo_deficit / jnp.maximum(dt, 1.0e-10),
            0.0,
        )
    else:
        homo_freeze_c = jnp.zeros_like(jnp.clip(q_c, 0.0))
        homo_freeze_N = jnp.zeros_like(homo_freeze_c)
    qc_sink_total = (dq_c_au + dq_c_ac + bergeron + riming_i + riming_s
                     + riming_g + cond_evap_sink + homo_freeze_c + bergs + het_frz_c)
    if _prog_nc:
        # MG2 droplet-number sinks from the UNLIMITED mass rates (nprc1, npra,
        # npsacws = rate*ncic/qcic, micro_mg_utils.F90:728-733, :1324-1330; the
        # qc mass limiter below scales mass only), on the size-reset in-cloud
        # ncic and the 5e-3-capped qcic; graupel riming adds its droplet share
        # (user decision 7a).  Grid-mean mass rates x in-cloud N/q = MG2's
        # (sum)*lcldm.  nsubc = 0 (MG2 :1549-1552); nnuccc + nnucct come in
        # het_frz_nc (cam6_bulk / cam6_hetfrz only, else 0).
        _has_c = q_c_ic >= MG2_QSMALL
        _nc_per_qc = mg2_presence(q_c_ic, config.mg2_presence_ramp_top) * jnp.where(
            _has_c, N_c_ic / jnp.where(_has_c, q_c_ic, 1.0), 0.0)
        nc_sink = (dq_c_au + dq_c_ac + riming_s + riming_g) * _nc_per_qc + het_frz_nc
        # MG2 conservation of nc with omsm (micro_mg2_0.F90:1628-1642), against
        # the post-activation grid-mean number.
        _nclim = nc_sink * dt > N_c_act
        _nc_lim = jnp.where(
            _nclim,
            N_c_act / dt / jnp.where(_nclim, nc_sink, 1.0) * _MG2_OMSM,
            1.0)
        nc_sink = nc_sink * _nc_lim
        # MG2 scales nnucct (the ice-number source) by the same nc ratio
        het_frz_ni = het_frz_ni * _nc_lim
        if _nc_pub:
            # APPLIED (post-limiter) sinks, split by process; they sum to
            # ``nc_sink`` up to round-off.
            _nc_terms = {
                "autoconversion": -dq_c_au * _nc_per_qc * _nc_lim,
                "accretion": -dq_c_ac * _nc_per_qc * _nc_lim,
                "riming_snow": -riming_s * _nc_per_qc * _nc_lim,
                "riming_graupel": -riming_g * _nc_per_qc * _nc_lim,
            }
            if _bulk_frz or _hetfrz:
                _nc_terms["heterogeneous_freezing"] = -het_frz_nc * _nc_lim
    qc_avail = jnp.clip(q_c, 0.0)
    if config.warm_rain_incloud:
        # CAM6 MG2 q_c limiter form (micro_mg2_0.F90:1566-1590): only where
        # the sinks would overdraw q_c, ratio = qc/dt/sinks x omsm.
        _qclim = qc_sink_total * dt > qc_avail
        qc_scale = jnp.where(
            _qclim,
            qc_avail / dt / jnp.where(_qclim, qc_sink_total, 1.0) * _MG2_OMSM,
            1.0)
    else:
        qc_scale = donor_clamp_scale(qc_avail, qc_sink_total, dt)
    homo_freeze_c = homo_freeze_c * qc_scale
    homo_freeze_N = homo_freeze_N * qc_scale
    dq_c_au = dq_c_au * qc_scale
    dq_c_ac = dq_c_ac * qc_scale
    bergeron = bergeron * qc_scale
    riming_i = riming_i * qc_scale
    riming_s = riming_s * qc_scale
    if mg2_snow:
        # MG2 scales msacwi with psacws but not nsacwi (micro_mg2_0.F90:1579-1580).
        msacwi = msacwi * qc_scale
    riming_g = riming_g * qc_scale
    bergs = bergs * qc_scale
    het_frz_c = het_frz_c * qc_scale     # MG2 scales mnuccc, mnucct, not their numbers
    # PGSACW: heavily-rimed snow converts to graupel. Uses the DONOR-CLAMPED
    # riming_s (so PGSACW ≤ the actual snow riming). It REDIRECTS a portion of
    # the riming to graupel — q_c still loses the full riming_s, snow gains
    # (riming_s − pgsacw), graupel gains pgsacw (mass conserved). The snow loses
    # number NSCNG = ρ_sn/(ρ_g−ρ_sn)·pgsacw/MG0·ρ (bounded by N_s/dt).
    if (snow_double_moment and config.do_graupel
            and config.do_snow_to_graupel and not mg2_route):
        pgsacw = snow_to_graupel_pgsacw(
            q_c, q_s, N_s, riming_s - msacwi if mg2_snow else riming_s,
            rho, config, dt)
        # NSCNG snow-number sink = (ρ_sn/(ρ_g−ρ_sn)·PGSACW)/MG0. PGSACW is a
        # MIXING-ratio rate [kg/kg/s] and MG0 the embryo mass [kg], so DUM/MG0 is
        # already a PER-MASS number rate [1/(kg·s)] — matching legoESM's per-mass
        # N_s (LAMS has no ρ_air). SAM's extra ·RHO would make it per-VOLUME;
        # dropped here (codex iter-38 D). Capped at N_s/dt.
        nscng = jnp.minimum(
            (config.rho_snow / (config.rho_graupel - config.rho_snow)
             * pgsacw / config.graupel_embryo_mass),
            jnp.clip(N_s, 0.0) / jnp.maximum(dt, 1.0e-12))
    else:
        pgsacw = jnp.zeros_like(jnp.clip(q_c, 0.0))
        nscng = jnp.zeros_like(pgsacw)
    # Scale the evaporation branch by the same factor: when condensation
    # is negative (evaporation), reduce its magnitude proportionally so
    # q_c doesn't go negative.  When condensation is positive
    # (saturation adjustment from supersaturation), the scaling does
    # nothing because ``cond_evap_sink = 0``.
    condensation = jnp.where(
        condensation < 0.0, condensation * qc_scale, condensation,
    )
    # Number tendency for autoconverted droplets must scale identically --
    # except in the CAM6 MG2 mode: MG2's q_c limiter scales prc but NOT the
    # rain-number source nprc (micro_mg2_0.F90:1575-1585).
    if not config.warm_rain_incloud:
        dN_r_au = dN_r_au * qc_scale

    if config.warm_rain_incloud:
        # CAM6 MG2 rain-MASS limiter (micro_mg2_0.F90:1660-1680), after the q_c
        # limiter: the in-precip rain sinks (evaporation, freezing, collection
        # by graupel here) may consume q_r PLUS this step's autoconversion +
        # accretion source, scaled by omsm = 1 - 1e-5 when they would
        # overdraw; only where the in-precip sink is >= qsmall.
        _rsrc = dq_c_au + dq_c_ac
        _rsink = evaporation + freeze_rain + pracg + pracs
        _rlim = (((_rsink - _rsrc) * dt > jnp.clip(q_r, 0.0))
                 & (_rsink / precip_frac >= MG2_QSMALL))
        _rscale = jnp.where(
            _rlim,
            (jnp.clip(q_r, 0.0) / dt + _rsrc)
            / jnp.where(_rlim, _rsink, 1.0) * _MG2_OMSM, 1.0)
        evaporation = evaporation * _rscale
        freeze_rain = freeze_rain * _rscale
        pracg = pracg * _rscale
        pracs = pracs * _rscale

    # (Routed here, after every rain limiter has acted on freeze_rain /
    # freeze_N_r.)  Route the Bigg-frozen rain by category: to GRAUPEL (SAM-faithful — dense
    # frozen drops) when do_graupel, else to SNOW (legacy). The L_f release is
    # identical either way (it stays in dT below); only the destination differs.
    # NUMBER routing: freeze_N_r always leaves the rain number; it arrives as
    # snow number on the legacy path (freeze_N_to_snow) and as GRAUPEL number
    # on the do_graupel path when a prognostic N_g is carried
    # (freeze_N_to_graupel in the graupel budget below, SAM NNUCCR).  Only
    # single-moment graupel — no N_g state — drops the frozen-drop number.
    # CAM6 MG2 mode has no graupel: frozen rain becomes SNOW, or CLOUD ICE
    # where the mean in-precip drop is smaller than DCS (micro_mg2_0.F90:
    # 1648-1656 mnuccri/nnuccri; qstend :1893-1895, qitend :1882-1886).
    freeze_to_ice = jnp.zeros_like(freeze_rain)
    freeze_N_to_ice = jnp.zeros_like(freeze_N_r)
    if mg2_route:
        to_ice = mg2_frozen_rain_ice_fraction(
            lamr_ic, config.ice_snow_d_auto, config.mg2_frozen_rain_ice_ramp_frac)
        freeze_to_graupel = jnp.zeros_like(freeze_rain)
        freeze_to_ice = to_ice * freeze_rain
        freeze_to_snow = freeze_rain - freeze_to_ice
        freeze_N_to_ice = to_ice * freeze_N_r
        freeze_N_to_snow = freeze_N_r - freeze_N_to_ice
    elif config.do_graupel:
        freeze_to_graupel = freeze_rain
        freeze_to_snow = jnp.zeros_like(freeze_rain)
        freeze_N_to_snow = jnp.zeros_like(freeze_N_r)
    else:
        freeze_to_graupel = jnp.zeros_like(freeze_rain)
        freeze_to_snow = freeze_rain
        freeze_N_to_snow = freeze_N_r

    # The vapour limits run BEFORE the MG2 qi limit (MG2 itself has none):
    # it credits deposition and nucleation, so it must credit what survives
    # them, or q_i goes negative when they bind.  They touch only the
    # positive (vapour-consuming) branches, which nothing between here and
    # the old site changes outside CAM6 MG2 mode.
    # === DONOR CLAMP for q_v sinks ===
    # The vapor budget in this scheme is ``dq_v_dt = -condensation +
    # evaporation - dq_i_dep``.  Positive ``condensation`` and positive
    # ``dq_i_dep`` together remove vapor; if their combined rate · dt
    # exceeds available ``q_v``, the explicit step drives q_v < 0.
    # ``saturation_adjustment`` clamps ``condensation`` against q_v in
    # isolation, but in a supersaturated icy layer the ice deposition
    # ``dq_i_dep`` can still over-draw q_v on its own or jointly with
    # condensation.  Mirror the q_c / q_i clamps: rescale all positive
    # vapor sinks (and their matching sources / latent heat) so the
    # combined removal cannot exceed the locally-available vapor mass.
    # Codex iter-25 finding #3.
    # Vapor donor clamp via the shared AD-safe helper
    # (donor_clamp_scale).  The helper's ``divisor_floor`` (default
    # 1e-15) keeps the VJP bounded under fp32 even for tiny
    # supersaturated icy layers where the sink is small but positive.
    # Snow vapour deposition/sublimation PRDS (incl. the M1b cloud-ice tail)
    # is now computed ABOVE, before the q_s donor clamp, so snow sublimation
    # is reserved against q_s jointly with melt_snow.  Its positive
    # (deposition) branch is vapour-limited just below; its negative
    # (sublimation) branch was already snow-limited by the q_s clamp.
    # Graupel vapor deposition/sublimation PRDG (the graupel analog of PRDS):
    # deposition (positive) joins the vapour-sink budget below; sublimation
    # (negative) shares the graupel with the melting (q_g donor clamp below).
    if config.do_graupel and config.do_graupel_deposition:
        prdg = graupel_deposition_prdg(
            q_v, q_g, q_sat_i, T, p_full, rho, config, dt=dt, N_g=N_g_arg)
    else:
        prdg = jnp.zeros_like(jnp.clip(q_g, 0.0))
    # === DONOR CLAMP for q_g sinks ===
    # Melting and sublimation are each limited to all of q_g; in warm dry air
    # their SUM is not, and the cell was left with negative graupel.  One factor
    # for both, as for q_i and q_s above (and WRF's Morrison scheme).
    qg_scale = donor_clamp_scale(
        jnp.clip(q_g, 0.0), melt_graupel + jnp.maximum(-prdg, 0.0), dt)
    melt_graupel = melt_graupel * qg_scale
    prdg = jnp.where(prdg < 0.0, prdg * qg_scale, prdg)
    if config.homogeneous_ice_nucleation:
        # === JOINT ICE-PHASE DEPOSITION BOUND === (ON-path only => the OFF
        # operation graph is unchanged.)
        # Cloud-ice deposition, snow PRDS and graupel PRDG all deposit vapour
        # onto ICE and all relax toward the SAME equilibrium q_sat_i, so their
        # SUM cannot exceed the available ice supersaturation in one explicit
        # step.  The per-branch cap at :502 bounds only cloud ice; with
        # pre-existing snow/graupel the parallel sinks push the total past it
        # (measured 228 K/222 hPa, dt=240 s, q_g = 1 g/kg: one step took
        # RH_ice 2.88 -> 0.52, a 48 % undershoot below ice saturation that the
        # next step partly sublimated back).  Liquid ``condensation`` is
        # deliberately EXCLUDED: it targets the LIQUID curve q_sat_l > q_sat_i,
        # so it is a physically distinct equilibrium, not part of this budget.
        # This is the ice-phase analogue of the q_c / q_i / q_v donor clamps and
        # uses the same AD-safe helper.
        # SCOPE (do not overstate): this is a FIXED-TEMPERATURE limiter on those
        # THREE deposition terms, NOT a guarantee that the step ends at
        # RH_ice >= 1.  The MI0 nucleation seed mass is a separate sink, liquid
        # condensation relaxes to a DIFFERENT curve, and the L_s release moves
        # q_sat_i itself (+1.24 K / +15.7 % q_sat_i in the q_g = 1 g/kg case).
        # Under the switch MG2's deposition limiter bounds cloud ice (13a).
        _ice_dep_total = ((jnp.zeros_like(dq_i_dep) if mg2_snow
                           else jnp.maximum(dq_i_dep, 0.0))
                          + jnp.maximum(prds, 0.0) + jnp.maximum(prdg, 0.0))
        _ice_dep_scale = donor_clamp_scale(
            jnp.maximum(q_v - q_sat_i, 0.0), _ice_dep_total, dt)
        # Scale ONLY the positive (deposition) branches; the negative
        # (sublimation) branches are condensate-limited, not vapour-limited,
        # and cloud-ice sublimation already carries its own symmetric bound.
        if not mg2_snow:
            dq_i_dep = jnp.where(dq_i_dep > 0.0, dq_i_dep * _ice_dep_scale, dq_i_dep)
        prds = jnp.where(prds > 0.0, prds * _ice_dep_scale, prds)
        prdg = jnp.where(prdg > 0.0, prdg * _ice_dep_scale, prdg)
    cond_pos = jnp.maximum(condensation, 0.0)
    # Nucleation mass source dq_i_nuc also consumes vapor (deposition onto
    # new crystals), so include it among the positive vapor sinks.
    if mg2_snow:
        # MG2's deposition limiter bounds cloud-ice deposition and nucleation (13a).
        qv_sink_total = cond_pos + jnp.maximum(prds, 0.0) + jnp.maximum(prdg, 0.0)
    else:
        qv_sink_total = (cond_pos + jnp.maximum(dq_i_dep, 0.0) + dq_i_nuc
                         + jnp.maximum(prds, 0.0) + jnp.maximum(prdg, 0.0))
    qv_avail = jnp.clip(q_v, 0.0)
    qv_scale = donor_clamp_scale(qv_avail, qv_sink_total, dt)
    # Scale only the positive (vapor-consuming) branch of condensation;
    # negative condensation (evaporation) is unaffected.
    condensation = jnp.where(condensation > 0.0, condensation * qv_scale, condensation)
    # Scale only the positive (vapor-consuming) DEPOSITION; sublimation
    # (negative dq_i_dep) is ice-limited not vapor-limited (Codex iter-8).
    if not mg2_snow:
        dq_i_dep = jnp.where(dq_i_dep > 0.0, dq_i_dep * qv_scale, dq_i_dep)
    # Same for the SNOW deposition PRDS (positive = vapour-limited; negative
    # sublimation is already snow-limited).
    prds = jnp.where(prds > 0.0, prds * qv_scale, prds)
    # ... and GRAUPEL deposition PRDG (positive vapour-limited; sublimation
    # graupel-limited). This scaling happens HERE, before every downstream use
    # of prdg — the sed extra_sink, the L_s heating, dq_v_dt and dq_g_dt all read
    # this SAME post-scale prdg, so vapour⇌graupel mass stays conserved when the
    # qv clamp fires (codex iter-36 D). Only the positive (deposition) branch is
    # vapour-limited; the negative (sublimation) branch is already q_g-limited.
    prdg = jnp.where(prdg > 0.0, prdg * qv_scale, prdg)
    # Nucleation is vapour-limited (deposition of MI0 seed mass onto new
    # crystals): scale BOTH the mass AND the number by the same qv_scale so
    # the SAM relation MNUCCD = NNUCCD·MI0 is preserved under the donor
    # clamp (Codex iter-9: don't create number without its seed mass).
    if not mg2_snow:
        dq_i_nuc = dq_i_nuc * qv_scale
        dN_i_nuc = dN_i_nuc * qv_scale
    else:
        # MG2 deposition limits (user decisions 2026-10-21 S10.6 10a, 13a; mg2_cam_inputs = MG2's own number).
        _dep, dq_i_nuc, dN_i_nuc = mg2_deposition_limiter(
            q_v, T, q_sat_i_mg2, q_c, qc_scale, jnp.maximum(dq_i_dep, 0.0), dq_i_nuc,
            dN_i_nuc, dt, 1.0 / MG2_CAP_SHARPNESS,
            presence_top=config.mg2_presence_ramp_top, keep_number=config.mg2_cam_inputs)
        dq_i_dep = _dep + jnp.minimum(dq_i_dep, 0.0)

    if config.warm_rain_incloud:
        # MG2 conservation of qi (micro_mg2_0.F90:1717-1735), after the q_c
        # and rain limiters: ice autoconversion + sublimation may take q_i
        # (less the donor-clamped melt_ice) plus this step's ice sources,
        # x omsm, where they would overdraw.  Grid-mean rates, so MG2's
        # lcldm/icldm/precip_frac weights are already folded in.  prai (ice
        # accreted by snow, mg2_snow_accretes_ice) shares the ratio, as in MG2.
        _isrc = (jnp.maximum(dq_i_dep, 0.0) + dq_i_nuc + bergeron + riming_i
                 + homo_freeze_c + freeze_to_ice + het_frz_c)
        if mg2_snow:
            _isrc = _isrc + msacwi
        _isnk = aggregation + prai + jnp.maximum(-dq_i_dep, 0.0)
        _iav = jnp.clip(jnp.clip(q_i, 0.0) - melt_ice * dt, 0.0)
        qi_scale = mg2_qi_conservation_ratio(
            _iav, _isrc, _isnk, dt, _MG2_OMSM, width=config.mg2_qi_limit_width)
        aggregation = aggregation * qi_scale
        prai = prai * qi_scale
        dq_i_dep = jnp.where(dq_i_dep < 0.0, dq_i_dep * qi_scale, dq_i_dep)
    # Ice-number transfer of the ice->snow autoconversion (an N_i sink and,
    # under double-moment snow, the N_s source), from the FINAL (clamped)
    # aggregation.
    if mg2_snow and _ice_to_snow == "mg_ferrier":
        # MG2 ice_autoconversion NUMBER (micro_mg_utils.F90:884):
        # nprci = n0i/(lami*180) exp(-lami*dcs) = N_i/180 exp(-lami*dcs) where
        # the Ferrier mass rate is active, scaled with it by the q_i donor
        # clamp, capped at N_i/dt like the other branches.
        if mg2_snow:
            # MG2 conservation of ni (micro_mg2_0.F90:1749-1761): nprci may
            # take N_i plus this step's ice-number sources, x omsm; the
            # approved smooth min at sharpness 100.  nsubi = 0.
            _nisrc = (dN_i_nuc + nsacwi + het_frz_ni
                      + freeze_N_to_ice / jnp.clip(rho, _RHO_FLOOR))
            # The limited sink with its exact product derivative
            # (mg2_limited_sink): a gate on the factor alone drops the
            # sink x (stock/sink) cancellation, and the gate keyed on the
            # stock N_i closed exactly at N_i = 0 with q_i > 0, where the
            # post-process number then carried a tangent 1e5 too large
            # (.physics-validator/mg2_absent_gradient_gate/README.md, s. 7).
            # nprai (mg2_snow_accretes_ice; 0 when off) shares the limiter
            # with nprci, as in MG2: both are parts of the one total sink.
            _ni_stock = jnp.clip(N_i, 0.0)
            _ni_snk = nprci_ferrier + nprai
            dN_i_autoconv = mg2_limited_sink(
                nprci_ferrier, _ni_stock, _nisrc, _ni_snk, dt,
                _MG2_OMSM, width=1.0 / MG2_CAP_SHARPNESS)
            nprai = mg2_limited_sink(
                nprai, _ni_stock, _nisrc, _ni_snk, dt,
                _MG2_OMSM, width=1.0 / MG2_CAP_SHARPNESS)
        else:
            dN_i_autoconv = jnp.minimum(nprci_ferrier * qi_scale,
                                        jnp.clip(N_i, 0.0) / jnp.clip(dt, 1.0))
    elif _ice_to_snow in ("m2005_autoconv", "mg_ferrier"):
        _cons22 = (
            jnp.pi * config.rho_cloud_ice
            * config.ice_snow_d_auto ** 3 / 6.0
        )
        dN_i_autoconv = jnp.minimum(
            aggregation / _cons22,
            jnp.clip(N_i, 0.0) / jnp.clip(dt, 1.0),
        )
    else:
        dN_i_autoconv = aggregation * jnp.clip(N_i, 0.0) / jnp.clip(q_i, 1.0e-15)

    if mg2_snow:
        # MG2 conservation of snow mixing ratio (micro_mg2_0.F90:1769-1781):
        # sublimation may take q_s plus this step's snow sources, x omsm, where
        # it would overdraw and the in-precip sublimation is >= qsmall.
        _ssrc = (aggregation + prai + pracs
                 + (riming_s - msacwi if mg2_snow else riming_s) + bergs
                 + freeze_to_snow)
        _slim = (((-prds - _ssrc) * dt > jnp.clip(q_s, 0.0))
                 & (-prds / precip_frac >= MG2_QSMALL))
        prds = prds * jnp.where(
            _slim,
            (jnp.clip(q_s, 0.0) / dt + _ssrc)
            / jnp.where(_slim, -prds, 1.0) * _MG2_OMSM, 1.0)
        # MG2 snow self-aggregation (grid = nsagg*precip_frac, :1963) and the
        # conservation of snow number (:1785-1801; nsubs = 0 in MG2): the
        # aggregation sink may take N_s plus this step's number sources
        # (ice autoconversion nprci, frozen rain on the do_graupel=False path).
        nsagg_mg2 = (mg2_snow_self_aggregation(q_sic, N_sic, T, rho, config)
                     * precip_frac
                     if config.do_snow_aggregation else jnp.zeros_like(q_s))
        _nsrc = dN_i_autoconv + freeze_N_to_snow / jnp.clip(rho, _RHO_FLOOR)
        # gradient only: no factor derivative where snow is absent (forward
        # unchanged; see div_gated_tangent)
        nsagg_mg2, _nskip = mg2_snow_number_limiter(
            nsagg_mg2, N_s, _nsrc, dt, _MG2_OMSM, q_s >= MG2_QSMALL)
        snow_number_limiter_skipped = jnp.sum(_nskip, axis=-1).astype(T.dtype)
    if config.warm_rain_incloud:
        # MG2 limit on rain evaporation + snow and ice sublimation, after every
        # conservation limiter (micro_mg2_0.F90:1805-1850): none of them may
        # take the cell past liquid saturation at the end of the step.  MG2
        # takes the rain-number loss nsubr from the evaporation BEFORE this
        # limit (:1687), so that value is kept for it.
        evaporation_nsubr = evaporation
        _pre, _prds, _isub = mg2_precip_sublimation_limiter(
            q_v, T, p_full, -evaporation,
            prds if mg2_snow else jnp.zeros_like(prds),
            jnp.minimum(dq_i_dep, 0.0), jnp.maximum(dq_i_dep, 0.0), dq_i_nuc,
            dt, cap_sharpness=config.cam_qsat_cap_sharpness)
        evaporation = -_pre
        if mg2_snow:
            prds = _prds
        dq_i_dep = jnp.maximum(dq_i_dep, 0.0) + _isub


    # Number sinks/sources that share the step with rain/ice sedimentation,
    # defined here (before it) so the MG2 post-source rain state below can
    # include them.  melt_ice / dq_i_dep / evaporation are FINAL here.
    _qi_floor = jnp.clip(q_i, 1.0e-15)
    _ni_pos = jnp.clip(N_i, 0.0)
    dN_i_melt = melt_ice * _ni_pos / _qi_floor
    # Rain-number loss during evaporation (SAM NSUBR, module_mp_graupel.f90:
    # 2177-2181): NSUBR = (PRE·dt/q_r)·N_r/dt = −evap·N_r/q_r — the same
    # fraction of number removed as mass, so the mean drop size is preserved
    # and N_r does not go stale as rain evaporates. evap is already donor-
    # clamped to q_r/dt, so the removed fraction ≤ 1 (SAM's MAX(-1,DUM)).
    if config.warm_rain_incloud:
        # CAM6 MG2 nsubr = pre*nr/qr on the ACTUAL qr (micro_mg2_0.F90:1688):
        # no 1e-15 floor (it under-removed number where q_r < 1e-15); only
        # where rain evaporates (MG2 'if pre < 0', :1687), which also keeps
        # the 1/q_r out of cells where q_r is tiny and nothing evaporates.
        _qr_pos = (evaporation_nsubr > 0.0) & (q_r > 0.0)
        dN_r_evap = jnp.where(
            _qr_pos,
            evaporation_nsubr * jnp.clip(N_r, 0.0)
            / jnp.where(_qr_pos, q_r, 1.0),
            0.0)
    else:
        dN_r_evap = evaporation * jnp.clip(N_r, 0.0) / jnp.clip(q_r, 1e-15)
    # NSMLTR / NGMLTR (SAM module_mp_graupel.f90:2189-2203, applied at :2211
    # NR3DTEN += (NSUBR - NSMLTR - NGMLTR)): every melted snow flake / graupel
    # particle becomes a RAIN drop — number is conserved across the phase
    # change, at the same fractional rate as the melted mass.  These are also
    # the NSMLTS/NGMLTG sinks of the snow/graupel number budgets below (single
    # owner: defined once here, reused there).  melt_snow / melt_graupel are
    # FINAL at this point (joint fusion-heat scale + donor clamps applied
    # above).  N_s/N_g are per-mass [1/kg] while N_r is per-volume [1/m^3],
    # hence the *rho on the rain-side source.  Without this the melted number
    # simply vanished: rain in melting layers under-counted drops -> too-large
    # mean size -> too-fast fallout / too-little evaporation.
    melt_N_to_rain = jnp.zeros_like(q_r)
    # NMLTR from cloud ice: melted crystals become rain drops (the Morrison
    # reference transfers this number; snow/graupel below already did — the
    # cloud-ice channel was missing, codex 2026-07-28).  dN_i_melt is
    # per-mass; *rho converts to the per-volume rain number.
    melt_N_to_rain = melt_N_to_rain + dN_i_melt * rho
    if snow_double_moment:
        dN_s_melt = melt_snow * jnp.clip(N_s, 0.0) / jnp.clip(q_s, 1e-15)
        melt_N_to_rain = melt_N_to_rain + dN_s_melt * rho
    if graupel_double_moment:
        dN_g_melt = melt_graupel * jnp.clip(N_g, 0.0) / jnp.clip(q_g, 1e-15)
        melt_N_to_rain = melt_N_to_rain + dN_g_melt * rho
    # === SEDIMENTATION ===
    # Faithfulness: the m2005_psd mass-/number-weighted fall speeds are pinned to
    # the gSAM MICRO_M2005 Fortran oracle to round-off (rel 1e-12) in
    # tests/unit/test_m2005_fall_speed_faithful.py — rain/ice mass (UMR/UMI) via
    # the sedimentation surface flux precip = V_t*q*rho, and every species' mass
    # AND number speed (UNR/UNI/UMS/UNS/UMG/UNG, snow+graupel in double-moment
    # mode) via a sedimentation_tendency intercept.  NOTE `config` is already
    # flavor-resolved here (line ~178): `config.fall_b_i` is 0.865 (gSAM MK tune)
    # for morrison_flavor="sam" but 1.0 (M2005-original) for the DEFAULT "mg" —
    # the runtime default ice fall exponent is NOT the raw-default 0.865.
    rho_sfc = rho[:, -1:]
    rho_ratio = rho / jnp.clip(rho_sfc, _RHO_FLOOR)
    if config.fall_speed_scheme == "m2005_psd":
        # Faithful SAM M2005 mass-weighted PSD fall speeds for the DOUBLE-
        # MOMENT species (rain via N_r, cloud ice via N_i; slopes
        # module_mp_graupel.f90:1640 / 2549, UM 1854-1855 / 4230-4238):
        #   LAMR = (π·ρ_w·N_r/q_r)^⅓,  LAMI = (ρ_ci·π·N_i/q_i)^⅓   (per-mass
        #     N[/kg], q[kg/kg]; NO ρ factor — matches the EFFI/deposition slope)
        #   UM   = a·Γ(4+b)/6 · LAM^−b · (ρ_su/ρ)^0.54
        # clamped to SAM's slope + "realistic fallspeed" limits. Snow/graupel use
        # this SAM PSD fall speed only when a prognostic N_s/N_g is supplied (the
        # snow_double_moment / graupel_double_moment branches below); the DEFAULT
        # single-moment path keeps the legacy bulk q-power V_t (snow) / fixed-N0G
        # closure (graupel).
        dum = safe_pow(config.rho_su / jnp.clip(rho, _RHO_FLOOR), _FALL_RHO_EXP)
        # Cloud ICE uses the Ikawa-Saito 1991 density exponent 0.35 (gSAM
        # AIN=(RHOSU/RHO)^0.35·AI, module_mp_graupel.f90:1542/4230), NOT the
        # 0.54 Heymsfield-Bensemer that rain/snow use (ARN/ASN=DUM·a) — so ice
        # falls slightly SLOWER in thin upper-trop air than the 0.54 form (the
        # 0.54 over-sped the anvil ice ~20-30%; iter-209 fix, pairs with #6).
        # The CAM6 MG2 mode does not use these: its cloud ice falls at MG2's
        # speeds in mg2_ice_sedimentation (below).
        dum_i = safe_pow(config.rho_su / jnp.clip(rho, _RHO_FLOOR), _FALL_RHO_EXP_ICE)
        cons4 = math.gamma(4.0 + config.fall_b_r) / 6.0
        cons28 = math.gamma(4.0 + config.fall_b_i) / 6.0
        qr_pos = jnp.clip(q_r, 0.0)
        qi_pos = jnp.clip(q_i, 0.0)
        # Floor q in the slope denominator (empty cell ⇒ large LAM ⇒ small
        # drops ⇒ clamp to LAM_max ⇒ V_t masked to 0 below). The 1e-20 floor
        # is a pure AD/zero-division safety floor (jnp.maximum gates the grad).
        # UNIT NOTE: SAM's LAMR/LAMI use PER-MASS number [#/kg]. In legoESM
        # N_i IS per-mass (Cooper nucleation divides by ρ), but N_r is stored
        # PER-VOLUME [#/m³] (the warm-rain autoconversion source dN_r∝ρ/x* and
        # the self-collection mean-drop mass q_r·ρ/N_r both treat it per-vol).
        # So LAMR converts N_r→per-mass via N_r/ρ (extra ρ in the denominator),
        # while LAMI uses N_i/q_i directly. QSMALL=1e-14 matches SAM.
        lamr = safe_pow(
            stable_div(jnp.pi * constants.rho_water * jnp.clip(N_r, 0.0),
                       jnp.maximum(rho * qr_pos, 1.0e-20)), 1.0 / 3.0)
        lamr = jnp.clip(lamr, config.lamr_min, config.lamr_max)
        V_t_r = config.fall_a_r * cons4 * safe_pow(lamr, -config.fall_b_r) * dum
        V_t_r = jnp.minimum(V_t_r, _VT_CAP_RAIN * dum)
        V_t_r = jnp.where(qr_pos > 1.0e-14, V_t_r, 0.0)
        lami = safe_pow(
            stable_div(config.rho_cloud_ice * jnp.pi * jnp.clip(N_i, 0.0),
                       jnp.maximum(qi_pos, 1.0e-20)), 1.0 / 3.0)
        lami = jnp.clip(lami, lami_lo, lami_hi)
        V_t_i = config.fall_a_i * cons28 * safe_pow(lami, -config.fall_b_i) * dum_i
        dum_i_cap = _VT_CAP_SNOW_ICE * dum_i
        V_t_i = jnp.minimum(V_t_i, dum_i_cap)
        V_t_i = jnp.where(qi_pos > 1.0e-14, V_t_i, 0.0)
        if snow_double_moment:
            # SAM PSD snow fall speeds (module_mp_graupel.f90:1719/1854-1856):
            #   LAMS = (π·ρ_sn·N_s/q_s)^⅓ (per-mass N_s), clamped;
            #   UMS = AS·Γ(4+BS)/6·LAMS^−BS·(ρ_su/ρ)^0.54  (mass), cap 1.2·dum;
            #   UNS = AS·Γ(1+BS)·LAMS^−BS·(ρ_su/ρ)^0.54     (number).
            qs_pos = jnp.clip(q_s, 0.0)
            lams = safe_pow(
                stable_div(config.rho_snow * jnp.pi * jnp.clip(N_s, 0.0),
                           jnp.maximum(qs_pos, 1.0e-20)), 1.0 / 3.0)
            lams = jnp.clip(lams, config.lams_min, config.lams_max)
            cons3_s = math.gamma(4.0 + config.fall_b_s) / 6.0
            cons5_s = math.gamma(1.0 + config.fall_b_s)
            V_t_s = config.fall_a_s * cons3_s * safe_pow(
                lams, -config.fall_b_s) * dum
            V_t_s = jnp.minimum(V_t_s, _VT_CAP_SNOW_ICE * dum)
            V_t_s = jnp.where(qs_pos > 1.0e-14, V_t_s, 0.0)
            V_n_s = config.fall_a_s * cons5_s * safe_pow(
                lams, -config.fall_b_s) * dum
            V_n_s = jnp.minimum(V_n_s, _VT_CAP_SNOW_ICE * dum)
            V_n_s = jnp.where(qs_pos > 1.0e-14, V_n_s, 0.0)
        else:
            V_t_s = config.a_v_s * safe_pow(
                jnp.clip(q_s, 0.0) * rho_ratio, config.b_v_s)
            V_t_s = jnp.clip(V_t_s, 0.0, _VT_CLIP_FROZEN)
            V_n_s = V_t_s
        # NUMBER-weighted fall speeds UNR/UNI (SAM module_mp_graupel.f90:
        # 1857/4237 rain, 4230 ice; caps 4268-4271): UN = a·Γ(1+b)/6·… no —
        # UNR=ARN·CONS6/LAMR^BR with CONS6=Γ(1+BR), UNI=AIN·CONS27/LAMI^BI with
        # CONS27=Γ(1+BI). Number falls SLOWER than mass (UNR/UMR=Γ(1+b)/(Γ(4+b)/6)
        # ≈0.31), so number sediments with size-sorting (big particles, which
        # carry more mass, fall faster). Same realistic-fallspeed caps as mass.
        cons6 = math.gamma(1.0 + config.fall_b_r)
        cons27 = math.gamma(1.0 + config.fall_b_i)
        V_n_r = config.fall_a_r * cons6 * safe_pow(lamr, -config.fall_b_r) * dum
        V_n_r = jnp.minimum(V_n_r, _VT_CAP_RAIN * dum)
        V_n_r = jnp.where(qr_pos > 1.0e-14, V_n_r, 0.0)
        V_n_i = config.fall_a_i * cons27 * safe_pow(lami, -config.fall_b_i) * dum_i
        V_n_i = jnp.minimum(V_n_i, dum_i_cap)
        V_n_i = jnp.where(qi_pos > 1.0e-14, V_n_i, 0.0)
    elif config.fall_speed_scheme == "bulk_qpower":
        # Legacy Marshall-Palmer bulk: V_t = a_v·(q·ρ/ρ_sfc)^b_v with
        # fractional exponents; safe_pow guards cold-start (q=0) AD.
        V_t_r = config.a_v_r * safe_pow(jnp.clip(q_r, 0.0) * rho_ratio, config.b_v_r)
        V_t_r = jnp.clip(V_t_r, 0.0, _VT_CLIP_RAIN)
        V_t_i = config.a_v_i * safe_pow(jnp.clip(q_i, 0.0) * rho_ratio, config.b_v_i)
        V_t_i = jnp.clip(V_t_i, 0.0, _VT_CLIP_FROZEN)
        V_t_s = config.a_v_s * safe_pow(jnp.clip(q_s, 0.0) * rho_ratio, config.b_v_s)
        V_t_s = jnp.clip(V_t_s, 0.0, _VT_CLIP_FROZEN)
        # Bulk scheme: number sediments at the mass fall speed (no PSD size-
        # sorting available without the PSD slope).
        V_n_r, V_n_i, V_n_s = V_t_r, V_t_i, V_t_s
    else:
        raise ValueError(
            f"Unknown fall_speed_scheme: {config.fall_speed_scheme!r}. "
            f"Expected 'm2005_psd' (SAM PSD mass-weighted, default) or "
            f"'bulk_qpower' (legacy)."
        )

    # Graupel fall speed. Default is the single-moment fixed-N0G intercept
    # closure (graupel_lamg with N_g=None); a prognostic N_g selects the SAM
    # double-moment PSD slope (LAMG=(π·ρ_g·N_g/q_g)^⅓). UMG = AG·Γ(4+BG)/6·
    # LAMG^(−BG)·(ρ_su/ρ)^0.54, capped at a realistic graupel terminal
    # velocity (graupel falls FAST — denser than snow).
    if config.do_graupel:
        dum_g = safe_pow(config.rho_su / jnp.clip(rho, _RHO_FLOOR), _FALL_RHO_EXP)
        lamg = graupel_lamg(q_g, rho, config, N_g=N_g_arg)
        cons7_g = math.gamma(4.0 + config.fall_b_g) / 6.0
        V_t_g = config.fall_a_g * cons7_g * safe_pow(
            lamg, -config.fall_b_g) * dum_g
        V_t_g = jnp.minimum(V_t_g, _VT_CAP_GRAUPEL * dum_g)
        V_t_g = jnp.where(jnp.clip(q_g, 0.0) > 1.0e-14, V_t_g, 0.0)
        # NUMBER-weighted graupel fall speed UNG = AG·Γ(1+BG)·LAMG^(−BG)·dum
        # (slower than mass ⇒ size-sorting), only needed for double-moment N_g.
        cons8_g = math.gamma(1.0 + config.fall_b_g)
        V_n_g = config.fall_a_g * cons8_g * safe_pow(
            lamg, -config.fall_b_g) * dum_g
        V_n_g = jnp.minimum(V_n_g, _VT_CAP_GRAUPEL * dum_g)
        V_n_g = jnp.where(jnp.clip(q_g, 0.0) > 1.0e-14, V_n_g, 0.0)
    else:
        V_t_g = jnp.zeros_like(jnp.clip(q_g, 0.0))
        V_n_g = V_t_g

    # Rain sedimentation ORDER.  Default: the PRE-source pools with the
    # same-step non-sedimentation sinks reserved in the flux cap (Morrison's
    # inherited split, see the module docstring).  CAM6 MG2
    # (warm_rain_incloud): rain sediments the POST-source state
    # dumr = qr + qrtend*dt, dumnr = max(nr + nrtend*dt, 0) (0 where
    # dumr < qsmall), with fall speeds re-diagnosed from it on the in-precip
    # PSD (micro_mg2_0.F90:2067-2068, :2185-2215), and no reservation (the
    # sources and sinks are already in dumr).
    if config.warm_rain_incloud:
        dq_r_src = (dq_c_au + dq_c_ac - evaporation + melt_ice + melt_snow
                    + melt_graupel - freeze_rain - pracg - pracs)
        # CAM6 MG2 rain-NUMBER limiter (micro_mg2_0.F90:1683-1709): the
        # number sinks (evaporation nsubr, freezing, self-collection nragg)
        # may consume N_r plus this step's autoconversion source, x omsm.
        _nsink = dN_r_evap + freeze_N_r - dN_r_selfcoll + npracs
        _nlim = (_nsink - dN_r_au) * dt > jnp.clip(N_r, 0.0)
        _nscale = jnp.where(
            _nlim,
            (jnp.clip(N_r, 0.0) / dt + dN_r_au)
            / jnp.where(_nlim, _nsink, 1.0) * _MG2_OMSM, 1.0)
        dN_r_evap = dN_r_evap * _nscale
        freeze_N_r = freeze_N_r * _nscale
        if mg2_snow:
            freeze_N_to_ice = freeze_N_to_ice * _nscale
            freeze_N_to_snow = freeze_N_to_snow * _nscale
        elif not config.do_graupel:
            # the snow-number destination follows the limited freezing
            freeze_N_to_snow = freeze_N_r
        dN_r_selfcoll = dN_r_selfcoll * _nscale
        npracs = npracs * _nscale
        dN_r_src = (dN_r_au + dN_r_selfcoll - dN_r_evap - freeze_N_r - npracs
                    + melt_N_to_rain)
        q_r_sed = q_r + dq_r_src * dt
        # MG2 sizes the fall speeds from the in-precip post-process number
        # dumnr = max((nr + nrtend dt)/precip_frac, 0) (micro_mg2_0.F90:2068,
        # :2160) and zeroes the number only in the grid-mean copy it
        # transports, where dumr < qsmall (:2209, :2215).
        _N_r_post = jnp.maximum(N_r + dN_r_src * dt, 0.0)
        N_r_sed = jnp.where(q_r_sed < MG2_QSMALL, 0.0, _N_r_post)
        if config.fall_speed_scheme == "m2005_psd":
            # MG2 size_dist_param_basic on the in-precip (dumr, dumnr) and
            # umr/unr = min(arn Gamma(4+br)/6 | Gamma(1+br) lamr^-br,
            # 9.1 rhof) where lamr >= qsmall (:2160-2178).  N/q is unchanged
            # by the precip_frac division, so the slope uses the grid ratio.
            # MG2's rhof = (rhosu/rho)^0.54 has no density floor (:895).
            _in_p = q_r_sed / precip_frac > MG2_QSMALL
            _den = jnp.where(_in_p, rho * q_r_sed, 1.0)
            _lamr_s = jnp.clip(
                safe_pow(stable_div(jnp.pi * constants.rho_water * _N_r_post, _den),
                         1.0 / 3.0),
                config.lamr_min, config.lamr_max)
            # a trace must not steer the gradient of the inflow from above
            _lamr_s = mg2_absent_gradient_gate(_lamr_s, q_r_sed)
            _umr, _unr = mg2_rain_fall_speeds(_lamr_s, rho, config)
            V_t_r = jnp.where(_in_p, _umr, 0.0)
            V_n_r = jnp.where(_in_p, _unr, 0.0)
        else:
            V_t_r = config.a_v_r * safe_pow(
                jnp.clip(q_r_sed, 0.0) * rho_ratio, config.b_v_r)
            V_t_r = jnp.clip(V_t_r, 0.0, _VT_CLIP_RAIN)
            V_n_r = V_t_r
        rain_sed_reserve = None
    else:
        q_r_sed = q_r
        N_r_sed = N_r
        rain_sed_reserve = evaporation + freeze_rain + pracg
    if mg2_snow:
        # CAM6 MG2 snow sediments the POST-source state (grid dums = qs +
        # qstend*dt, dumns = max(ns + nstend*dt, 0), 0 where dums < qsmall) at
        # the 'final' fall speeds of the in-precip PSD of that state
        # (micro_mg2_0.F90:2067-2069, :2183-2216); no reservation, the sources
        # and sinks are already in it.
        dN_s_src = (dN_i_autoconv + nsagg_mg2
                    + freeze_N_to_snow / jnp.clip(rho, _RHO_FLOOR))
        q_s_sed = q_s + (aggregation + prai + pracs + riming_s + bergs + prds
                         + freeze_to_snow) * dt
        _ns_post = jnp.maximum(N_s + dN_s_src * dt, 0.0)
        _, _lams_sed = mg2_snow_slope(q_s_sed / precip_frac,
                                      _ns_post / precip_frac, config)
        _lams_sed = mg2_absent_gradient_gate(_lams_sed, q_s_sed)
        V_t_s, V_n_s = mg2_snow_fall_speeds(_lams_sed, rho, config)
        N_s_sed = jnp.where(q_s_sed < MG2_QSMALL, 0.0, _ns_post)
        snow_sed_reserve = None
    else:
        q_s_sed = q_s
        N_s_sed = N_s
        snow_sed_reserve = melt_snow + jnp.maximum(-prds, 0.0)
    # Joint donor caps: each `extra_sink` is the in-column sink that
    # shares the same explicit-Euler step as sedimentation.
    # Without these, the post-donor-clamp in-column sinks (aggregation +
    # melt_ice for q_i, melt_snow for q_s, evaporation for q_r) ALREADY
    # consume up to q/dt, AND sed independently can drain another q/dt
    # — driving the pool negative.  Mirrors the iter-29 q_r/evap fix.
    # MG2 CFL sub-stepping (static gate; 1 = the one-pass flux-capped form).
    # One nstep per species from max(mass-, number-weighted) fall speed, as
    # micro_mg2_0.F90 does, so mass and number fall in lock-step.
    if config.sed_cfl_substeps_strict and not config.sed_cfl_substeps:
        raise ValueError(
            "MorrisonConfig.sed_cfl_substeps_strict=True needs "
            "sed_cfl_substeps=True (nothing to check otherwise)")
    if (not isinstance(config.sed_cfl_substeps_max, int)
            or isinstance(config.sed_cfl_substeps_max, bool)
            or not 1 <= config.sed_cfl_substeps_max
            <= SED_CFL_SUBSTEPS_MAX_LIMIT):
        raise ValueError(
            "MorrisonConfig.sed_cfl_substeps_max must be an int in "
            f"[1, {SED_CFL_SUBSTEPS_MAX_LIMIT}] (the sub-step loop cost is "
            f"linear in it), got {config.sed_cfl_substeps_max!r}")
    _nsub_max = int(config.sed_cfl_substeps_max)
    _nsub = (_nsub_max if config.sed_cfl_substeps else 1)
    _wsub = config.sed_cfl_substeps_width  # RULE 5, see output.fading_substep
    # The fall speed that sets the number of sub-steps: MG2's cap of it, or None = the
    # actual speeds.  Graupel, the other flavours and bulk_qpower keep theirs.
    if not isinstance(config.sed_cfl_substeps_from_cap, bool):
        raise TypeError("MorrisonConfig.sed_cfl_substeps_from_cap must be a bool, got "
                        f"{config.sed_cfl_substeps_from_cap!r}")
    _from_cap = (config.sed_cfl_substeps_from_cap and config.warm_rain_incloud
                 and config.fall_speed_scheme == "m2005_psd")
    _count_r = mg2_fall_speed_cap("rain", rho, config) if _from_cap else None
    _count_s = mg2_fall_speed_cap("snow", rho, config) if _from_cap and mg2_snow else None
    dN_i_subl = jnp.maximum(-dq_i_dep, 0.0) * _ni_pos / _qi_floor
    if mg2_snow:
        dN_i_subl = jnp.zeros_like(dN_i_subl)    # MG2 sublim_factor = 0 (S10.6 4a)
    _mg2_ice_sed = config.warm_rain_incloud and config.fall_speed_scheme == "m2005_psd"
    _ni_cap_sink = None
    if _mg2_ice_sed:
        # CAM6 MG2 cloud-ice sedimentation in micro_mg2_0.F90 order: the
        # POST-PROCESS ice dumi = qi + qitend dt, dumni = max(ni + nitend dt, 0)
        # is both sized (:2063-2064, :2088-2089, MG2 fall speeds :2119-2147)
        # and transported (:2206-2214, :2232-2316), no sinks reserved, with
        # MG2's sub-steps and the sublimation of ice falling into a smaller
        # cloud fraction (icldm = cf_eff here).  The process terms are those
        # of dq_i_dt / dN_i_dt below without sedimentation.
        dq_i_src = (dq_i_dep + dq_i_nuc + bergeron + riming_i - aggregation - prai
                    - melt_ice + homo_freeze_c + freeze_to_ice + het_frz_c)
        dN_i_src = (dN_i_nuc - dN_i_autoconv - nprai + homo_freeze_N - dN_i_melt
                    - dN_i_subl + freeze_N_to_ice / jnp.clip(rho, _RHO_FLOOR)
                    + het_frz_ni)
        if mg2_snow:
            dq_i_src = dq_i_src + msacwi
            dN_i_src = dN_i_src + nsacwi
        if _ni_cap == "mg2_nimax":
            # MG2 caps the PROCESS tendency (:1974-1976) before the ice is
            # sized and transported, and before melting; the removed crystals
            # are the number budget's explicit sink.
            _proc, _ni_cap_sink = mg2_ice_number_cap(
                N_i, dN_i_src + dN_i_melt, _nimax, dt, config.cirrus_rel_width)
            dN_i_src = _proc - dN_i_melt
        _q_i_post = q_i + dq_i_src * dt
        (sed_i, sed_N_i, sed_qv_i, sed_T_i, precip_i,
         _req_i) = mg2_ice_sedimentation(
            _q_i_post, jnp.maximum(N_i + dN_i_src * dt, 0.0), cf_eff, rho,
            p_half, dt, _nsub, config, dcs, presence_top=config.mg2_presence_ramp_top,
            slope_log_width=config.mg2_ice_slope_log_width)
    sed_r, precip_r, _req_r = sedimentation_tendency(
        q_r_sed, rho, V_t_r, dz, dt=dt,
        return_surface_flux=True,
        extra_sink=rain_sed_reserve,
        n_substeps_max=_nsub, cfl_speed=V_n_r, return_substeps=True,
        count_width=_wsub, count_speed=_count_r,
    )
    if not _mg2_ice_sed:
        sed_i, precip_i, _req_i = sedimentation_tendency(
            q_i, rho, V_t_i, dz, dt=dt, return_surface_flux=True,
            extra_sink=(aggregation + prai + melt_ice
                        + jnp.maximum(-dq_i_dep, 0.0)),
            n_substeps_max=_nsub, cfl_speed=V_n_i, return_substeps=True,
            count_width=_wsub,
        )
    sed_s, precip_s, _req_s = sedimentation_tendency(
        q_s_sed, rho, V_t_s, dz, dt=dt, return_surface_flux=True,
        extra_sink=snow_sed_reserve,
        n_substeps_max=_nsub, cfl_speed=V_n_s, return_substeps=True,
        count_width=_wsub, count_speed=_count_s,
    )
    # Graupel sedimentation. In-column q_g sinks sharing the step are melting
    # AND sublimation (the negative PRDG branch); both reserve mass so sed +
    # melt + sublimation ≤ q_g/dt (deposition is a SOURCE, not in the clamp).
    sed_g, precip_g, _req_g = sedimentation_tendency(
        q_g, rho, V_t_g, dz, dt=dt, return_surface_flux=True,
        extra_sink=melt_graupel + jnp.maximum(-prdg, 0.0),
        n_substeps_max=_nsub, cfl_speed=V_n_g, return_substeps=True,
        count_width=_wsub,
    )
    # Required (unclipped) count, max over species; the number calls below
    # share each species' count (cfl_speed pairs mass and number speeds).
    _sed_poison = None
    if config.sed_cfl_substeps:
        sed_substeps_required = jnp.maximum(
            jnp.maximum(_req_r, _req_i), jnp.maximum(_req_s, _req_g))
        if config.sed_cfl_substeps_strict:
            # Strict gate + NaN poison (see ``sedimentation_overflow_guard``):
            # the abort rides on the sedimentation tendencies and surface
            # fluxes, and ``_sed_poison`` multiplies EVERY returned field.
            ((sed_substeps_required, sed_r, sed_i, sed_s, sed_g,
              precip_r, precip_i, precip_s, precip_g),
             _sed_poison) = sedimentation_overflow_guard(
                sed_substeps_required, _nsub_max,
                (sed_substeps_required, sed_r, sed_i, sed_s, sed_g,
                 precip_r, precip_i, precip_s, precip_g),
                "Morrison sedimentation: a column needs more CFL sub-steps "
                f"than MorrisonConfig.sed_cfl_substeps_max={_nsub_max} (the "
                "loop clamps and the species falls slower than its terminal "
                "speed); shorten the physics sub-step or raise the cap")
    else:
        sed_substeps_required = None
    # NUMBER sedimentation (so the rain/ice number falls WITH the mass and the
    # PSD stays consistent in a column). N_i is per-mass ⇒ the same flux form
    # as q (sedimentation_tendency directly). N_r is per-VOLUME ⇒ sediment
    # N_r/ρ (per-mass) and multiply the tendency back by ρ; the SAME ρ_eff is
    # used for the divide AND the routine so the flux is exactly V·N_r in all
    # layers (codex iter-23 A — a bare clip in only the divide would corrupt
    # the flux where ρ<0.1). ρ_eff is constant over the step ⇒ ρ·d(N_r/ρ)/dt =
    # dN_r/dt and the per-volume flux divergence is exact.
    rho_eff = jnp.maximum(rho, _RHO_FLOOR)
    sed_N_r = rho_eff * sedimentation_tendency(
        jnp.clip(N_r_sed, 0.0) / rho_eff, rho_eff, V_n_r, dz, dt=dt,
        n_substeps_max=_nsub, cfl_speed=V_t_r, count_width=_wsub, count_speed=_count_r)
    # Ice-NUMBER sinks sharing this step with number sedimentation — melt,
    # sublimation (both mass-proportional; melt_ice / dq_i_dep are FINAL
    # donor-clamped values here) and the ice->snow autoconversion number
    # transfer.  Computed BEFORE the sedimentation call so their sum is
    # RESERVED via extra_sink: without the joint reservation, sedimentation
    # could remove all N_i on top of these sinks, the non-negativity floor
    # would clamp, and the post-step LAMI lower bound would then RECREATE
    # number to match surviving q_i — an artificial ice-number source with
    # no phase-transfer counterpart (codex 2026-07-28 round 2).
    # (dN_i_subl: defined before the sedimentation calls, above.)
    # (dN_i_autoconv: defined after the q_i donor clamp, above.)
    if not _mg2_ice_sed:
        sed_N_i = sedimentation_tendency(
            jnp.clip(N_i, 0.0), rho, V_n_i, dz, dt=dt,
            extra_sink=dN_i_melt + dN_i_subl + dN_i_autoconv + nprai,
            n_substeps_max=_nsub, cfl_speed=V_t_i, count_width=_wsub)
    if snow_double_moment:
        # N_s is per-mass ⇒ same flux form as q (UNS number-weighted speed).
        sed_N_s = sedimentation_tendency(
            jnp.clip(N_s_sed, 0.0), rho, V_n_s, dz, dt=dt,
            n_substeps_max=_nsub, cfl_speed=V_t_s, count_width=_wsub, count_speed=_count_s)
    if graupel_double_moment:
        # N_g per-mass ⇒ same flux form as q (UNG number-weighted speed).
        sed_N_g = sedimentation_tendency(
            jnp.clip(N_g, 0.0), rho, V_n_g, dz, dt=dt,
            n_substeps_max=_nsub, cfl_speed=V_t_g, count_width=_wsub)


    # === LATENT HEATING ===
    L_v = constants.L_v  # latent-ok: Morrison/MG2 oracle constant
    L_s = constants.L_s  # latent-ok: Morrison/MG2 oracle constant
    L_f = constants.L_f  # latent-ok: Morrison/MG2 oracle constant
    c_pd = constants.c_pd

    dT_dt = (
        L_v * condensation / c_pd
        - L_v * evaporation / c_pd
        + L_s * (dq_i_dep + dq_i_nuc + prds + prdg) / c_pd  # +snow/graupel dep
        # Cloud water → ice/snow freezing releases latent heat of fusion
        # (~333 kJ/kg).  Bergeron is liquid → ice via the WBF mechanism,
        # riming is supercooled-droplet capture by ice/snow.  Both are
        # phase changes that release L_f; the moist-enthalpy invariant
        # ``h = c_pd T + L_v q_v - L_f q_ice`` requires this term for
        # column conservation.  Magnitude estimate: ~2 K/day at default
        # rates in mixed-phase clouds.
        + L_f * (bergeron + riming_i + riming_s + riming_g) / c_pd
        - L_f * (melt_ice + melt_snow + melt_graupel) / c_pd
        + L_f * freeze_rain / c_pd          # Bigg rain freezing releases L_f
        + L_f * pracg / c_pd                # rain frozen onto graupel (PRACG)
        + L_f * pracs / c_pd                # rain frozen onto snow (MG2 pracs)
        + L_f * homo_freeze_c / c_pd        # cloud-water homogeneous freezing
        + L_f * bergs / c_pd                # MG2 Bergeron onto snow (liquid -> snow)
        + L_f * het_frz_c / c_pd            # MG2 immersion + contact droplet freezing
    )
    if mg2_snow:
        # MG2 instantaneous snow melt at the start of the call (tlat, :1159)
        dT_dt = dT_dt - L_f * minstsm / dt / c_pd
        # and its rain freezing below -40 C (tlat, :1202-1204)
        dT_dt = dT_dt + L_f * _prefrz / dt / c_pd

    # === COMBINE TENDENCIES ===
    dq_v_dt = -condensation + evaporation - dq_i_dep - dq_i_nuc - prds - prdg
    dq_c_dt = (
        condensation - dq_c_au - dq_c_ac - bergeron - riming_i - riming_s
        - riming_g - homo_freeze_c - bergs - het_frz_c
    )
    dq_r_dt = (
        dq_c_au + dq_c_ac - evaporation + melt_ice + melt_snow + melt_graupel
        - freeze_rain - pracg - pracs + sed_r
    )
    dq_i_dt = (
        dq_i_dep + dq_i_nuc + bergeron + riming_i - aggregation - prai
        - melt_ice + homo_freeze_c + sed_i + freeze_to_ice + het_frz_c
    )
    # Snow riming grows snow EXCEPT the portion PGSACW that converts to graupel.
    dq_s_dt = (aggregation + prai + pracs + (riming_s - pgsacw) - melt_snow
               + freeze_to_snow + prds + bergs + sed_s)
    if mg2_snow:
        dq_i_dt = dq_i_dt + msacwi      # splinters leave the snow's rime share
        dq_s_dt = dq_s_dt - msacwi
    # Graupel (single-moment): gains the Bigg-frozen rain + cloud-water riming
    # (PSACWG) + rain accretion (PRACG) + snow→graupel conversion (PGSACW) +
    # vapor deposition (PRDG, can be negative=sublimation), loses melt → rain,
    # sediments (fast).
    dq_g_dt = (freeze_to_graupel + riming_g + pracg + pgsacw + prdg
               - melt_graupel + sed_g)

    # AD-safe number-concentration tendencies (issue #249).
    #
    # ``dN_c_dt = -dq_c_au · ρ / x_c``: ``x_c = q_c·ρ/N_c`` has no
    # upstream clip (``effective_Nc`` clips ``N_c`` only), so ``x_c``
    # can land anywhere in ``(0, ∞)`` including the AD-unsafe range
    # ``(1e-20, 1e-15)`` where the legacy ``clip(x_c, 1e-20)`` floor
    # was inactive but ``-dq_c_au·ρ / x_c²`` cotangents reached
    # ``∼1e30`` — the dominant NaN-gradient source in the issue's
    # repro.  ``safe_divide(eps=1e-15)`` masks the unphysical residue
    # below the cloud-water scale (``q_c=1e-7 kg/kg`` → ``x_c ≈ 1e-15
    # kg``); cells that legitimately contain cloud stay in the divide
    # branch.  ``dq_c_au ∝ q_c² ∝ x_c²`` also vanishes there, so
    # ``fill=0.0`` matches the physical limit.
    #
    # ``dN_i_dt`` keeps the legacy ``clip(q_i, 1e-15) + divide`` form:
    # the floor is large enough relative to ``aggregation ∝ q_i`` that
    # the divide's cotangent stays bounded, and ``clip``'s zero VJP in
    # the floor-active branch already breaks the AD propagation.
    # ``safe_divide`` here would lose the trace-positive
    # ``q_i ∈ (0, 1e-15)`` scaling of the legacy expression
    # (``aggregation · N_i / 1e-15 ∝ q_i``); the per-mass-rate rewrite
    # is also non-equivalent in that regime (codex round 4).  Issue
    # #249 listed this as a vanishing-numerator site, but the
    # ``q_i``-floor clip already saves the AD path.
    # Cloud-droplet NUMBER sink from RIMING (SAM NPSACWS/NPSACWG, codex iter-35
    # B): ice/snow/graupel each sweep up cloud droplets at the SAME collection
    # kernel for number as for mass, so the number removed per unit time is the
    # rimed-mass fraction × N_c (NPSACW/PSACW = N_c/q_c). The riming masses are
    # already donor-clamped (qc_scale ⇒ Σ sinks ≤ q_c/dt), so this is bounded by
    # N_c/dt. Without it, riming would shrink the mean droplet size (lower q_c,
    # same N_c) and spuriously slow autoconversion in mixed-phase cloud.
    dN_c_riming = ((riming_i + riming_s + riming_g)
                   * jnp.clip(N_c, 0.0) / jnp.clip(q_c, 1e-15))
    if _prog_nc:
        # MG2 nctend (micro_mg2_0.F90:1947) + activation re-applied everywhere
        # (:2019-2022).
        dN_c_dt = -nc_sink + npccn
        if _nc_pub:
            _nc_terms["activation"] = npccn
    elif getattr(config, "predict_Nc", False):
        dN_c_dt = safe_divide(-dq_c_au * rho, x_c, eps=1e-15) - dN_c_riming
    else:
        # SAM dopredictNc=.false.: droplet number is the specified constant Nc_0
        # (used via N_c_eff); the prognostic field is NOT evolved, so no sink can
        # drive it negative.
        dN_c_dt = jnp.zeros_like(q_c)
    # Bigg freezing removes the frozen rain drops from the rain number.
    dN_r_dt = (dN_r_au + dN_r_selfcoll - dN_r_evap - freeze_N_r - npracs + sed_N_r
               + melt_N_to_rain)
    # Ice-number sink from ice→snow autoconversion. For SAM PRCI the removed
    # crystals are DCS-SIZED, so NPRCI = PRCI / m_DCS (m_DCS = CONS22 =
    # π·ρ_ci·DCS³/6), clamped to N_i/dt (codex iter-20 B) — NOT the mean-mass
    # rate, which would over-remove number. The heuristic scheme keeps the
    # legacy mean-mass form (clip(q_i,1e-15) floor preserves the AD path).
    # +homo_freeze_N: cloud droplets that homogeneously freeze become ice
    # crystals (SAM NI3D += NC3D).
    #
    # Number leaves WITH the mass (SAM: melting/sublimation deplete NI3D
    # alongside QI3D).  Without these sinks, sedimented crystals melt or
    # sublimate their MASS away while their NUMBER accumulates forever —
    # measured as century5's residual Ni^max growth engine (argmax at
    # 277 K, surface level: +4 C "ice number" with no melting sink,
    # 2026-07-28; the same surface pile ended century3 at N_i=1e193).
    dN_i_dt = (dN_i_nuc - dN_i_autoconv - nprai + homo_freeze_N + sed_N_i
               - dN_i_melt - dN_i_subl
               + freeze_N_to_ice / jnp.clip(rho, _RHO_FLOOR) + het_frz_ni)
    if mg2_snow:
        dN_i_dt = dN_i_dt + nsacwi      # unscaled source (capped below under cirrus_number_cap)
    if _ni_cap == "mg2_nimax":
        if _ni_cap_sink is None:    # not the MG2 ice-sedimentation lane
            _ni_cap_sink = mg2_ice_number_cap(
                N_i, dN_i_dt - sed_N_i + dN_i_melt, _nimax, dt,
                config.cirrus_rel_width)[1]
        dN_i_dt = dN_i_dt - _ni_cap_sink

    # MG2 order (micro_mg2_0.F90:2232-2377, then :2536-2700): the heating of
    # the ice and droplet sedimentation (the sublimated / evaporated inflow
    # into a smaller cloud fraction, tlat :2296, :2367) is in t + tlat/cpp
    # dt before the post-sedimentation snow melt, ice melt and homogeneous
    # freezing test it, so it is added first.
    if _mg2_ice_sed:
        # vapour and latent cooling of the ice that falls into clear air
        # during the MG2 ice sedimentation above (qvlat, tlat, :2290-2296)
        dq_v_dt = dq_v_dt + sed_qv_i
        dT_dt = dT_dt + sed_T_i
    if _prog_nc or _sed_spec:
        # MG2 cloud-droplet sedimentation on the post-process state
        # (micro_mg2_0.F90:2056-2377; user decision 9a), sharing the
        # sedimentation sub-step cap, its required-count report and strict
        # error (user decision 2026-10-20).  N_c is per volume here.
        if _prog_nc:
            _nc_sed_kg = (N_c + dN_c_dt * dt) / rho
        else:
            # MG2 nccons: the fall speeds see the in-cloud number ncnst/rho
            # (:2074-2076), here N_c_eff (the specified number every other
            # warm-rain rate reads, per volume, in cloud), handed over as the
            # grid mean because the routine divides by lcldm.  The number
            # sediments too in MG2, but the specified number is not evolved
            # here, so only the mass, vapour, heat and surface terms are kept.
            _nc_sed_kg = N_c_eff / rho * cf_eff
        (sed_c, sed_nc_kg, sed_qv, sed_T, precip_c,
         _req_c) = mg2_cloud_sedimentation(
            q_c + dq_c_dt * dt, _nc_sed_kg, cf_eff, T, rho,
            p_half, dt, _nsub, presence_top=config.mg2_presence_ramp_top,
            count_width=_wsub,
            # RULE 5: the fall-speed size reset rounded by its width (0 = MG2's
            # hard clip; KNOWN DIFFERENCE in mg2_droplet_fall_coefficients)
            number_cap_log_width=config.mg2_drop_sed_reset_log_width,
            slope_log_width=config.mg2_drop_sed_reset_log_width)
        if config.sed_cfl_substeps:
            sed_substeps_required = jnp.maximum(sed_substeps_required, _req_c)
            if config.sed_cfl_substeps_strict:
                _overflow_c = jnp.any(_req_c > _nsub_max)
                sed_c, sed_nc_kg, sed_qv, sed_T, precip_c = eqx.error_if(
                    (sed_c, sed_nc_kg, sed_qv, sed_T, precip_c), _overflow_c,
                    "Morrison cloud-droplet sedimentation: a column needs more "
                    "CFL sub-steps than MorrisonConfig.sed_cfl_substeps_max="
                    f"{_nsub_max}; shorten the physics sub-step or raise the cap")
                _sed_poison = jnp.where(_overflow_c, jnp.nan, _sed_poison)
        dq_c_dt = dq_c_dt + sed_c
        if _prog_nc:
            dN_c_dt = dN_c_dt + sed_nc_kg * rho
            if _nc_pub:
                _nc_terms["sedimentation"] = sed_nc_kg * rho
        dq_v_dt = dq_v_dt + sed_qv
        dT_dt = dT_dt + sed_T
    if mg2_snow:
        # MG2's post-sedimentation rain pool (micro_mg2_0.F90:2511-2512, :2527),
        # taken before the snow melt below adds to it: the rain the freezing at
        # -40 C acts on.  Number per kg here.
        _dumr = jnp.maximum(q_r + dq_r_dt * dt, 0.0)
        _dumnr = jnp.where(_dumr < MG2_QSMALL, 0.0,
                           jnp.maximum(N_r + dN_r_dt * dt, 0.0) / rho)
        dN_s_mg2 = dN_s_src + sed_N_s
        if config.do_snow_melting:
            # MG2 melting of snow AFTER sedimentation (micro_mg2_0.F90:2536-
            # 2566), on the post-step snow and temperature, sedimentation
            # heating included, before the final size re-adjustments: melted
            # snow -> rain, flakes -> drops.
            _dums = jnp.maximum(q_s + dq_s_dt * dt, 0.0)
            _dumns = jnp.where(_dums < MG2_QSMALL, 0.0,
                               jnp.maximum(N_s + dN_s_mg2 * dt, 0.0))
            _m2, _n2 = mg2_instant_snow_melt(
                T + dT_dt * dt, _dums, _dumns, mg2_instant_widths(config)[0])
            dq_s_dt = dq_s_dt - _m2 / dt
            dN_s_mg2 = dN_s_mg2 - _n2 / dt
            dq_r_dt = dq_r_dt + _m2 / dt
            dN_r_dt = dN_r_dt + _n2 * rho / dt          # N_r per-volume
            dT_dt = dT_dt - L_f * _m2 / dt / c_pd
        # MG2 freezing of rain below rainfrze = -40 C after sedimentation
        # (micro_mg2_0.F90:2571-2610) on t + tlat/cpp dt, the sedimentation
        # heating and the snow-melt cooling included, heat-limited so the air
        # is not warmed above rainfrze.  The frozen drops go to snow where
        # lamr < 1/Dcs, the slope of the grid-mean rain, and to cloud ice
        # otherwise (:2591-2602), so a drop at the slope bound 1/lamr = Dcs
        # (500 um) goes to ice: the size switch with ice_at_dcs.
        # Graupel takes none of it, with do_graupel too: the CAM6 reference has
        # no graupel.  The ice share is added after the instant ice melt below,
        # which sees MG2's dumi, the ice before this freezing.  The rain loss
        # is the sum of the two shares, so they add up to it exactly.  The
        # rain loses the frozen share of its number; snow or ice gains that
        # share of the number size_dist_param_basic re-adjusted to the slope
        # bounds (it updates dumnr in place between the two, :2589-2602).
        _fr_w = mg2_instant_widths(config)[1]
        _fr_m, _fr_n = mg2_instant_rain_freeze(T + dT_dt * dt, _dumr, _dumnr, _fr_w)
        _dumnr_adj, _lamr_g = mg2_rain_size_dist(_dumr, _dumnr * rho, rho,
                                                 config.lamr_min, config.lamr_max)
        _fr_n_dest = mg2_instant_rain_freeze(T + dT_dt * dt, _dumr, _dumnr_adj / rho,
                                             _fr_w)[1]
        _to_ice = mg2_frozen_rain_ice_fraction(
            _lamr_g, config.ice_snow_d_auto, config.mg2_frozen_rain_ice_ramp_frac,
            ice_at_dcs=True)
        _postfrz_ice = _to_ice * _fr_m
        _postfrz_snow = _fr_m - _postfrz_ice
        _postfrz_N_ice = _to_ice * _fr_n_dest
        _postfrz = _postfrz_ice + _postfrz_snow
        dq_r_dt = dq_r_dt - _postfrz / dt
        dN_r_dt = dN_r_dt - _fr_n * rho / dt          # N_r per-volume
        dq_s_dt = dq_s_dt + _postfrz_snow / dt
        dN_s_mg2 = dN_s_mg2 + (_fr_n_dest - _postfrz_N_ice) / dt
        dT_dt = dT_dt + L_f * _postfrz / dt / c_pd
    if mg2_snow:
        # MG2 instant ice melt -> droplets and homogeneous freezing on the
        # post-sedimentation state (micro_mg2_0.F90:2503-2685; decisions 4b, 1a,
        # 2a, 2026-10-20 smooth switch-on of width 4/sharpness), in every CAM6
        # run (2026-10-22, 2a).  The droplet number moves only where it is
        # prognostic; elsewhere N_c is not evolved.
        _q_c_raw = q_c + dq_c_dt * dt
        (_q_c_end, _N_c_end, _q_i_end, _N_i_end, _T_end, _melt, _frz,
         _chg) = mg2_instant_ice_melt_homog_freeze(
            _q_c_raw, (N_c + dN_c_dt * dt) / rho, q_i + dq_i_dt * dt,
            N_i + dN_i_dt * dt, T + dT_dt * dt, config.homogeneous_freeze_T,
            RAMP_WIDTH_PER_SHARPNESS / config.melt_sharpness,
            RAMP_WIDTH_PER_SHARPNESS / config.homogeneous_freeze_sharpness,
            presence_top=config.mg2_presence_ramp_top)
        # added as increments on the raw post state (end - raw), so a cell's
        # existing tendency survives in single precision; heat from the masses
        _dqc = jnp.where(_chg, (_q_c_end - _q_c_raw) / dt, 0.0)
        dq_c_dt = dq_c_dt + _dqc
        if _prog_nc or config.predict_Nc:
            _dnc_mf = jnp.where(
                _chg, (_N_c_end * rho - (N_c + dN_c_dt * dt)) / dt, 0.0)
            dN_c_dt = dN_c_dt + _dnc_mf
            if _nc_pub:
                _nc_terms["ice_melt_homog_freeze"] = _dnc_mf
        dq_i_dt = dq_i_dt + jnp.where(
            _chg, (_q_i_end - (q_i + dq_i_dt * dt)) / dt, 0.0)
        dN_i_dt = dN_i_dt + jnp.where(
            _chg, (_N_i_end - (N_i + dN_i_dt * dt)) / dt, 0.0)
        dT_dt = dT_dt + constants.L_f * (_frz - _melt) / (constants.c_pd * dt)  # latent-ok: Morrison/MG2 oracle constant
        _qc_ice_melt = _melt / dt
        _qc_homog = _dqc - _qc_ice_melt
        # the cloud-ice share of the rain frozen after sedimentation (above)
        dq_i_dt = dq_i_dt + _postfrz_ice / dt
        dN_i_dt = dN_i_dt + _postfrz_N_ice / dt
    if _prog_nc:
        # MG2 final droplet mean-size re-adjust (micro_mg2_0.F90:2743-2753,
        # :2812-2830; Q2'a).
        _dnc_pre = dN_c_dt
        dN_c_dt = mg2_droplet_number_readjust(
            q_c + dq_c_dt * dt, N_c + dN_c_dt * dt, N_c, cf_eff, rho, dt, dN_c_dt,
            presence_top=config.mg2_presence_ramp_top,
            log_width=config.mg2_drop_readjust_log_width)
        if _nc_pub:
            _nc_terms["size_readjust"] = dN_c_dt - _dnc_pre
            _dnc_pre = dN_c_dt
        # MG2's last droplet-number write (micro_mg2_0.F90:2913): no cloud
        # water left after the step => no droplets.
        _on = mg2_presence(q_c + dq_c_dt * dt, config.mg2_presence_ramp_top)
        dN_c_dt = _on * dN_c_dt + (1.0 - _on) * (-N_c / dt)
        if _nc_pub:
            _nc_terms["no_cloud_clear"] = dN_c_dt - _dnc_pre

    # === Non-negativity floor on the cloud/rain/ice NUMBER tendencies ===
    # Each individual number sink above is bounded (evap/riming ∝ N/dt,
    # ice autoconv clamped to N_i/dt), but their SUM — plus an inward
    # sedimentation divergence — can still overshoot the locally
    # available number in one explicit step and drive N negative. A
    # negative number concentration is unphysical and poisons every
    # PSD-derived quantity (mean mass q·ρ/N, slope λ, fall speed),
    # cascading to NaN. Cap the NET sink so the post-step number cannot
    # fall below zero; positive sources pass through. N_s/N_g already
    # get the equivalent treatment via their LAMS/LAMG consistency
    # limiters (``n_s_new``/``n_g_new``) below.
    if not _prog_nc:
        # MG2 has no net floor: its re-adjust and number clear above keep the
        # number consistent (user decision 2026-10-20, removed in S10.4).
        dN_c_dt = jnp.maximum(dN_c_dt, -jnp.clip(N_c, 0.0) / jnp.clip(dt, 1.0))
    dN_r_dt = jnp.maximum(dN_r_dt, -jnp.clip(N_r, 0.0) / jnp.clip(dt, 1.0))
    dN_i_dt = jnp.maximum(dN_i_dt, -jnp.clip(N_i, 0.0) / jnp.clip(dt, 1.0))

    # SAM-style N_r consistency CEILING (the LAMMAXR side of module_mp_graupel
    # .f90's in-place "adjust var check" — the rain analog of the N_i/N_s/N_g
    # limiters below; rain was the ONE two-moment species missing a prognostic
    # number repair): cap the POST-STEP rain number so LAMR cannot exceed
    # lamr_max w.r.t. the POST-STEP mass, and CLEAR orphan number below
    # QSMALL.  N_r is per-VOLUME [1/m^3] (HydrometeorState conventions), so
    # the PSD bound carries the rho*q_r factor of the LAMR slope used by the
    # fall-speed/evaporation/Bigg kernels above
    # (lamr = (pi*rho_w*N_r/(rho*q_r))^(1/3)):
    #   N_r_hi = lamr_max^3 * rho * q_r_new / (pi*rho_w).
    # Forensics (2026-08-04, cldF_fsd cell 9576, diagnosis_cell9576.md):
    # without this ceiling the transport-side naive positivity clip inflated
    # N_r to 1e15-1e25 /m^3 (2000+ cells above 1e8 by day 465), pinning LAMR
    # at lamr_max => sub-drizzle V_t_r (~0.4 m/s) => rain could not
    # precipitate; ~55 kg/m^2 of water pooled in one lowest-layer cell and
    # locked into a period-2 graupel<->rain melt/freeze flip-flop
    # (+-115 K/step) whose Bigg freeze removes mass 4.2e6x faster
    # (fractionally) than number (the orphan-number ratchet), ending in the
    # day-540 NaN.
    # (The warm_rain_incloud branch above is the CAM6 MG2 re-adjustment and
    # applies BOTH bounds -- user decision 2026-10-19; the paragraph below
    # describes the default branch.)
    # DELIBERATELY CEILING-ONLY: the SAM check also RAISES N_r to the
    # lamr_min (big-drop) floor, but on the failing campaign state 66% of
    # cell-levels sit BELOW the window (measured, _probe_cell9576_i_healthy),
    # so the floor would broadly perturb warm-rain number dynamics
    # (self-collection, NSUBR) far outside this defect — it needs its own
    # validated change.  The ceiling alone removes the death mechanism.
    # The jnp.where keeps the ORIGINAL dN_r_dt BITWISE wherever the ceiling
    # and the orphan clearing are no-ops, so a cell at-or-below the window
    # with q_r above QSMALL is exactly unchanged — EXCEPT within the fp
    # margin band described below: a post-step number within
    # 4*eps*max(N_r, ceiling) of the ceiling is now clipped (and its rate
    # recomputed) where it previously passed through.
    q_r_new = jnp.maximum(jnp.clip(q_r, 0.0) + dq_r_dt * dt, 0.0)
    _cr_psd = jnp.pi * constants.rho_water
    if config.warm_rain_incloud:
        # CAM6 MG2 'final' rain re-adjustment (micro_mg2_0.F90:2746-2747,
        # :2765, :2873-2889, :2913): on the in-precip post-step state
        # dumr = min(max(qr+qrtend*dt,0)/precip_frac, 0.01), BOTH slope
        # bounds re-adjust the number (nrtend = (dumnr*precip_frac-nr)/dt),
        # and the number is cleared where qr+qrtend*dt < qsmall.
        _q_ip = jnp.minimum(q_r_new / precip_frac, MG2_QRIC_MAX)
        n_r_hi = (config.lamr_max ** 3 * rho * _q_ip / _cr_psd) * precip_frac
        n_r_lo = jnp.where(
            _q_ip > MG2_QSMALL,
            (config.lamr_min ** 3 * rho * _q_ip / _cr_psd) * precip_frac, 0.0)
    else:
        n_r_hi = config.lamr_max ** 3 * rho * q_r_new / _cr_psd
    n_r_post = jnp.clip(N_r, 0.0) + dN_r_dt * dt
    # AIM 4*eps BELOW THE CEILING, RELATIVE TO max(N_r, ceiling) (codex
    # adversarial review, 2026-08-04).  "4*eps of the SCALE", not "4 ulp":
    # eps*S is 1-2 ulp(S) depending on where S sits in its binade, so this is
    # 4-8 ulp of the scale, and MORE than that in units of ulp(ceiling)
    # whenever N_r exceeds the ceiling — which is exactly the case it exists
    # to cover.
    # The cap is applied here to a NUMBER, but it leaves this routine as a
    # RATE and every caller reconstructs N_r + dt*dN_r_dt then floors at 0
    # (compiled_segments.py:1259 and :2097, model_driver.py:948).  Collapsing
    # N_r ~ 1e23 to ~7e7 in ONE step is a catastrophic cancellation:
    # fl(dN_r_dt*dt) carries an absolute error of ~ulp(N_r), so a target
    # placed exactly AT the ceiling reconstructs ABOVE it (measured without
    # this margin: 1.0036x at N_r=1e22, 1.18x at 1e23, 1.89x at 1e24).
    # This is NOT cosmetic: N_r is consumed UNCLIPPED by number-linear
    # kernels on the NEXT call — SB2001 self-collection (_warm_rain.py:1064)
    # and Bigg freezing number/mass (_warm_rain.py:1111-1112) — so a residual
    # overshoot scales those rates directly and is NOT absorbed by the
    # jnp.clip(lamr, lamr_min, lamr_max) that protects the fall speed.
    # 4 ulp is the right size and is dt-INDEPENDENT: every error term in the
    # round-trip scales as eps*S where S = max(N_r, ceiling) — fl of the
    # quotient contributes eps*|target-N_r|/dt, which the caller's *dt turns
    # back into eps*S — so dt cancels and ~3 eps*S is the bound.  (An FMA in
    # the caller rounds once instead of twice, so it can only help.)
    # THE RESIDUAL LIMIT IS A LATTICE LIMIT, NOT A MARGIN FAILURE: once
    # ulp(N_r) exceeds the ceiling itself, NO target is representable and the
    # reconstruction cannot land below it.  That crossover is
    # N_r > ceiling/eps, so it moves with the ceiling (i.e. with q_r and rho),
    # it is not a fixed N_r.  MEASURED (60 random mantissas per binade,
    # scripts/tmp/_probe_mantissa.py, and a dt sweep in _probe_dt.py): with
    # q_r = 1 g/kg the caller-stored N_r is at or below the ceiling for every
    # mantissa up to 2^78 ~ 4.6e23 at dt = 75/150 s and to well beyond at the
    # production dt = 240 s (worst ratio 0.39); at dt = 30 s the smaller
    # ceiling pulls the crossover down and 2^78 already shows 1.21.  Above
    # the crossover the residual doubles per binade.  Fixing THAT needs a
    # post-update cap applied by the state updaters (a caller-side change),
    # deliberately not in this PR — and it is unreachable in a run where this
    # ceiling has been active from the start, since it takes the ratchet this
    # very code removes to reach N_r ~ 1e23 (campaign's observed max 2.25e23).
    # Cost to healthy cells: a cell is newly clipped only if its post-step
    # number lies within 4*eps*max(N_r, ceiling) of the ceiling.  That is
    # 4*eps ~ 8.9e-16 RELATIVE to the ceiling while N_r <= ceiling — i.e. for
    # every healthy cell.  For N_r >> ceiling the band widens in proportion
    # to N_r/ceiling and can swallow the ceiling entirely (the target then
    # floors at 0), but that is precisely the pathological state the ceiling
    # exists to collapse, not a cell whose number was already consistent.
    # Locked by test_ceiling_holds_across_dynamic_range.
    _n_scale = jnp.maximum(jnp.clip(N_r, 0.0), n_r_hi)
    _n_margin = 4.0 * jnp.finfo(jnp.result_type(n_r_post)).eps * _n_scale
    # jnp.where keeps an INFINITE ceiling (q_r already +inf) a PASS-THROUGH:
    # inf - inf would be NaN, so subtracting the margin unguarded would turn
    # a state the un-margined code merely declines to touch into a fresh NaN.
    # Scope, precisely: this covers +inf ONLY.  A NaN ceiling still
    # propagates NaN — but so did the un-margined jnp.minimum(n_r_post, NaN),
    # so that is pre-existing behaviour and not a regression this margin
    # introduces.  DEFENSIVE and deliberately untested: q_r = inf has already
    # destroyed the column through every other term, so a unit test driving
    # it would assert on NaNs from unrelated kernels, and a test that instead
    # re-implemented this arithmetic would pass with the guard deleted and
    # prove nothing.
    _n_cap = jnp.maximum(
        n_r_hi - jnp.where(jnp.isfinite(n_r_hi), _n_margin, 0.0), 0.0)
    n_r_new = jnp.minimum(n_r_post, _n_cap)
    if config.warm_rain_incloud:
        n_r_new = jnp.maximum(n_r_new, n_r_lo)
        n_r_new = jnp.where(q_r_new >= MG2_QSMALL, n_r_new, 0.0)
    else:
        n_r_new = jnp.where(q_r_new > 1.0e-14, n_r_new, 0.0)
    dN_r_dt = jnp.where(
        n_r_new == n_r_post, dN_r_dt,
        (n_r_new - jnp.clip(N_r, 0.0)) / jnp.maximum(dt, 1.0e-10))

    # SAM N_i consistency limiter (mirrors the N_s pattern below): bound the
    # POST-STEP number so LAMI stays in [lami_min, lami_max] w.r.t. the
    # POST-STEP mass, and CLEAR the number entirely below QSMALL — orphan
    # number (q_i ~ 0, N_i > 0) is what accumulated into the century3/5
    # surface pile (N_i = 1e193 by day 803).  Applied AFTER every physical
    # number tendency (in-place SAM reset semantics: adjusting the OLD state
    # alternated 0 <-> lami_min across steps, and a q_i floor in the lower
    # bound created number in CLEAR AIR — both codex 2026-07-28 round 1).
    q_i_new = jnp.maximum(jnp.clip(q_i, 0.0) + dq_i_dt * dt, 0.0)
    # Gradient only: what is left where the step takes nearly all of the ice must
    # not steer the number (new ice, from splinters for example, does).
    _q_i_lim = mg2_absent_gradient_gate(
        q_i_new, q_i_new, _ICE_LEFT_FRACTION * jnp.clip(q_i, 0.0))
    _ci_psd = jnp.pi * config.rho_cloud_ice
    n_i_hi = lami_hi ** 3 * _q_i_lim / _ci_psd
    n_i_lo = lami_lo ** 3 * _q_i_lim / _ci_psd
    _n_i_post = jnp.clip(N_i, 0.0) + dN_i_dt * dt
    n_i_new = jnp.clip(_n_i_post, n_i_lo, n_i_hi)
    n_i_new = jnp.where(q_i_new > 1.0e-14, n_i_new, 0.0)
    # Recompute the rate ONLY where a bound or the clearing actually moved the
    # number, the way the rain branch above already does. Without the guard the
    # rate was back-solved in EVERY cell, and that round trip is not the
    # identity in single precision: measured, a cell carrying 1e18 per cubic
    # metre has its rate returned 4.0e8 different, so a cell nothing touched
    # was having the scheme's own computed tendency replaced by a noisier
    # reconstruction of itself, every step.
    dN_i_dt = jnp.where(
        n_i_new == _n_i_post, dN_i_dt,
        (n_i_new - jnp.clip(N_i, 0.0)) / jnp.maximum(dt, 1.0e-10))

    # Snow NUMBER budget (double-moment snow). Number is CONSERVED across the
    # phase changes: the ice→snow autoconversion that removes dN_i_autoconv
    # from ice ADDS it to snow (NPRCI), and the frozen rain drops removed from
    # N_r (freeze_N_r, per-volume ⇒ /ρ for per-mass N_s) become snow particles
    # (NNUCCR). Snow loses number to melting (∝ the melted mass fraction), to
    # self-aggregation (NSAGG: flakes merge, mass conserved), and sediments at
    # the number-weighted UNS. The PRDS/PSACWS number changes (flakes just grow)
    # are intentionally zero.
    if mg2_snow:
        # MG2 'final' snow re-adjustment (micro_mg2_0.F90:2748-2766,
        # :2890-2900, :2916): on the in-precip post-step snow
        # dums = min(max(qs + qstend*dt, 0)/precip_frac, 0.01), the slope bounds
        # re-adjust the number (nstend = (dumns*precip_frac - ns)/dt), and the
        # number is cleared where qs + qstend*dt < qsmall.
        _qs_new = q_s + dq_s_dt * dt
        _q_ip = jnp.minimum(jnp.maximum(_qs_new, 0.0) / precip_frac,
                            MG2_QSIC_MAX)
        _n_ip = jnp.maximum(N_s + dN_s_mg2 * dt, 0.0) / precip_frac
        _n_adj, _ = mg2_snow_slope(_q_ip, _n_ip, config)
        dN_s_dt = jnp.where((_q_ip >= MG2_QSMALL) & (_n_adj != _n_ip),
                            (_n_adj * precip_frac - N_s) / dt, dN_s_mg2)
        dN_s_dt = jnp.where(_qs_new < MG2_QSMALL, -N_s / dt, dN_s_dt)
    elif snow_double_moment:
        # dN_s_melt (NSMLTS) defined ONCE above with the NSMLTR rain-number
        # source, so the snow sink and the rain source can never diverge.
        # NSUBS: snow-number sink during SUBLIMATION (SAM), removing number at
        # the same fractional rate as mass (mean-size preserving) — codex
        # iter-27 C. Deposition (PRDS>0) grows existing flakes ⇒ no number
        # change. The N_s limiter below is the backstop.
        dN_s_subl = (jnp.minimum(prds, 0.0)
                     * jnp.clip(N_s, 0.0) / jnp.clip(q_s, 1e-15))
        # NSAGG snow self-aggregation: a physical number sink (merging flakes),
        # now explicit rather than left to the consistency limiter (iter-30).
        nsagg = (snow_self_aggregation_nsagg(q_s, N_s, rho, config, dt=dt)
                 if config.do_snow_aggregation
                 else jnp.zeros_like(q_s))
        dN_s_dt = (dN_i_autoconv + freeze_N_to_snow / jnp.clip(rho, _RHO_FLOOR)
                   - dN_s_melt + dN_s_subl - nsagg - nscng + sed_N_s)
        # SAM N_s consistency limiter (module_mp_graupel.f90:1727-1737): clamp
        # N_s so the snow PSD slope LAMS stays in [lams_min, lams_max]. Uses
        # the snow mass AFTER the step (q_s + dq_s·dt) as the reference. This
        # BOUNDS N_s — substituting for the deferred NSAGG self-aggregation
        # (codex iter-26 E: N_s would otherwise only grow) — and removes stale
        # snow number when the snow melts/sediments away (N_s_hi ∝ q_s_new → 0
        # ⇒ N_s → 0, codex C). N_s_{lo,hi} = LAMS_{min,max}³·q_s/(π·ρ_sn).
        q_s_new = jnp.maximum(jnp.clip(q_s, 0.0) + dq_s_dt * dt, 0.0)
        _cs = jnp.pi * config.rho_snow
        n_s_hi = config.lams_max ** 3 * q_s_new / _cs
        n_s_lo = config.lams_min ** 3 * q_s_new / _cs
        n_s_new = jnp.clip(jnp.clip(N_s, 0.0) + dN_s_dt * dt, n_s_lo, n_s_hi)
        dN_s_dt = (n_s_new - jnp.clip(N_s, 0.0)) / jnp.maximum(dt, 1.0e-10)
    else:
        dN_s_dt = None

    # Graupel NUMBER budget (double-moment graupel). New graupel PARTICLES come
    # from frozen rain (NNUCCR: each frozen drop ⇒ a graupel particle) and the
    # snow→graupel embryos (NSCNG). Riming/rain-accretion/deposition GROW
    # existing graupel (no number change). Graupel loses number to melting + the
    # sublimation branch of PRDG (∝ melted/sublimated mass fraction) and
    # sediments at the number-weighted UNG. A SAM-style consistency limiter
    # keeps LAMG ∈ [lamg_min, lamg_max].
    if graupel_double_moment:
        # dN_g_melt (NGMLTG) defined ONCE above with the NGMLTR rain-number
        # source, so the graupel sink and the rain source can never diverge.
        dN_g_subl = (jnp.minimum(prdg, 0.0)
                     * jnp.clip(N_g, 0.0) / jnp.clip(q_g, 1e-15))
        # Frozen rain drops → graupel particles (per-volume freeze_N_r ⇒ /ρ for
        # per-mass N_g); the snow→graupel embryos NSCNG (already per-mass).
        freeze_N_to_graupel = (freeze_N_r / jnp.clip(rho, _RHO_FLOOR)
                               if config.do_graupel and not mg2_route
                               else jnp.zeros_like(q_g))
        dN_g_dt = (freeze_N_to_graupel + nscng
                   - dN_g_melt + dN_g_subl + sed_N_g)
        q_g_new = jnp.maximum(jnp.clip(q_g, 0.0) + dq_g_dt * dt, 0.0)
        _cg = jnp.pi * config.rho_graupel
        n_g_hi = config.lamg_max ** 3 * q_g_new / _cg
        n_g_lo = config.lamg_min ** 3 * q_g_new / _cg
        n_g_new = jnp.clip(jnp.clip(N_g, 0.0) + dN_g_dt * dt, n_g_lo, n_g_hi)
        dN_g_dt = (n_g_new - jnp.clip(N_g, 0.0)) / jnp.maximum(dt, 1.0e-10)
    else:
        # N_g without its budget = graupel off: carried only to the fold below
        dN_g_dt = None if N_g is None else jnp.zeros_like(N_g)

    # Precipitation (rain + ice + snow at surface) uses the dt-limited
    # surface flux from ``sedimentation_tendency`` so column water
    # conservation holds exactly when the CFL limiter fires.
    precipitation = precip_r + precip_i + precip_s + precip_g
    if _prog_nc or _sed_spec:
        # droplets reaching the surface count as precipitation (CAM6 prect;
        # user decision 2026-10-20)
        precipitation = precipitation + precip_c
    if gsam_satadj:
        # The pre-rate saturation adjustment, as a tendency (enthalpy
        # c_pd*T + L_v*q_v and q_v + q_c conserved by construction).
        # One exchange amount for q_v, q_c and the latent heat, so the water
        # and energy budgets close in any precision (the state differences
        # q_v - q_v_in, T - T_in round at the vapour / temperature scale).
        condensation = (q_c_adj - q_c_in) / dt
        dT_dt = dT_dt + (constants.L_v / constants.c_pd) * condensation  # latent-ok: gSAM microphysics.f90 satadj_liquid (L_v/c_pd)
        dq_v_dt = dq_v_dt - condensation
        dq_c_dt = dq_c_dt + condensation
        # The start-of-call small-condensate removal, relative to the adjusted
        # state (difference form, as before; its fp32 residual is reported in
        # the commit, not changed here).
        dT_dt = dT_dt + (T - T_sa) / dt
        dq_v_dt = dq_v_dt + (q_v - q_v_sa) / dt
        _pre_removal_c = (hydrometeors.q_c - q_c_adj) / dt
        dq_c_dt = dq_c_dt + _pre_removal_c
        # The published q_c budget lists the preamble removal inside
        # "condensation" (relative to the input q_c), as before.
        condensation = condensation + _pre_removal_c
        # The removal's increments (relative to the adjusted state; its T,
        # q_v, q_c parts are already in the two lines above).
        dq_r_dt = dq_r_dt + (hydrometeors.q_r - hyd_in.q_r) / dt
        dq_i_dt = dq_i_dt + (hydrometeors.q_i - hyd_in.q_i) / dt
        dq_s_dt = dq_s_dt + (hydrometeors.q_s - hyd_in.q_s) / dt
        dq_g_dt = dq_g_dt + (hydrometeors.q_g - hyd_in.q_g) / dt
        dN_r_dt = dN_r_dt + (hydrometeors.N_r - hyd_in.N_r) / dt
        dN_i_dt = dN_i_dt + (hydrometeors.N_i - hyd_in.N_i) / dt
        if dN_s_dt is not None:
            dN_s_dt = dN_s_dt + (hydrometeors.N_s - hyd_in.N_s) / dt
        if dN_g_dt is not None:
            dN_g_dt = dN_g_dt + (hydrometeors.N_g - hyd_in.N_g) / dt
        # Post-step removal (:4664-4700) on the end-of-step state.
        tend = dict(q_c=dq_c_dt, q_r=dq_r_dt, q_i=dq_i_dt, q_s=dq_s_dt, q_g=dq_g_dt,
                    N_r=dN_r_dt, N_i=dN_i_dt, N_s=dN_s_dt, N_g=dN_g_dt)
        new = hyd0._replace(**{k: getattr(hyd0, k) + dt * v for k, v in tend.items()
                               if v is not None})
        T_new, q_v_new = T_in + dt * dT_dt, q_v_in + dt * dq_v_dt
        T_rm, q_v_rm, rm = _gsam_small_removal(T_new, q_v_new, new, p_full, config)
        dT_dt = dT_dt + (T_rm - T_new) / dt
        dq_v_dt = dq_v_dt + (q_v_rm - q_v_new) / dt
        small_removal_c = (rm.q_c - new.q_c) / dt
        dq_c_dt = dq_c_dt + small_removal_c
        dq_r_dt = dq_r_dt + (rm.q_r - new.q_r) / dt
        dq_i_dt = dq_i_dt + (rm.q_i - new.q_i) / dt
        dq_s_dt = dq_s_dt + (rm.q_s - new.q_s) / dt
        dq_g_dt = dq_g_dt + (rm.q_g - new.q_g) / dt
        dN_r_dt = dN_r_dt + (rm.N_r - new.N_r) / dt
        dN_i_dt = dN_i_dt + (rm.N_i - new.N_i) / dt
        if dN_s_dt is not None:
            dN_s_dt = dN_s_dt + (rm.N_s - new.N_s) / dt
        if dN_g_dt is not None:
            dN_g_dt = dN_g_dt + (rm.N_g - new.N_g) / dt

    # (No placeholder outputs here — every MicrophysicsOutput field below is
    # a computed tendency, so no dtype pin is needed; a former bare
    # ``jnp.zeros(...)`` expression at this point was dead code.)
    if mg2_snow:
        # Tendencies relative to the INPUT state: fold the start-of-call
        # instantaneous snow melt back in (MG2 "re-apply", :2024-2040).
        dq_s_dt = dq_s_dt + (q_s - q_s0) / dt
        dN_s_dt = dN_s_dt + (N_s - N_s0) / dt
        dq_r_dt = dq_r_dt + (q_r - q_r0) / dt
        dN_r_dt = dN_r_dt + (N_r - N_r0) / dt

    if not config.do_graupel:
        # Graupel off: no process makes or removes graupel, so graupel present
        # on entry (a graupel-on restart; the positivity borrow refilling a
        # negative q_g from vapour) would stay as an inert pool that only
        # grows.  It joins snow, the same ice phase: no latent heat, total
        # water and frozen static energy unchanged, linear in the state.  A
        # prognostic graupel number goes with it (dropped where snow carries no
        # number); q_g + dt*dq_g_dt may keep ~1 ulp of q_g, folded again next call.
        _fold = q_g_entry / dt + dq_g_dt
        dq_s_dt = dq_s_dt + _fold
        dq_g_dt = dq_g_dt - _fold
        if dN_g_dt is not None:
            _fold = N_g_entry / dt + dN_g_dt
            dN_g_dt = dN_g_dt - _fold
            if dN_s_dt is not None:
                dN_s_dt = dN_s_dt + _fold

    out = MicrophysicsOutput(
        dT_dt=dT_dt,
        dq_v_dt=dq_v_dt,
        dq_c_dt=dq_c_dt,
        dq_r_dt=dq_r_dt,
        dq_i_dt=dq_i_dt,
        dq_s_dt=dq_s_dt,
        dq_g_dt=dq_g_dt,
        dN_c_dt=dN_c_dt,
        dN_r_dt=dN_r_dt,
        dN_i_dt=dN_i_dt,
        precipitation=precipitation,
        precip_frozen=precip_i + precip_s + precip_g,
        dN_s_dt=dN_s_dt,
        dN_g_dt=dN_g_dt,
        sed_substeps_required=sed_substeps_required,
        snow_number_limiter_skipped=snow_number_limiter_skipped,
    )
    if getattr(config, "publish_qc_budget", False):
        # APPLIED terms: every sink below already carries ``qc_scale`` (the
        # donor clamp), and ``condensation`` is the saturation-adjustment
        # source.  They reconstruct ``dq_c_dt`` exactly -- the probe asserts
        # the residual, so a term added to ``dq_c_dt`` without being listed
        # here is caught rather than hidden.  Cloud droplets sediment only
        # under prognostic_droplet_number (MG2), where "sedimentation" is
        # listed, and under specified_nc_droplet_sedimentation; otherwise
        # cloud water does not sediment.
        out = out._replace(qc_budget={
            "condensation": condensation,
            "autoconversion": -dq_c_au,
            "accretion": -dq_c_ac,
            "bergeron": -bergeron,
            "riming_ice": -riming_i,
            "riming_snow": -riming_s,
            "riming_graupel": -riming_g,
            "homogeneous_freezing": -homo_freeze_c,
            "bergeron_snow": -bergs,
        })
        if _bulk_frz or _hetfrz:
            out.qc_budget["heterogeneous_freezing"] = -het_frz_c
        if gsam_satadj:
            # post-step M2005 small-condensate removal (the preamble one is
            # inside "condensation", relative to the input q_c)
            out.qc_budget["small_removal"] = small_removal_c
        if _prog_nc or _sed_spec:
            out.qc_budget["sedimentation"] = sed_c
        if mg2_snow:
            out.qc_budget["ice_melt"] = _qc_ice_melt
            out.qc_budget["homogeneous_freezing"] = _qc_homog
    if _nc_pub:
        # Droplet-number terms [1/(m^3 s)], APPLIED: each later stage is booked
        # as the increment it made to ``dN_c_dt``, so they sum to ``dN_c_dt``
        # up to round-off (the probe asserts the residual).
        out = out._replace(nc_budget=_nc_terms)
    if _sed_poison is not None:
        # Strict mode: every FLOAT field carries the overflow guard.  Static
        # Python branch -- the non-strict graph is untouched.
        out = apply_sedimentation_poison(out, _sed_poison)
    if _ni_cap_sink is not None:
        out = out._replace(ni_cap_sink=_ni_cap_sink)
    return out
