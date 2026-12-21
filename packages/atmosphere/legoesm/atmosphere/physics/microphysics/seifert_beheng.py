"""Seifert-Beheng two-moment microphysics with gSAM and ICON variants.

For the default ``gsam_m2005`` variant, at the hard limit of its three
``gsam_satadj_*`` fields (defaults smooth, RULE 5)
the scheme IS gSAM 1.8.8's liquid-only Morrison (2005) microphysics with the
Seifert & Beheng (2001) warm rain: ``micro_proc`` (SRC/MICRO_M2005/
microphysics.f90) with ``doicemicro=.false.`` (ILIQ=1), ``dosb_warm_rain=
.true.`` (IRAIN=1), ``dopredictNc=.false.`` (INUM=1, droplet number specified
as ``SeifertBehengConfig.Nc_0``) and ``dofix_pgam=.false.`` -- the gSAM
defaults apart from the two switches that make it warm-rain-only and SB2001:

1. ``satadj_liquid``: the state is put on the liquid saturation curve
   (:func:`_warm_rain.saturation_adjustment_gsam`; smooth by default, exact at
   the hard limit of the three ``gsam_satadj_*`` fields, RULE 5);
2. ``M2005MICRO_GRAUPEL`` (module_mp_graupel.f90) on the adjusted state:
   small-amount removal, rain and droplet size distributions with the number
   reset at the slope bounds, SB2001 autoconversion / accretion, SB2001 rain
   self-collection + breakup, M2005 rain evaporation, the q_c / q_r
   conservation limiters, rain-number evaporation sink, and sedimentation of
   rain (mass and number) and cloud droplets (Stokes) from the post-source
   state with gSAM's CFL sub-steps (:func:`_warm_rain.m2005_liquid_step`).

Oracle-pinned at the hard limit of the three ``gsam_satadj_*`` fields (whole
call, fp64, max relative error <= 1e-10 on T, q_v, q_c,
q_r, N_r and surface precipitation against the compiled gSAM) by
``tests/atmosphere/microphysics/unit/test_gsam_sb_liquid_oracle.py``.

gSAM's data-dependent sedimentation sub-step count runs in Morrison's fixed
maximum loop (``MorrisonConfig.sed_cfl_substeps_max`` default) and the call
FAILS (``equinox.error_if`` + NaN outputs, the Morrison strict path) when a
column needs more sub-steps than that maximum.

``N_c`` is not evolved (``dN_c_dt = 0``; INUM=1).  Fields of
:class:`SeifertBehengConfig` that the gSAM scheme has no counterpart for (the
former proxy-rate coefficients, fall-speed law, smoothing sharpnesses and the
opt-in hard-adjustment guard) must stay at their defaults; setting one raises.

References
----------
- Seifert, A., & Beheng, K. D. (2001). A double-moment parameterization for
  simulating autoconversion, accretion and selfcollection. Atmos. Res.,
  59-60, 265-281.
- Morrison, H., Curry, J. A., & Khvorostyanov, V. I. (2005). A new double-
  moment microphysics parameterization for application in cloud and climate
  models. Part I. J. Atmos. Sci., 62, 1665-1677.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm.atmosphere.physics.microphysics._icon_2mom import (
    icon_2mom,
    icon_2mom_constants,
    icon_2mom_widths,
)
from legoesm.atmosphere.physics.microphysics.config import (
    MorrisonConfig,
    SeifertBehengConfig,
)
from legoesm.atmosphere.physics.microphysics.output import (
    HydrometeorState,
    MicrophysicsOutput,
    apply_sedimentation_poison,
    sedimentation_overflow_guard,
)
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    m2005_liquid_step,
    saturation_adjustment_gsam,
)

# gSAM M2005 rain constants (AR, BR, F1R, F2R, LAMMINR/LAMMAXR, RHOSU, NRAGG):
# Morrison's sam-flavour parameter set, which IS gSAM's (resolve_morrison_flavor
# returns the sam config unchanged).
_GSAM_M2005_PARAMS = MorrisonConfig(morrison_flavor="sam")
# Static bound of the fixed-shape sedimentation sub-step loop: Morrison's
# default (``MorrisonConfig.sed_cfl_substeps_max``), reused unchanged.
_SED_SUBSTEPS_MAX = MorrisonConfig._field_defaults["sed_cfl_substeps_max"]
# gSAM reads NDCNST (per-volume) and the gSAM/SB2001 smoothing widths.
_GSAM_FIELDS = ("Nc_0", "gsam_satadj_excess_sharpness", "gsam_satadj_qc_floor_sharpness",
                "gsam_satadj_p_min_width_pa", "sb2001_autoconv_ramp_top",
                "sb2001_accretion_qr_ramp_top", "sb2001_accretion_qc_ramp_top")
_ICON_FIELDS = ("variant", "icon_2mom", "icon_2mom_auto_typ", "icon_2mom_nuc_c_typ",
                "icon_2mom_nuc_typ", "icon_2mom_i2mom_solver", "icon_2mom_lturb_enhc",
                "icon_2mom_turb_len", "icon_2mom_lprogmelt", "icon_2mom_luse_mu_Dm_rain",
                "icon_2mom_lwf_bound_width_rel")

__physics_contract__ = {
    "summary": (
        "Seifert-Beheng two-moment warm rain as gSAM 1.8.8 M2005 runs it "
        "(liquid only, SB2001 warm rain, specified droplet number): liquid "
        "saturation adjustment (smooth by default, exact at the hard "
        "limit), SB2001 autoconversion/accretion/"
        "self-collection+breakup, M2005 rain evaporation, conservation "
        "limiters, CFL-sub-stepped rain and cloud-droplet sedimentation to "
        "surface precipitation. Oracle-pinned to the compiled gSAM at the hard limit."
    ),
    "inputs": {
        "T": "K", "q_v": "kg/kg", "hydrometeors.q_c": "kg/kg",
        "hydrometeors.q_r": "kg/kg", "hydrometeors.N_r": "1/m^3",
        "p_full": "Pa", "rho": "kg/m^3", "dz": "m", "dt": "s",
    },
    "outputs": {
        "dT_dt": "K/s", "dq_v_dt": "kg/kg/s", "dq_c_dt": "kg/kg/s",
        "dq_r_dt": "kg/kg/s", "dN_c_dt": "1/(m^3 s)", "dN_r_dt": "1/(m^3 s)",
        "precipitation": "kg/m^2/s",
    },
    "sign_convention": (
        "z up; surface at [:, -1]. Latent heating dT_dt = (L_v/c_pd) x net "
        "vapour->liquid conversion. SURFACE PRECIPITATION (>= 0, rain plus "
        "cloud-droplet fallout) removes water: column q_v+q_c+q_r changes by "
        "-precipitation*dt/(rho dz) summed, so column moisture is NOT "
        "conserved and no contract-level conservation is claimed. Mixing "
        "ratios and number concentrations stay >= 0."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "gSAM 1.8.8 SRC/MICRO_M2005 (Morrison et al. 2005; Seifert & "
        "Beheng 2001)"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_gsam_sb_liquid_oracle.py -- "
        "warm and supercooled columns against the RUNNING gSAM oracle "
        "(fixture), plus column water closure and finite gradients."
    ),
}


def _nondefault_fields(config: SeifertBehengConfig, supported: tuple[str, ...]) -> list[str]:
    bad = []
    for f in SeifertBehengConfig._fields:
        if f in supported:
            continue
        try:    # a traced (trained) value is never "the default"
            differs = bool(getattr(config, f)
                           != SeifertBehengConfig._field_defaults[f])
        except jax.errors.ConcretizationTypeError:
            differs = True
        if differs:
            bad.append(f)
    return bad


def _reject_fields_without_gsam_counterpart(config: SeifertBehengConfig) -> None:
    """Raise if ``config`` sets a field gSAM's M2005 has no counterpart for."""
    bad = _nondefault_fields(config, _GSAM_FIELDS + ("variant",))
    if bad:
        raise ValueError(
            "seifert_beheng runs gSAM 1.8.8 M2005 (liquid only, SB2001 warm "
            f"rain), which has no counterpart for {bad}; leave them at their "
            "defaults (only Nc_0, the specified droplet number, the three "
            "gsam_satadj_* smooth-switch fields and the sb2001_* ramp tops "
            "are read).")


def _gsam_call(T, q_v, hydrometeors, p_full, rho, dz, dt, config):
    """satadj_liquid then the M2005 liquid-only step (no sub-step guard)."""
    _reject_fields_without_gsam_counterpart(config)
    T1, q_v1, q_c1 = saturation_adjustment_gsam(
        T, q_v, hydrometeors.q_c, p_full,
        excess_sharpness=config.gsam_satadj_excess_sharpness,
        qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
        p_min_width_pa=config.gsam_satadj_p_min_width_pa)
    return m2005_liquid_step(
        T1, q_v1, q_c1, hydrometeors.q_r, hydrometeors.N_r, p_full, rho, dz,
        dt, config.Nc_0, _GSAM_M2005_PARAMS, _SED_SUBSTEPS_MAX,
        sb2001_autoconv_ramp_top=config.sb2001_autoconv_ramp_top,
        sb2001_accretion_qr_ramp_top=config.sb2001_accretion_qr_ramp_top,
        sb2001_accretion_qc_ramp_top=config.sb2001_accretion_qc_ramp_top)


def _guard(state):
    """The strict sub-step gate on ``state`` (last entry = required count)."""
    *fields, required = state
    (required, *fields), poison = sedimentation_overflow_guard(
        required, _SED_SUBSTEPS_MAX, (required, *fields),
        "seifert_beheng sedimentation: a column needs more CFL sub-steps "
        f"than the fixed maximum {_SED_SUBSTEPS_MAX} (gSAM's sub-step "
        "count is data-dependent); shorten the physics sub-step")
    return (*fields, required), poison


def seifert_beheng_step(T, q_v, hydrometeors, p_full, rho, dz, dt,
                        config: SeifertBehengConfig = SeifertBehengConfig()):
    """The post-step state of one gSAM call: ``(T, q_v, q_c, q_r, N_r,
    precipitation [kg/m^2/s], required sedimentation sub-steps)``.

    ``N_r`` per-volume [1/m^3].  Fails (``equinox.error_if``; NaN state) when a
    column needs more sedimentation sub-steps than the fixed maximum.
    :func:`seifert_beheng_microphysics` returns the same call as tendencies
    ``(state - input)/dt``.
    """
    state, poison = _guard(_gsam_call(T, q_v, hydrometeors, p_full, rho, dz,
                                      dt, config))
    bias = jnp.where(jnp.isnan(poison), jnp.nan, 0.0)
    *fields, required = state
    return (*(f * poison + bias for f in fields), required)


def _icon_2mom_call(T, q_v, hydrometeors, p_full, rho, dz, dt, config,
                   *, w_half, z_half, n_inact, tke):
    if not jax.config.jax_enable_x64:
        raise ValueError("seifert_beheng variant 'icon_2mom' requires JAX x64.")
    bad = _nondefault_fields(config, _ICON_FIELDS)
    if bad:
        raise ValueError(f"seifert_beheng variant 'icon_2mom' has no counterpart "
                         f"for {bad}; leave them at their defaults.")
    if config.icon_2mom_lturb_enhc and tke is None:
        raise ValueError("seifert_beheng icon_2mom: lturb_enhc requires explicit half-level tke.")
    missing = [
        name for name, value in (
            ("w_half", w_half), ("z_half", z_half), ("n_inact", n_inact),
            ("N_s", hydrometeors.N_s), ("N_g", hydrometeors.N_g),
            ("q_h", hydrometeors.q_h), ("N_h", hydrometeors.N_h),
        ) if value is None
    ]
    if config.icon_2mom_lprogmelt:
        missing.extend(key for key in ("qgl", "qhl") if getattr(hydrometeors, key) is None)
    if missing:
        raise ValueError(f"seifert_beheng variant 'icon_2mom' requires {', '.join(missing)}.")

    dtype = T.dtype
    # The column backend and ICON both use top-first levels.
    state = {
        key: jnp.asarray(value, dtype=jnp.float64)
        for key, value in dict(
            tk=T, qv=q_v, qc=hydrometeors.q_c, qr=hydrometeors.q_r,
            qi=hydrometeors.q_i, qs=hydrometeors.q_s, qg=hydrometeors.q_g,
            qh=hydrometeors.q_h, qnc=hydrometeors.N_c, qnr=hydrometeors.N_r,
            qni=hydrometeors.N_i, qns=hydrometeors.N_s, qng=hydrometeors.N_g,
            qnh=hydrometeors.N_h, ninact=n_inact,
            pres=p_full, rho=rho, dz=dz, w=w_half, hhl=z_half,
        ).items()
    }
    rho = state["rho"]
    if config.icon_2mom_lprogmelt:
        for key in ("qgl", "qhl"):
            state[key] = jnp.asarray(getattr(hydrometeors, key), dtype=jnp.float64)
    state["qnc"] = state["qnc"] / rho
    state["qnr"] = state["qnr"] / rho
    dt = jnp.asarray(dt, dtype=jnp.float64)
    updated = icon_2mom(state, icon_2mom_constants(), dt,
                        widths=icon_2mom_widths(config.icon_2mom),
                        auto_typ=config.icon_2mom_auto_typ, nuc_c_typ=config.icon_2mom_nuc_c_typ,
                        nuc_typ=config.icon_2mom_nuc_typ, i2mom_solver=config.icon_2mom_i2mom_solver,
                        lturb_enhc=config.icon_2mom_lturb_enhc, tke=tke,
                        turb_len=config.icon_2mom_turb_len,
                        lprogmelt=config.icon_2mom_lprogmelt,
                        luse_mu_Dm_rain=config.icon_2mom_luse_mu_Dm_rain)

    def rate(key):
        return (updated[key] - state[key]) / dt

    rain = 0.5 * (updated["rain_flux_now"] + updated["prec_r"])
    ice = 0.5 * (updated["ice_flux_now"] + updated["prec_i"])
    snow = 0.5 * (updated["snow_flux_now"] + updated["prec_s"])
    graupel = 0.5 * (updated["graupel_flux_now"] + updated["prec_g"])
    hail = 0.5 * (updated["hail_flux_now"] + updated["prec_h"])
    frozen = ice + snow + graupel + hail
    return MicrophysicsOutput(
        dT_dt=rate("tk").astype(dtype),
        dq_v_dt=rate("qv").astype(dtype),
        dq_c_dt=rate("qc").astype(dtype),
        dq_r_dt=rate("qr").astype(dtype),
        dq_i_dt=rate("qi").astype(dtype),
        dq_s_dt=rate("qs").astype(dtype),
        dq_g_dt=rate("qg").astype(dtype),
        dq_h_dt=rate("qh").astype(dtype),
        dN_c_dt=(rate("qnc") * rho).astype(dtype),
        dN_r_dt=(rate("qnr") * rho).astype(dtype),
        dN_i_dt=rate("qni").astype(dtype),
        dN_s_dt=rate("qns").astype(dtype),
        dN_g_dt=rate("qng").astype(dtype),
        dN_h_dt=rate("qnh").astype(dtype),
        dn_inact_dt=rate("ninact").astype(dtype),
        precipitation=(rain + frozen).astype(dtype),
        precip_frozen=frozen.astype(dtype),
        prec_r=updated["prec_r"].astype(dtype),
        prec_i=updated["prec_i"].astype(dtype),
        prec_s=updated["prec_s"].astype(dtype),
        prec_g=updated["prec_g"].astype(dtype),
        prec_h=updated["prec_h"].astype(dtype),
        dqgl_dt=rate("qgl").astype(dtype) if "qgl" in state else None,
        dqhl_dt=rate("qhl").astype(dtype) if "qhl" in state else None,
    )


def seifert_beheng_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt: float,
    config: SeifertBehengConfig = SeifertBehengConfig(),
    *,
    w_half: jax.Array | None = None,
    z_half: jax.Array | None = None,
    n_inact: jax.Array | None = None,
    tke: jax.Array | None = None,
) -> MicrophysicsOutput:
    """Seifert-Beheng tendencies on top-first columns.

    The default gSAM M2005 path uses specified ``config.Nc_0`` and evolves
    liquid only. Its tendencies are ``(state - input)/dt`` of
    :func:`seifert_beheng_step` (exact gSAM at the ``gsam_satadj_*`` hard limit).

    The ICON variant requires x64, ``w_half`` (m/s up) and ``z_half`` (m)
    shaped (ncol, nlev+1), and per-mass ``n_inact`` plus the optional
    hydrometeor fields. With ``icon_2mom_lturb_enhc`` enabled, pass float64
    half-level ``tke`` in m²/s². With ``icon_2mom_lprogmelt`` enabled, pass
    ``qgl`` and ``qhl`` as liquid subsets of total graupel and hail.
    ``p_half`` is unused by either variant.

    KNOWN DIFFERENCE (V123): surface precipitation uses the time-centred
    per-species flux ``0.5 * (F_now + F_new)`` so the host water budget
    closes. Explicit sedimentation returns the interval-mean rate in both
    slots. With prognostic melting, the whole graupel and hail flux is
    reported as frozen precipitation (RV31); rain supplies the liquid flux.
    The ``prec_r``, ``prec_i``, ``prec_s``, ``prec_g`` and ``prec_h``
    diagnostics retain ICON's new-time fluxes.

    KNOWN DIFFERENCE (V124): the whole lane column is passed, so the
    model's top layer is ICON's ``ks``. The semi-implicit solver starts its
    microphysics and sedimentation below that layer. The explicit solver
    starts at ``ks``.
    """
    config.validate_lwf_bound_width()
    if config.variant not in ("gsam_m2005", "icon_2mom"):
        raise ValueError(f"Unknown Seifert-Beheng variant: {config.variant!r}")
    for field in ("icon_2mom_lprogmelt", "icon_2mom_luse_mu_Dm_rain"):
        if not isinstance(getattr(config, field), bool):
            raise ValueError(f"{field} must be a static boolean")
    if config.variant == "icon_2mom":
        return _icon_2mom_call(T, q_v, hydrometeors, p_full, rho, dz, dt, config,
                               w_half=w_half, z_half=z_half, n_inact=n_inact, tke=tke)
    del p_half
    (T1, q_v1, q_c1, q_r1, N_r1, precipitation, required), poison = _guard(
        _gsam_call(T, q_v, hydrometeors, p_full, rho, dz, dt, config))
    z = jnp.zeros_like(T)
    out = MicrophysicsOutput(
        dT_dt=(T1 - T) / dt,
        dq_v_dt=(q_v1 - q_v) / dt,
        dq_c_dt=(q_c1 - hydrometeors.q_c) / dt,
        dq_r_dt=(q_r1 - hydrometeors.q_r) / dt,
        dq_i_dt=z,
        dq_s_dt=z,
        dq_g_dt=z,
        dN_c_dt=z,
        dN_r_dt=(N_r1 - hydrometeors.N_r) / dt,
        dN_i_dt=z,
        precipitation=precipitation,
        precip_frozen=jnp.zeros_like(precipitation),   # liquid only
        sed_substeps_required=required,
    )
    return apply_sedimentation_poison(out, poison)
