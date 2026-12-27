"""ESCOMP and ICON Kessler warm-rain microphysics column backends.

The default ``variant="escomp"`` ports ``kessler_run`` from ESCOMP/atmospheric_physics tag
``atmos_phys0_31_000`` (SHA 856127273a3f8b6a64315967e0d7d42ce4d02994),
``schemes/kessler/kessler.F90`` (the 2020 CFL-subcycled reformulation of the
DCMIP2016 Kessler code by C. Jablonowski and P. Ullrich, after J. Klemp).
Every formula, coefficient and operation order is the oracle's:

* the physics step ``dt`` is subcycled with ``dt0 <= 0.8 dz_c / V_r`` (CFL on
  the rain terminal velocity, recomputed after every subcycle) until the
  elapsed time is within 1e-5 s of ``dt``;
* per subcycle: upstream mass-weighted rain sedimentation over the distance
  between level centres (half that distance at the top level; the default
  departs from this, see DEPARTURE below), the
  Klemp-Wilhelmson (1978) autoconversion + semi-implicit collection
  (eqs. 2.13a,b), the KW78 eq. 2.11 Tetens saturation mixing ratio, the
  Durran-Klemp (1983) one-step saturation adjustment ``max(prod, -q_c)``
  (eqs. A1-A4, A13-A14), and the KW78 eq. 2.14 rain evaporation limited by
  the saturation deficit ``max(-prod - q_c, 0)`` and by ``q_r``;
* the surface precipitation is the time-weighted mean of
  ``rho_sfc q_r V_r`` over the subcycles.

Mapping onto legoESM (each one a recorded convention, not oracle physics):

* host constants as ``kessler_init`` receives them: ``lv = L_v``,
  ``cpair = c_pd``, ``rair = R_d``, ``pref = p_ref``; ``pk = (p/p_ref)^kappa``,
  ``theta = T/pk``; the returned tendencies are ``(state_after - state)/dt``;
* the oracle's level heights are the midpoints of the layers ``dz``
  (``_shared.heights_from_layer_dz``);
* ``q_v``/``q_c``/``q_r`` and ``rho`` are passed through as the caller holds
  them (legoESM: specific humidity and moist density; the oracle documents
  dry mixing ratios and dry density);
* precipitation is returned in kg m-2 s-1 (the oracle's m s-1 of water times
  the water density cancels against its ``/rhoqr``).

Differentiability: fractional powers go through ``safe_pow``. Saturation
adjustment uses a C2 taper and autoconversion uses a C1 taper. The other
ESCOMP switches use piecewise-differentiable ``jnp.maximum`` / ``jnp.minimum``.
The saturation taper is
``-q_c + q_vs * zero_at_or_below(x, 0, 1/k)``, with
``x = (prod + q_c) / q_vs`` and ``k = KesslerConfig.saturation_sharpness``.

KNOWN DIFFERENCE (saturation adjustment smoothing)
The reference uses ``max(prod, -q_c)``.  The port uses a C2 taper over
``q_vs / k`` in the units of the moisture variable, with default ``k = 100``.
Over both fixture timesteps the maximum absolute gaps are 0.110 K in T,
4.4e-5, 2.7e-5 and 9.1e-6 kg/kg in q_v, q_c and q_r, respectively, and
4.0e-5 kg m-2 s-1 in precipitation. At 290 K the band-cell cloud-water
gap reaches 3.4e-5 kg/kg. The measured
gaps at that setting are recorded per fixture column and band case in
``tests/atmosphere/microphysics/unit/kessler_smooth_gaps.json``.
Finite ``k`` must keep ``1/k >= finfo(dtype).tiny`` in the working dtype.
Set ``saturation_sharpness=math.inf`` to recover the reference switch
(``1e30`` in the oracle tests).  Cloud-free air at or below Kessler saturation
never condenses. Cloud after adjustment lies in ``[0, q_v + q_c]``.
Inside ``0 < x < 1/k`` the taper condenses less than the reference (by up to
about ``0.273 * q_vs / k``), so thin cloud can retain residual supersaturation.
A supersaturated cell holding less than ``q_vs / k`` of cloud can even lose
cloud where the reference condenses (up to about ``0.273 * q_vs / k``); for
example, ``q_c = 0.5 q_vs/k`` and ``x = 0.6/k`` evaporate ``0.09 q_vs/k`` where
the reference condenses ``0.1 q_vs/k``.
The old softplus condensed ``ln(2) * q_vs / k`` at saturation and a positive,
exponentially decreasing amount in subsaturated clear air
(``scripts/validate/oracle/kessler/clear_air_probe.py``).
In the 6 h BOMEX SCM run, mean cloud fraction at k = 100 and at the hard
limit was 2.95 % and 3.11 % with Holtslag–Boville and 2.07 % and 2.73 %
with Louis. Softplus at k = 100 gave 14.3 % and 14.5 %, respectively.

KNOWN DIFFERENCE (autoconversion cutoff smoothing)
The reference uses ``max(k1 * (q_c - thr), 0)``. The port uses the C1 rate
``k1 * x * t * (2 - t)`` for ``x = q_c - thr`` and ``t = x / (w * thr)``
inside the band. The band follows the traced threshold with relative width
``w = autoconversion_rel_width`` (default 0.01). The rate is exactly zero
at or below ``thr`` and equals the reference from ``thr * (1 + w)`` upward.
It never exceeds the reference rate. The peak shortfall is
``(4 / 27) * k1 * w * thr``.
Set ``autoconversion_rel_width=0`` to recover the reference.
Autoconversion transfers the same amount from cloud to rain. With both tapers
enabled and oracle sedimentation, the maximum absolute fixture gaps over
300 s and 1200 s are 0.109655 K in T, 4.40480e-5, 2.72918e-5 and
9.12655e-6 kg/kg in q_v, q_c and q_r, respectively, and 3.96949e-5
kg m-2 s-1 in precipitation. The 290 K autoconversion-band cells have a
maximum absolute gap of 1.40625e-9 kg/kg each in q_c and q_r.

DEPARTURE FROM THE ORACLE (user decision 2026-11-09):
``KesslerConfig.conserving_sedimentation`` (default True) divides the
sedimentation flux divergence by the layer thickness ``dz`` (full ``dz`` at
the top) and takes the CFL subcycle limit over the same thickness, every level
included.  Then sum_k rho dz sed telescopes to minus the surface flux, so the
column loses exactly the rain it reports (fixture columns at the hard limit:
<= 4.6e-13 of the rain).  The oracle form (False) reports 1.4-33 % more
surface rain than leaves the fixture columns, and 7.2 % of the rain in a
2-day MPAS run (``scripts/validate/mpas_water_closure_stages.py``); False
reproduces the oracle bit for bit.

The data-dependent subcycle
count reuses the Morrison sedimentation sub-step machinery unchanged (user
decision 2026-10-20): a static-length masked ``fori_loop`` whose length is the
``MorrisonConfig.sed_cfl_substeps_max`` default, and Morrison's strict error
path (``equinox.error_if`` plus a NaN poison on every output, so neither a
jitted nor a differentiated caller can silently use a clamped step) when any
column needs more subcycles than that -- or when the oracle itself errors
(``dt <= 0``, initial ``dt0 < 1e-12``).

``KesslerConfig`` fields without an oracle counterpart (``evaporation_coeff``,
``rain_fall_speed``, ``hard_saturation_adjustment``,
``hard_sat_adjust_threshold``, ``hard_sat_max_heating_K``) must stay at their
defaults: a non-default (or traced) value raises.

Oracle-match test: ``tests/atmosphere/microphysics/unit/test_kessler_oracle.py``
(fixture generated by running the compiled oracle,
``scripts/validate/oracle/kessler/``).

KNOWN DIFFERENCE (ICON variant)
-------------------------------
``variant="icon"`` selects ICON 2026.10 ``gscp_kessler.f90:kessler`` with
``iautocon=1``. The host runs its GSAM saturation adjustment before and after
the kernel. The bitwise oracle covers the intervening kernel and its
``kessler_run`` driver entry. The hard-limit test uses fp64, SSE4.2, disabled
XLA algebraic simplification, glibc exp and the compiled oracle's CPU
flush-to-zero mode. The raw IEEE bank retains 24 subnormal rain tendencies.

The default uses a C1 presence ramp (1e-9 in the tested mass units) and
relative comparison, limiter and positive-part bands (0.01). Their maximum
per-column normalized effects when disabled individually on the bank are
4.33649016 (presence_width), 320.644437 (comparison_rel_width), 0.296981426
(limiter_rel_width), and 2.73235321 (positive_part_rel_width). The maxima
occur on the targeted threshold columns. Normalization uses the maximum
absolute oracle value per fixture field, with a 1e-12 scale floor. Zeroing all
four fields selects the literal oracle arithmetic. Kessler has no temperature
switch. See ``test_icon_kessler.py`` and its per-column gap JSON.

ICON deletes trace condensate, gates rain evaporation on cloud absence,
and clips cloud and vapour after calculating the transfers. Its SB2001
autoconversion omits the droplet-number divisor and can drain more cloud
than exists. Smooth mode keeps the inactive condensate in its original
species, admits partial cloud and evaporation rates in the presence band,
and transfers the bounded donor changes to rain. It gives up ICON's exact
zeroing, abrupt process exclusivity and unbounded rain production.
The default's largest column-water residual was 1.34e-15 kg/m² per step
on the bank. The ICON hard form's standalone input reached 2.02e9 kg/m².
Latent heating follows the realised vapour transfer. LHN flux diagnostics
are available through ``sed_flux_half`` when ``ldass_lhn`` is enabled.

References
----------
- Kessler (1969), Meteorol. Monogr. 10(32).
- Klemp & Wilhelmson (1978), J. Atmos. Sci. 35, 1070-1096.
- Durran & Klemp (1983), Mon. Wea. Rev. 111, 2341-2361.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics._shared import heights_from_layer_dz
from legoesm.atmosphere.physics.microphysics._warm_rain import (
    safe_pow,
    saturation_adjustment_gsam,
)
from legoesm.atmosphere.physics.microphysics.config import (
    IconCloudiceConfig,
    KesslerConfig,
    MorrisonConfig,
)
from legoesm.atmosphere.physics.microphysics.icon_graupel import (
    icon_1mom_bounds,
    icon_1mom_call_coefficients,
    icon_1mom_coefficients,
    icon_1mom_column,
    icon_1mom_dtype,
    icon_1mom_tendencies,
    icon_sb_enhancement,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS,
    and_,
    clip_q,
    fmax,
    if_,
    min_tie_first,
    not_,
    qsat_rho,
)
from legoesm.atmosphere.physics.microphysics.output import (
    HydrometeorState,
    MicrophysicsOutput,
)
from legoesm.core.smooth import positive_part_rel, validate_smoothing_width, zero_at_or_below

# --- KW78 / DK83 coefficients as coded in atmos_phys0_31_000 kessler.F90 ---
_KESSLER_ACCR_EXP = 0.875      # collection exponent on q_r (KW78 2.13b)
_VT_COEFF = 36.34              # terminal velocity prefactor [m/s] (KW78 2.15)
_VT_EXP = 0.1364               # terminal velocity exponent on rho*q_r [g/cm3]
_G_CM3_PER_KG_M3 = 0.001       # kg m-3 -> g cm-3 (the oracle's ``r``)
_QVS_P_HPA = 3.8               # Tetens prefactor [hPa] (KW78 2.11)
_QVS_A = 17.27                 # satcurve-ok: KW78 2.11 Tetens exponent (oracle curve)
_QVS_T0_K = 273.0              # const-ok: KW78 2.11 offset as coded (not T_freeze)
_QVS_T1_K = 36.0               # KW78 2.11 denominator offset [K]
_COND_COEFF = 4093.0           # 17.27*(273-36), DK83 A13-A14 condensation slope
_VENT_A = 1.6                  # KW78 2.14 ventilation constant
_VENT_B = 124.9                # KW78 2.14 ventilation coefficient
_VENT_EXP = 0.2046             # KW78 2.14 ventilation exponent
_EVAP_EXP = 0.525              # KW78 2.14 rain-content exponent
_EVAP_D1 = 2550000.0           # KW78 2.14 thermodynamic-resistance term
_EVAP_D2 = 540000.0            # KW78 2.14 diffusion-resistance term
_CFL_FRACTION = 0.8            # dt0 <= 0.8 dz_c / V_r
_VEL_EPS = 1.0e-12             # |V_r| above which the CFL limit applies [m/s]
_DT0_MIN_S = 1.0e-12           # oracle 'bad time splitting' threshold [s]
_TIME_EPS_S = 1.0e-5           # subcycling stops within this of dt [s]
_PA_PER_HPA = 100.0
# Static subcycle cap of the masked loop (reverse-mode AD needs a static
# length): the Morrison sedimentation sub-step cap, reused unchanged.
_MAX_SUBCYCLES = MorrisonConfig._field_defaults["sed_cfl_substeps_max"]

# Versioned identifier for the ESCOMP Kessler scheme.
KESSLER_SCHEME_ID = "kessler-escomp-v1"

# Config fields with no counterpart in the oracle (must stay at default).
_NO_ORACLE_FIELDS = (
    "evaporation_coeff", "rain_fall_speed", "hard_saturation_adjustment",
    "hard_sat_adjust_threshold", "hard_sat_max_heating_K",
)

__physics_contract__ = {
    "summary": (
        "Kessler (1969) warm-rain microphysics as the ESCOMP atmos_phys0_31_000 "
        "kessler_run: CFL-subcycled rain sedimentation, KW78 autoconversion + "
        "semi-implicit collection, DK83 saturation adjustment, KW78 rain "
        "evaporation, surface precipitation. The ICON variant instead uses "
        "one top-down implicit sedimentation pass and GSAM adjustment on both sides."
    ),
    "inputs": {
        "T": "K", "q_v": "kg/kg", "hydrometeors.q_c": "kg/kg",
        "hydrometeors.q_r": "kg/kg", "p_full": "Pa", "rho": "kg/m^3",
        "dz": "m", "dt": "s",
    },
    "outputs": {
        "dT_dt": "K/s", "dq_v_dt": "kg/kg/s", "dq_c_dt": "kg/kg/s",
        "dq_r_dt": "kg/kg/s", "precipitation": "kg/m^2/s",
    },
    "sign_convention": (
        "z up; surface at [:, -1]. Latent heating L_v/c_pd*(condensation - "
        "rain evaporation) (condensation warms). Water moves vapour<->cloud<->"
        "rain; SURFACE PRECIPITATION (>= 0) removes water from the column. "
        "Sedimentation conserves column water + surface rain by default "
        "(conserving_sedimentation; the oracle's level-centre form, selected "
        "by False, reports more rain than leaves the column). As in the oracle "
        "the positivity floors are not "
        "compensated; the bounded smooth saturation adjustment keeps cloud and "
        "vapour non-negative up to round-off, so it feeds no water into the "
        "cloud and vapour floors (the rain floor is the oracle's; see module "
        "docstring). ICON smooth mode closes water across the column plus rain "
        "fallout and balances its latent heating with the actual vapour change."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ESCOMP/atmospheric_physics atmos_phys0_31_000 schemes/kessler/"
        "kessler.F90; Klemp & Wilhelmson (1978); Durran & Klemp (1983); "
        "ICON 2026.10 gscp_kessler.f90 and microphysics_1mom_schemes.f90"
    ),
    "idealized_test": (
        "tests/atmosphere/microphysics/unit/test_kessler_oracle.py -- compiled "
        "oracle outputs on 7 columns at dt 1200 and 300 s, max rel err <= 1e-10. "
        "tests/atmosphere/microphysics/unit/test_icon_kessler.py verifies the ICON "
        "hard limit, smooth per-column gaps, gradients and water/latent budgets."
    ),
}


def _require_oracle_defaults(config: KesslerConfig) -> None:
    default = KesslerConfig()
    for name in _NO_ORACLE_FIELDS:
        value = getattr(config, name)
        if isinstance(value, jax.core.Tracer) or value != getattr(default, name):
            raise ValueError(
                f"KesslerConfig.{name}={value!r}: the Kessler scheme is the "
                "faithful port of the ESCOMP kessler_run, which has no such "
                f"parameter; leave it at its default {getattr(default, name)!r}.")


_VARIANT_INDEX = KesslerConfig._fields.index("variant")
_ESCOMP_FIELDS = KesslerConfig._fields[:_VARIANT_INDEX]
_ICON_FIELDS = KesslerConfig._fields[_VARIANT_INDEX + 1:]


def _require_variant_defaults(config, inactive_fields):
    default = KesslerConfig()
    for name in inactive_fields:
        value = getattr(config, name)
        if isinstance(value, jax.core.Tracer) or value != getattr(default, name):
            raise ValueError(f"KesslerConfig.{name} is inactive for variant={config.variant!r}; "
                             f"leave it at its default {getattr(default, name)!r}")


def _terminal_velocity(q_r, r, rhalf):
    """KW78 eq. 2.15: ``36.34 sqrt(rho_sfc/rho) (r q_r)^0.1364`` [m/s]."""
    return _VT_COEFF * rhalf * safe_pow(q_r * r, _VT_EXP)


def _cfl_dt(dt_max, vel, dist):
    """``min(dt_max, 0.8 dist / V_r)`` where ``|V_r| > 1e-12`` (the oracle's
    ``dt0`` update).  ``dist`` is the oracle's ``dz_c`` (every level but the
    top) or the layer thickness (every level); ``vel`` is matched to it from
    the surface up."""
    v = vel[:, vel.shape[1] - dist.shape[1]:]
    live = jnp.abs(v) > _VEL_EPS
    lim = jnp.where(live, _CFL_FRACTION * dist / jnp.where(live, v, 1.0),
                    jnp.inf)
    return jnp.minimum(dt_max, jnp.min(lim, axis=1))


def kessler_microphysics(
    T: jax.Array,
    q_v: jax.Array,
    hydrometeors: HydrometeorState,
    p_full: jax.Array,
    p_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dt: float,
    config: KesslerConfig = KesslerConfig(),
) -> MicrophysicsOutput:
    """Kessler tendencies over one physics step ``dt`` (faithful port).

    Parameters
    ----------
    T : Temperature [K], (ncol, nlev), level 0 = model top.
    q_v : Water vapour [kg/kg], (ncol, nlev).
    hydrometeors : only ``q_c`` and ``q_r`` are used.
    p_full : Full-level pressure [Pa], (ncol, nlev).
    p_half : Half-level pressure [Pa], (ncol, nlev+1) (unused; kept for the
        shared microphysics signature).
    rho : Air density [kg/m^3], (ncol, nlev).
    dz : Layer thickness [m], (ncol, nlev); level heights are its midpoints.
    dt : Physics time step [s].
    config : KesslerConfig.

    Returns
    -------
    MicrophysicsOutput with ``(state_after - state)/dt`` tendencies and the
    step-mean surface precipitation [kg m-2 s-1].
    """
    if config.variant == "icon":
        _require_variant_defaults(config, _ESCOMP_FIELDS)
        return icon_kessler_microphysics(T, q_v, hydrometeors, p_full, rho, dz, dt, config)
    if config.variant != "escomp":
        raise ValueError(f"Unknown Kessler variant {config.variant!r}; expected 'escomp' or 'icon'")
    del p_half
    q_c0 = hydrometeors.q_c
    q_r0 = hydrometeors.q_r
    conserving = config.conserving_sedimentation is True
    res = kessler_step_states(T, q_v, q_c0, q_r0, p_full, rho, dz, dt, config,
                              return_sed_flux=conserving)
    T_n, qv, qc, qr, precipitation, cond_rate = res[:6]
    ncol, nlev = T.shape
    dt = jnp.asarray(dt, T_n.dtype)      # the core's working dtype
    # Zero outputs carry the core's strict-path NaN poison too (0*NaN = NaN),
    # so no field of an overflowed step reads as a finite number (as
    # Morrison poisons every float output).
    zcol = 0.0 * precipitation
    z = jnp.broadcast_to(zcol[:, None], (ncol, nlev))
    return MicrophysicsOutput(
        dT_dt=(T_n - T) / dt,
        dq_v_dt=(qv - q_v) / dt,
        dq_c_dt=(qc - q_c0) / dt,
        dq_r_dt=(qr - q_r0) / dt,
        dq_i_dt=z,
        dq_s_dt=z,
        dq_g_dt=z,
        dN_c_dt=z,
        dN_r_dt=z,
        dN_i_dt=z,
        precipitation=precipitation,
        precip_frozen=zcol,                            # L_v-only: all liquid
        # Step-mean positive saturation-adjustment condensation (the q_v sink
        # that becomes cloud water), for the coupled pipeline's joint vapour
        # donor clamp.
        dq_v_to_qc_dt=cond_rate,
        # rain sedimentation mass flux at half levels (conserving form only:
        # there its divergence IS the rain's sedimentation mass change; the
        # oracle form's does not match it, so it reports none)
        sed_flux_half=(None if not conserving else jnp.zeros(
            res[6].shape + (6,), res[6].dtype).at[..., 2].set(res[6])),
    )


def _kessler_saturation_pressure_factor(pk):
    xk = constants.c_pd / constants.R_d
    pref_hpa = constants.p_ref / _PA_PER_HPA
    return _QVS_P_HPA / ((pk ** xk) * pref_hpa)


def kessler_saturation_mixing_ratio(T, p_full, *, pressure_factor=None):
    """KW78 2.11 saturation mixing ratio for T [K] and full pressure [Pa].

    The subcycling kernel supplies its precomputed pressure factor.
    """
    T = jnp.asarray(T)
    if pressure_factor is None:
        p_full = jnp.asarray(p_full)
        pk = (p_full / constants.p_ref) ** (constants.R_d / constants.c_pd)
        pressure_factor = _kessler_saturation_pressure_factor(pk)
    return pressure_factor * jnp.exp(_QVS_A * (T - _QVS_T0_K) / (T - _QVS_T1_K))


def kessler_step_states(T, q_v, q_c0, q_r0, p_full, rho, dz, dt,
                        config: KesslerConfig = KesslerConfig(), *,
                        return_sed_flux: bool = False):
    """One Kessler step in the oracle's own output form.

    Returns ``(T, q_v, q_c, q_r)`` after the step, the step-mean surface
    precipitation [kg m-2 s-1] and the step-mean positive saturation-adjustment
    condensation [kg/kg/s].  Shapes and conventions as
    :func:`kessler_microphysics`.  ``return_sed_flux`` (static) appends the
    step-mean downward rain mass flux at the half levels ``(ncol, nlev+1)``
    [kg m-2 s-1] (top 0; the bottom equals the surface precipitation); with
    ``conserving_sedimentation`` its divergence is the rain's sedimentation
    mass change ``rho dz dq_r`` exactly (each subcycle's ``rho q_r V dt0``).
    """
    if config.variant != "escomp":
        raise ValueError(f"Unknown ESCOMP step variant {config.variant!r}; use kessler_microphysics")
    rw = config.autoconversion_rel_width
    validate_smoothing_width("KesslerConfig.autoconversion_rel_width", rw)
    # k1 * taper(q_c - thr) would move rain back into cloud for k1 < 0 and
    # create water at the rain floor; a traced (trained, sigmoid-bounded) k1
    # is not checked.
    k1 = config.autoconversion_rate
    if not isinstance(k1, jax.core.Tracer) and k1 < 0:
        raise ValueError(f"KesslerConfig.autoconversion_rate must be >= 0, got {k1!r}.")
    sharpness = config.saturation_sharpness
    if isinstance(sharpness, jax.core.Tracer):
        raise ValueError("KesslerConfig.saturation_sharpness must be a static Python number.")
    if not sharpness > 0:   # also rejects NaN; math.inf is the reference switch
        raise ValueError(f"KesslerConfig.saturation_sharpness must be > 0, got {sharpness!r}.")
    if config.saturation_form != "c2_taper":
        raise ValueError(f"Unknown Kessler saturation formula {config.saturation_form!r}. "
                         "KesslerConfig.saturation_form must be 'c2_taper'.")
    _require_variant_defaults(config, _ICON_FIELDS)
    _require_oracle_defaults(config)
    conserving = config.conserving_sedimentation
    if not isinstance(conserving, bool):
        raise ValueError(
            f"KesslerConfig.conserving_sedimentation={conserving!r}: must be a "
            "static Python bool (it selects the sedimentation divisor).")
    # One working dtype for the loop carry: the inputs' ordinary JAX type
    # promotion, applied once up front (the arithmetic promotes anyway).
    dtype = jnp.result_type(T, q_v, q_c0, q_r0, p_full, rho, dz)
    saturation_width = 1.0 / sharpness
    if math.isfinite(sharpness) and saturation_width < float(jnp.finfo(dtype).tiny):
        raise ValueError(
            f"KesslerConfig.saturation_sharpness={sharpness!r} makes 1/k "
            f"smaller than finfo({dtype}).tiny. Use math.inf for the hard switch.")
    T, q_v, q_c0, q_r0, p_full, rho, dz = (
        jnp.asarray(a, dtype) for a in (T, q_v, q_c0, q_r0, p_full, rho, dz))
    dt = jnp.asarray(dt, dtype)   # a Python float is weakly typed anyway
    ncol = T.shape[0]
    qc_thr = config.autoconversion_threshold
    k2 = config.accretion_coeff

    lv = constants.L_v
    cp = constants.c_pd
    f5 = _COND_COEFF * lv / cp

    z_full = heights_from_layer_dz(dz)[0]
    dz_c = z_full[:, :-1] - z_full[:, 1:]          # centre k-1 above centre k
    dz_top = 0.5 * (z_full[:, 0] - z_full[:, 1])
    if conserving:
        # Layer thickness: sum_k rho dz sed telescopes to minus the surface
        # flux, so the column loses exactly the rain it reports.  The CFL
        # distance is the same thickness, top level included.
        div_below, div_top, cfl_dz = dz[:, 1:], dz[:, 0], dz
    else:
        div_below, div_top, cfl_dz = dz_c, dz_top, dz_c
    pk = (p_full / constants.p_ref) ** (constants.R_d / cp)
    theta0 = T / pk
    r = _G_CM3_PER_KG_M3 * rho
    rho_sfc = rho[:, -1:]
    rhalf = jnp.sqrt(rho_sfc / rho)
    pc = _kessler_saturation_pressure_factor(pk)
    lv_cp_pk = lv / (cp * pk)

    q_r_init = jnp.maximum(q_r0, 0.0)
    vel0 = _terminal_velocity(q_r_init, r, rhalf)
    dt0_init = _cfl_dt(jnp.full((ncol,), dt, dtype=T.dtype), vel0, cfl_dz)

    def subcycle(_, carry):
        theta, qv, qc, qr, vel, dt0, tc, acc, cond, facc = carry
        active = jnp.abs(dt - tc) > _TIME_EPS_S                    # (ncol,)
        dt0c = dt0[:, None]
        acc_n = acc + rho_sfc[:, 0] * qr[:, -1] * vel[:, -1] * dt0
        # bottom face of every layer: rho q_r V dt0 (the bottom one = acc_n's term)
        facc_n = (facc.at[:, 1:].add(rho * qr * vel * dt0c) if return_sed_flux
                  else facc)
        # upstream sedimentation (oracle level loop surface -> top-1, top)
        flux = r * qr * vel
        sed_below = dt0c * (flux[:, :-1] - flux[:, 1:]) / (r[:, 1:] * div_below)
        sed_top = -dt0 * qr[:, 0] * vel[:, 0] / div_top
        sed = jnp.concatenate([sed_top[:, None], sed_below], axis=1)
        # autoconversion + semi-implicit collection (KW78 2.13a,b)
        autoconversion = k1 * positive_part_rel(qc - qc_thr, qc_thr, rw)
        qrprod = qc - (qc - dt0c * autoconversion) / (
            1.0 + dt0c * k2 * safe_pow(qr, _KESSLER_ACCR_EXP))
        qc_n = jnp.maximum(qc - qrprod, 0.0)
        qr_n = jnp.maximum(qr + qrprod + sed, 0.0)
        # saturation mixing ratio (KW78 2.11) and condensation (DK83 A13-A14)
        T_c = pk * theta
        qvs = kessler_saturation_mixing_ratio(T_c, p_full, pressure_factor=pc)
        prod = (qv - qvs) / (1.0 + qvs * f5 / (T_c - _QVS_T1_K) ** 2)
        # rain evaporation (KW78 2.14a,b)
        rq = r * qr_n
        ern = jnp.minimum(jnp.minimum(
            dt0c * (((_VENT_A + _VENT_B * safe_pow(rq, _VENT_EXP))
                     * safe_pow(rq, _EVAP_EXP))
                    / (_EVAP_D1 * pc / (_QVS_P_HPA * qvs) + _EVAP_D2))
            * (jnp.maximum(qvs - qv, 0.0) / (r * qvs)),
            jnp.maximum(-prod - qc_n, 0.0)), qr_n)
        # The taper leaves at most max(prod + qc_n, 0) cloud, within the
        # available water since prod < qv. Positive adj condenses and warms.
        x = (prod + qc_n) / qvs
        adj = -qc_n + qvs * zero_at_or_below(x, 0.0, saturation_width)
        theta_n = theta + lv_cp_pk * (adj - ern)
        qv_n = jnp.maximum(qv - adj + ern, 0.0)
        qc_n = qc_n + adj
        qr_n = jnp.maximum(qr_n - ern, 0.0)
        tc_n = tc + dt0
        vel_n = _terminal_velocity(qr_n, r, rhalf)
        dt0_n = _cfl_dt(jnp.maximum(dt - tc_n, 0.0), vel_n, cfl_dz)
        cond_n = cond + jnp.maximum(adj, 0.0)

        a2 = active[:, None]
        return (jnp.where(a2, theta_n, theta), jnp.where(a2, qv_n, qv),
                jnp.where(a2, qc_n, qc), jnp.where(a2, qr_n, qr),
                jnp.where(a2, vel_n, vel), jnp.where(active, dt0_n, dt0),
                jnp.where(active, tc_n, tc), jnp.where(active, acc_n, acc),
                jnp.where(a2, cond_n, cond),
                jnp.where(a2, facc_n, facc) if return_sed_flux else facc)

    zcol = jnp.zeros((ncol,), dtype=T.dtype)
    facc0 = (jnp.zeros((ncol, T.shape[1] + 1), dtype=T.dtype) if return_sed_flux
             else zcol)
    carry = (theta0, q_v, q_c0, q_r_init, vel0, dt0_init, zcol, zcol,
             jnp.zeros_like(T), facc0)
    theta, qv, qc, qr, _, _, tc, acc, cond, facc = jax.lax.fori_loop(
        0, _MAX_SUBCYCLES, subcycle, carry)

    # Oracle error paths (dt <= 0, initial dt0 < 1e-12) and a column the
    # static loop could not finish: Morrison's strict sub-step error path,
    # unchanged -- equinox error_if on the outputs plus a NaN poison that
    # multiplies every output (error_if sits outside AD, so jit(grad(.))
    # would otherwise keep a finite gradient of a clamped step).
    overflow = jnp.any((dt <= 0.0) | (dt0_init < _DT0_MIN_S)
                       | (jnp.abs(dt - tc) > _TIME_EPS_S))
    outs = (theta * pk, qv, qc, qr, acc / dt, cond / dt)
    if return_sed_flux:
        outs = outs + (facc / dt,)
    outs = eqx.error_if(
        outs, overflow,
        "Kessler: a column needs more CFL subcycles than the static cap "
        f"{_MAX_SUBCYCLES} (MorrisonConfig.sed_cfl_substeps_max default), or "
        "the oracle rejects the step (dt <= 0 or initial dt0 < 1e-12); "
        "shorten the physics step")
    poison = jnp.where(overflow, jnp.nan, 1.0).astype(T.dtype)
    return tuple(o * poison for o in outs)


# ICON gscp_kessler.f90. The fall-speed exponent is fixed at 1/8 even when
# the DSD tuning changes zvz0r0. The evaporation coefficient is signed.
_ICON_KESSLER_ZNULL = 1.0e-20
_ICON_KESSLER_FALL_EXP = 1.0 / 8.0
_ICON_KESSLER_VENT_EXP = 3.0 / 16.0
_ICON_KESSLER_EVAP_A, _ICON_KESSLER_EVAP_B, _ICON_KESSLER_VENT = 3.86e-3, 9.41e-5, 9.0
ICON_KESSLER_HARD_LIMIT = dict.fromkeys(SWITCH_WIDTH_FIELDS, 0.0)
_ICON_STATE = ("t", "qv", "qc", "qr")
_ICON_CARRY = ("predictor", "exit_flux", "speed")
_exp = jnp.exp  # The CPU oracle comparison injects the Fortran build's glibc exp.


class IconKesslerFields(NamedTuple):
    """The warm-rain arrays of ICON kessler_run, oriented top to bottom."""

    dz: jax.Array
    t: jax.Array
    p: jax.Array
    rho: jax.Array
    qv: jax.Array
    qc: jax.Array
    qr: jax.Array
    prr_gsp: jax.Array
    qrsflux: jax.Array
    ddt_tend_t: jax.Array
    ddt_tend_qv: jax.Array
    ddt_tend_qc: jax.Array
    ddt_tend_qr: jax.Array


def icon_kessler_coefficients(config: KesslerConfig) -> dict[str, float]:
    """Initialize only the coefficients read by the ICON warm-rain kernel."""
    init = IconCloudiceConfig(tune_mu_rain=config.tune_mu_rain,
                             tune_rain_n0_factor=config.tune_rain_n0_factor,
                             itype_satpres=config.itype_satpres)
    all_coefs = icon_1mom_coefficients(init, igscp=9, include_getters=False)
    return {k: all_coefs[k] for k in ("t0", "alv", "r_v", "cpdr", "cvdr", "c1es", "c3les", "c4les",
                                      "zconst", "zkcac", "zkphi1", "zkphi2", "zkphi3", "zvz0r0",
                                      "zqmin", "qc_sb_min", "tau_max")}


def icon_kessler_widths(config: KesslerConfig) -> dict[str, float]:
    """The four traced-switch widths. Kessler has no temperature threshold."""
    return {k: getattr(config, k) if k != "temperature_width_K" else 0.0
            for k in SWITCH_WIDTH_FIELDS}


def _icon_warm_rain_rates(c, sw, qc, qr, active):
    total = sw.safe(qc + qr, active)
    tau = sw.min(1.0 - qc / total, c["tau_max"])
    if sw.diff:
        # The fractional power's zero endpoint has an infinite slope in ICON.
        # Reuse the comparison ramp, scaled by SB's accretion transition.
        positive = tau > 0.0
        weight = sw.gt("comparison_rel_width", positive, tau, c["zkphi3"])
        tau_power = if_(weight, jnp.power(jnp.where(positive, tau, 1.0), c["zkphi2"]), 0.0)
    else:
        tau_power = jnp.power(tau, c["zkphi2"])
    au, ac = icon_sb_enhancement(c, tau, tau_power)
    # ICON's iautocon=1 has no cloud-number factor.
    return if_(active, c["zconst"] * qc * qc * qc * qc * au, 0.0), if_(
        active, c["zkcac"] * qc * qr * ac, 0.0)


def _icon_evaporation(c, t, rho, qv, rain_mass, ln_rain_mass):
    qsat = qsat_rho(_exp, c["c1es"], c["c3les"], c["c4les"], c["t0"], c["r_v"], t, rho)
    a = _ICON_KESSLER_EVAP_A - _ICON_KESSLER_EVAP_B * (t - c["t0"])
    coeff = a * jnp.sqrt(rain_mass) * (1.0 + _ICON_KESSLER_VENT * _exp(
        ln_rain_mass * _ICON_KESSLER_VENT_EXP))
    return -coeff * (qv - qsat)


def _icon_kessler_level(c, opts, sw, carry, x):
    t, qv, rho = x["t"], x["qv"], x["rho"]
    zmin, znull = c["zqmin"], _ICON_KESSLER_ZNULL
    qc = if_(sw.pres(x["qc"] >= zmin, x["qc"], zmin), x["qc"], 0.0)
    qr = if_(sw.pres(x["qr"] >= zmin, x["qr"], zmin), x["qr"], 0.0)
    rain_mass = qr * rho
    half_dt_dz = 0.5 * c["zdt"] / x["dz"]
    available = rain_mass / half_dt_dz + carry["exit_flux"] + carry["predictor"]
    has_mass = sw.cgt(rain_mass > znull, rain_mass, znull)
    log_mass = jnp.log(sw.safe(rain_mass, has_mass))
    predictor = if_(has_mass, rain_mass * c["zvz0r0"] * _exp(_ICON_KESSLER_FALL_EXP * log_mass), 0.0)
    predictor = min_tie_first(sw, predictor, available)
    available_mass = half_dt_dz * (available - predictor)
    speed = jnp.where(x["first"], c["zvz0r0"] * _exp(_ICON_KESSLER_FALL_EXP * jnp.log(
        sw.max(0.5 * rain_mass, znull))), carry["speed"])
    implicit = 1.0 / (1.0 + speed * half_dt_dz)
    rain_sed = available_mass * implicit
    available_q = available_mass * (1.0 / rho)

    cloud = sw.pres(qc > 0.0, qc, 0.0)
    sb = and_(cloud, sw.cgt(qc > c["qc_sb_min"], qc, c["qc_sb_min"]))
    auto, accr = _icon_warm_rain_rates(c, sw, qc, qr, sb)
    rain = sw.pres(rain_sed > 0.0, rain_sed, 0.0)
    evaporates = and_(not_(cloud), rain)
    log_live = sw.cgt(rain_sed > znull, rain_sed, znull)
    ln_rain = if_(log_live, jnp.log(sw.safe(rain_sed, log_live)), 0.0)
    evap = _icon_evaporation(c, t, rho, qv, sw.safe(rain_sed, evaporates), ln_rain)
    evap = if_(evaporates, sw.min(available_q * c["zdtr"], evap), 0.0)

    dqc = (-auto - accr) * c["zdt"]
    dqv = evap * c["zdt"]
    qc_new = clip_q(sw, fmax(0.0, qc + dqc), qc + dqc, jnp.abs(qc) + jnp.abs(dqc))
    qv_new = clip_q(sw, fmax(0.0, qv + dqv), qv + dqv, jnp.abs(qv) + jnp.abs(dqv))
    if sw.diff:
        # Every bounded transfer has a matching donor and receiver.
        # Keep the inactive portion of the trace condensate in its species.
        dqv = qv_new - qv
        qr_new = (available_q + (qc - qc_new) - dqv) * implicit
        heat = (-c["alv"] * dqv) * c["z_heat_cap_r"]
    else:
        qr_change = if_(cloud, auto + accr, -evap)
        qr_new = if_(cloud | evaporates, fmax(0.0, (available_q + qr_change * c["zdt"]) * implicit), qr)
        heat = (-c["alv"] * evap * c["z_heat_cap_r"]) * c["zdt"]

    exit_flux = qr_new * rho * speed
    flux = 0.5 * (exit_flux + predictor)
    next_speed = c["zvz0r0"] * _exp(_ICON_KESSLER_FALL_EXP * jnp.log(sw.max(
        (qr_new + x["qr_dn"]) * 0.5 * rho, znull)))
    if sw.diff:
        qr_new = qr_new + (x["qr"] - qr)
        qc_new = qc_new + (x["qc"] - qc)
    return (dict(predictor=predictor, exit_flux=exit_flux, speed=next_speed),
            dict(t=t + heat, qv=qv_new, qc=qc_new, qr=qr_new, qrsflux=flux))


def icon_kessler_run(fields: IconKesslerFields, coefs: dict, *, zdt, qc0,
                     iv_start: int, iv_end: int, k_start: int, l_cv: bool,
                     ldass_lhn: bool, ldiag_ttend: bool, ldiag_qtend: bool,
                     widths: dict) -> IconKesslerFields:
    """ICON kessler_run, including its diagnostic slice and buffer writes.

    Indices are zero-based and the horizontal end is exclusive. The state
    loop starts at the top even when the diagnostic k_start is below it.
    """
    f = fields
    sw, _, nlev = icon_1mom_bounds(f, widths, iv_start, iv_end, k_start, "kessler_run")
    icon_1mom_dtype(f, "kessler_run")
    for flag in (l_cv, ldass_lhn, ldiag_ttend, ldiag_qtend):
        if type(flag) is not bool:
            raise ValueError("kessler_run flags must be static Python bools")
    c = icon_1mom_call_coefficients(f.t.dtype, coefs, zdt, 0.0, qc0, l_cv)
    upd = {"prr_gsp": jnp.zeros_like(f.prr_gsp)}
    if ldass_lhn:
        upd["qrsflux"] = jnp.zeros_like(f.qrsflux)
    if iv_end <= iv_start or nlev == 0:
        return f._replace(**upd)
    cs, ks = slice(iv_start, iv_end), slice(k_start, None)
    columns = {k: getattr(f, k)[cs] for k in (*_ICON_STATE, "dz", "rho")}
    out = jax.vmap(lambda col: icon_1mom_column(
        _icon_kessler_level, _ICON_CARRY, ("qr",), c, None, sw, col))(columns)
    upd.update({k: getattr(f, k).at[cs].set(out[k]) for k in _ICON_STATE})
    upd["prr_gsp"] = upd["prr_gsp"].at[cs].set(out["qrsflux"][:, -1])
    if ldass_lhn:
        upd["qrsflux"] = upd["qrsflux"].at[cs].set(out["qrsflux"])
    return icon_1mom_tendencies(f, upd, cs, ks, c["zdtr"], sw, ldiag_ttend, ldiag_qtend, _ICON_STATE[1:])


def icon_kessler_microphysics(T, q_v, hydrometeors, p_full, rho, dz, dt, config):
    """Repository GSAM adjustment, ICON warm rain, then GSAM adjustment."""
    dz, p_full, rho = (jnp.asarray(x, T.dtype) for x in (dz, p_full, rho))
    sat = dict(excess_sharpness=config.gsam_satadj_excess_sharpness,
               qc_floor_sharpness=config.gsam_satadj_qc_floor_sharpness,
               p_min_width_pa=config.gsam_satadj_p_min_width_pa)
    qc, qr = hydrometeors.q_c, hydrometeors.q_r
    t1, qv1, qc1 = saturation_adjustment_gsam(T, q_v, qc, p_full, **sat)
    ncol = T.shape[0]
    z = jnp.zeros_like(T)
    zcol = jnp.zeros((ncol,), dtype=T.dtype)
    fields = IconKesslerFields(dz, t1, p_full, rho, qv1, qc1, qr, zcol, z, z, z, z, z)
    out = icon_kessler_run(
        fields, icon_kessler_coefficients(config), zdt=dt, qc0=config.qc0,
        iv_start=0, iv_end=ncol, k_start=0, l_cv=config.l_cv, ldass_lhn=config.ldass_lhn,
        ldiag_ttend=False, ldiag_qtend=False, widths=icon_kessler_widths(config))
    t2, qv2, qc2 = saturation_adjustment_gsam(out.t, out.qv, out.qc, p_full, **sat)
    flux = None
    if config.ldass_lhn:
        # ICON qrsflux is the downward flux at each layer's lower interface.
        interfaces = jnp.pad(out.qrsflux, ((0, 0), (1, 0)))
        flux = jnp.zeros(interfaces.shape + (6,), T.dtype).at[..., 2].set(interfaces)
    return MicrophysicsOutput(
        dT_dt=(t2 - T) / dt, dq_v_dt=(qv2 - q_v) / dt, dq_c_dt=(qc2 - qc) / dt,
        dq_r_dt=(out.qr - qr) / dt, dq_i_dt=z, dq_s_dt=z, dq_g_dt=z,
        dN_c_dt=z, dN_r_dt=z, dN_i_dt=z, precipitation=out.prr_gsp, precip_frozen=zcol, sed_flux_half=flux,
    )
