"""Diagnostic cloud fraction and cloud optical property computation.

Implements two cloud fraction schemes:

1. **Sundqvist, Berge & Kristjansson (1989)**: RH-based, simple and robust.
   The sqrt-form ``(1 − b)² = (1 − RH)/(1 − RH_crit)``, i.e.
   ``cf = 1 − sqrt((1 − RH)/(1 − RH_crit))`` for RH ≥ RH_crit, else 0
   (clamped to [0, 1]).  See ``sundqvist_cloud_fraction`` for the
   AD-safe double-``where`` implementation.

2. **Xu-Randall (1996)**: RH + condensate-based, more physical.
   ``cf = RH^p * [1 - exp(-alpha * q_c / ((1 - RH) * q_s)^gamma)]``

Both schemes compute cloud fraction per column per layer and derive
cloud liquid/ice water paths for RRTMGP cloud optics.

Faithfulness to Xu-Randall (1996) / Sundqvist-Berge-Kristjansson (1989)
----------------------------------------------------------------------
FAITHFUL (forms + published constants):
  * **Xu-Randall (1996)** cloud fraction is the paper's semiempirical Eq. (6)
    ``cf = RH^p · [1 − exp(−α·q_c / ((1−RH)·q_sat)^γ)]`` with the PAPER-RECOMMENDED
    constants ``α = 100``, ``p = 0.25``, ``γ = 0.49`` (``alpha_xr``/``p_xr``/
    ``gamma_xr`` config defaults). ``q_c`` is the total cloud condensate.
  * **Sundqvist-Berge-Kristjansson (1989)** cloud fraction is the √-form
    ``cf = 1 − √((1−RH)/(1−RH_crit))`` for RH ≥ RH_crit (else 0), as used by ECHAM
    — NOT a linear RH ramp (an earlier mislabeled linear form was replaced).
DEPARTURES / SURROGATES:
  * **AD guards** (Xu-Randall): the denominator base ``(1−RH)·q_sat`` is floored at
    1e-10 BEFORE the fractional power γ<1, and the ``RH`` base of ``RH^p`` (p<1) is
    clipped to [1e-6, 1], so the otherwise-infinite fractional-power DERIVATIVES at
    0 cannot leak an inf/NaN reverse-mode cotangent. For physical inputs (q_c ≥ 0,
    q_sat > 0) the forward value equals the bare Eq. (6) wherever NEITHER guard
    alters its argument (RH ≥ 1e-6 AND (1−RH)·q_sat ≥ 1e-10); in a guarded cell it
    CAN differ from bare Eq. (6), and the diagnosed cf → 0 as q_c → 0 (or, at fixed
    RH < 1, as q_sat → ∞).
  * **Boundary enforcement**: both cloud fractions are clipped to [0, 1]. For
    Sundqvist this clip IS the ``RH < RH_crit → 0`` branch; for Xu-Randall the clip
    is redundant for physical inputs (q_c ≥ 0, q_sat > 0 ⇒ both factors in [0, 1] ⇒
    cf ∈ [0, 1]; the upper end is reached when exp underflows to 0 at saturation).
  * **Model choices** (not Xu-Randall/Sundqvist forms): ``rh_crit = 0.77`` is a
    TUNED critical RH (the cloud-fraction diagnostic value, distinct from the
    microphysics ``SundqvistConfig.rh_crit``), and the temperature ice-fraction
    split is a linear ramp (T_freeze → T_ice_only).
Non-behavioral pins: ``tests/atmosphere/hydrostatic/unit/test_xu_randall_faithful.py``.

References
----------
- Sundqvist, H. (1988). Parameterization of condensation and
  associated clouds in models for weather prediction and general
  circulation simulation. *Physically-Based Modelling and Simulation
  of Climate and Climatic Change*, NATO ASI Series, 243, 433-461.
- Xu, K.-M. & Randall, D. A. (1996). A semiempirical cloudiness
  parameterization for use in climate models. *J. Atmos. Sci.*,
  53, 3084-3102.
"""

from __future__ import annotations

import functools
import math
from typing import NamedTuple

import jax.numpy as jnp
from jax import lax, nn

from legoesm.atmosphere.physics.clouds.config import CloudConfig
from legoesm.core.smooth import (cap_ln, floor_ln, ramp_above_ln, smooth_min, stable_div,
                                 validate_smoothing_width)
from legoesm.thermo import (
    mixing_ratio_to_specific_humidity,
    saturation_mixing_ratio,
    saturation_mixing_ratio_goff,
    saturation_mixing_ratio_ice,
    saturation_specific_humidity,
    saturation_specific_humidity_goff_gratch,
    saturation_vapor_pressure_goff,
    saturation_vapor_pressure_goff_gratch,
    saturation_vapor_pressure_ice_flatau,
    saturation_vapor_pressure_ice_goff_gratch,
)
from legoesm import constants

# --- CAM6 aist_vector limiters (cldfrc2m.F90, CESM2.1 cam_cesm2_1_rel_60) ---
_CAM6_AIST_MINICE = 1.0e-12   # cldfrc2m.F90:776 minice: grid-mean qi below this => no ice cloud
_CAM6_AIST_MINCLD = 1.0e-4    # cldfrc2m.F90:777 mincld: minimum ice-cloud fraction when qi >= minice
_CAM6_QIST_MIN = 1.0e-7       # cldfrc2m.F90:46 qist_min: minimum in-stratus ice [kg/kg]
_CAM6_QIST_MAX = 5.0e-3       # cldfrc2m.F90:47 qist_max: maximum in-stratus ice [kg/kg]
_CAM6_AIST_MAX = 0.999        # cldfrc2m.F90:895 upper clip on aist
# --- CAM6 analytic tropopause (tropopause.F90:395) tP = 25000 - 15000 cos^2(lat) [Pa] ---
_CAM6_TROP_P0_PA = 25000.0
_CAM6_TROP_P1_PA = 15000.0
# --- CAM chemistry tropopause (tropopause.F90, cam_cesm2_1_rel == cesm2_2_rel):
#     Reichler (2003) lapse-rate locator ``twmo`` + findChemTrop's polar rule ---
_CAM_TWMO_GAM_K_PER_M = -0.002  # tropopause.F90:829 gam: lapse-rate threshold -2 K/km
_CAM_TWMO_PLIMU_PA = 45000.0    # tropopause.F90:830 plimu: lowest allowed tropopause
_CAM_TWMO_PLIML_PA = 7500.0     # tropopause.F90:831 pliml: highest allowed tropopause
_CAM_TWMO_DELTAZ_M = 2000.0     # tropopause.F90:726 deltaz: depth of the 2-km test
_CAM_CHEMTROP_POLAR_LAT_DEG = 50.0  # tropopause.F90:1193 |lat| > 50 deg: polar rule applies
_CAM_CHEMTROP_POLAR_P_PA = 12500.0  # tropopause.F90:1195 pmid(troplev) <= 125 hPa rejected

# Machine-checked scheme contract (see tests/test_physics_contracts.py). This is
# a DIAGNOSTIC (state -> cloud fraction + optical properties), not a tendency
# scheme, so it conserves nothing.
__physics_contract__ = {
    "summary": (
        "Diagnostic cloud fraction and cloud optical properties (grid-mean "
        "liquid/ice water paths + effective radii) from the column state: "
        "RH-based Sundqvist, RH+condensate Xu-Randall, resolved-condensate, "
        "or CAM6 cam6_clubb (CLUBB liquid + cldfrc2m ice stratus + deep-"
        "convective fraction) schemes, with an optional precip-based "
        "convective cover surrogate."
    ),
    "inputs": {
        "T": "K", "p_full": "Pa", "q_v": "kg/kg", "dp": "Pa",
        "q_cloud": "kg/kg", "q_ice": "kg/kg",
        "n_cloud": "1/m^3 (droplet number, per volume)",
        "n_ice": "1/kg (ice number, per mass)",
        "conv_precip": "kg/m^2/s",
        "cloud_fraction_override": "1 (CLUBB PDF liquid cloud fraction)",
        "lat": "rad", "conv_mass_flux_up": "kg/m^2/s (interfaces, top->bottom)",
        "conv_icwmr": "kg/kg", "p_half": "Pa (interfaces, top->bottom)",
    },
    "outputs": {
        "cloud_fraction": "1 (0-1 area fraction)",
        "lwp": "kg/m^2 (grid-mean liquid water path per layer)",
        "iwp": "kg/m^2 (grid-mean ice water path per layer)",
        "r_eff_liq": "m", "r_eff_ice": "m",
    },
    "sign_convention": (
        "Diagnostic only (no state tendency): cloud_fraction in [0,1], "
        "monotonically non-decreasing in RH (0 below rh_crit, 1 at RH>=1); "
        "lwp, iwp >= 0; effective radii > 0; ice fraction ramps 0->1 as T "
        "drops from T_freeze to T_ice_only."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Sundqvist (1988), NATO ASI Ser. 243, 433-461; Xu & Randall (1996), "
        "JAS 53, 3084-3102; convective cover = own log-precip surrogate"
    ),
    "idealized_test": (
        "tests/unit/test_resolved_cloud_fraction.py; sub-saturated column "
        "(RH<rh_crit) -> cf=0, RH>=1 -> cf=1, cf monotone in RH; lwp,iwp>=0; "
        "unknown scheme raises ValueError"
    ),
}

# Cloud-optics defaults (fixed): effective-radius bounds.
_CLOUD_R_EFF_MAX_M = 60.0e-6     # max liquid effective radius for lamc clip [m]
_R_EFF_ICE_PSD_COEFF = 1.5       # ice effective-radius PSD coefficient
_MG2_ICE_QIC_MAX = 5.0e-3         # MG2 in-cloud ice cap [kg/kg] (micro_mg2_0.F90:2763)
_RHO_CLOUD_ICE_DEFAULT = 500.0   # coeff-ok: CloudConfig.rho_cloud_ice default [kg/m^3]
_R_EFF_ICE_DEFAULT_M = 25.0e-6   # fallback ice effective radius [m]


def initial_ice_number_from_mass(q_i, rho_cloud_ice: float = _RHO_CLOUD_ICE_DEFAULT):
    """Ice crystal number [1/kg] giving a PHYSICAL crystal size for seeded ice.

    The initialization counterpart of the M2005 ice effective radius diagnosed
    below.  That diagnostic inverts the ice PSD, ``r_eff = 1.5 / lambda_i`` with
    ``lambda_i = (rho_ci*pi*N_i/q_i)^(1/3)``, so ice MASS with a zero crystal
    NUMBER produces an effective radius of HUNDREDS OF METRES — a finite,
    plausible-looking number that makes the cloud radiatively almost invisible
    until the downstream lookup-table clamp pins it at the largest tabulated
    size instead.

    An initial condition that takes cloud ice from a reanalysis has mass but no
    number (a reanalysis reports neither), so it hits exactly that case on its
    first radiation call.  Inverting the same relation at the module's own
    default ice radius gives the crystals a sane size from the start; the
    prognostic scheme then evolves the number from there, and its own
    mass-consistency limiter is free to move it.

    Returns per-MASS number [1/kg], the convention the tracer carries.
    """
    lami = _R_EFF_ICE_PSD_COEFF / _R_EFF_ICE_DEFAULT_M
    return jnp.maximum(jnp.asarray(q_i), 0.0) * lami ** 3 / (
        jnp.pi * rho_cloud_ice)
# Cloud schemes whose droplet radius has an oracle for an IN-CLOUD droplet
# number (``n_cloud_in_cloud``): cam6_clubb = CAM6 MG2 REL; resolved = the
# cloud-resolving M2005 convention (cell fully cloudy, WRF
# module_mp_morr_two_moment.F EFFC on the cell q_c and N_c).  sundqvist /
# xu_randall have no reference with this M2005 PSD (#2072 ask 2; ICON-AES pairs
# q/cover with in-cloud CDNC but through its own ECHAM radius law), so an
# in-cloud number there is refused until that choice is made.
_IN_CLOUD_NUMBER_SCHEMES = ("cam6_clubb", "resolved")
# --- sub-grid cloud-optics inhomogeneity / partial coverage ---
_INHOM_CF_FLOOR = 1.0e-3         # min cloud fraction for the in-cloud water path
_INHOM_R_EFF_FLOOR_M = 1.0e-6    # min effective radius in the tau estimate [m]
_TAU_GEOMETRIC_COEFF = 1.5       # 3 Q_ext/4 with Q_ext≈2 (geometric-optics extinction)



_R_EFF_SCHEMES = ("repo", "icon_nwp")   # CloudConfig.r_eff_scheme


class CloudProperties(NamedTuple):
    """Cloud properties for radiation coupling.

    All arrays have shape (ncol, nlev).

    Fields
    ------
    cloud_fraction : jnp.ndarray
        Cloud fraction per layer [0, 1].
    lwp : jnp.ndarray
        Grid-mean liquid water path per layer [kg/m^2].
    iwp : jnp.ndarray
        Grid-mean ice water path per layer [kg/m^2].
    r_eff_liq : jnp.ndarray
        Effective radius for liquid droplets [m].
    r_eff_ice : jnp.ndarray
        Effective radius for ice crystals [m].
    """
    cloud_fraction: jnp.ndarray
    lwp: jnp.ndarray
    iwp: jnp.ndarray
    r_eff_liq: jnp.ndarray
    r_eff_ice: jnp.ndarray
    # LONGWAVE radiative water paths [kg/m^2] (``None`` == same as lwp/iwp).
    # Populated ONLY by ``cloud_partial_coverage_optics="two_column"``: the
    # coverage inversion is nonlinear and DIFFERENT in reflectance (SW) and
    # emissivity (LW) space, so a single scaled path cannot serve both
    # streams — the SW-space factor applied to the LW path over-trapped OLR
    # by ~10 W/m2 globally against the subcolumn ICA treatment (#1521).
    lwp_lw: jnp.ndarray | None = None
    iwp_lw: jnp.ndarray | None = None
    # CAM6 fractions behind ``cloud_fraction`` (scheme "cam6_clubb" only,
    # ``None`` otherwise): the CLUBB liquid fraction alst, the stratiform
    # fraction ast = max(alst, aist) and the deep convective fraction deepcu.
    # Diagnostics; the radiation does not read them.
    alst: jnp.ndarray | None = None
    ast: jnp.ndarray | None = None
    deepcu: jnp.ndarray | None = None
    # CAM6 snow for the radiation (``CloudConfig.cam6_snow_in_rad``, else
    # ``None``): snow cloud fraction cldfsnow, in-cloud snow path icswp
    # [kg/m2] and snow effective diameter des [micron].
    cldfsnow: jnp.ndarray | None = None
    icswp: jnp.ndarray | None = None
    des: jnp.ndarray | None = None
    # Shape mu of MG2's droplet size distribution (CAM pbuf ``MU``), set on the
    # CAM6 in-cloud droplet branch only; with it r_eff_liq = (mu+3)/(2 lambda),
    # so (mu, r_eff_liq) is the pair CAM's gamma-distribution liquid optics
    # read.  Not part of ``to_rrtmg_kwargs``: the radiation call hands it to
    # the solver only when that table is selected.
    liq_mu: jnp.ndarray | None = None

    def to_rrtmg_kwargs(self) -> dict:
        """Return cloud kwargs dict for ``rrtmgp_radiation`` / ``solve_columns``.

        **Deliberately omits cloud_fraction.** ``compute_cloud_properties``
        returns GRID-MEAN water paths (``lwp = q_c * dp / g``, q_c the
        grid-mean prognostic cloud water), which already carry the
        partial-coverage discount ``LWP_grid = cf · LWP_in-cloud``.
        RRTMG's optics multiplies cloud optical depth by
        ``cloud_fraction`` again ("scale cloud optical depth by cloud
        fraction for partial coverage", optics.py) — that scaling
        expects IN-CLOUD paths.  Passing grid-mean LWP *and*
        ``cloud_fraction`` double-counts the discount:
        ``τ_used = cf² · τ_in-cloud`` instead of ``cf · τ_in-cloud``,
        making clouds ~cf× too optically thin in both SW and LW
        (→ OSR too low, OLR too high).  Calibration probe found the
        bug cost 59 W/m² OSR at cf=0.6 and 113 W/m² at cf=0.3 (commit
        4c9591bb).

        Since τ is linear in LWP, "grid-mean LWP, no cf scaling" gives
        the same OPTICAL DEPTH as "in-cloud LWP × cf scaling", so this
        helper centralises the right behaviour and the ``cf²`` bug
        cannot resurface at a third call site (iter-15 restored it in
        ``physics_pipeline.py``, iter-16 fixed an independent copy in
        ``integration.py``).

        **That equality is in τ ONLY, not in flux.**  Both forms feed a
        SINGLE homogeneous column of depth ``cf·τ_in-cloud``, whereas
        the independent-column answer for a partly cloudy layer is
        ``cf·R(τ_in-cloud) + (1−cf)·R(0)``.  ``R`` is concave, so this
        path is always the BRIGHTER of the two — the partial-coverage
        plane-parallel bias.  There is no McICA/subcolumn/overlap
        machinery anywhere under ``radiation/rrtmgp`` to recover it.
        ``cloud_partial_coverage_optics="two_column"`` corrects it by
        thinning the path; see :func:`_partial_coverage_factor`.
        """
        kwargs = {
            "cloud_path_liq": self.lwp,
            "cloud_path_ice": self.iwp,
            "cloud_r_eff_liq": self.r_eff_liq,
            "cloud_r_eff_ice": self.r_eff_ice,
        }
        # Separate LONGWAVE paths (two_column coverage optics only): the
        # emissivity-space inversion produces a different effective path for
        # the LW stream.  Emitted only when present so every other scheme's
        # kwargs (and their consumers) stay byte-identical.
        if self.lwp_lw is not None:
            kwargs["cloud_path_liq_lw"] = self.lwp_lw
        if self.iwp_lw is not None:
            kwargs["cloud_path_ice_lw"] = self.iwp_lw
        return kwargs


def _ice_fraction(T: jnp.ndarray, config: CloudConfig) -> jnp.ndarray:
    """Fraction of condensate that is ice, based on temperature.

    Linear ramp from 0 (all liquid) at T_freeze to 1 (all ice) at T_ice_only.
    """
    frac = (config.T_freeze - T) / jnp.maximum(
        config.T_freeze - config.T_ice_only, 1.0
    )
    return jnp.clip(frac, 0.0, 1.0)


def cover_saturation_specific_humidity(
    T: jnp.ndarray, p_full: jnp.ndarray, config: CloudConfig,
) -> jnp.ndarray:
    """Saturation SPECIFIC humidity [kg/kg] the cloud-COVER schemes measure RH
    against, per ``config.saturation_scheme`` (the single dispatch point; the
    diagnostics that rebuild the cover's RH call this, never a copy).

    * ``"liquid"``: liquid saturation at all temperatures.
    * ``"mixed_phase"``: liquid/ice saturation blended with the SAME
      ``_ice_fraction`` ramp (T_freeze -> T_ice_only) that partitions this
      scheme's condensate, so the RH criterion and the diagnosed phase agree.
      Bit-identical to the liquid curve at and above T_freeze (ice weight 0).
    Unknown scheme raises (dispatch-hardening; never a silent default).
    """
    if config.saturation_scheme == "liquid":
        return saturation_specific_humidity(T, p_full)
    if config.saturation_scheme == "mixed_phase":
        f_ice = _ice_fraction(T, config)
        r_blend = ((1.0 - f_ice) * saturation_mixing_ratio(T, p_full)
                   + f_ice * saturation_mixing_ratio_ice(T, p_full))
        return mixing_ratio_to_specific_humidity(r_blend)
    raise ValueError(
        f"Unknown cloud saturation_scheme: {config.saturation_scheme!r}. "
        f"Valid schemes: 'liquid' (legacy, liquid saturation at all T), "
        f"'mixed_phase' (ice-fraction-blended liquid/ice saturation)."
    )


def sundqvist_cloud_fraction(
    RH: jnp.ndarray,
    config: CloudConfig,
) -> jnp.ndarray:
    """Sundqvist (1989) cloud fraction from relative humidity.

    Sundqvist, Berge & Kristjánsson (1989, MWR 117) relate the cloud
    cover ``b`` to the grid-mean RH by ``(1−b)² = (1−RH)/(1−RH_crit)``,
    i.e.

        ``b = 1 − √((1−RH)/(1−RH_crit))``   for RH ≥ RH_crit, else 0.

    This √-form (used by ECHAM and most Sundqvist implementations) is the
    faithful scheme; the earlier code here used a *linear* ramp
    ``(RH−RH_crit)/(1−RH_crit)`` mislabeled as Sundqvist.  The √-form stays
    BELOW the linear ramp on the whole interior (e.g. 1−√½ ≈ 0.29 vs 0.5 at
    the midpoint): its slope at RH_crit is ``0.5/(1−RH_crit)`` — HALF the
    linear ramp's ``1/(1−RH_crit)`` — and diverges only as RH → 1⁻.

    Parameters
    ----------
    RH : jnp.ndarray
        Relative humidity [0, 1+], shape (ncol, nlev).
    config : CloudConfig

    Returns
    -------
    jnp.ndarray
        Cloud fraction [0, 1], same shape as RH.
    """
    arg = (1.0 - RH) / jnp.maximum(1.0 - config.rh_crit, 1.0e-6)
    # Double-``where`` for the √-form: at RH ≥ 1 (arg ≤ 0) the cloud is
    # full so b = 1 *exactly*, while keeping ``√`` off zero so its
    # otherwise-infinite derivative cannot leak a NaN cotangent through
    # the dead branch (same AD-safe pattern as the Smagorinsky–Lilly
    # cutoff).  For RH < RH_crit, arg > 1 ⇒ b < 0 ⇒ clipped to 0.
    arg_safe = jnp.where(arg > 0.0, arg, 1.0)
    cf = jnp.where(arg > 0.0, 1.0 - jnp.sqrt(arg_safe), 1.0)
    return jnp.clip(cf, 0.0, 1.0)


def xu_randall_cloud_fraction(
    RH: jnp.ndarray,
    q_condensate: jnp.ndarray,
    q_sat: jnp.ndarray,
    config: CloudConfig,
) -> jnp.ndarray:
    """Xu-Randall (1996) cloud fraction from RH and condensate.

    Units: ``q_condensate`` and ``q_sat`` in kg/kg with ``alpha_xr = 100`` —
    the WRF ``cal_cldfra1`` / GFS ``cld_frac_XuRandall`` convention (alpha
    carries (kg/kg)^(gamma-1)).  Differentiable CORE only: none of WRF's
    cutoffs (q_cond < 1e-12 -> 0, cf < 0.01 -> 0, RH >= 1 -> 1, exponent cap)
    nor GFS's pressure-dependent condensate threshold are applied; the only
    departures are the AD floors below.

    Parameters
    ----------
    RH : jnp.ndarray
        Relative humidity [0, 1+], shape (ncol, nlev).
    q_condensate : jnp.ndarray
        Total cloud condensate (q_cloud + q_ice) [kg/kg], shape (ncol, nlev).
    q_sat : jnp.ndarray
        Saturation mixing ratio [kg/kg], shape (ncol, nlev).
    config : CloudConfig

    Returns
    -------
    jnp.ndarray
        Cloud fraction [0, 1].
    """
    # Xu-Randall (1996) denominator ((1−RH)·q_sat)^γ.  Floor the base
    # at 1e-10 *before* the power so the fractional γ<1 exponent never
    # sees 0 (1e-10^γ stays finite + positive ⇒ AD-safe).
    denominator = jnp.maximum((1.0 - RH) * q_sat, 1.0e-10) ** config.gamma_xr
    exponent = -config.alpha_xr * q_condensate / denominator
    # Floor the RH base of the fractional power at 1e-6 (not 0): p_xr < 1, so
    # ``RH**p_xr`` has an infinite derivative at RH=0 (0**-0.75), giving an inf
    # reverse-mode gradient d(cf)/d(q_v) for any dry layer (RH=0 ⇒ q_v=0, e.g.
    # upper stratosphere / dry init).  The forward value CAN change below the floor
    # (RH**p_xr evaluated at 1e-6, not RH; identical only where q_c = 0, as both
    # forms are then 0); the clip's role is to zero the reverse-mode gradient chain
    # there.  (A dry layer physically carries q_c ~ 0, so cf ~ 0 regardless.)
    cf = jnp.power(jnp.clip(RH, 1.0e-6, 1.0), config.p_xr) * (
        1.0 - jnp.exp(exponent)
    )
    return jnp.clip(cf, 0.0, 1.0)


def convective_cloud_fraction(
    conv_precip: jnp.ndarray,
    p_full: jnp.ndarray,
    config: CloudConfig,
) -> jnp.ndarray:
    """Precipitation-based convective (cumulus) cloud-cover SURROGATE.

    NOT Slingo (1987): Slingo's relation is ``a = 0.245 + 0.125 ln(P[mm/day])``
    capped at 0.8; this scheme keeps only the log-of-precip *form* with its own
    constants (``conv_cloud_coeff``, ``conv_cloud_max``, ``conv_precip_scale``)
    and a custom sigma deck.  Label corrected 2026-09-08 (codex audit).

    Adjustment convection schemes (sbm Betts-Miller) hold the grid-mean column
    near ``RH_ref`` (~0.7) and detrain no ``q_c``, so the RH/condensate
    stratiform schemes diagnose ~0 cloud in the convecting tropics — the
    surface then radiates LW straight to space (the measured ~4.5 K coupled
    cold bias: tropical ``LW_net_sfc`` ~−137 W/m², precip ~1 mm/day).
    Inspired by Slingo-1987-inspired surrogate (own constants, not Slingo-1987-inspired surrogate's), tie a *bounded* cumulus cloud cover to the
    convective precipitation rate:

        ``cf_conv = clip(conv_cloud_coeff · ln(1 + P_conv/P0), 0, conv_cloud_max)``

    distributed over the free-tropospheric convective deck
    ``[conv_cloud_sigma_top, conv_cloud_sigma_base]``.  The log-of-precip form
    saturates (so heavy ITCZ precip gives a capped, not overcast, cover — the
    failure mode of feeding a moistened column to the steep Sundqvist √-curve,
    which goes to cf≈1).  Combine with the stratiform fraction by MAXIMUM
    overlap in :func:`compute_cloud_properties`.

    Parameters
    ----------
    conv_precip : jnp.ndarray
        Column precipitation rate [kg/m²/s] used as the cumulus-activity proxy,
        shape (ncol,).  The coupled driver passes the (lagged) TOTAL column
        precip — in the convecting tropics this is dominated by convection (the
        target regime); precipitating extratropical columns also gain a modest
        capped cover, which is physically reasonable (rain ⇒ cloud).  Swap in a
        convective-only rate here if extratropical over-clouding appears.
    p_full : jnp.ndarray
        Full-level pressure [Pa], shape (ncol, nlev).
    config : CloudConfig

    Returns
    -------
    jnp.ndarray
        Convective cloud fraction [0, 1], shape (ncol, nlev).
    """
    # Normalize to strict (ncol,): accept (ncol,) or (ncol, 1) without the
    # ``[:, None]`` below producing a rank-3 broadcast (codex review).
    P = jnp.maximum(
        jnp.reshape(jnp.asarray(conv_precip, p_full.dtype), (p_full.shape[0],)),
        0.0,
    )
    cf_col = jnp.clip(
        config.conv_cloud_coeff * jnp.log1p(P / config.conv_precip_scale),
        0.0, config.conv_cloud_max,
    )  # (ncol,)
    # Sigma from the column's own surface (bottom full level ≈ surface).
    sigma = p_full / jnp.maximum(p_full[:, -1:], 1.0)
    deck = (
        (sigma >= config.conv_cloud_sigma_top)
        & (sigma <= config.conv_cloud_sigma_base)
    ).astype(p_full.dtype)
    return cf_col[:, None] * deck


# Smooth cloudy-DECK membership gate for the geometric-depth integral in
# ``_adiabatic_incloud_condensate``.  A sigmoid in cf (centred at
# ``_ADIAB_DECK_CF0``, width ~1/``_ADIAB_DECK_SHARPNESS``) turns cf into a smooth
# 0->1 STEP that is NOT proportional to cf, so the accumulated depth ``D`` is the
# GEOMETRIC cloudy depth and cloud COVERAGE enters exactly ONCE (the outer
# ``cf_strat``) rather than as cf^2.  Deck-MEMBERSHIP numerics, not a tunable.
_ADIAB_DECK_CF0 = 0.05          # cf at which a layer is a HALF deck member
_ADIAB_DECK_SHARPNESS = 200.0   # inverse membership-transition width [1/cf]


def _adiabatic_incloud_condensate(cf, dp, T, p_full, config):
    """Capped adiabatic IN-CLOUD LIQUID water content [kg/kg] for the stratiform
    radiative floor.

    Real in-cloud LWC grows ~linearly with height above cloud base (adiabatic
    ascent), so a THIN low cloud holds far less water than a deep one.  The flat
    ``q_c_diagnostic`` floor ignores this and over-brightens shallow marine
    stratocumulus (measured: the floor is the radiative q_c there, ~11x the
    prognostic).  Returns ``q_ad = min(adiabatic_lwc_rate * D, q_c_diagnostic)``,
    ``D`` the LAYER-MEAN cloudy geometric depth above cloud base.

    This is the LIQUID in-cloud value ONLY.  PHASE and COVERAGE are applied by the
    caller (``compute_cloud_properties``): it weights this by cloud fraction and by
    the LIQUID fraction ``(1 - f_ice)`` and floors the ICE part SEPARATELY with
    ``q_c_diagnostic`` — so the liquid adiabatic gradient never leaks into IWP,
    ``adiabatic_lwc_rate`` stays the physical gradient (coverage is not squared),
    and phase is applied EXACTLY once.

    Depth integral (surface-last: index 0 = model top, -1 = surface; height
    increases toward index 0 — reverse to surface->up, cumulative-sum, reverse
    back = a within-column suffix sum that grows base->top):

    * a SMOOTH deck-membership gate ``sigmoid(_ADIAB_DECK_SHARPNESS*(cf -
      _ADIAB_DECK_CF0))`` (a step in cf, not proportional to cf) weights each
      layer's geometric thickness ``dz = dp/(rho g)``;
    * the value is taken at the layer MIDPOINT (``- 0.5*dz``): a linear base->top
      profile averages to the midpoint, so the layer top over-counts a 1-layer
      cloud by 2x;
    * ``q_ad`` is capped at ``q_c_diagnostic`` so it can only DIM, never exceed the
      validated floor — deep clouds are ~unchanged above the cap depth
      (``q_c_diagnostic/rate`` ~ 667 m); only near-base layers dim.

    STACKED decks are ISOLATED by a hard reset at clear gaps (``gate < 0.5``): an
    upper deck gets its OWN base->top depth, not the lower deck's.  The caller also
    floors ICE separately at ``q_c_diagnostic``, so no liquid gradient reaches
    IWP/OLR even for a stacked cold deck.

    Mostly subdifferentiable (sigmoid, cumsum, cummax, minimum, maximum); the only
    kink is the gap boolean at cf~0.05 (a subgradient there, forward-exact, and
    negligible for genuinely cloudy cells).  No Python control flow on traced
    values.
    """
    # Layer geometric thickness dz = dp / (rho g), with rho = p / (R_d T) [m].
    rho = p_full / (constants.R_d * T)
    dz = dp / jnp.maximum(rho * constants.g, 1.0e-12)
    # Smooth deck-membership gate (sigmoid step in cf): coverage stays single.
    gate = nn.sigmoid(_ADIAB_DECK_SHARPNESS * (cf - _ADIAB_DECK_CF0))
    cloudy_dz = gate * dz
    # Cloudy geometric depth from cloud base to the layer MIDPOINT, RESET at clear
    # gaps so a stacked upper deck does NOT inherit a lower deck's depth.  Work on
    # the reversed (surface->up) axis: ``cr`` is the running cloudy depth (non-
    # decreasing), and ``cr`` minus the running-MAX of ``cr`` sampled at gap
    # layers (``gate < 0.5``) is the depth SINCE the last gap — a valid segmented
    # sum.  Then subtract half the current layer (midpoint).  The gap boolean is a
    # subgradient KINK at the deck threshold cf~0.05 (negligible for cloudy cells,
    # forward-exact); everything else is smooth.
    xr = cloudy_dz[..., ::-1]
    _vax = xr.ndim - 1
    cr = jnp.cumsum(xr, axis=_vax)
    is_gap = gate[..., ::-1] < 0.5
    last_gap = lax.cummax(jnp.where(is_gap, cr, 0.0), axis=_vax)
    depth_top = jnp.maximum(cr - last_gap, 0.0)
    depth_mid = jnp.maximum(depth_top - 0.5 * xr, 0.0)[..., ::-1]  # surface-last
    return jnp.minimum(config.adiabatic_lwc_rate * depth_mid,
                       config.q_c_diagnostic)


def _partial_coverage_factor(
    tau_grid: jnp.ndarray, cf: jnp.ndarray, g,
) -> jnp.ndarray:
    r"""Partial-cloud-COVER optics factor (chi_cover) for the radiative path.

    NOT YET FAITHFUL (tier-2 audit, 2026-10-19): ``two_column`` names no
    oracle; against a maximum-random independent-column reference solved by
    ecRad it captures 42% of the SW and 35% of the LW partial-coverage effect
    (TOA reflected SW +16.2 W/m2, OLR -1.8 W/m2, sunlit mean).  No committed
    configuration selects it; what it should become is a pending user
    decision.

    ``tau_grid`` is the GRID-MEAN optical depth of the layer (``cf tau_ic``),
    summed over phases, and ``cf`` is the TRUE cloud fraction -- not the floored
    one.  Both choices are deliberate; see NUMERICS and MIXED PHASE below.

    The RRTMGP path solves ONE homogeneous column carrying the GRID-MEAN water
    path, i.e. reflectance ``R(cf tau_ic)``.  The independent-column (ICA)
    answer weights two SEPARATE solves,

        R_ICA = cf R(tau_ic) + (1 - cf) R(0),   R(t) = t/(t + gamma0).

    ``R`` is CONCAVE, so ``R(cf tau_ic) >= R_ICA`` for every ``cf < 1``: the
    single-column form is ALWAYS too bright.  This is the partial-coverage
    plane-parallel albedo bias, and it is INDEPENDENT of the in-cloud (fsd)
    variability (the ``cloud_optics_inhomogeneity`` options) -- that one
    subdivides the CLOUDY region, this one accounts for the CLEAR fraction.

    Solving ``R(tau_eff) = R_ICA`` for the effective optical depth gives the
    exact closed form ``tau_eff = gamma0 cf tau_ic/(gamma0 + (1-cf) tau_ic)``.
    Substituting ``tau_ic = tau_grid/cf`` and dividing by ``tau_grid`` (the
    optical depth is linear in the water path, so this IS the path scaling):

        chi_cover = gamma0 cf / (gamma0 cf + (1 - cf) tau_grid).

    NUMERICS -- this grid-mean form, not the algebraically equal
    ``gamma0/(gamma0 + (1-cf) tau_ic)``, is what ships.  The latter needs
    ``tau_ic = tau_grid/cf``, which forces a cf floor; the radiative path then
    PLATEAUS at the artificial floor value instead of vanishing as the true
    ``cf -> 0``, leaving a hidden optically-thick cloud in a layer that reports
    ``cloud_fraction = 0`` (codex review, 2026-07-31).  The form above never
    divides by ``cf``, so it takes the TRUE ``cf`` and reaches the right limit.
    There is likewise no ``1/(1-R)`` division and no cancellation; the value is
    analytically bounded in ``[0, 1]``, smooth, and jax.grad-safe.

    ``tau_grid`` MUST be the optical depth the layer actually has AFTER any
    in-cloud (fsd) correction -- see COMPOSITION below.

    MIXED PHASE -- ``tau_grid`` is the SUM over liquid and ice, and the single
    resulting factor is applied to BOTH paths.  Cloud cover is a property of the
    LAYER, and RRTMGP adds the phase optical depths into one layer total
    (rrtmgp/optics/cloud_optics.py), so inverting each phase separately and
    summing is not the same function and leaves the layer too bright whenever
    both phases are present.

    Limits (each exercised in tests/unit/test_partial_coverage_optics.py):
      * ``cf -> 1``       => chi_cover -> 1 (overcast: nothing to correct).
      * ``tau_grid -> 0`` => chi_cover -> 1 (thin: R already linear in tau).
      * ``cf -> 0`` at fixed grid-mean water => chi_cover -> 0, i.e. no
        radiative effect, the correct ICA limit.
      * ``tau_ic -> inf`` => tau_eff -> gamma0 cf/(1-cf), BOUNDED -- a sky that
        is only fraction ``cf`` cloudy cannot reflect more than ``cf``, which
        the single-column form violates outright.

    SIGN: ``chi_cover <= 1`` always, so this can only DIM the cloud, never
    brighten it.

    ACCURACY / SCOPE -- this factor is EXACT only for a SINGLE layer under a
    grey conservative two-stream.  Known, deliberate approximations:
      * SHORTWAVE, verified against the model's OWN RRTMGP by the committed
        solver-level regression ``test_rrtmgp_single_layer_moves_toward_ica``:
        the corrected TOA albedo lies strictly between the uncorrected value
        and the two-column ICA reference.  Residual = grey-vs-per-band g /
        Rayleigh / gas mismatch (RRTMGP spans g 0.71-0.98 and single-scatter
        albedo 0.53-1.0 across bands and phases, against the single grey
        gamma0 = 2/(1-0.85) here), so exact agreement is NOT expected or
        claimed.
      * LONGWAVE: the path also feeds LW, where the nonlinearity is
        ``eps = 1-exp(-tau)``, not ``R``.  The corrected LW emissivity is never
        FURTHER from the ICA value ``cf(1-exp(-tau_ic))`` than the uncorrected
        one (cf=0.5, tau_ic=10: 0.993 uncorrected -> 0.974 here, against 0.500
        ICA); equality holds at ``tau=0`` and at ``cf in {0,1}``.  This is an
        improvement in sign but NOT an LW fix -- a proper treatment needs a
        separate emissivity-space inversion.  NOTE the bound
        ``cf(1-e^-t) <= 1-e^-x <= 1-e^-ct`` relies on ``gamma0 >= 2``, i.e.
        ``g >= 0``, NOT merely on ``chi_cover <= 1``; a negative
        ``cloud_optics_asymmetry_g`` would break it.
      * VERTICAL OVERLAP: applied per layer independently, because the solver
        carries no overlap state.  For a multi-layer cloud that is between the
        maximum- and random-overlap ICA answers (codex review, two identical
        cf=0.4/tau=25 layers: 0.600 uncorrected, 0.414 here, 0.316 max-overlap,
        0.439 random-overlap) -- i.e. still too bright under maximum overlap and
        slightly too dim under random.  "Always too bright" holds per layer, NOT
        for a deep cloud.
    """
    gamma0 = 2.0 / jnp.maximum(1.0 - g, 1.0e-6)   # g is a fixed numerics const
    num = gamma0 * cf
    # Floor only guards the 0/0 at cf=0 AND tau_grid=0 (a cloud-free layer,
    # where the path it multiplies is itself zero); it never perturbs a real
    # cloud, since the denominator is then >= min(gamma0 cf, tau_grid) >> eps.
    # Avoid a denominator-squared cotangent overflowing at the fp32 floor.
    return stable_div(num, jnp.maximum(num + (1.0 - cf) * tau_grid, 1.0e-30))


# --- LW grey absorption surrogate (geometric-optics limit) ---
# The LW coverage inversion needs the in-cloud ABSORPTION optical depth; the
# pipeline carries the geometric EXTINCTION depth tau_ext = 1.5*WP/(rho*r_eff)
# (Q_ext ~ 2).  For cloud particles large against LW wavelengths the
# absorption efficiency is Q_abs ~ 1 (van de Hulst 1957 large-sphere limit;
# Stephens 1984 review), i.e. tau_abs ~ 0.5 * tau_ext.  Using tau_ext raw
# over-thins the effective LW path (k_abs < k_ext) and OVERSHOOTS the ICA
# OLR by ~12% of the correction in the single-layer solver test; 0.5 lands
# the per-band RRTMGP answer on the ICA reference.  Fixed published limit,
# not a tunable (both the thin and thick limits of the inversion are
# k-independent — this only places the transition region).
_LW_ABS_TO_EXT_RATIO = 0.5

# Underflow guard for the LW emissivity inversion: floors the TRANSMITTED
# fraction ``(1-cf) + cf e^{-tau} = 1 + cf expm1(-tau)`` so ``-log1p`` stays
# finite when an overcast (cf -> 1) layer's in-cloud tau is large enough that
# ``expm1(-tau)`` rounds to exactly -1.  The floor must survive the
# ``x - 1.0`` subtraction in BOTH dtypes (1e-30 - 1.0 == -1.0 exactly, which
# defeats the guard): 1e-6 - 1.0 is representable in fp32 and fp64.  Caps
# ``tau_eff`` at ``-ln(1e-6) ~ 13.8`` — layer emissivity 0.999999, a
# < 1e-3 W/m2 flux difference from a fully black layer, invisible against
# any real cloud signal.  Numerics floor, not a tunable.
_LW_EMISS_ARG_FLOOR = 1.0e-6


def _partial_coverage_factor_lw(tau_ic: jnp.ndarray, cf: jnp.ndarray) -> jnp.ndarray:
    r"""Partial-cloud-COVER optics factor for the LONGWAVE path (chi_lw).

    The SW factor (:func:`_partial_coverage_factor`) inverts the ICA answer in
    REFLECTANCE space, ``R(t) = t/(t + gamma0)``.  The LW nonlinearity is the
    layer EMISSIVITY ``eps(t) = 1 - e^{-t}``, a different concave function, so
    the SW-derived effective tau applied to the LW path systematically
    OVER-TRAPS OLR: for a thick cloud the SW inversion caps ``tau_eff`` at
    ``gamma0 cf/(1-cf)`` (finite), whose emissivity ``1-e^{-tau_eff}`` far
    exceeds the ICA value ``cf``.  Measured on the AMIP day-365 state the
    surrogate cost ~10 W/m2 of global OLR against the subcolumn-ICA (McICA
    max_random) treatment, concentrated in the small-cf / large-tau tropical
    anvil (#1521, #929).  The SW factor's own docstring flags this: "a proper
    treatment needs a separate emissivity-space inversion" — this is it.

    Inversion (grey, per layer, in ABSORPTION space): with the in-cloud
    absorption depth ``tau_abs_ic = _LW_ABS_TO_EXT_RATIO * tau_ic`` (Q_abs ~
    Q_ext/2 in the large-particle limit; see the constant), the ICA
    emissivity of a partly cloudy layer

        eps_ICA = cf (1 - e^{-tau_abs_ic})

    equals the homogeneous column's ``1 - e^{-tau_eff}`` at

        tau_eff = -ln((1 - cf) + cf e^{-tau_abs_ic}),

    so the path scaling is ``chi_lw = tau_eff / (cf tau_abs_ic)`` (tau is
    linear in the water path, and RRTMGP applies its own per-band k_abs to
    the scaled path, so the k in numerator and denominator cancels).

    GREY SURROGATE: ``tau_ic`` is the same fsd-corrected GEOMETRIC
    (extinction) in-cloud optical depth the SW factor uses; the fixed 0.5
    absorption fraction stands in for the spectral LW k_abs.  Both limits
    are k-INDEPENDENT — thin (``tau -> 0`` => chi -> 1, no correction
    needed) and thick (``tau -> inf`` => eps_eff -> cf EXACTLY, for any
    absorption coefficient) — so the surrogate only places the transition
    region, unlike the reflectance-space surrogate it replaces, which is
    wrong in the thick limit itself.  Verified against the model's own
    per-band RRTMGP in tests/unit/test_partial_coverage_optics.py
    (single-layer OLR lands on the two-column ICA reference).

    Limits (each exercised in tests/unit/test_partial_coverage_optics.py):
      * ``cf -> 1``      => tau_eff = tau_ic exactly => chi_lw = 1 (overcast).
      * ``tau_ic -> 0``  => chi_lw -> 1 (thin: eps already linear in tau).
      * ``tau_ic -> inf``=> eps_eff -> cf: a sky only fraction ``cf`` cloudy
        cannot emit/absorb more than ``cf`` of a black layer.
      * ``cf -> 0``      => chi_lw -> (1-e^{-tau_abs_ic})/tau_abs_ic
        (bounded, <= 1); the grid-mean path it multiplies -> 0, and
        eps_eff -> eps_ICA -> 0.

    SIGN: concavity of ``1-e^{-t}`` gives ``tau_eff <= cf tau_ic`` always, so
    ``chi_lw <= 1`` — the factor can only DIM the LW path, never brighten it
    (same one-way guarantee as the SW factor; pinned by test).

    NUMERICS: no division by ``cf`` anywhere (the SW factor's NUMERICS note);
    the log argument is analytically in ``(0, 1]`` and floored only against
    e^{-tau} underflow at overcast+thick (see ``_LW_EMISS_ARG_FLOOR``); the
    ``tau -> 0`` limit is taken by a ``where`` on the denominator with the
    exact limit value 1 (AD-safe: both branches finite).
    """
    # Absorption depth from the pipeline's extinction depth (see
    # ``_LW_ABS_TO_EXT_RATIO``): the inversion must be solved — and the
    # resulting effective tau re-expressed as a PATH scaling — in ABSORPTION
    # space, since RRTMGP's LW optics applies its own per-band k_abs to the
    # path this factor scales.
    tau_abs_ic = _LW_ABS_TO_EXT_RATIO * tau_ic
    tau_abs_grid = cf * tau_abs_ic
    # ``(1-cf) + cf e^{-tau} == 1 + cf expm1(-tau)`` — the expm1/log1p pair
    # avoids the 1-minus-almost-1 cancellation in the THIN limit (the plain
    # log form loses ~4 digits of (1 - chi) at tau ~ 1e-12); the max() floors
    # the log1p argument at ``_LW_EMISS_ARG_FLOOR - 1`` against e^{-tau}
    # underflow at overcast+thick (see the constant's comment).
    tau_eff = -jnp.log1p(
        jnp.maximum(cf * jnp.expm1(-tau_abs_ic), _LW_EMISS_ARG_FLOOR - 1.0)
    )
    # 0/0 only at tau_abs_grid = 0 (clear or zero-depth layer), where the
    # exact limit is 1; the untaken branch is finite (denominator floored).
    return jnp.where(
        tau_abs_grid > 1.0e-30,
        stable_div(tau_eff, jnp.maximum(tau_abs_grid, 1.0e-30)),
        jnp.ones_like(tau_abs_grid),
    )


def cam6_tropopause_analytic(lat_rad: jnp.ndarray) -> jnp.ndarray:
    """CAM6 analytic tropopause pressure [Pa] (tropopause.F90:395).

    ``tP = 25000 - 15000 cos^2(lat)``: CAM's ``TROP_ALG_ANALYTIC``.  It is
    NOT in the chain of ``tropopause_findChemTrop`` (cesm2_1/2_2: twmo, then
    the polar rule, then the monthly climatology file ``trop_climo``,
    tropopause.F90:65-66, 1176-1205).  Here it stands in for that
    climatology (no file is ported) as the fallback of
    :func:`cam_chem_tropopause_level`; the aist stratosphere switch
    (rhminis/rhmaxis) uses this surface directly.
    """
    return _CAM6_TROP_P0_PA - _CAM6_TROP_P1_PA * jnp.cos(lat_rad) ** 2


def _level_holding(p_trop, p_half):
    """CAM's level search (tropopause.F90:856-861 / 398-403): ``do k = pver,
    2, -1; if (tP >= pint(i, k)) troplev = k; exit``.  0-based top-down: the
    largest layer ``k`` in ``1..nlev-1`` whose TOP interface ``p_half[:, k]``
    satisfies ``p_trop >= p_half[:, k]``; ``-1`` (CAM NOTFOUND) if none."""
    k = jnp.arange(p_half.shape[1] - 1)
    hit = (p_trop[:, None] >= p_half[:, :-1]) & (k >= 1)
    return jnp.max(jnp.where(hit, k, -1), axis=1)


def cam_chem_tropopause_level(T, p_full, p_half, lat_rad):
    """CAM ``tropopause_findChemTrop`` layer index, 0-based top-down (ncol,).

    Port of tropopause.F90 (cam_cesm2_1_rel; cesm2_2_rel identical) as
    called by clubb_intr.F90:1611 (``call tropopause_findChemTrop(state,
    troplev)``, default algorithms):

    1. ``twmo`` (Reichler 2003, 720-812) on the layer temperatures
       ``T`` [K] and pressures ``p_full`` [Pa], with ``gam`` = -2 K/km,
       ``plimu`` = 450 hPa, ``pliml`` = 75 hPa (829-831).  Per layer pair
       ``(j-1, j)`` (751-763): ``pmk = .5 (p(j-1)^kap + p(j)^kap)``, ``pm =
       pmk^(1/kap)``, ``a = (t(j-1)-t(j)) / (p(j-1)^kap - p(j)^kap)``,
       ``b = t(j) - a p(j)^kap``, ``tm = a pmk + b``, ``dtdz = faktor a kap
       pm^(kap-1) pm / tm`` with ``faktor = -g/R`` (141-143).  Pairs are
       scanned from the surface up (``do j=level-1,2,-1``); a pair with
       ``dtdz <= gam`` or ``pm > plimu`` is skipped (765-766); the crossing
       ``ptph`` is interpolated linearly in ``p^kap`` against the pair below
       when that one has ``dtdz0 < gam``, else ``ptph = pm`` (769-775); it
       must lie in ``[pliml, plimu]`` (777-778); the 2-km test (781-801):
       ``p2km = ptph + deltaz (pm/tm) faktor``, and scanning ``jj = j..2``
       (skip ``pm2 > ptph``, stop at ``pm2 < p2km``) the running mean of the
       pair lapse rates must stay ``> gam``.  The first pair that survives
       gives ``tP = ptph``.
    2. Level = layer holding ``tP`` (tropopause_twmo 856-861, see
       :func:`_level_holding`).
    3. Polar rule (findChemTrop 1191-1200): ``|lat| > 50 deg`` and
       ``pmid(troplev) <= 12500 Pa`` -> not found.
    4. Fallback for every column not found: CAM uses the monthly climatology
       file (``default_backup = TROP_ALG_CLIMATE``, l.66).  DEPARTURE (user
       decision 2026-10-15): the analytic ``25000 - 15000 cos^2(lat)`` Pa
       surface (:func:`cam6_tropopause_analytic`) stands in for it, located
       with the same level search.  ``-1`` (CAM NOTFOUND) if even that
       surface lies above the top interface of layer 1.

    ``p_half`` (ncol, nlev+1) top-down interfaces [Pa]; ``lat_rad`` (ncol,)
    [rad].  Integer output: no gradient flows through it (inputs are
    stop-gradient'd); every branch is ``jnp.where``, so it is jit-safe.
    """
    T, p_full, p_half, lat_rad = (lax.stop_gradient(x)
                                  for x in (T, p_full, p_half, lat_rad))
    nlev = T.shape[1]
    if nlev < 3:
        raise ValueError(f"twmo needs >= 3 layers (got {nlev})")
    kap = constants.kappa
    faktor = -constants.g / constants.R_d
    gam = _CAM_TWMO_GAM_K_PER_M
    # Pair m = layers (m, m+1), 0-based top-down == Fortran pair j = m + 2.
    pk = p_full ** kap
    pmk = 0.5 * (pk[:, :-1] + pk[:, 1:])
    pm = pmk ** (1.0 / kap)
    a = (T[:, :-1] - T[:, 1:]) / (pk[:, :-1] - pk[:, 1:])
    tm = a * pmk + (T[:, 1:] - a * pk[:, 1:])
    dtdz = faktor * (a * kap * pm ** (kap - 1.0)) * pm / tm
    # Candidates m = 0..nlev-3 (Fortran j = 2..level-1); the pair below
    # (m+1) supplies dtdz0/pmk0.
    dz, dz0 = dtdz[:, :-1], dtdz[:, 1:]
    pk_c, pk0 = pmk[:, :-1], pmk[:, 1:]
    pm_c, tm_c = pm[:, :-1], tm[:, :-1]
    ag = (dz - dz0) / (pk_c - pk0)
    arg = (gam - (dz0 - ag * pk0)) / ag            # (gam - bg) / ag
    # arg > 0 whenever this branch is taken (dz0 < gam < dz: a convex
    # combination of pk0 and pk_c); the guard only keeps untaken lanes finite.
    ptph = jnp.where(dz0 < gam,
                     jnp.where(arg > 0.0, arg, 1.0) ** (1.0 / kap), pm_c)
    ok = ((dz > gam) & (pm_c <= _CAM_TWMO_PLIMU_PA)
          & (ptph >= _CAM_TWMO_PLIML_PA) & (ptph <= _CAM_TWMO_PLIMU_PA))
    p2km = ptph + _CAM_TWMO_DELTAZ_M * (pm_c / tm_c) * faktor
    # 2-km test, candidate c x pair m' (c, m' 0-based), in loop order
    # jj = j..2  <=>  m' = c, c-1, ..., 0: reverse the pair axis so the loop
    # runs along increasing index i, m' = (nlev-2) - i.
    pm2 = pm[:, None, ::-1]
    dtdz2 = dtdz[:, None, ::-1]
    c = jnp.arange(nlev - 2)[:, None]
    m2 = (nlev - 2) - jnp.arange(nlev - 1)[None, :]
    live = (m2 <= c) & (pm2 <= ptph[:, :, None])           # not "cycle in_loop"
    stop = live & (pm2 < p2km[:, :, None])                  # "exit in_loop"
    counted = live & (jnp.cumsum(stop, axis=-1) == 0)
    n = jnp.cumsum(counted, axis=-1)
    mean = jnp.cumsum(jnp.where(counted, dtdz2, 0.0), axis=-1) / jnp.maximum(n, 1)
    ok = ok & ~jnp.any(counted & (mean <= gam), axis=-1)
    # First survivor scanning upward from the surface = largest c.
    best = jnp.max(jnp.where(ok, jnp.arange(nlev - 2), -1), axis=1)
    p_tw = jnp.take_along_axis(ptph, jnp.maximum(best, 0)[:, None], axis=1)[:, 0]
    lev = jnp.where(best >= 0, _level_holding(p_tw, p_half), -1)
    pmid = jnp.take_along_axis(p_full, jnp.maximum(lev, 0)[:, None], axis=1)[:, 0]
    polar = jnp.abs(jnp.degrees(lat_rad)) > _CAM_CHEMTROP_POLAR_LAT_DEG
    lev = jnp.where(polar & (pmid <= _CAM_CHEMTROP_POLAR_P_PA), -1, lev)
    return jnp.where(
        lev >= 0, lev, _level_holding(cam6_tropopause_analytic(lat_rad), p_half))


def trop_cloud_top_taper(p_full, trop_cloud_top_press, trop_cloud_taper_lnp_width):
    """Weight of CAM's ``top_lev`` cut (ref_pres ``trop_cloud_top_press``):
    0 above the CLUBB top, 1 below, a sigmoid in log-pressure of width
    ``trop_cloud_taper_lnp_width`` [ln Pa] (CLUBBConfig fields of the same
    names).  CAM slices at ``top_lev`` = the first level with
    ``pref_mid > trop_cloud_top_press`` (ref_pres.F90:126, 158-165); the
    width -> 0 limit is that hard switch on ``p_full``.  Shared by CLUBB's
    tendency cut and the ice-stratus cut so both sit on one surface."""
    return nn.sigmoid(
        (jnp.log(jnp.clip(p_full, 1.0, None)) - jnp.log(trop_cloud_top_press))
        / trop_cloud_taper_lnp_width)


def cam6_ice_stratus_fraction(
    q_v: jnp.ndarray,
    T: jnp.ndarray,
    p_full: jnp.ndarray,
    q_i: jnp.ndarray,
    lat_rad: jnp.ndarray,
    config: CloudConfig,
    p_top: jnp.ndarray,
    *,
    trop_cloud_top_press: float,
    trop_cloud_taper_lnp_width: float,
    return_qsatfac: bool = False,
    troplev: jnp.ndarray | None = None,
) -> jnp.ndarray | tuple[jnp.ndarray, jnp.ndarray]:
    """CAM6 ice-stratus fraction ``aist`` (cldfrc2m.F90 aist_vector, iceopt=5).

    cldfrc2m.F90:846-856: ``rhi = (qv+qi)/qs * esl/esi``, ``rhdif =
    (rhi-rhmini)/(rhmaxi-rhmini)`` (a step at rhmini when rhmaxi == rhmini),
    ``aist = min(1, max(rhdif, 0)^2)``; :870-889 limiters (minice, mincld,
    qist_min/qist_max in-cloud ice bounds); :895 clip to [0, 0.999].  The
    stratosphere uses rhminis/rhmaxis: CAM's ``troplev`` is the layer whose
    TOP interface first satisfies ``tP >= pint(k)`` scanning upward
    (tropopause.F90:398-403), and ``k <= troplev`` (clubb_intr.F90) is every
    layer whose top-interface pressure ``p_top <= tP`` -- the layer that
    straddles the tropopause counts as stratosphere.  ``troplev`` (ncol,) is that
    layer as CAM finds it (:func:`cam_chem_tropopause_level`; an index, so no
    gradient flows through the search); ``None`` puts ``tP`` on the fixed surface
    :func:`cam6_tropopause_analytic` instead, up to about 100 hPa too high.

    ``return_qsatfac=True`` (CloudConfig.cam6_do_subgrid_growth) also returns
    the ramp term of cldfrc2m.F90:1116-1117 ``qsatfac = max(min(qv/qs, 1),
    (1 - aist)*rhmini + aist*rhmaxi)``, i.e. ``(1 - aist)*rhmini +
    aist*rhmaxi`` on the RAW ramp aist (before the minice/qist limiters, as in
    the Fortran).  MG2 completes qsatfac with ``min(qv/qs, 1)`` on its own
    saturation curve (:func:`legoesm.atmosphere.physics.microphysics.morrison.
    mg2_qsfm`): in CAM both ``qs`` are the same Goff-Gratch ``qsat_water``, so
    where that branch wins MG2's scaled qvl equals qv exactly, which the aist
    curves here would not give.  In the stratosphere rhminis = rhmaxis = 1
    gives 1.  Above CLUBB's top CAM sets qsatfac = 0 where MG2 does not run
    (clubb_intr.F90:2536); legoESM's MG2 runs on every level, so there the
    term is blended to 1 (qsfm = 1) by the same top taper as aist.

    DEPARTURE (curves) at the default ``config.cam6_saturation_curves =
    "legoesm"``: CAM's ``qs`` is Goff-Gratch liquid (``qsat_water``) and
    ``esi`` Goff-Gratch ice; here ``qs``/``esl`` are the shared Goff liquid
    curve and ``esi`` the Flatau (1992) ice polynomial (< 0.5 % apart over
    200-273 K).  ``"goff_gratch"`` uses CAM's three curves (``qs`` with its
    ``q = 1`` cap, smooth by the thermo default).  Shapes (ncol, nlev); ``lat_rad`` (ncol,) [rad];
    ``p_top`` (ncol, nlev) is each layer's top-interface pressure [Pa].

    Top cutoff: clubb_intr.F90:2535 ``aist(:,:top_lev-1) = 0`` above CLUBB's
    ``top_lev``.  ``trop_cloud_top_press`` / ``trop_cloud_taper_lnp_width``
    are the run's CLUBBConfig fields (keyword-only, no default: every caller
    threads them from the CLUBB config); the cut is
    :func:`trop_cloud_top_taper`, the same weight CLUBB's own tendencies use.
    ``trop_cloud_top_press == 0`` is CLUBB's static "no top" gate (CAM:
    ``top_lev = 1``, nothing zeroed).

    KNOWN DIFFERENCE (user decision 2026-10-20): CAM's cut is a hard step on
    the reference-pressure ``top_lev``; here it is the smooth log-pressure
    taper, kept because differentiability is never traded for oracle
    fidelity.  It leaves a little aist above the top and trims it just
    below; on production L32 (top 100 Pa, lid 225 Pa) the top layer is
    scaled by 0.99982.  ``trop_cloud_taper_lnp_width -> 0`` gives a hard
    cut, but on the column's own ``p_full`` (CAM: reference pressure), so
    the cut level can differ by one layer and a layer exactly at the top
    pressure keeps weight 0.5.
    """
    if config.cam6_saturation_curves == "goff_gratch":
        # CAM's own: qsat_water, svp_water, svp_ice (cldfrc2m.F90:1010, :1023-1024)
        q_s = saturation_specific_humidity_goff_gratch(T, p_full)
        esl = saturation_vapor_pressure_goff_gratch(T)
        esi = saturation_vapor_pressure_ice_goff_gratch(T)
    elif config.cam6_saturation_curves == "legoesm":
        q_s = mixing_ratio_to_specific_humidity(saturation_mixing_ratio_goff(T, p_full))
        esl = saturation_vapor_pressure_goff(T)
        esi = saturation_vapor_pressure_ice_flatau(T)
    else:
        raise ValueError(
            "CloudConfig cam6_saturation_curves must be one of ('legoesm', "
            f"'goff_gratch'); got {config.cam6_saturation_curves!r}")
    rhi = (q_v + q_i) / jnp.maximum(q_s, 1.0e-30) * (esl / jnp.maximum(esi, 1.0e-30))
    if troplev is None:
        strat = p_top <= cam6_tropopause_analytic(lat_rad)[:, None]
    else:
        strat = jnp.arange(T.shape[1]) <= troplev[:, None]
    rhmini = jnp.where(strat, config.cam6_rhminis, config.cam6_rhmini)
    rhmaxi = jnp.where(strat, config.cam6_rhmaxis, config.cam6_rhmaxi)
    ramp = rhmaxi - rhmini
    # cldfrc2m.F90:847-855: the step branch is taken on EXACT equality only
    # (an inverted ramp, rhmini > rhmaxi, follows the Fortran's sign-flipped
    # ramp -- not a validated configuration, kept faithful rather than fixed).
    degenerate = ramp == 0.0
    rhdif = jnp.where(
        degenerate,
        jnp.where(rhi > rhmini, 1.0, 0.0),
        (rhi - rhmini) / jnp.where(degenerate, 1.0, ramp),
    )
    aist = jnp.minimum(1.0, jnp.maximum(rhdif, 0.0) ** 2)
    if return_qsatfac:
        qsatfac = (1.0 - aist) * rhmini + aist * rhmaxi
    has_ice = q_i >= _CAM6_AIST_MINICE
    aist = jnp.where(has_ice, jnp.maximum(_CAM6_AIST_MINCLD, aist), 0.0)
    icimr = q_i / jnp.where(has_ice, aist, 1.0)
    aist = jnp.where(has_ice & (icimr < _CAM6_QIST_MIN),
                     jnp.clip(q_i / _CAM6_QIST_MIN, 0.0, 1.0), aist)
    aist = jnp.where(has_ice & (icimr > _CAM6_QIST_MAX),
                     jnp.clip(q_i / _CAM6_QIST_MAX, 0.0, 1.0), aist)
    aist = jnp.clip(aist, 0.0, _CAM6_AIST_MAX)
    if trop_cloud_top_press > 0.0:
        _w = trop_cloud_top_taper(p_full, trop_cloud_top_press,
                                  trop_cloud_taper_lnp_width)
        aist = aist * _w
        if return_qsatfac:
            qsatfac = 1.0 + _w * (qsatfac - 1.0)
    if return_qsatfac:
        return aist, qsatfac
    return aist


def cam6_deep_convective_fraction(
    mass_flux_up_half: jnp.ndarray,
    icwmr: jnp.ndarray,
    config: CloudConfig,
) -> jnp.ndarray:
    """CAM6 deep-convective cloud fraction ``deepcu`` (clubb_intr.F90:2492-2506).

    ``deepcu(k) = max(0, min(dp1*log(1 + dp2*cmfmc(k+1)), max))`` with
    ``cmfmc`` the deep updraft mass flux on interfaces (CAM top->bottom, so
    ``k+1`` is layer k's LOWER face); zeroed when ``deepcu <= frac_limit`` or
    the deep in-cloud water ``dp_icwmr < ic_limit``; bottom layer 0.  CAM's
    shallow mass flux ``cmfmc_sh`` is identically zero under CLUBB (no shallow
    scheme) and is omitted.  The mass flux is floored at 0 before the log so
    a stray negative cannot NaN it (CAM's is non-negative by construction).

    ``mass_flux_up_half`` (ncol, nlev+1) [kg/m^2/s] top->bottom interfaces;
    ``icwmr`` (ncol, nlev) [kg/kg].
    """
    m_lower = jnp.maximum(mass_flux_up_half[:, 1:], 0.0)
    deepcu = jnp.maximum(
        0.0,
        jnp.minimum(config.cam6_deepcu_dp1 * jnp.log1p(config.cam6_deepcu_dp2 * m_lower),
                    config.cam6_deepcu_max),
    )
    deepcu = jnp.where(
        (deepcu <= config.cam6_deepcu_frac_limit)
        | (icwmr < config.cam6_deepcu_ic_limit),
        0.0, deepcu)
    return deepcu.at[:, -1].set(0.0)


_CW_IC_LIMIT = 1.0e-12       # conv_water.F90 ic_limit [kg/kg]
_CW_ICE_RATIO_EPS = 1.0e-36  # conv_water.F90 wrk1 denominator guard [kg/kg]
_CD_MIN_CLD = 1.0e-4         # cloud_diagnostics.F90:391 floor on CLD
_CD_IC_MAX = 5.0e-3          # cloud_diagnostics.F90:391 in-cloud cap [kg/kg]
# CAM6 snow for the radiation (micro_mg_cam.F90, micro_mg_utils.F90)
_SN_MINCLD = 1.0e-4          # micro_mg_utils mincld; cldfsnow thresholds :2311-2317
_SN_QLIQ_MIN = 1.0e-10       # :2313 no-liquid threshold [kg/kg]
_SN_QS_FRAC = 1.0e-6         # :2317 snow that gets the 0.25 fraction [kg/kg]
_SN_FRAC_NOCLD = 0.25        # :2318
_SN_CONCLD_MAX = 0.80        # clubb_intr.F90:2512 concld cap
_SN_QS_DES = 1.0e-7          # :2576 snow mass needed for a diameter [kg/kg]
_MG2_RHOSN = 250.0           # micro_mg_utils rhosn, bulk snow density [kg/m3]
_MG2_RHOWS = 917.0           # micro_mg_utils rhows, solid ice density [kg/m3]
# Particles of a layer with hardly any stratiform cloud (micro_mg_cam.F90:1637-1639,
# :2640-2643): its condensate is deep convection's, for which MG2 holds no sizes.
_CONV_AST_MAX = math.nextafter(1.0e-4, 0.0)  # CAM tests cover < 1e-4: at 1e-4 the sizes are MG2's
_CONV_DROP_MU = 5.3          # mucon, droplet shape; slope (mucon + 1)/dcon
_CONV_DROP_D_M = 25.0e-6     # dcon [m]
_CONV_DROP_R_M = 0.5 * (_CONV_DROP_MU + 3.0) * _CONV_DROP_D_M / (_CONV_DROP_MU + 1.0)
_CONV_ICE_DEI_M = 50.0e-6    # deicon = 50, in micron (history dei_cloud), diameter of solid ice [m]


def cam6_snow_for_radiation(cld, deepcu, q_liq, q_snow, n_snow, T, p_full, dp,
                            log_width=0.0, q_snow_in=None):
    """CAM6 snow fields the radiation reads: ``(cldfsnow, icswp, des)``.

    micro_mg_cam.F90 (cam_cesm2_1_rel_60): cldfsnow at :2309-2319 (starts
    from CLD; 0 where there is cloud but no convective cloud and no liquid;
    0.25 where there is no cloud but snow above 1e-6 kg/kg), the in-cloud
    snow path ``icswp = q_s/max(mincld, cldfsnow) dp/g`` [kg/m2] at :2321,
    and the snow effective diameter ``des = 3 rhosn/rhows avg_diameter(q_s,
    n_s rho, rho, rhosn)`` in micron at :2576-2583, :2639, 0 where q_s is
    below 1e-7.  ``concld = min(deepcu, 0.8)`` is clubb_intr.F90:2512 with
    CLUBB's cloud_frac still equal to alst there.  ``n_snow`` is per kg;
    ``rho = p/(R_d T)`` as CAM (it cancels in the diameter).

    ``q_snow_in``: the snow mass of the fraction and the path, CAM's ``qsout``: what the last
    MG2 sub-step started from (``qsout = qs``, micro_mg2_0.F90:1990), while the diameter
    reads the snow that came out of it.  ``None`` = ``q_snow`` for all.

    One guard beyond CAM: a cell with snow mass but zero snow number (MG2
    keeps the number bounded away from zero, legoESM's tracer need not)
    gets des = 0, i.e. no snow optics, instead of an infinite diameter.
    """
    rho = p_full / (constants.R_d * T)
    q_snow_in = q_snow if q_snow_in is None else q_snow_in
    if log_width == 0:
        concld = jnp.minimum(deepcu, _SN_CONCLD_MAX)
        cldfsnow = jnp.where((cld > _SN_MINCLD) & (concld < _SN_MINCLD)
                             & (q_liq < _SN_QLIQ_MIN), 0.0, cld)
        cldfsnow = jnp.where((cldfsnow <= _SN_MINCLD) & (q_snow_in > _SN_QS_FRAC),
                             _SN_FRAC_NOCLD, cldfsnow)
        icswp = q_snow_in / jnp.maximum(_SN_MINCLD, cldfsnow) * dp / constants.g
        on = (q_snow >= _SN_QS_DES) & (n_snow > 0.0)
        qs_on = jnp.where(on, q_snow, 1.0)
        n_on = jnp.where(on, n_snow, 1.0)
        dsout = (jnp.pi * _MG2_RHOSN * (n_on * rho) / (qs_on * rho)) ** (-1.0 / 3.0)
        des = jnp.where(on, dsout * 3.0 * _MG2_RHOSN / _MG2_RHOWS * 1.0e6, 0.0)
        return cldfsnow, icswp, des
    # RULE 5 smooth default (CloudConfig.cam6_rad_gate_log_width): every
    # threshold above is an ln-space C2 ramp (ramp_above_ln) and the icswp
    # floor an ln-space smooth max.  concld = min(deepcu, 0.8) is only
    # compared against 1e-4, so deepcu is tested directly.  The n_snow > 0
    # guard stays hard (beyond CAM; voted).  KNOWN DIFFERENCE vs CAM6:
    # quantities within a factor exp(log_width) above a threshold are only
    # partly switched (test_cam6_rad_smooth_gates.py records the gap).
    w = log_width
    r = functools.partial(ramp_above_ln, log_width=w)
    zero_w = r(cld, _SN_MINCLD) * (1.0 - r(deepcu, _SN_MINCLD)) * (1.0 - r(q_liq, _SN_QLIQ_MIN))
    cldfsnow = cld * (1.0 - zero_w)
    nocld_w = (1.0 - r(cldfsnow, _SN_MINCLD)) * r(q_snow_in, _SN_QS_FRAC)
    cldfsnow = cldfsnow + nocld_w * (_SN_FRAC_NOCLD - cldfsnow)
    icswp = q_snow_in / floor_ln(cldfsnow, _SN_MINCLD, w) * dp / constants.g
    on = n_snow > 0.0
    qs_on = jnp.where(on, jnp.maximum(q_snow, _SN_QS_DES), 1.0)
    n_on = jnp.where(on, n_snow, 1.0)
    dsout = (jnp.pi * _MG2_RHOSN * (n_on * rho) / (qs_on * rho)) ** (-1.0 / 3.0)
    des = jnp.where(on, dsout * 3.0 * _MG2_RHOSN / _MG2_RHOWS * 1.0e6
                    * r(q_snow, _SN_QS_DES), 0.0)
    return cldfsnow, icswp, des


def cam6_conv_water_4rad(ls_liq, ls_ice, ast, dp_frac, dp_icwmr, frac_limit,
                         sh_frac=None, sh_icwmr=None, log_width=0.0):
    """Grid-mean liquid and ice for the radiation, stratus plus cumulus.

    Port of CAM6 ``conv_water_4rad`` (conv_water.F90, cam_cesm2_1_rel_60,
    the loop at :299-390) for ``conv_water_in_rad = 1`` (area-weighted
    arithmetic average).  Inputs (ncol, nlev): ``ls_liq``/``ls_ice`` the
    grid-mean stratiform cloud liquid and ice [kg/kg] (CLDLIQ, CLDICE),
    ``ast`` the stratiform fraction max(alst, aist), ``dp_frac`` deepcu,
    ``dp_icwmr`` the deep in-cloud water (ZM ql, ICWMRDP) [kg/kg]; shallow
    fraction and water default to zero (no shallow scheme under CLUBB).
    Returns ``(totg_liq, totg_ice)`` [kg/kg].

    Both branches of the Fortran ``if`` are evaluated and selected with
    ``where``; every division has a ``max(frac_limit, .)`` denominator, as in
    the Fortran, so ``frac_limit`` must be positive.  The convective water is
    split by the STRATIFORM ice ratio, so cumulus with no stratiform
    condensate in the cell is booked as liquid, as CAM6 does.
    """
    if not frac_limit > 0.0:
        raise ValueError(f"conv_water_frac_limit must be > 0, got {frac_limit}")
    zero = jnp.zeros_like(ls_liq)
    sh_frac = zero if sh_frac is None else sh_frac
    sh_icwmr = zero if sh_icwmr is None else sh_icwmr
    fl = frac_limit
    wrk1 = jnp.minimum(1.0, jnp.maximum(
        0.0, ls_ice / (ls_ice + ls_liq + _CW_ICE_RATIO_EPS)))
    ls_sum = ls_liq + ls_ice
    ls_icwmr = ls_sum / floor_ln(ast, fl, log_width)
    if log_width == 0:
        sh0 = jnp.where((sh_frac <= fl) | (sh_icwmr <= _CW_IC_LIMIT), 0.0, sh_frac)
        dp0 = jnp.where((dp_frac <= fl) | (dp_icwmr <= _CW_IC_LIMIT), 0.0, dp_frac)
        cu0 = sh0 + dp0
        no_cu = (cu0 < fl) | ((sh_icwmr + dp_icwmr) < _CW_IC_LIMIT)
        # stratus only (:330-341): a fraction under frac_limit is dropped
        tot0_a = jnp.where(ast < fl, 0.0, ast)
        tot_ic_a = jnp.where(ast < fl, 0.0, ls_icwmr)
    else:
        # RULE 5 smooth default (CloudConfig.cam6_rad_gate_log_width): each
        # threshold is an ln-space C2 ramp (ramp_above_ln), the branch select
        # a blend by the cumulus weight, the stratiform floor max(frac_limit,
        # ast) an ln-space smooth max (floor_ln).  The two cumulus-branch
        # floors stay hard: each sits where the cumulus weight from the same
        # floor is already 0 with zero slope.  KNOWN DIFFERENCE vs CAM6:
        # fractions and water within a factor exp(log_width) of a threshold
        # are only partly switched (test_cam6_rad_smooth_gates.py records
        # the gap).
        r = functools.partial(ramp_above_ln, log_width=log_width)
        sh0 = sh_frac * r(sh_frac, fl) * r(sh_icwmr, _CW_IC_LIMIT)
        dp0 = dp_frac * r(dp_frac, fl) * r(dp_icwmr, _CW_IC_LIMIT)
        cu0 = sh0 + dp0
        cu_w = r(cu0, fl) * r(sh_icwmr + dp_icwmr, _CW_IC_LIMIT)
        _ast_w = r(ast, fl)
        tot0_a = ast * _ast_w
        tot_ic_a = ls_icwmr
    # stratus and cumulus (:345-385), mode 1
    cu_icwmr = (sh0 * sh_icwmr + dp0 * dp_icwmr) / jnp.maximum(fl, cu0)
    tot0_b = ast + cu0
    tot_ic_b = (ast * ls_icwmr + cu0 * cu_icwmr) / jnp.maximum(fl, tot0_b)
    if log_width == 0:
        tot = jnp.where(no_cu, tot0_a, tot0_b) * jnp.where(no_cu, tot_ic_a, tot_ic_b)
    else:
        tot = tot0_a * tot_ic_a + cu_w * (tot0_b * tot_ic_b - tot0_a * tot_ic_a)
    totg_ice = tot * wrk1
    totg_liq = tot * (1.0 - wrk1)
    return totg_liq, totg_ice


def compute_cloud_properties(
    T: jnp.ndarray,
    p_full: jnp.ndarray,
    q_v: jnp.ndarray,
    dp: jnp.ndarray,
    config: CloudConfig,
    q_cloud: jnp.ndarray | None = None,
    q_ice: jnp.ndarray | None = None,
    n_ice: jnp.ndarray | None = None,
    n_cloud: jnp.ndarray | None = None,
    conv_precip: jnp.ndarray | None = None,
    cloud_fraction_override: jnp.ndarray | None = None,
    lat: jnp.ndarray | None = None,
    conv_mass_flux_up: jnp.ndarray | None = None,
    conv_icwmr: jnp.ndarray | None = None,
    p_half: jnp.ndarray | None = None,
    clubb_config=None,
    mf_cloudfrac: jnp.ndarray | None = None,
    mf_qc: jnp.ndarray | None = None,
    n_cloud_in_cloud: bool = False,
    mg2_ice_dcs_m: float | None = None,
    mg2_ice_slope_log_width: float | None = None,
    mg2_slope_floor_rel_width: float | None = None,
    subcolumn_inhomogeneity: bool = False,
    q_snow: jnp.ndarray | None = None,
    n_snow: jnp.ndarray | None = None,
    n_cloud_specified: float | None = None,
    icon_koe_clouds=None,
    ice_stratus_fraction: jnp.ndarray | None = None,
    q_snow_in: jnp.ndarray | None = None,
) -> CloudProperties:
    """Compute diagnostic cloud fraction and cloud optical properties.

    Parameters
    ----------
    T : jnp.ndarray
        Temperature [K], shape (ncol, nlev).
    p_full : jnp.ndarray
        Pressure at full levels [Pa], shape (ncol, nlev).
    q_v : jnp.ndarray
        Water vapor mixing ratio [kg/kg], shape (ncol, nlev).
    dp : jnp.ndarray
        Layer pressure thickness [Pa], shape (ncol, nlev).
        Computed as ``p_half[..., 1:] - p_half[..., :-1]`` (positive).
    config : CloudConfig
    q_cloud : jnp.ndarray or None
        Explicit cloud liquid water [kg/kg] from microphysics.
    q_ice : jnp.ndarray or None
        Explicit cloud ice [kg/kg] from microphysics.
    cloud_fraction_override : jnp.ndarray or None
        Optional sub-grid cloud fraction [-], shape (ncol, nlev), from a moist
        higher-order turbulence closure (CLUBB's PDF).  When supplied it REPLACES
        the RH-diagnosed ``cf`` (before the convective overlap), so the sub-grid
        condensate floor and hence radiation reflect the moist closure's
        less-overcast marine BL.  ``None`` (default) keeps the RH grid-scale
        fraction (byte-identical).
    clubb_config : CLUBBConfig or None
        The run's CLUBB config, required by scheme ``cam6_clubb`` (raises if
        None): its ``trop_cloud_top_press`` / ``trop_cloud_taper_lnp_width``
        zero the ice-stratus fraction above CLUBB's top (clubb_intr.F90:2535).
    ice_stratus_fraction : jnp.ndarray or None
        CAM's AIST of the last macrophysics sub-step (ncol, nlev), read by
        ``cam6_clubb`` with ``config.cam6_carried_cover`` in place of its own.
    q_snow_in : jnp.ndarray or None
        Snow mass the last MG2 sub-step started from (ncol, nlev), read by
        ``config.cam6_snow_in_rad`` (:func:`cam6_snow_for_radiation`).
    n_cloud_in_cloud : bool
        True when ``n_cloud`` is an IN-CLOUD droplet number (the aerosol/CCN
        activated number, CAM6 MG2 ``nccons`` convention ``ncic = ncnst/rho``),
        False (default) when it is the GRID-MEAN prognostic ``N_c`` tracer.
        Under scheme ``cam6_clubb`` an in-cloud number gives CAM6's
        radiation droplet radius REL (micro_mg_cam.F90:2296, 2534-2554): the
        in-cloud water ``min(q_c / max(ast, mincld), 5e-3)`` (ast =
        max(alst, aist), mincld = 1e-4, micro_mg_utils.F90:123), the MG2
        droplet PSD ``size_dist_param_liq``, and 10 um where that water is
        below qsmall = 1e-18.  Under ``resolved`` the cell is fully cloudy,
        so the M2005 PSD on the cell q_c is the in-cloud pairing (WRF M2005).
    mg2_ice_dcs_m, mg2_ice_slope_log_width : float or None
        The run's microphysics MG2 ice size threshold dcs [m] and ice-slope
        RULE 5 width (MorrisonConfig, resolved), read -- never defaulted -- by
        the CAM6 REL path (``cam6_clubb`` with an in-cloud number), which
        raises without them.
        Any other scheme raises: no oracle pairs an in-cloud number with its
        cloud fraction.

    Returns
    -------
    CloudProperties
        Cloud fraction and water/ice paths for radiation.
    """
    # Saturation mixing ratio and relative humidity.
    # ``saturation_scheme`` selects the curve RH is measured against
    # (dispatch-hardening: unknown value raises at fn entry on the static
    # config string, never a silent default):
    #   * "liquid" (legacy): liquid (Tetens) saturation at ALL temperatures.
    #     Genuinely ICE-saturated cold air (TTL / tropical anvil, ~205-245 K,
    #     where the liquid curve sits up to ~60% above the ice curve) then
    #     reads RH ~ 0.55-0.75 — below any rh_crit — so the RH-based schemes
    #     diagnose NO stratiform cloud exactly where the model carries
    #     substantial detrained ice (#1521: production day-365 anvil had
    #     Sundqvist cf = 0.000 at every level against RH_liq while 77% of the
    #     anvil cells were super-saturated over the mixed-phase curve).
    #   * "mixed_phase": w(T)-blended liquid/ice saturation, weighted by the
    #     SAME linear ice-fraction ramp ``_ice_fraction`` (T_freeze ->
    #     T_ice_only) that partitions this scheme's condensate — so the RH
    #     criterion and the diagnosed condensate PHASE agree by construction
    #     (a cloud diagnosed via the ice curve gets ice condensate).  This is
    #     the standard mixed-phase saturation convention (ECMWF IFS alpha(T)
    #     blend, Tiedtke 1993; Morrison M2005 partition ramp), and at the
    #     default ``T_ice_only = 233.15 K = constants.T_hom_freeze`` it equals
    #     the shared ``microphysics._warm_rain.mixed_phase_saturation_mixing_
    #     ratio`` curve used by the hard-saturation drain (verified equal to
    #     1.7e-18 kg/kg over 190-310 K at the CloudConfig defaults).  At and
    #     above T_freeze the ICE weight ``_f_ice_sat`` is exactly 0, so the
    #     blend collapses to ``1.0*q_sat_liq + 0.0*q_sat_ice`` = q_sat_liq
    #     BIT-identically (the ice curve is bounded, never inf/NaN, so the
    #     0.0*x term is exactly 0.0) => warm cloud is unchanged.
    if config.r_eff_scheme not in _R_EFF_SCHEMES:
        raise ValueError(f"Unknown CloudConfig.r_eff_scheme {config.r_eff_scheme!r}; "
                         f"expected one of {_R_EFF_SCHEMES}.")
    if (n_cloud_in_cloud and n_cloud is not None
            and config.scheme not in _IN_CLOUD_NUMBER_SCHEMES):
        raise ValueError(
            f"cloud scheme {config.scheme!r} with an in-cloud (aerosol/CCN) "
            "droplet number: no reference pairs that number with this "
            "scheme's cloud fraction and the M2005 droplet PSD, so the "
            "radiation would run an unreferenced pairing. Use one of "
            f"{_IN_CLOUD_NUMBER_SCHEMES} or drop the aerosol CCN coupling "
            "(--aerosol-ccn).")
    if config.cam6_conv_water_in_rad != 0 or config.cam6_snow_in_rad:
        validate_smoothing_width("CloudConfig.cam6_rad_gate_log_width",
                                 config.cam6_rad_gate_log_width)
    if config.cam6_rad_specified_nc and n_cloud_specified is None:
        raise ValueError(
            "CloudConfig.cam6_rad_specified_nc needs the microphysics' "
            "specified droplet number (n_cloud_specified = MG2 ncnst, Nc_0).")
    if config.cam6_rad_prognostic_nc and (
            config.scheme != "cam6_clubb" or n_cloud is None or n_cloud_in_cloud
            or config.cam6_rad_specified_nc):
        raise ValueError(
            "CloudConfig.cam6_rad_prognostic_nc takes CAM6's radiation radii from "
            "the prognostic GRID-MEAN droplet number: it needs scheme "
            "'cam6_clubb', the N_c tracer, and neither an in-cloud (aerosol) "
            "number nor cam6_rad_specified_nc.")
    if n_cloud_specified is not None and not config.cam6_rad_specified_nc:
        raise ValueError(
            "n_cloud_specified given but CloudConfig.cam6_rad_specified_nc is "
            "off; the radiation would read the tracer anyway.")
    q_sat = cover_saturation_specific_humidity(T, p_full, config)
    RH = q_v / jnp.maximum(q_sat, 1.0e-10)

    # --- Cloud fraction ---
    _ast_cam6 = None  # CAM6 stratiform fraction max(alst, aist); cam6_clubb only
    _alst_cam6 = None
    _deepcu_cam6 = None
    if config.scheme == "icon_koe":
        if icon_koe_clouds is None:
            raise ValueError("ICON KOE optics require cc_tot, qc_tot and qi_tot profiles")
        cf = icon_koe_clouds.cc_tot
        q_cloud = icon_koe_clouds.qc_tot
        q_ice = icon_koe_clouds.qi_tot
    elif config.scheme == "xu_randall":
        q_c = jnp.zeros_like(T) if q_cloud is None else q_cloud
        q_i = jnp.zeros_like(T) if q_ice is None else q_ice
        q_condensate = q_c + q_i
        cf = xu_randall_cloud_fraction(RH, q_condensate, q_sat, config)
    elif config.scheme == "sundqvist":
        cf = sundqvist_cloud_fraction(RH, config)
    elif config.scheme == "resolved":
        # Cloud-resolving cloud fraction: a grid cell is (smoothly) FULLY
        # cloudy where it holds resolved condensate — SAM's CRM convention
        # (cf = 1 wherever qn = qcl+qci > 0), unlike Xu-Randall's sub-grid
        # fraction that under-represents the cloud-radiative effect at CRM
        # resolution.  Smooth saturating surrogate keeps it AD-safe.
        if q_cloud is None and q_ice is None:
            raise ValueError(
                "cloud scheme 'resolved' requires explicit q_cloud/q_ice "
                "from microphysics (it cannot diagnose condensate from RH "
                "like 'sundqvist')."
            )
        q_c = jnp.zeros_like(T) if q_cloud is None else jnp.maximum(q_cloud, 0.0)
        q_i = jnp.zeros_like(T) if q_ice is None else jnp.maximum(q_ice, 0.0)
        q_condensate = q_c + q_i
        cf = q_condensate / (q_condensate + config.q_cloud_resolved_ref)
    elif config.scheme == "cam6_clubb":
        # CAM6 clubb_intr.F90 assembly: alst = CLUBB PDF liquid fraction (the
        # carry override), aist = cldfrc2m ice stratus, deepcu = deep
        # convective fraction; ast = max(alst, aist) (:2575); cloud_frac =
        # min(ast + deepcu, 1) (:2586).  The RH blend / floor / level-gate
        # knobs and the convective overlay below are NOT part of CAM6 and are
        # bypassed (the overlay is refused so it can never silently no-op).
        if cloud_fraction_override is None:
            raise ValueError(
                "cloud scheme 'cam6_clubb' requires the CLUBB PDF cloud "
                "fraction (cloud_fraction_override); got None.  Run "
                "turbulence='clubb' with use_clubb_cloud_fraction=True so the "
                "carry reaches the cloud call.")
        if lat is None or p_half is None:
            raise ValueError(
                "cloud scheme 'cam6_clubb' needs lat [rad] and p_half "
                "(interface pressures) for the CAM6 tropopause layer switch "
                "(rhminis/rhmaxis); got None.")
        if q_cloud is None and q_ice is None:
            raise ValueError(
                "cloud scheme 'cam6_clubb' requires explicit q_cloud/q_ice "
                "from microphysics (CAM6 has no diagnostic condensate floor).")
        if config.convective_cloud:
            raise ValueError(
                "CloudConfig.convective_cloud is not part of CAM6's "
                "clubb_intr cloud fraction (deepcu takes that role); unset it "
                "for scheme 'cam6_clubb'.")
        if clubb_config is None:
            raise ValueError(
                "cloud scheme 'cam6_clubb' needs the run's CLUBBConfig "
                "(clubb_config): CAM zeroes the ice-stratus fraction above "
                "CLUBB's top_lev (clubb_intr.F90:2535); got None.")
        if (conv_mass_flux_up is None) != (conv_icwmr is None):
            raise ValueError(
                "cam6_clubb deepcu needs BOTH conv_mass_flux_up and conv_icwmr "
                "(or neither); got one of them None.")
        q_i = jnp.zeros_like(T) if q_ice is None else jnp.maximum(q_ice, 0.0)
        alst = jnp.clip(cloud_fraction_override, 0.0, 1.0)
        if config.cam6_carried_cover != (ice_stratus_fraction is not None):
            raise ValueError(
                "CloudConfig.cam6_carried_cover=True reads the ice cover of the "
                "last macrophysics sub-step (PhysicsState.ice_cloud_fraction), "
                f"False computes it here; got cam6_carried_cover="
                f"{config.cam6_carried_cover} and ice_stratus_fraction "
                f"{'None' if ice_stratus_fraction is None else 'given'}.")
        if ice_stratus_fraction is not None:
            aist = ice_stratus_fraction
        else:
            aist = cam6_ice_stratus_fraction(
                q_v, T, p_full, q_i, lat, config, p_half[:, :-1],
                trop_cloud_top_press=clubb_config.trop_cloud_top_press,
                trop_cloud_taper_lnp_width=clubb_config.trop_cloud_taper_lnp_width)
        if conv_mass_flux_up is None:
            # No deep-convection producer wired (a scheme that publishes no
            # updraft mass flux): deepcu = 0, exactly CAM's value when the
            # deep scheme's cmfmc is zero.
            deepcu = jnp.zeros_like(T)
        else:
            deepcu = cam6_deep_convective_fraction(
                conv_mass_flux_up, conv_icwmr, config)
        _ast_cam6 = jnp.maximum(alst, aist)
        _alst_cam6 = alst
        if config.clubb_mf_cloud:
            if mf_cloudfrac is None or mf_qc is None:
                raise ValueError(
                    "CloudConfig.clubb_mf_cloud needs the plume cloud "
                    "(PhysicsState.mf_cloudfrac / mf_qc); got None.")
            from legoesm.atmosphere.physics.turbulence.clubb_mf import (
                mf_concld, mf_deep_cloud)
            deepcu, conv_icwmr = mf_deep_cloud(
                deepcu, jnp.zeros_like(T) if conv_icwmr is None else conv_icwmr,
                mf_cloudfrac, mf_qc, config)
            _deepcu_cam6 = deepcu
            cf = jnp.minimum(_ast_cam6 + mf_concld(deepcu, config), 1.0)
        else:
            _deepcu_cam6 = deepcu
            cf = jnp.minimum(_ast_cam6 + deepcu, 1.0)
    else:
        raise ValueError(
            f"Unknown cloud scheme: {config.scheme!r}. "
            f"Valid schemes: 'sundqvist', 'xu_randall', 'resolved', "
            f"'cam6_clubb', 'icon_koe'. "
            f"(Use cloud_scheme='none' upstream to skip clouds entirely.)"
        )

    # --- Moist-closure (CLUBB) cloud-fraction override ---
    # A moist higher-order closure (CLUBB) diagnoses a sub-grid cloud fraction
    # from its assumed PDF that is physically LESS overcast than the RH-diagnosed
    # grid-scale ``cf`` above over a saturated marine boundary layer.  When the
    # caller routes CLUBB's fraction here (via PhysicsState; gated to the
    # clubb-active path by ``RadiationConfig.use_clubb_cloud_fraction``), it
    # SUPERSEDES the RH ``cf`` so the sub-grid condensate floor
    # (``cf * q_c_diagnostic``, below) — which sets the marine-Sc LWP and hence
    # the planetary albedo — reflects the moist closure instead.  The override is
    # CLUBB's LIQUID fraction; the floor splits it by ``f_ice_diag(T)``, exact for
    # the warm-liquid marine BL target (cold-cloud ice reuse is a minor
    # approximation).  Convective overlap below still adds cumulus on top.
    # AD-safe: a plain clip, no NaN sentinel — the caller supplies a real
    # fraction; on the first step before turbulence has run it is the zero-init
    # carry, which merely drops the floor for that single step.
    if cloud_fraction_override is not None and config.scheme not in ("cam6_clubb", "icon_koe"):
        _cf_clubb = jnp.clip(cloud_fraction_override, 0.0, 1.0)
        # STRENGTH: partial blend toward CLUBB rather than a full replacement
        # (``strength*CLUBB + (1-strength)*RH``).  Full replacement removed enough
        # low cloud under real forcing to drive a surface-heating runaway (day
        # 15-20 blowup, not fixed by halving dt); a gentler blend still lowers
        # albedo while keeping the column stable.  Static config branch; the blend
        # is on traced arrays (AD-safe).
        _strength = config.clubb_cf_override_strength
        if _strength < 1.0:
            _cf_clubb = _strength * _cf_clubb + (1.0 - _strength) * cf
        # FLOOR: keep a minimum BL cloud fraction so the override cannot collapse
        # the low cloud to ~0 (which triggered the cloud-temperature runaway).
        # Breaks the runaway while still allowing a bounded reduction.  Static
        # config branch (JIT-safe); jnp.maximum is AD-safe.
        _floor = config.clubb_cf_override_floor
        if _floor > 0.0:
            _cf_clubb = jnp.maximum(_cf_clubb, _floor)
        # LEVEL GATE (real-SST A/B fix): apply CLUBB's cf only in the boundary
        # layer / low cloud (p_full >= clubb_cf_override_p_min_pa, the marine-Sc
        # target) and keep the RH grid-scale fraction ALOFT.  A full-column
        # override over-clouds at altitude (CLUBB's PDF over-diagnoses high/mid
        # cloud -> OLR collapse + albedo RISE, the real-SST backfire).  The gate
        # is a static Python branch on the config (p_full is traced; the
        # threshold is a compile-time float): 0.0 restores the full-column
        # override (the analytical-A/B behaviour).
        _p_min = config.clubb_cf_override_p_min_pa
        _ramp = config.clubb_cf_override_ramp_pa
        if _p_min > 0.0 and _ramp > 0.0:
            # SMOOTH gate: linear weight w=1 in the BL (p_full >= p_min), 0 aloft
            # (p_full <= p_min - ramp), ramping between — a blend rather than a
            # step so the cloud/heating field has no discontinuity at the gate
            # (the sharp step seeded a late blowup in the real-SST A/B).  p_full is
            # traced; p_min/ramp are compile-time config floats.
            _w = jnp.clip((p_full - (_p_min - _ramp)) / _ramp, 0.0, 1.0)
            cf = _w * _cf_clubb + (1.0 - _w) * cf
        elif _p_min > 0.0:
            cf = jnp.where(p_full >= _p_min, _cf_clubb, cf)
        else:
            cf = _cf_clubb

    # --- Opt-in condensate-aware cover floor (RH-diagnosed schemes only) ---
    # A layer holding prognostic condensate is never "clear": cf >= q/(q+q_ref)
    # (bounded, monotone, AD-safe; 0 where q_cond = 0).  Static config branch
    # so 0.0 is byte-identical to the RH-only cover.  See CloudConfig.
    if config.cover_condensate_q_ref > 0.0:
        if config.scheme not in ("sundqvist", "xu_randall"):
            raise ValueError(
                "CloudConfig.cover_condensate_q_ref applies to the RH-diagnosed "
                f"schemes ('sundqvist', 'xu_randall'); got {config.scheme!r}.")
        if q_cloud is None and q_ice is None:
            raise ValueError(
                "CloudConfig.cover_condensate_q_ref > 0 requires explicit "
                "q_cloud/q_ice from microphysics; got None.")
        _q_cond_floor = (
            (jnp.zeros_like(T) if q_cloud is None else jnp.maximum(q_cloud, 0.0))
            + (jnp.zeros_like(T) if q_ice is None else jnp.maximum(q_ice, 0.0)))
        cf = jnp.maximum(
            cf, _q_cond_floor / (_q_cond_floor + config.cover_condensate_q_ref))

    # --- Opt-in convective (cumulus) cloud, MAXIMUM-overlap combined ---
    # The stratiform RH/condensate fractions above miss convective cloud when an
    # adjustment scheme (sbm) holds the column subsaturated, so the convecting
    # tropics get cf≈0 and leak surface LW.  When enabled, add a bounded
    # Slingo-1987-inspired surrogate cumulus cover tied to the convective precip rate; the
    # condensate floor below makes it radiatively active.  Default-off /
    # ``conv_precip=None`` ⇒ ``cf`` unchanged.  ``cf_strat`` is the stratiform
    # fraction BEFORE the convective overlap; the convective EXCESS
    # (``cf - cf_strat``) gets the optically-THIN ``conv_cloud_condensate``
    # (anvil cirrus: LW-active, SW-transparent) instead of the thick
    # ``q_c_diagnostic`` stratiform floor — without this, the high anvil
    # over-reflects SW (validation: planetary albedo ~42% vs Earth 30%).
    cf_strat = cf
    # Only the diagnostic-fraction schemes have the cf·condensate floor that
    # makes the added convective cover radiatively active; for 'resolved' (CRM,
    # explicit condensate is the truth) raising cf would leave the convective
    # excess optically inert, so restrict the feature to sundqvist/xu_randall
    # (codex review).
    if config.convective_cloud and config.scheme in ("sundqvist", "xu_randall"):
        if conv_precip is None:
            # Loud misconfiguration: the feature was requested but the caller
            # never plumbed the convective precip, so it would silently be a
            # no-op (dispatch-hardening — never a silent default).
            raise ValueError(
                "CloudConfig.convective_cloud=True requires conv_precip to be "
                "passed to compute_cloud_properties (the column convective "
                "precipitation rate [kg/m^2/s]); got None.  Wire the "
                "convection scheme's precip into the radiation cloud call."
            )
        cf_conv = convective_cloud_fraction(conv_precip, p_full, config)
        cf = jnp.maximum(cf, cf_conv)

    # --- Diagnostic in-cloud condensate scale, split stratiform/convective ---
    # Stratiform fraction carries the thick ``q_c_diagnostic``; the convective
    # EXCESS carries the thin ``conv_cloud_condensate`` so the anvil is LW-active
    # but SW-transparent.  When the convective cloud is off, ``cf_strat == cf``
    # ⇒ the excess is 0 ⇒ this reduces EXACTLY to ``cf * q_c_diagnostic``
    # (value-identical legacy behaviour — same numbers; the extra max/add ops
    # constant-fold but are not byte-identical HLO).
    _conv_excess = jnp.maximum(cf - cf_strat, 0.0)
    # In-cloud condensate for the STRATIFORM floor: a flat calibrated value
    # ("constant", the validated default) or a depth-scaled adiabatic LWC
    # ("adiabatic") that dims thin low clouds while leaving deep clouds at the
    # cap (see ``_adiabatic_incloud_condensate`` / CloudConfig docstring).  The
    # convective EXCESS keeps the thin anvil condensate regardless.
    if config.diagnostic_condensate_scheme == "constant":
        q_liq_incloud = config.q_c_diagnostic
    elif config.diagnostic_condensate_scheme == "adiabatic":
        # LIQUID in-cloud value only; the ICE floor stays q_c_diagnostic below.
        q_liq_incloud = _adiabatic_incloud_condensate(
            cf_strat, dp, T, p_full, config
        )
    else:
        # Dispatch-hardening: a typo must never silently fall back to the flat
        # floor and run different cloud physics (validated at fn entry on the
        # static config value).
        raise ValueError(
            f"Unknown diagnostic_condensate_scheme: "
            f"{config.diagnostic_condensate_scheme!r}; choose 'constant' "
            f"(flat q_c_diagnostic floor) or 'adiabatic' (depth-scaled "
            f"adiabatic in-cloud LWC)."
        )
    # PHASE-AWARE stratiform + convective-anvil floor (grid-mean), with ice
    # fraction applied EXACTLY ONCE: the LIQUID part carries the (adiabatic or
    # constant) in-cloud value, the ICE part ALWAYS the calibrated q_c_diagnostic
    # — so the liquid adiabatic gradient never contaminates IWP.  For
    # scheme='constant' both use q_c_diagnostic, so these reduce EXACTLY to the
    # legacy ``q_total_diag`` split by ice fraction (byte-identical).
    f_ice_diag = _ice_fraction(T, config)
    _conv_floor = _conv_excess * config.conv_cloud_condensate
    q_floor_liq = (cf_strat * q_liq_incloud + _conv_floor) * (1.0 - f_ice_diag)
    q_floor_ice = (cf_strat * config.q_c_diagnostic + _conv_floor) * f_ice_diag
    q_floor_total = q_floor_liq + q_floor_ice

    # --- Cloud condensate ---
    has_explicit_condensate = q_cloud is not None or q_ice is not None
    if has_explicit_condensate:
        q_c = jnp.zeros_like(T) if q_cloud is None else jnp.maximum(q_cloud, 0.0)
        q_i = jnp.zeros_like(T) if q_ice is None else jnp.maximum(q_ice, 0.0)
        # Coarse-GCM cloud-radiation floor (planetary-albedo fix).  The
        # prognostic GRID-MEAN condensate from microphysics under-represents the
        # radiatively-active SUB-GRID in-cloud water: a coarse grid-mean rarely
        # reaches saturation, so the grid-mean saturation-adjustment condenses
        # ~0 (q_c->0) even where the DIAGNOSTIC cloud fraction cf>0.  Feeding
        # that q_c~=0 to the cloud optics makes clouds OPTICALLY INERT and the
        # planetary albedo collapses to the clear-sky value (~12% vs Earth ~30%;
        # rrtmgp 8525261 measured rsut 35 W/m^2 with q_c~=0).  For the
        # DIAGNOSTIC-fraction schemes (sundqvist / xu_randall — sub-grid by
        # construction) floor the RADIATIVE condensate with ``cf *
        # q_c_diagnostic`` (the SAME calibrated in-cloud value the no-microphysics
        # path below uses), temperature-partitioned.  ``jnp.maximum`` so a scheme
        # carrying genuinely resolved/large q_c is unchanged (no double-count),
        # and condensate stays proportional to cf (aligned with the rh_crit=0.8
        # onset — does NOT re-introduce the cf/condensate MISMATCH that drove the
        # earlier overcast cold-drift; see CloudConfig.rh_crit).  Radiation-only:
        # the prognostic q_c and the water/energy budget are untouched.
        # NOT applied to 'resolved' (CRM: q_c IS the truth; a floor would inject
        # spurious cloud water).
        if config.scheme in ("sundqvist", "xu_randall"):
            if config.diagnostic_condensate_scheme == "constant":
                # EXACT legacy: ONE total floor F = cf*q_c_diagnostic + conv split
                # by ice fraction — no reconstruction, no division, so BYTE-
                # IDENTICAL (incl fp32) to the pre-feature path.  (Static branch on
                # the compile-time scheme string, not a traced value.)
                _F = cf_strat * config.q_c_diagnostic + _conv_floor
                deficit = jnp.maximum(_F - (q_c + q_i), 0.0)
                q_c = q_c + deficit * (1.0 - f_ice_diag)
                q_i = q_i + deficit * f_ice_diag
            else:
                # Adiabatic: deficit on the TOTAL (adds nothing when the prognostic
                # TOTAL already meets the floor — preserves the explicit phase
                # split there), apportioned by the floor's OWN phase ratio so ICE
                # gets the constant-floor share and LIQUID the dimmed share.  NB
                # for MIXED-PHASE explicit-condensate cells the ice deficit weakly
                # depends on the dimmed liquid TOTAL (a bounded coupling inherent
                # to the total-deficit form); the marine-BL target is warm-liquid,
                # where it is exact.
                deficit = jnp.maximum(q_floor_total - (q_c + q_i), 0.0)
                _liq_frac = q_floor_liq / jnp.maximum(q_floor_total, 1.0e-30)
                q_c = q_c + deficit * _liq_frac
                q_i = q_i + deficit * (1.0 - _liq_frac)
    else:
        # Diagnose condensate directly from the phase-aware floor (liquid part
        # carries the adiabatic/constant value, ice part the constant floor).
        q_c = q_floor_liq
        q_i = q_floor_ice

    # --- Cloud water/ice paths [kg/m^2] ---
    # Grid-mean water/ice paths: q * dp / g
    # These are grid-mean (not in-cloud) values, which is what RRTMGP expects
    # when treating each layer independently (no overlap assumption).
    # Grid-mean water/ice paths [kg/m^2].  The sub-grid inhomogeneity
    # correction (Cahalan scalar; two_region is applied per subcolumn by the
    # radiation lane) comes AFTER the effective radii below, because the
    # partial-coverage factor needs the in-cloud optical depth = f(path, r_eff).
    lwp = q_c * dp / constants.g
    iwp = q_i * dp / constants.g
    if config.cam6_conv_water_in_rad != 0:
        # CAM6 conv_water_in_rad (cloud_diagnostics.F90:364-404): the grid
        # water for the optics is conv_water_4rad's stratus + cumulus water,
        # taken in cloud over CLD = cf (floor 1e-4, cap 5 g/kg) and back to
        # the grid with cf.  q_c and q_i stay STRATIFORM below: CAM6's REL
        # and REI come from the MG2 stratiform water only.
        if config.scheme != "cam6_clubb":
            raise ValueError(
                "CloudConfig.cam6_conv_water_in_rad needs scheme 'cam6_clubb' "
                f"(it reads ast and deepcu); got {config.scheme!r}.")
        if config.cam6_conv_water_in_rad != 1:
            raise ValueError(
                "cam6_conv_water_in_rad: only CAM6's mode 1 (area-weighted "
                f"average) is ported; got {config.cam6_conv_water_in_rad}.")
        _dp_icwmr = jnp.zeros_like(T) if conv_icwmr is None else conv_icwmr
        _totg_liq, _totg_ice = cam6_conv_water_4rad(
            q_c, q_i, _ast_cam6, _deepcu_cam6, _dp_icwmr,
            config.cam6_conv_water_frac_limit,
            log_width=config.cam6_rad_gate_log_width)
        _w = config.cam6_rad_gate_log_width
        _cld = floor_ln(cf, _CD_MIN_CLD, _w)
        lwp = cap_ln(_totg_liq / _cld, _CD_IC_MAX, _w) * dp / constants.g * cf
        iwp = cap_ln(_totg_ice / _cld, _CD_IC_MAX, _w) * dp / constants.g * cf
    _cldfsnow = _icswp = _des = None
    if config.cam6_snow_in_rad:
        if config.scheme != "cam6_clubb":
            raise ValueError(
                "CloudConfig.cam6_snow_in_rad needs scheme 'cam6_clubb' "
                f"(CAM6's snow fraction reads CLD and deepcu); got {config.scheme!r}.")
        if q_snow is None or n_snow is None:
            raise ValueError(
                "CloudConfig.cam6_snow_in_rad needs the snow mass and number "
                "(q_snow, n_snow); the run carries no prognostic two-moment "
                "snow, or the caller did not pass it.")
        _cldfsnow, _icswp, _des = cam6_snow_for_radiation(
            cf, _deepcu_cam6, q_c, jnp.maximum(q_snow, 0.0),
            jnp.maximum(n_snow, 0.0), T, p_full, dp,
            log_width=config.cam6_rad_gate_log_width,
            q_snow_in=None if q_snow_in is None else jnp.maximum(q_snow_in, 0.0))

    # Effective radii (constant for now): ``broadcast_to`` produces a
    # zero-copy logical view, whereas ``jnp.full_like(T, scalar)``
    # materialises a fresh ``(ncol, nlev)`` constant buffer every
    # physics step.  XLA folds the broadcast at trace time but the
    # broadcast form keeps the HLO graph small and avoids two
    # allocator round-trips per cloud_optics call.
    _scalar_dtype = T.dtype
    _cam6_rel_liq = n_cloud_in_cloud
    if config.cam6_rad_specified_nc:
        if config.scheme != "cam6_clubb":
            raise ValueError(
                "CloudConfig.cam6_rad_specified_nc needs scheme 'cam6_clubb' "
                f"(the CAM6 REL path over ast); got {config.scheme!r}.")
        # CAM6 nccons: the number MG2 leaves in the state, ncnst/rho * lcldm
        # (micro_mg2_0.F90:2824, lcldm = max(alst, mincld) :878), taken in
        # cloud over max(ast, mincld) (micro_mg_cam.F90:2539).  rho is MG2's
        # dry p/(R T).  Handed to the REL branch below as a per-volume number
        # at the moist density, the convention that branch converts from.
        from legoesm.atmosphere.physics._shared import compute_rho
        from legoesm.atmosphere.physics.microphysics._warm_rain import MG2_MINCLD
        _rho_d = compute_rho(jnp.maximum(T, 1.0), p_full)
        _ncic_kg = (n_cloud_specified / _rho_d
                    * jnp.maximum(_alst_cam6, MG2_MINCLD)
                    / jnp.maximum(_ast_cam6, MG2_MINCLD))
        n_cloud = _ncic_kg * compute_rho(jnp.maximum(T, 1.0), p_full, q_v)
        _cam6_rel_liq = True
    if config.cam6_rad_prognostic_nc:
        # CAM6 ncic = NUMLIQ / max(mincld, ast) (micro_mg_cam.F90:2539; cesm-jax
        # micro_mg_cam.py).  n_cloud is the grid-mean tracer per volume at the
        # moist density; the per-volume in-cloud number at the same density is
        # the form the REL branch below converts from (the density cancels).
        from legoesm.atmosphere.physics.microphysics._warm_rain import MG2_MINCLD
        n_cloud = n_cloud / jnp.maximum(_ast_cam6, MG2_MINCLD)
        _cam6_rel_liq = True
    liq_mu = None
    if n_cloud is not None:
        # RAD-1-liq: SAM+Morrison M2005 cloud-water effective RADIUS from the
        # gamma PSD, ``reffc = (PGAM+3)/(2·LAMC)`` (module_mp_graupel.f90:495).
        # PGAM = Martin et al. (1994) shape from the droplet number (:1676-1680);
        # LAMC the PSD slope (:1691) with Γ(PGAM+4)/Γ(PGAM+1) =
        # (PGAM+1)(PGAM+2)(PGAM+3). N_c is per-VOLUME [#/m³] in legoESM (≠ the
        # per-mass N_i), so the #/cm³ for PGAM is N_c/1e6 and the per-MASS number
        # for LAMC is N_c/ρ. Replaces the fixed 14 µm (= SAM's CAM OCEAN fallback;
        # SAM-M2005 uses this PSD reffc by default, douse_reffc=.true.).
        # Where the prognostic droplet number is 0/garbage (SAM specified-Nc
        # Morrison, dopredictNc=.false., keeps the Nc slot at 0), fall back to the
        # specified Nc_default so r_eff is the SAM constant-Nc value, not 35 um.
        # The PSD ratio N_c/q_c must pair LIKE WITH LIKE.  A prognostic ``N_c``
        # tracer (``n_cloud_in_cloud=False``) is a GRID-MEAN number density,
        # and ``q_c`` above is a grid-mean mixing ratio (:833-836), so where
        # the prognostic tracer is live the
        # ratio is already the in-cloud ratio and needs no cf.  ``Nc_default``
        # is NOT a grid mean: it is SAM's specified IN-CLOUD concentration
        # (dopredictNc=.false.), exact there because a CRM cell is either fully
        # cloudy or fully clear.  Pairing that in-cloud number with a grid-mean
        # q_c makes LAMC too large by cf^(-1/3), so reffc = (PGAM+3)/(2 LAMC)
        # comes out too SMALL by cf^(1/3) and the in-cloud tau below too LARGE
        # by cf^(-1/3), a spurious brightening that is ~1 for overcast layers
        # and grows without limit as the layer breaks up, i.e. it lands hardest
        # on exactly the subsidence regimes that should be the DARK end of the
        # shortwave contrast.  Reconstruct the in-cloud condensate there, with
        # the same floor the in-cloud water path uses for ``_cf_safe`` below so
        # the two agree on what "in-cloud" means; the LAMMIN clip below bounds
        # the result for vanishing cf (r_eff saturates near 36 um, well inside
        # the 60 um DIAMETER bound), so no column can run away as cover goes to
        # zero.  NB ``has_liq`` below still gates on the GRID-MEAN q_c against
        # SAM's QSMALL, unchanged: a cell whose grid mean is under 1e-14 but
        # whose reconstructed in-cloud value is above it takes the constant
        # r_eff_liq rather than the PSD.  Radiatively irrelevant at those water
        # paths, but the gate and the PSD do look at different condensate.
        _nc_is_specified = n_cloud <= 1.0
        if not config.cam6_rad_prognostic_nc:
            # CAM6 hands the prognostic number to its bounded PSD as it is
            # (micro_mg_cam.F90:2539), so the switch takes no constant fallback.
            n_cloud = jnp.where(n_cloud > 1.0, n_cloud, config.Nc_default)
        # MOIST density, same basis as the bridges that produced ``n_cloud``
        # from the per-mass tracer: a dry rho here un-does that conversion
        # with a different density and biases nc_permass — hence LAMC and
        # r_eff — by ~(1+0.61 q_v)^(1/3) systematically (codex P2).
        from legoesm.atmosphere.physics._shared import compute_rho
        rho_air = compute_rho(jnp.maximum(T, 1.0), p_full, q_v)
        if _cam6_rel_liq and _ast_cam6 is not None:
            # CAM6 REL (micro_mg_cam.F90:2277, 2296, 2534-2554): in-cloud
            # water icwmrst = min(q_c/max(ast, mincld), 5 g/kg) (ast, not the
            # radiative cover that also holds deepcu), paired with the
            # in-cloud number, MG2 droplet PSD size_dist_param_liq
            # (exponential Martin pgam >= 2, mean diameter 2-50 um), REL =
            # (pgam+3)/(2 lambda) where icwmrst >= qsmall, else 10 um.  The
            # dead-number branch divides by ast too (micro_mg_cam.F90:2539
            # divides by the liquid cloud fraction, not the radiative cover).
            from legoesm.atmosphere.physics.microphysics._warm_rain import (
                KK2000_CAM6_QC_MAX,
                MG2_MINCLD,
                MG2_QSMALL,
                mg2_droplet_effective_radius,
                mg2_droplet_psd,
            )
            from legoesm.atmosphere.physics.microphysics._warm_rain import (
                mg2_size_bounded_nc,
            )
            q_c_ic = jnp.minimum(q_c / jnp.maximum(_ast_cam6, MG2_MINCLD),
                                 KK2000_CAM6_QC_MAX)
            # CAM's REL density is dry, p/(rair t) (micro_mg_cam.F90:2507-2508);
            # n_cloud is per volume at the moist density, so take it back to
            # per kg with that density first (follow-up row 47, user decision).
            rho_dry = compute_rho(jnp.maximum(T, 1.0), p_full)
            n_vol = n_cloud / rho_air * rho_dry
            # CAM's REL reads the number after MG2's mean-size re-adjust
            # (micro_mg2_0.F90:2826-2834, applied before micro_mg_cam.F90:2534;
            # follow-up row 48), both limits smooth at the RULE 5 widths.
            # KNOWN DIFFERENCE (RULE 5): CAM runs the PSD clamp twice (MG2's
            # re-adjust, then REL); the hard clamp is idempotent, the smooth one
            # is not.  Where the raw slope saturates a bound, the second call
            # moves ln(lambda) by a further ~w ln 2 (w = mg2_drop_slope_log_width),
            # i.e. a radius ~0.69% larger at w = 0.01 than one smooth clamp; the
            # fixture has no bound-saturated column, so its per-column gaps do
            # not show this.  Width 0 recovers CAM exactly (codex + GLM chose to
            # keep CAM's two-call structure, 2026-10-29).
            psd_widths = dict(
                number_cap_log_width=config.mg2_drop_number_cap_log_width,
                slope_log_width=config.mg2_drop_slope_log_width)
            n_vol = mg2_size_bounded_nc(q_c_ic, n_vol, rho_dry, **psd_widths)
            r_eff_liq = mg2_droplet_effective_radius(q_c_ic, n_vol, rho_dry,
                                                     **psd_widths)
            # CAM's MU (micro_mg_cam.F90:2543-2554): the shape of the same
            # distribution, 0 where the in-cloud water is below qsmall.
            liq_mu = jnp.where(
                q_c_ic >= MG2_QSMALL,
                mg2_droplet_psd(q_c_ic, n_vol, rho_dry, **psd_widths)[1], 0.0)
        else:
            _cf_psd = jnp.clip(cf, _INHOM_CF_FLOOR, 1.0)
            q_c_psd = jnp.where(_nc_is_specified, q_c / _cf_psd, q_c)
            nc_cm3 = jnp.maximum(jnp.clip(n_cloud, 0.0), 0.0) / 1.0e6
            pgam = config.martin_pgam_slope * nc_cm3 + config.martin_pgam_intercept
            pgam = jnp.clip(
                1.0 / jnp.maximum(pgam, 1.0e-12) ** 2 - 1.0,
                config.pgam_min, config.pgam_max,
            )
            cons26 = jnp.pi * constants.rho_water / 6.0
            q_c_pos = jnp.maximum(jnp.clip(q_c_psd, 0.0), 1.0e-15)
            nc_permass = (jnp.maximum(jnp.clip(n_cloud, 0.0), 1.0e-15)
                          / jnp.maximum(rho_air, 0.1))  # coeff-ok: density floor [kg/m^3]
            lamc = (cons26 * nc_permass * (pgam + 1.0) * (pgam + 2.0) * (pgam + 3.0)
                    / q_c_pos) ** (1.0 / 3.0)
            # SAM LAMMIN/LAMMAX (1-60 µm DIAMETER, :1697-1698) bound LAMC ⇒ reffc.
            lamc = jnp.clip(lamc, (pgam + 1.0) / _CLOUD_R_EFF_MAX_M, (pgam + 1.0) / 1.0e-6)
            r_eff_liq_psd = (pgam + 3.0) / (2.0 * lamc)
            has_liq = jnp.clip(q_c, 0.0) > 1.0e-14            # SAM QSMALL
            r_eff_liq = jnp.where(
                has_liq, r_eff_liq_psd,
                jnp.asarray(config.r_eff_liq, dtype=_scalar_dtype))
    else:
        r_eff_liq = jnp.broadcast_to(
            jnp.asarray(config.r_eff_liq, dtype=_scalar_dtype), T.shape,
        )
    if n_ice is not None:
        # RAD-1-ice: SAM+Morrison M2005 ice effective RADIUS from the ice
        # PSD, ``EFFI = 1.5/LAMI`` (module_mp_graupel.f90:4866), with
        # ``LAMI = (CONS12·N_i/q_i)^(1/3)``, CONS12 = ρ_ci·π (DI=3) and N_i
        # per-mass [1/kg] — the SAME PSD as the M2005 deposition.  So
        # ``r_eff_ice = 1.5·(q_i/(CONS12·N_i))^(1/3)`` [m].  EFFI = 25 µm in
        # ice-free cells (SAM uses 25 µm when q_i < QSMALL = 1e-14).
        # The radius is returned in metres (bulk-density-500 PSD radius);
        # the RRTMGP cloud-optics (cloud_optics.py) converts it to CAM6's
        # solid-ice effective DIAMETER ``2·r·500/917`` (MG2
        # micro_mg2_0.F90:2795) and clamps to the ice lookup-table validity
        # range, so NO explicit bound is imposed here.
        #
        # PAIR LIKE WITH LIKE (#1520): ``n_ice`` is the PROGNOSTIC (tracer)
        # ice number, so the M2005 PSD is meaningful only for the PROGNOSTIC
        # ice mass.  The ``q_i`` at this point additionally carries the
        # DIAGNOSTIC sub-grid condensate floor (``cf·q_c_diagnostic·f_ice``
        # + convective-anvil floor, :768-831), which has NO number of its
        # own.  Pairing that floor mass with the tracer ``N_i`` produced PSD
        # radii of metres wherever the floor dominates and ``N_i`` is
        # 0/tiny — on the #1520 production checkpoint ~34% of the radiative
        # IWP was pinned at the RRTMGP ice-LUT 180 µm diameter ceiling
        # (92% of that pinned mass floor-injected), leaving the ice ~3x
        # optically too thin.  Mirror of the liquid branch's dead-``N_c``
        # ``Nc_default`` fallback: the PSD radius applies to the TRACER
        # mass only, the floor-injected mass carries the configured
        # constant ``r_eff_ice`` (its own calibration knob), and the two
        # populations combine by EXTINCTION (τ ∝ IWP/r_eff ⇒ mass-weighted
        # HARMONIC mean):
        #   r_eff = (m_psd + m_flr) / (m_psd/r_psd + m_flr/r_const).
        # A cell with no floor mass (``m_flr = 0``: any 'resolved'-scheme
        # cell, or a cell whose prognostic condensate already exceeds the
        # floor) keeps the PSD radius EXACTLY (the ``jnp.where`` selects
        # the unblended value, so pre-#1520 behaviour is bit-preserved
        # there).
        cons12 = config.rho_cloud_ice * jnp.pi
        q_i_trc = (jnp.maximum(q_ice, 0.0) if q_ice is not None
                   else jnp.zeros_like(T))
        q_i_pos = jnp.maximum(q_i_trc, 1.0e-15)
        n_i_pos = jnp.maximum(jnp.clip(n_ice, 0.0), 1.0e-15)
        if (n_cloud_in_cloud or config.cam6_rad_prognostic_nc) and _ast_cam6 is not None:
            # CAM6 MG2 effi (micro_mg2_0.F90:2742-2763, 2772-2786; follow-up
            # row 52) on the tracer ice: in-cloud over ast floored at mincld,
            # the 5 g/kg in-cloud cap and the ice slope bounds 1/[2 dcs, 1 um]
            # (number re-adjusted), each smooth at its RULE 5 width.
            if mg2_ice_dcs_m is None or mg2_ice_slope_log_width is None:
                raise ValueError(
                    "the CAM6 radiation ice radius reads the run's MG2 ice "
                    "dcs and ice-slope width from the microphysics config; "
                    "pass mg2_ice_dcs_m and mg2_ice_slope_log_width.")
            from legoesm.atmosphere.physics.microphysics._warm_rain import (
                MG2_MINCLD,
                rule5_sharpness,
                mg2_ice_slope,
            )
            _icldm = jnp.maximum(_ast_cam6, MG2_MINCLD)
            _tiny = jnp.finfo(jnp.result_type(q_i_pos)).tiny
            # Opt-in prognostic radii admit the actual thin ice down to qsmall.
            # Keep main's aerosol-number floor and gate when this switch is OFF.
            _q_i_psd = q_i_trc if config.cam6_rad_prognostic_nc else q_i_pos
            q_i_ic = jnp.exp(smooth_min(
                jnp.log(jnp.maximum(_q_i_psd / _icldm, _tiny)),
                math.log(_MG2_ICE_QIC_MAX),
                rule5_sharpness(config.mg2_ice_cap_log_width)))
            _, lami = mg2_ice_slope(q_i_ic, n_i_pos / _icldm,
                                    config.rho_cloud_ice, mg2_ice_dcs_m,
                                    mg2_ice_slope_log_width,
                                    floor_rel_width=mg2_slope_floor_rel_width)
            # MG2's effi gate is IN-CLOUD ice >= qsmall = 1e-18
            # (micro_mg2_0.F90:2742-2763; cesm-jax micro_mg3_0.py:528), not
            # SAM's grid-mean 1e-14.  Hard, as the liquid MU gate above.
            from legoesm.atmosphere.physics.microphysics._warm_rain import MG2_QSMALL
            if config.cam6_rad_prognostic_nc:
                has_trc_ice = q_i_trc / _icldm >= MG2_QSMALL
                has_ice = jnp.clip(q_i, 0.0) / _icldm >= MG2_QSMALL
            else:
                has_trc_ice = q_i_trc > 1.0e-14           # main's SAM QSMALL
                has_ice = jnp.clip(q_i, 0.0) > 1.0e-14
        else:
            lami = (cons12 * n_i_pos / q_i_pos) ** (1.0 / 3.0)
            has_trc_ice = q_i_trc > 1.0e-14               # SAM QSMALL
            has_ice = jnp.clip(q_i, 0.0) > 1.0e-14        # SAM QSMALL
        r_eff_ice_psd = _R_EFF_ICE_PSD_COEFF / jnp.clip(lami, 1.0e-30)
        m_psd = jnp.where(has_trc_ice, q_i_trc, 0.0)
        m_flr = jnp.maximum(q_i - m_psd, 0.0)
        r_const = jnp.asarray(config.r_eff_ice, dtype=_scalar_dtype)
        # Extinction sum: both denominators are strictly positive by the
        # clips above (r_psd ≥ 1.5e-30 via the lami clip; r_const a config
        # float), so the untaken ``where`` branch stays finite.
        _ext = (m_psd / jnp.maximum(r_eff_ice_psd, 1.0e-30)
                + m_flr / jnp.maximum(r_const, 1.0e-30))
        # The untaken branch's denominator is 1: at _ext = 0 the 1e-30 floor
        # squares to 0 in fp32 and its 0/0 slope would NaN the gradient
        # (forward unchanged).
        r_eff_ice_blend = jnp.where(
            m_flr > 0.0,
            (m_psd + m_flr) / jnp.where(m_flr > 0.0, jnp.maximum(_ext, 1.0e-30), 1.0),
            r_eff_ice_psd,
        )
        r_eff_ice = jnp.where(has_ice, r_eff_ice_blend, _R_EFF_ICE_DEFAULT_M)
    else:
        r_eff_ice = jnp.broadcast_to(
            jnp.asarray(config.r_eff_ice, dtype=_scalar_dtype), T.shape,
        )
    if config.cam6_rad_prognostic_nc:
        # With hardly any stratiform cloud the condensate is the cumulus': CAM
        # gives it fixed sizes (_CONV_*).  RULE 5: ramp in ln(ast) above the
        # threshold, the hard switch at width 0.
        _strat = ramp_above_ln(_ast_cam6, _CONV_AST_MAX, config.cam6_rad_gate_log_width)
        # r_eff_ice is the radius at MG2's bulk density; the optics take 2 r rhoi/rhows
        _r_conv_ice = 0.5 * _CONV_ICE_DEI_M * _MG2_RHOWS / config.rho_cloud_ice
        r_eff_liq = _CONV_DROP_R_M + _strat * (r_eff_liq - _CONV_DROP_R_M)
        liq_mu = _CONV_DROP_MU + _strat * (liq_mu - _CONV_DROP_MU)
        r_eff_ice = _r_conv_ice + _strat * (r_eff_ice - _r_conv_ice)
    if config.r_eff_scheme == "icon_nwp":
        # ICON NWP radii (mo_nwp_reff_interface, icalc_reff 1/2) on the radiative
        # condensate and cloud fraction; ICON's set_max_reff lowers the radiative
        # water where it caps the radius (keeps q / r_eff).  The radii above stay
        # where ICON computes none (q <= 1e-6 kg/kg).  Number: the lane's n_cloud
        # (in-cloud when _cam6_rel_liq) else ICON's constant cloud_num.
        from legoesm.atmosphere.physics._shared import compute_rho
        from legoesm.atmosphere.physics.microphysics.icon_effective_radius import (
            ICON_REFF_HARD_LIMIT, icon_nwp_cloud_reff)
        r_eff_liq, r_eff_ice, _f_liq, _f_ice = icon_nwp_cloud_reff(
            T, compute_rho(jnp.maximum(T, 1.0), p_full, q_v), jnp.maximum(q_c, 0.0),
            jnp.maximum(q_i, 0.0), jnp.clip(cf, 0.0, 1.0),
            jnp.broadcast_to(r_eff_liq, T.shape), jnp.broadcast_to(r_eff_ice, T.shape),
            n_cloud=n_cloud, n_cloud_in_cloud=_cam6_rel_liq,
            # ICON's Fu radius is in solid-ice terms (rhoi = 917, mo_reff_main) and goes
            # to ecRad unchanged; the RRTMGP ice table here is read at 2 r rho_cloud_ice
            # / rho_ice (bulk-density radius convention), so ICON's radius is restated
            # in that convention (the table then reads 2 r_ICON; vote WR14) before it is
            # blended with the repo radius, which cells ICON does not compute keep.
            ice_radius_factor=constants.rho_ice / config.rho_cloud_ice,
            widths=ICON_REFF_HARD_LIMIT if config.icon_reff_hard_limit else None)
        lwp = lwp * _f_liq
        iwp = iwp * _f_ice

    # --- Sub-grid cloud-optics inhomogeneity (applied to the radiative paths) -
    # Real clouds are horizontally PATCHY, so a plane-parallel HOMOGENEOUS layer
    # carrying the same mean water is too reflective (the plane-parallel albedo
    # bias).  This THINS the radiative lwp/iwp; SIGN: chi <= 1 (never brightens).
    # Dispatch raises on an unknown scheme (fn-entry, static config value).
    # In-cloud optical depth tau = (3 Q_ext / 4) * WP_incloud / (rho_p r_eff)
    # with Q_ext≈2 => coeff 1.5; WP_incloud = grid-mean WP / cf.  Computed ONCE
    # here from the UNCORRECTED paths so the fsd and coverage factors below are
    # both functions of the same physical tau_ic and cannot double-discount.
    _cf_safe = jnp.clip(cf, _INHOM_CF_FLOOR, 1.0)
    _r_liq = jnp.maximum(r_eff_liq, _INHOM_R_EFF_FLOOR_M)
    _r_ice = jnp.maximum(r_eff_ice, _INHOM_R_EFF_FLOOR_M)
    _tau_liq = _TAU_GEOMETRIC_COEFF * (lwp / _cf_safe) / (constants.rho_water * _r_liq)
    _tau_ice = _TAU_GEOMETRIC_COEFF * (iwp / _cf_safe) / (config.rho_cloud_ice * _r_ice)
    _g = config.cloud_optics_asymmetry_g

    _inhom_scheme = getattr(config, "cloud_optics_inhomogeneity", "constant")
    if _inhom_scheme == "constant":
        # Cahalan et al. (1994) fixed scalar (legacy; chi=1 => byte-identical).
        _chi = getattr(config, "cloud_inhomogeneity_factor", 1.0)
        lwp = lwp * _chi
        iwp = iwp * _chi
        # tau is linear in the path, so the in-cloud tau the COVER correction
        # must see is scaled by the same factor.
        _tau_liq = _tau_liq * _chi
        _tau_ice = _tau_ice * _chi
    elif _inhom_scheme == "two_region":
        # ecRad McICA gamma-PDF scaling per subcolumn cell, applied by the
        # radiation lane (subcolumns.ecrad_inhomogeneity_scaling); the paths
        # leave here unscaled.  Any other caller would silently drop it.
        if not (subcolumn_inhomogeneity
                and getattr(config, "cloud_vertical_overlap_optics", "none") == "max_random"
                and getattr(config, "cloud_partial_coverage_optics", "none") == "none"):
            raise ValueError(
                "cloud_optics_inhomogeneity='two_region' (ecRad McICA gamma "
                "scaling) needs cloud_vertical_overlap_optics='max_random', "
                "cloud_partial_coverage_optics='none' and a radiation lane that "
                "applies the subcolumn scaling (subcolumn_inhomogeneity=True)"
            )
    else:
        raise ValueError(
            f"unknown cloud_optics_inhomogeneity {_inhom_scheme!r}; "
            "expected 'constant' or 'two_region'"
        )

    # --- Partial cloud COVER (the CLEAR fraction, not the in-cloud variance) -
    # The radiative solver has no McICA / subcolumn / overlap machinery: it sees
    # ONE homogeneous column at the grid-mean path, which is too bright whenever
    # cf < 1.  SIGN: chi_cover <= 1 (never brightens).  Unknown scheme => raise.
    _cover_scheme = getattr(config, "cloud_partial_coverage_optics", "none")
    _overlap_scheme = getattr(config, "cloud_vertical_overlap_optics", "none")
    if _cover_scheme != "none" and _overlap_scheme != "none":
        # Both correct PARTIAL COVERAGE -- two_column horizontally per layer,
        # max_random with real subcolumns. Enabling both discounts the cloud
        # twice, which would read as a bigger "fix" while being wrong.
        raise ValueError(
            "cloud_partial_coverage_optics and cloud_vertical_overlap_optics "
            "are mutually exclusive (both correct partial cloud coverage); "
            f"got {_cover_scheme!r} and {_overlap_scheme!r}"
        )
    lwp_lw = iwp_lw = None
    if _cover_scheme == "none":
        pass                       # legacy path; byte-identical to before
    elif _cover_scheme == "two_column":
        # ONE factor for the layer, from the COMBINED grid-mean optical depth of
        # both phases (RRTMGP sums tau_liq + tau_ice into a single layer total),
        # and from the TRUE cf -- _cf_safe would plateau the correction at the
        # 1e-3 floor instead of vanishing as cf -> 0.  _tau_* are in-cloud, so
        # cf_safe * tau_ic recovers the grid-mean depth the solver will see.
        _tau_ic_tot = _tau_liq + _tau_ice
        _tau_grid = _cf_safe * _tau_ic_tot
        _chi_cover = _partial_coverage_factor(_tau_grid, cf, _g)
        # SEPARATE LW paths: the coverage inversion is stream-specific —
        # reflectance space for SW (above), emissivity space for LW.  The
        # SW-space factor applied to the LW path over-trapped OLR by ~10 W/m2
        # globally (small-cf/thick tropical anvil worst; #1521 measurement vs
        # the McICA subcolumn treatment).  Same composition rule: chi_lw is a
        # function of the fsd-THINNED in-cloud tau (sequential, not raw).
        _chi_cover_lw = _partial_coverage_factor_lw(_tau_ic_tot, cf)
        lwp_lw = lwp * _chi_cover_lw
        iwp_lw = iwp * _chi_cover_lw
        lwp = lwp * _chi_cover
        iwp = iwp * _chi_cover
    else:
        raise ValueError(
            f"unknown cloud_partial_coverage_optics {_cover_scheme!r}; "
            "expected 'none' or 'two_column'"
        )

    return CloudProperties(
        cloud_fraction=cf,
        lwp=lwp,
        iwp=iwp,
        r_eff_liq=r_eff_liq,
        r_eff_ice=r_eff_ice,
        lwp_lw=lwp_lw,
        iwp_lw=iwp_lw,
        alst=_alst_cam6,
        ast=_ast_cam6,
        deepcu=_deepcu_cam6,
        cldfsnow=_cldfsnow,
        icswp=_icswp,
        des=_des,
        liq_mu=liq_mu,
    )


def apply_cap_cloud_floor(props: CloudProperties, lat_rad, p_full, dp, config: CloudConfig) -> CloudProperties:
    """Polar-cap radiative cloud floor (attribution lever, see ``CloudConfig``).

    Poleward of ``config.cap_floor_lat_deg`` and where ``p_full > cap_floor_p_max_pa``
    the layer cloud fraction becomes ``max(cf, cap_floor_cf)`` and the grid-mean
    liquid path ``max(lwp, cf_new * cap_floor_q_c * dp / g)`` (the LW-only path
    too when the scheme carries one).  Ice paths, effective radii and every
    other layer are returned unchanged.  ``lat_rad`` is the radiation backend's
    latitude [rad] (the backend's ozone factor uses ``sin(lat)`` on the same
    array); ``dp`` the layer pressure thickness [Pa].  NORTHERN cap only
    (``lat >= +lat_deg``): built for the Arctic A/B, the Antarctic is not
    floored.  The liquid floor scales with the FLOORED fraction (``cf_new``),
    so a layer already above ``cap_floor_cf`` gets ``cf * q_c * dp/g`` with its
    own cf; nothing is ever lowered.  The solver never receives the fraction
    (``to_rrtmg_kwargs``): under ``cloud_vertical_overlap_optics="max_random"``
    ``cap_floor_cf`` sets how many subcolumns are cloudy, under ``"none"`` it
    acts only through the grid-mean liquid path (a partial cover then reads
    as a thinner full cover, which longwave barely distinguishes).  The A/B
    this was built for pins ``max_random``.
    """
    if not config.cap_floor_on:
        return props
    cap = (lat_rad >= jnp.deg2rad(config.cap_floor_lat_deg))[:, None] & (p_full > config.cap_floor_p_max_pa)
    cf_new = jnp.where(cap, jnp.maximum(props.cloud_fraction, config.cap_floor_cf), props.cloud_fraction)
    lwp_floor = cf_new * config.cap_floor_q_c * dp / constants.g
    lwp_new = jnp.where(cap, jnp.maximum(props.lwp, lwp_floor), props.lwp)
    lwp_lw = None if props.lwp_lw is None else jnp.where(cap, jnp.maximum(props.lwp_lw, lwp_floor), props.lwp_lw)
    return props._replace(cloud_fraction=cf_new, lwp=lwp_new, lwp_lw=lwp_lw)
