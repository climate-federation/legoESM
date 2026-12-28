"""Canopy radiative transfer for the two-leaf energy balance model.

Shortwave: Sellers (1985) / Ryu et al. (2011) two-stream approach.
  - Separates sunlit and shaded leaf fractions.
  - Handles PAR, NIR, and UV independently.
  - Distributes Vcmax25 using a nitrogen extinction profile.

Longwave: Ryu et al. (2011) extinction-based scheme.

SW decomposition: Liu-Jordan clearness-index direct/diffuse split.

All functions are pure JAX, JIT-compatible, and differentiable.

Faithfulness
------------
The shortwave path is pinned term-for-term by
``tests/land/unit/test_canopy_rt_faithful.py`` against an independent scalar
oracle (rel 1e-9) that reimplements the published closed forms:

  * Direct/diffuse split (``split_sw_components``): the Erbs et al. (1982)
    piecewise diffuse-fraction correlation f_d(k_t) — linear ``1 - 0.09 k_t``
    for k_t <= 0.22, the quartic mid branch for 0.22 < k_t <= 0.80, constant
    0.165 above — on the clearness index k_t = sw_down / (S_0 cos Z).  The
    downstream PAR/NIR/UV = 0.48/0.50/0.02 spectral fractions are FIXED MODEL
    assumptions (broadly after Weiss & Norman 1985 for the visible/NIR split;
    the 2% UV band is a model choice, NOT a Weiss-Norman published form).
  * Two-stream absorption (``canopy_shortwave_rt``, Ryu et al. 2011): the beam
    kb = G / cos Z (spherical leaf-angle G = 0.5), the scattered-beam
    kk_Pb = 0.46 / cos Z and diffuse kk_Pd = 0.72 PAR extinctions (Ryu 2011
    Table A1, attributed there to de Pury & Farquhar 1997), the integrated-Beer
    sunlit fraction fSun = (1 - e^{-kb L_CI}) / (kb LAI) with the foliar-clumping
    L_CI = LAI CI, the beam+diffuse+scattered sunlit/shaded/soil partition with
    the k/(k + kb) two-stream weights, and the exponential-nitrogen-profile
    canopy Vcmax25 integral (sunlit = LAI Vc (1 - e^{-CI(kn + kb LAI)})/(kn +
    kb LAI)) — all Ryu (2011) forms, with Sellers (1985) the two-stream lineage.
    MODEL-SPECIFIC choices layered on top: the fixed 2% UV band, the
    canopy-cover scaling of the ground-reflected soil term, and the tanh dusk ramp.

The Erbs / spectral-fraction / Sellers-Ryu scheme coefficients are transcribed
as independent oracle literals and canaried against the module constants
(module == literal == value), so no scheme coefficient is sourced from the SUT;
S_0 is the shared ``legoesm.constants`` value.  DEPARTURES / numeric guards
(documented, not the pure closed form; reproduced by the oracle so the pin
stays exact): the cos Z <= 0.01 low-sun branch of the split (all of sw_down
handed on as diffuse), the SZA > 89 deg night guard with the
kb = kk_Pb = 50 night sentinel, the fSun clip to [0, 1] and LAI > 0 zeroing,
the max(., 0) floors on the scattered-sunlit and shaded down-fluxes, and the
tanh day-weight ramp (centre 30, half-width 20 W m-2 in beam SW) that fades
fSun TOWARD zero at dusk (weight ~0.047 at zero beam SW — never exactly zero).
The SZA > 89 deg sentinel only swaps in the sentinel extinction; it does NOT
zero fSun (a nonzero-beam night still leaves fSun ~ 0.007).  fSun is exactly
zero on the LAI <= 0 (bare-soil) where()-branch, or whenever L_CI = LAI CI = 0
(e.g. CI = 0).  The longwave path
is covered separately by test_canopy_rt.py (conservation, isothermal-zero,
clumping, kb == kd smoothness / AD).
"""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.core.smooth import smooth_max_c1, smooth_min_c1

# Module-local conversion factor (not a physical constant per se).
APAR_CONVERSION = 4.56           # [W m-2] → [μmol m-2 s-1] for PAR

# --- Weiss & Norman (1985) broadband → spectral fractions [-] ---
_PAR_FRACTION = 0.48
_NIR_FRACTION = 0.50
_UV_FRACTION  = 0.02

# --- Erbs et al. (1982) diffuse-fraction correlation in clearness index k_t ---
_ERBS_KT_LOW    = 0.22     # k_t below which the low-clearness branch applies
_ERBS_KT_HIGH   = 0.80     # k_t above which f_d saturates to _ERBS_FD_HIGH
_ERBS_LOW_SLOPE = 0.09     # low branch: f_d = 1 - 0.09 k_t
_ERBS_MID_C0 = 0.9511      # mid branch: quartic polynomial in k_t
_ERBS_MID_C1 = 0.1604
_ERBS_MID_C2 = 4.388
_ERBS_MID_C3 = 16.638
_ERBS_MID_C4 = 12.336
_ERBS_FD_HIGH = 0.165      # diffuse fraction for k_t > _ERBS_KT_HIGH

# --- Sellers (1985) / Ryu et al. (2011) two-stream scattering & extinction [-] ---
_SIGMA_PAR    = 0.175      # PAR leaf scattering coefficient
_SIGMA_NIR    = 0.825      # NIR leaf scattering coefficient
_RHO_PAR_SOIL = 0.15       # PAR soil reflectance factor (x canopy cover)
_RHO_NIR_SOIL = 0.30       # NIR soil reflectance factor (x canopy cover)
_KPB_PAR      = 0.46       # beam + scattered PAR extinction numerator (/cos SZA)
_KD_PAR       = 0.72       # diffuse PAR extinction
_KD_NIR_COEF  = 0.35       # diffuse NIR extinction coefficient
_RHO_UV       = 0.05       # UV reflectance (leaf + soil, PAR-like band)
_KD_LW        = 0.78       # diffuse longwave extinction
_KB_BEAM      = 0.5        # direct-beam extinction numerator = G-function for a
                           # spherical (uniform) leaf-angle distribution (Ryu 2011)


def _visible_and_ultraviolet(sw_scheme):
    """Shares of the sunlight in the visible band and in a band of its own for the
    ultraviolet, which reflects ``_RHO_UV``.  CLM5's visible band (up to 0.7 um) holds the
    ultraviolet, so that snow reflects it too."""
    if sw_scheme == "clm5":
        return _PAR_FRACTION + _UV_FRACTION, 0.0
    return _PAR_FRACTION, _UV_FRACTION


def broadband_albedo(ALB_VIS: jax.Array, ALB_NIR: jax.Array, sw_scheme="ryu") -> jax.Array:
    """Broadband reflectance the two-leaf RT realises for these band albedos:
    the band albedo weights PAR and NIR, the UV band reflects ``_RHO_UV``
    regardless (``sw_scheme = "clm5"``: as the visible one).
    ``1 - sum(absorbed)/sw_down`` of :func:`canopy_shortwave_rt`
    equals this exactly (the soil-reflection terms cancel in the sum)."""
    visible, ultraviolet = _visible_and_ultraviolet(sw_scheme)
    return (visible * ALB_VIS + _NIR_FRACTION * ALB_NIR
            + ultraviolet * _RHO_UV)


def bands_absorbing(ALB_VIS, ALB_NIR, sw_down, sw_net, sw_scheme="ryu"):
    """The band albedos with which the two-leaf RT absorbs exactly ``sw_net`` of
    ``sw_down`` [W/m2] (a UV band of its own keeps ``_RHO_UV``; no light: unchanged).

    Less than these bands would absorb: one factor on both absorptances; more:
    one factor on both reflectances.  Each band so stays between 0 and 1.  The
    two forms meet where nothing changes, with a kink in the slope there."""
    lit = sw_down > 0.0
    visible, ultraviolet = _visible_and_ultraviolet(sw_scheme)
    own = visible * ALB_VIS + _NIR_FRACTION * ALB_NIR
    both = visible + _NIR_FRACTION
    refl = jnp.where(lit, 1.0 - sw_net / jnp.where(lit, sw_down, 1.0)
                     - ultraviolet * _RHO_UV, own)
    less = refl >= own
    absorb = (both - refl) / jnp.where(less, both - own, 1.0)
    reflect = refl / jnp.where(less, 1.0, own)
    return tuple(jnp.where(less, 1.0 - absorb * (1.0 - a), reflect * a)
                 for a in (ALB_VIS, ALB_NIR))


def _floor_soil_absorption(total: jax.Array, q_sun: jax.Array, q_sh: jax.Array):
    """Return ``(I_soil, q_sun, q_sh)`` with the ground's share of ``total``
    floored at zero and the leaf shares scaled to keep the sum exact.

    The two-leaf closure derives the sunlit-leaf beam term from the LEAF
    scattering coefficient while the column total is set by the band albedo
    supplied to it; under a bright band (snow at 0.7-0.8 beneath leaves) the
    leaf terms can exceed the whole column's absorption and the remainder
    handed to the ground goes negative.  A snow surface under a canopy absorbs
    little and the leaves absorb most, so the excess belongs to the leaves:
    scale both leaf classes down to the column total and give the ground
    nothing.  Untouched wherever the ground share is already positive."""
    q_can = q_sun + q_sh
    i_soil = jnp.maximum(total - q_can, 0.0)
    scale = jnp.where(q_can > 0.0, (total - i_soil) / jnp.maximum(q_can, 1e-30), 1.0)
    return i_soil, q_sun * scale, q_sh * scale

def canopy_cover(LAI: jax.Array, CI: jax.Array) -> jax.Array:
    """Fraction of the ground shaded by foliage, ``1 - exp(-G CI LAI)``.

    The complement of the canopy GAP fraction, with the same spherical-leaf
    ``G = 0.5`` and clumping the beam extinction uses.  It vanishes like
    ``0.5 CI LAI`` as the leaf area does, which is the property everything
    downstream needs: a term describing radiation intercepted BY LEAVES must
    go to zero with the leaves.

    This is computed here rather than taken as an input because it used to be
    one: a per-column ``FNonVeg`` field that two builders filled in two
    incompatible ways — the flux-tower builder with this gap fraction, the
    global builder with a BINARY dominant-plant-type flag. At a leaf area of
    0.019 those disagree by 0.99, and the binary value left the ground-reflected
    radiation heating a canopy that had no leaves to absorb it: measured, the
    sunlit leaf temperature ran 124 K from freezing and the closure failed to
    solve in 405 of 4500 sampled weather states. Deriving it from ``LAI`` and
    ``CI``, which the caller already passes, makes the inconsistency
    unrepresentable.

    The same expression appears as the bare-vs-dense weight in
    ``stability.compute_below_canopy_resistance``; that one keeps its own form
    because it may later want stem area or snow burial, which this one must not.
    """
    return -jnp.expm1(-_KB_BEAM * CI * LAI)

# --- Night ramp for the sunlit fraction (numerics; see canopy_shortwave_rt) ---
_NIGHT_RAMP_CENTER_WM2    = 30.0   # tanh centre in direct-beam SW [W m-2]
_NIGHT_RAMP_HALFWIDTH_WM2 = 20.0   # tanh half-width [W m-2]


# ---------------------------------------------------------------------------
# Output NamedTuples
# ---------------------------------------------------------------------------

class CanopySWOutput(NamedTuple):
    """Outputs of the shortwave radiative transfer calculation."""
    fSun: jax.Array           # Sunlit fraction of LAI [-]
    APAR_Sun: jax.Array       # Absorbed PAR by sunlit leaves [μmol m-2 s-1]
    APAR_Sh: jax.Array        # Absorbed PAR by shaded leaves [μmol m-2 s-1]
    ASW_Sun: jax.Array        # Absorbed shortwave by sunlit leaves [W m-2]
    ASW_Sh: jax.Array         # Absorbed shortwave by shaded leaves [W m-2]
    ASW_Soil: jax.Array       # Absorbed shortwave by soil [W m-2]
    Vcmax25_C3Sun: jax.Array  # Canopy-integrated C3 Vcmax25, sunlit [μmol m-2 s-1]
    Vcmax25_C3Sh: jax.Array   # Canopy-integrated C3 Vcmax25, shaded
    Vcmax25_C4Sun: jax.Array  # Canopy-integrated C4 Vcmax25, sunlit
    Vcmax25_C4Sh: jax.Array   # Canopy-integrated C4 Vcmax25, shaded


class CanopyLWOutput(NamedTuple):
    """Outputs of the longwave radiative transfer calculation."""
    ALW_Sun: jax.Array     # Net absorbed LW by sunlit leaves [W m-2 ground]
    ALW_Sh: jax.Array      # Net absorbed LW by shaded leaves [W m-2 ground]
    ALW_Soil: jax.Array    # Net absorbed LW by soil [W m-2 ground]
    Ls: jax.Array          # Upward LW emitted by soil [W m-2]
    Lcanopy_up: jax.Array  # Kernel-weighted canopy LW emitted upward (= S_up) [W m-2 ground]
    gap_LW: jax.Array      # LW gap fraction exp(-kd L_eff) [-]
    LW_out: jax.Array      # Total top-of-canopy upward LW escaping to atmosphere
                           # (S_up + t_c*U_g + r_c*La) [W m-2 ground]; conservative
                           # land->atmosphere flux
    eps_col: jax.Array     # Atmosphere-equivalent column LW emissivity 1 - R_col,
                           # R_col = dLW_out/dLa = r_c + t_c^2*rho/(1-rho*r_c) [-]
    LW_emit: jax.Array     # Emission-only upward LW = LW_out - R_col*La [W m-2 ground];
                           # eps_col*sigma*T^4 + (1-eps_col)*La = LW_out exactly


# ---------------------------------------------------------------------------
# SW decomposition: sw_down → PAR/NIR/UV direct/diffuse components
# ---------------------------------------------------------------------------

@jax.jit
def split_sw_components(
    sw_down: jax.Array,
    cos_zenith: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Decompose broadband sw_down into PAR/NIR/UV direct and diffuse.

    Uses fixed spectral fractions (Weiss & Norman 1985):
      PAR ≈ 48 % of sw_down
      NIR ≈ 50 % of sw_down
      UV  ≈  2 % of sw_down

    Direct/diffuse split follows the Liu-Jordan (1960) clearness-index
    approach as adapted for instantaneous radiation (Erbs et al. 1982).
    All arithmetic is differentiable.  With cos Z <= 0.01 all of sw_down is
    returned as diffuse, so the five components always sum to sw_down.

    Parameters
    ----------
    sw_down : array, shape (ncol,)
        Downward broadband shortwave radiation [W m-2].
    cos_zenith : array, shape (ncol,)
        Cosine of the solar zenith angle [-].

    Returns
    -------
    PAR_dir, PAR_diff, NIR_dir, NIR_diff, UV : arrays, each (ncol,)
        Direct and diffuse PAR [W m-2], direct and diffuse NIR [W m-2],
        and total UV [W m-2].
    """
    # Low-sun guard: avoid division by zero (the light is routed diffuse below)
    is_day = cos_zenith > 0.01  # coeff-ok: low-sun guard, cos(zenith) floor to avoid /0

    # Extra-terrestrial irradiance (top-of-atmosphere, W m-2)
    I0 = constants.S_0  # total solar irradiance
    I_ext = I0 * jnp.where(is_day, cos_zenith, 1.0)  # avoid zero denominator

    # Clearness index k_t = sw_down / I_ext  (clamped to [0, 1])
    k_t = jnp.clip(sw_down / I_ext, 0.0, 1.0)

    # Diffuse fraction f_d (Erbs et al. 1982, Eq. 1)
    # Piecewise polynomial: valid for k_t in [0, 1]
    f_d_low  = 1.0 - _ERBS_LOW_SLOPE * k_t
    f_d_mid  = (_ERBS_MID_C0 - _ERBS_MID_C1 * k_t + _ERBS_MID_C2 * k_t**2
                - _ERBS_MID_C3 * k_t**3 + _ERBS_MID_C4 * k_t**4)
    f_d_high = _ERBS_FD_HIGH
    f_d = jnp.where(k_t <= _ERBS_KT_LOW, f_d_low,
          jnp.where(k_t <= _ERBS_KT_HIGH, f_d_mid, f_d_high))
    f_d = jnp.clip(f_d, 0.0, 1.0)
    # Low sun (cos Z <= 0.01): the clearness index is undefined there, so the
    # whole of sw_down is handed on as diffuse light rather than dropped -- the
    # atmosphere has already deposited it at the surface (#2650).
    f_d = jnp.where(is_day, f_d, 1.0)

    # Broadband direct and diffuse
    sw_diff = f_d * sw_down
    sw_dir  = sw_down - sw_diff

    # Spectral fractions
    PAR_dir  = _PAR_FRACTION * sw_dir
    PAR_diff = _PAR_FRACTION * sw_diff
    NIR_dir  = _NIR_FRACTION * sw_dir
    NIR_diff = _NIR_FRACTION * sw_diff
    UV       = _UV_FRACTION * sw_down

    return PAR_dir, PAR_diff, NIR_dir, NIR_diff, UV


# ---------------------------------------------------------------------------
# Shortwave radiative transfer
# ---------------------------------------------------------------------------

def _decay_mean(y):
    """(1 - exp(-y)) / y, the mean of exp(-y s) over s in [0, 1]; 1 at y = 0."""
    near_zero = jnp.abs(y) < 0.02   # coeff-ok: Taylor series there; the quotient's derivatives lose digits
    series = 1.0
    for k in range(7, 1, -1):
        series = 1.0 - y / k * series
    y_safe = jnp.where(near_zero, 1.0, y)
    return jnp.where(near_zero, series, -jnp.expm1(-y_safe) / y_safe)


def _vcmax_sun_shade(LAI, CI, kn, kb, Vcmax25_C3_leaf, Vcmax25_C4_leaf):
    """Canopy Vcmax25 sunlit/shaded split on the exponential nitrogen profile
    (Sellers 1985 / DifferBESS): (C3 sun, C3 shade, C4 sun, C4 shade), unmasked.
    ``kn * CI`` is the decay exponent over the whole canopy."""
    total = LAI * _decay_mean(kn * CI)
    sunlit = LAI * CI * _decay_mean(CI * (kn + kb * LAI))
    Vcmax25_C3Sun, Vcmax25_C4Sun = Vcmax25_C3_leaf * sunlit, Vcmax25_C4_leaf * sunlit
    return (Vcmax25_C3Sun, Vcmax25_C3_leaf * total - Vcmax25_C3Sun,
            Vcmax25_C4Sun, Vcmax25_C4_leaf * total - Vcmax25_C4Sun)


def _day_weight(PAR_dir, NIR_dir):
    """tanh dusk ramp on the direct-beam SW that fades fSun toward 0 at night."""
    return 0.5 * (1.0 + jnp.tanh(
        (PAR_dir + NIR_dir - _NIGHT_RAMP_CENTER_WM2) / _NIGHT_RAMP_HALFWIDTH_WM2))


@jax.jit
def canopy_shortwave_rt(
    PAR_dir: jax.Array,
    PAR_diff: jax.Array,
    NIR_dir: jax.Array,
    NIR_diff: jax.Array,
    UV: jax.Array,
    SZA: jax.Array,
    LAI: jax.Array,
    CI: jax.Array,
    ALB_VIS: jax.Array,
    ALB_NIR: jax.Array,
    Vcmax25_C3_leaf: jax.Array,
    Vcmax25_C4_leaf: jax.Array,
    kn: jax.Array,
) -> CanopySWOutput:
    """Two-leaf shortwave radiative transfer (Sellers 1985, Ryu et al. 2011).

    Separates absorbed PAR and shortwave into sunlit and shaded components,
    and distributes Vcmax25 according to the nitrogen extinction profile.

    Parameters
    ----------
    PAR_dir, PAR_diff : (ncol,) [W m-2]
    NIR_dir, NIR_diff : (ncol,) [W m-2]
    UV                : (ncol,) [W m-2]  total UV
    SZA               : (ncol,) solar zenith angle [degrees]
    LAI               : (ncol,) [m2 m-2]
    CI                : (ncol,) clumping index [-]
    ALB_VIS, ALB_NIR  : (ncol,) visible and NIR albedo [-]
    Vcmax25_C3_leaf,
    Vcmax25_C4_leaf   : (ncol,) per-leaf Vcmax25 [μmol m-2 s-1]
    kn                : (ncol,) nitrogen decay over the whole canopy, divided by CI [-]

    Returns
    -------
    CanopySWOutput NamedTuple.
    """
    mskNight = SZA > 89.0   # coeff-ok: night mask, solar-zenith threshold [deg]

    # ---- Scattering/reflectance coefficients (Sellers 1985) ----
    sigma_P   = _SIGMA_PAR                  # PAR leaf scattering coefficient
    # Ground-reflected radiation returned UPWARD INTO THE CANOPY, so it is
    # scaled by the foliage that can intercept it — NOT the bare-ground albedo,
    # which is applied to the incident flux further down.
    cover    = canopy_cover(LAI, CI)
    rho_PSoil = _RHO_PAR_SOIL * cover       # PAR soil reflectance into the canopy
    sigma_N   = _SIGMA_NIR                  # NIR leaf scattering coefficient
    rho_NSoil = _RHO_NIR_SOIL * cover       # NIR soil reflectance into the canopy

    # ---- Extinction coefficients (Ryu et al. 2011 Table A1) ----
    cos_sza = jnp.cos(jnp.radians(SZA))
    cos_sza_safe = jnp.where(mskNight, 0.01, cos_sza)   # coeff-ok: /0 guard on cos(SZA) at night

    kb     = _KB_BEAM / cos_sza_safe    # beam extinction
    kk_Pb  = _KPB_PAR / cos_sza_safe    # beam + scattered PAR
    kb     = jnp.where(mskNight, 50.0, kb)   # coeff-ok: night sentinel extinction (kills beam)
    kk_Pb  = jnp.where(mskNight, 50.0, kk_Pb)   # coeff-ok: night sentinel extinction (kills beam)
    kk_Pd  = _KD_PAR                # diffuse PAR extinction
    kk_Nb  = kb * jnp.sqrt(1.0 - sigma_N)          # beam NIR
    kk_Nd  = _KD_NIR_COEF * jnp.sqrt(1.0 - sigma_N)  # diffuse NIR

    # ---- Sunlit fraction (integrated Beer's law, Eq. 1 in Ryu 2011) ----
    L_CI = LAI * CI
    # The unselected branch is differentiated too: LAI = 0 must not divide by zero.
    LAI_safe = jnp.where(LAI > 0, LAI, 1.0)
    fSun = jnp.where(
        LAI > 0,
        jnp.clip((1.0 / kb) * (1.0 - jnp.exp(-kb * L_CI)) / LAI_safe, 0.0, 1.0),
        0.0,
    )

    # Pre-compute repeated exponentials
    exp_kk_Pd = jnp.exp(-kk_Pd * L_CI)
    exp_kk_Nd = jnp.exp(-kk_Nd * L_CI)

    # ---- PAR absorption ----
    # Total absorbed downward PAR
    Q_PDn = ((1.0 - ALB_VIS) * PAR_dir  * (1.0 - jnp.exp(-kk_Pb * L_CI))
           + (1.0 - ALB_VIS) * PAR_diff * (1.0 - exp_kk_Pd))
    # Sunlit: beam + diffuse + scattered
    Q_PbSunDn  = PAR_dir * (1.0 - sigma_P) * (1.0 - jnp.exp(-kb * L_CI))
    Q_PdSunDn  = (PAR_diff * (1.0 - ALB_VIS)
                  * (1.0 - jnp.exp(-(kk_Pd + kb) * L_CI))
                  * kk_Pd / (kk_Pd + kb))
    Q_PsSunDn  = jnp.maximum(
        PAR_dir * ((1.0 - ALB_VIS)
                   * (1.0 - jnp.exp(-(kk_Pb + kb) * L_CI))
                   * kk_Pb / (kk_Pb + kb)
                   - (1.0 - sigma_P) * (1.0 - jnp.exp(-2.0 * kb * L_CI)) / 2.0),
        0.0,
    )
    Q_PSunDn   = Q_PbSunDn + Q_PdSunDn + Q_PsSunDn
    Q_PShDn    = jnp.maximum(Q_PDn - Q_PSunDn, 0.0)
    # Soil: the column total minus the leaves, floored at zero
    I_PSoil, Q_PSunDn, Q_PShDn = _floor_soil_absorption(
        (1.0 - ALB_VIS) * (PAR_dir + PAR_diff), Q_PSunDn, Q_PShDn)
    APAR_Soil  = (1.0 - rho_PSoil) * I_PSoil
    # Reflected soil PAR absorbed by leaves
    Q_PSunUp   = I_PSoil * rho_PSoil * exp_kk_Pd
    Q_PShUp    = I_PSoil * rho_PSoil * (1.0 - exp_kk_Pd)
    APAR_Sun   = Q_PSunDn + Q_PSunUp
    APAR_Sh    = Q_PShDn  + Q_PShUp

    # ---- NIR absorption ----
    Q_NSunDn = (NIR_dir  * (1.0 - sigma_N) * (1.0 - jnp.exp(-kb * L_CI))
              + NIR_diff * (1.0 - ALB_NIR)
                         * (1.0 - jnp.exp(-(kk_Nd + kb) * L_CI))
                         * kk_Nd / (kk_Nd + kb)
              + NIR_dir  * ((1.0 - ALB_NIR)
                            * (1.0 - jnp.exp(-(kk_Nb + kb) * L_CI))
                            * kk_Nb / (kk_Nb + kb)
                            - (1.0 - sigma_N) * (1.0 - jnp.exp(-2.0 * kb * L_CI)) / 2.0))
    Q_NShDn  = ((1.0 - ALB_NIR) * NIR_dir  * (1.0 - jnp.exp(-kk_Nb * L_CI))
               + (1.0 - ALB_NIR) * NIR_diff * (1.0 - exp_kk_Nd)
               - Q_NSunDn)
    I_NSoil, Q_NSunDn, Q_NShDn = _floor_soil_absorption(
        (1.0 - ALB_NIR) * (NIR_dir + NIR_diff), Q_NSunDn, Q_NShDn)
    ANIR_Soil = (1.0 - rho_NSoil) * I_NSoil
    Q_NSunUp  = I_NSoil * rho_NSoil * exp_kk_Nd
    Q_NShUp   = I_NSoil * rho_NSoil * (1.0 - exp_kk_Nd)
    ANIR_Sun  = Q_NSunDn + Q_NSunUp
    ANIR_Sh   = Q_NShDn  + Q_NShUp

    # ---- UV (treated as narrow PAR-like band) ----
    # Split UV into beam/diffuse proportional to PAR fractions
    total_PAR = PAR_dir + PAR_diff + 1e-5   # coeff-ok: /0 guard on UV beam/diffuse split
    UV_dir  = UV * PAR_dir  / total_PAR
    UV_diff = UV - UV_dir
    # Beam component uses beam extinction kk_Pb, diffuse uses diffuse kk_Pd —
    # mirrors the PAR Q_PDn split above.  (Previously both terms used UV_diff,
    # applying beam extinction to the diffuse flux and dropping UV_dir, which
    # mis-partitioned the beam/diffuse and leaf/soil UV split.)
    Q_U    = ((1.0 - _RHO_UV) * UV_dir  * (1.0 - jnp.exp(-kk_Pb * L_CI))
            + (1.0 - _RHO_UV) * UV_diff * (1.0 - exp_kk_Pd))
    AUV_Sun  = Q_U * fSun
    AUV_Sh   = Q_U * (1.0 - fSun)
    AUV_Soil = (1.0 - _RHO_UV) * UV - Q_U

    # ---- Total absorbed shortwave ----
    ASW_Sun  = APAR_Sun  + ANIR_Sun  + AUV_Sun
    ASW_Sh   = APAR_Sh   + ANIR_Sh   + AUV_Sh
    ASW_Soil = APAR_Soil + ANIR_Soil + AUV_Soil

    # ---- Convert APAR W m-2 → μmol m-2 s-1 ----
    APAR_Sun = APAR_Sun * APAR_CONVERSION
    APAR_Sh  = APAR_Sh  * APAR_CONVERSION

    # ---- Vcmax25 canopy integration via nitrogen extinction profile ----
    # (Sellers 1985 / DifferBESS: exponential N profile with extinction kn)
    Vcmax25_C3Sun, Vcmax25_C3Sh, Vcmax25_C4Sun, Vcmax25_C4Sh = _vcmax_sun_shade(
        LAI, CI, kn, kb, Vcmax25_C3_leaf, Vcmax25_C4_leaf)

    # ---- Night / bare soil guard ----
    zero = jnp.zeros_like(LAI)
    APAR_Sun      = jnp.where(LAI > 0, APAR_Sun,      zero)
    APAR_Sh       = jnp.where(LAI > 0, APAR_Sh,       zero)
    ASW_Sun       = jnp.where(LAI > 0, ASW_Sun,        zero)
    ASW_Sh        = jnp.where(LAI > 0, ASW_Sh,         zero)
    Vcmax25_C3Sun = jnp.where(LAI > 0, Vcmax25_C3Sun,  zero)
    Vcmax25_C3Sh  = jnp.where(LAI > 0, Vcmax25_C3Sh,   zero)
    Vcmax25_C4Sun = jnp.where(LAI > 0, Vcmax25_C4Sun,  zero)
    Vcmax25_C4Sh  = jnp.where(LAI > 0, Vcmax25_C4Sh,   zero)

    # Night guard: when direct-beam radiation is small, the two-stream
    # quadrature still returns a non-zero fSun (~1/ngauss for the first
    # Gauss point) that would make ``Rb_Sun = rb / (LAI · fSun)``
    # artificially finite and let the canopy closure assign spurious
    # temperatures to a negligible sunlit leaf fraction at night.  Ramp
    # fSun smoothly to 0 via a tanh weight centred at
    # ``sw_dir = 30 W/m²`` with half-width 20 W/m².  The wide transition
    # (sw_dir ∈ [0, 60]) is intentional: with a 30-min model timestep
    # the dusk forcing ``sw_dir`` typically drops from O(50) to 0 in one
    # step, so a narrow transition would still produce a kink at the
    # first night step.  By the time sw_dir > 60 the day_weight is ~1
    # and the sunlit fraction is fully active.
    fSun = fSun * _day_weight(PAR_dir, NIR_dir)

    return CanopySWOutput(
        fSun=fSun,
        APAR_Sun=APAR_Sun,
        APAR_Sh=APAR_Sh,
        ASW_Sun=ASW_Sun,
        ASW_Sh=ASW_Sh,
        ASW_Soil=ASW_Soil,
        Vcmax25_C3Sun=Vcmax25_C3Sun,
        Vcmax25_C3Sh=Vcmax25_C3Sh,
        Vcmax25_C4Sun=Vcmax25_C4Sun,
        Vcmax25_C4Sh=Vcmax25_C4Sh,
    )


# ---------------------------------------------------------------------------
# Sellers (1985) analytic two-stream with CLM5 leaf optics (sw_scheme="two_stream")
# ---------------------------------------------------------------------------
# Transcribed from DifferBESS ``process/CanopyShortwaveRadiationTwoStream.py`` and
# ``process/canopy_geometry.py`` (v10 ``two_stream_shared``; checkout bd38955c7b
# working tree, file md5 89755866fd49ead196440691f2818cac), the form of the CLM5
# Tech Note eqs 2.3.3-2.3.14.  Per band and incidence (beam, diffuse) the diffuse
# up/down fluxes are solved analytically with the soil as the lower boundary; the
# sunlit leaves take the unscattered beam plus a CI-weighted share of the diffuse
# absorption; the three absorbed parts are then rescaled to the MODIS-anchored
# total (1 - ALB) I, as upstream does.  Numeric guards kept exactly as upstream
# (documented departures from the closed form): K nudged by _TS_K_NUDGE off the
# K = h removable singularity, the h -> K series of the cross integral, the
# omega*beta and leaf-area floors, the SZA > 89 deg night extinction, the
# rescale skipped below _TS_FLUX_EPS, LAI <= 0 zeroing.  Departure: at LAI <= 0
# the soil takes the whole absorbed total (upstream discards the leaf share of
# the floored solve, ~1e-4 of (1 - ALB) I).  RULE 5 KNOWN DIFFERENCE: upstream's
# hard clip of the sunlit fraction to [0, canopy absorbed] is smoothed in ratio
# space (sunlit / canopy absorbed clipped to [0, 1] by smooth_max_c1 /
# smooth_min_c1, exact outside a band of ``clip_width``); ``clip_width = 0``
# recovers the reference.  At the default 0.01 the sunlit absorbed SW differs
# from the reference only where that ratio is within 0.005 of 1 (sparse canopies:
# per-case gaps in tests/land/unit/test_canopy_two_stream_sw.py); invariants
# kept: 0 <= sunlit <= canopy absorbed, sunlit + shaded = canopy absorbed.
# KNOWN DIFFERENCE (UV): upstream rescales the UV band to (1 - ALB_VIS) UV; here
# to (1 - _RHO_UV) UV, the UV reflectance broadband_albedo reports to the
# atmosphere, so absorbed SW = (1 - broadband_albedo) SW holds for this scheme
# too.  Size 0.02 (ALB_VIS - 0.05) SW (~0-1 W m-2).
# Not ported (separate upstream differences): its PFT-geometry Vcmax split (ours
# kept), its longwave k_d, its per-site soil-albedo inversion.
_TS_NIGHT_SZA = 89.0          # deg; beyond it the beam extinction is _TS_NIGHT_K
_TS_NIGHT_K = 50.0
_TS_SIGMA_GUARD = 1e-4        # |sigma| below which K is nudged off K = h
_TS_K_NUDGE = 1e-3            # relative nudge of K at that singularity
_TS_HK_GUARD = 1e-3           # |h - K| below which the cross integral uses its series
_TS_FLUX_EPS = 1e-9           # absorbed band total below which no rescale is applied
_TS_OMEGA_BETA_MIN = 1e-6     # floor on the diffuse upscatter omega*beta
_TS_L_MIN = 1e-4              # leaf-area floor inside the solver
_TS_UV_LEAF_SCATTERING = 0.05  # UV leaf scattering (absorptance 0.95), split rho = tau
# Ross-Goudriaan projection G(mu) = phi1 + phi2 mu (CLM eqs 2.3.3-2.3.4).
_TS_PHI1_A = 0.633
_TS_PHI1_B = 0.33
_TS_PHI2_A = 0.877
# Diffuse extinction k_d(chi_L): exp fit to the uniform-sky transmission through
# black leaves over LAI 0-5 (DifferBESS canopy_geometry._KD_CHI / _KD_VAL).
_TS_KD_CHI = (-0.6, -0.5, -0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
_TS_KD_VAL = (0.6500, 0.6640, 0.6815, 0.7020, 0.7240, 0.7485, 0.7735, 0.7990,
              0.8245, 0.8475, 0.8675, 0.8805, 0.8775)
_TS_CHI_L_RANGE = (-0.34, 0.6)


class TwoStreamLeafOptics(NamedTuple):
    """Per-column leaf optics and leaf-angle geometry of the two-stream scheme."""
    rho_vis: jax.Array
    tau_vis: jax.Array
    rho_nir: jax.Array
    tau_nir: jax.Array
    phi1: jax.Array
    phi2: jax.Array
    k_d: jax.Array
    cos2_theta: jax.Array


def _ts_geometry(chi_l: float) -> tuple[float, float, float, float]:
    """(phi1, phi2, k_d, cos^2 theta_bar) of a leaf-angle index chi_L (host floats)."""
    if not _TS_CHI_L_RANGE[0] <= chi_l <= _TS_CHI_L_RANGE[1]:
        raise ValueError(f"chi_L = {chi_l} outside {_TS_CHI_L_RANGE}")
    phi1 = 0.5 - _TS_PHI1_A * chi_l - _TS_PHI1_B * chi_l ** 2
    phi2 = _TS_PHI2_A * (1.0 - 2.0 * phi1)
    k_d = float(np.interp(chi_l, _TS_KD_CHI, _TS_KD_VAL))
    return phi1, phi2, k_d, ((1.0 + chi_l) / 2.0) ** 2


def two_stream_leaf_optics(pft: str) -> dict[str, float]:
    """``leaf_*`` CanopyLandParams values of a PFT (CLM5 optics, PFT_LEAF_OPTICS);
    a mixture class mixes optics and geometry by leaf-area share (upstream
    ``leaf_optics_for_pft``).  Raises on a PFT with no row."""
    from legoesm.land.canopy.config import PFT_LEAF_OPTICS, PFT_LEAF_OPTICS_MIXTURE
    if pft in PFT_LEAF_OPTICS_MIXTURE:
        tree, grass, w = PFT_LEAF_OPTICS_MIXTURE[pft]
        parts = [(w, PFT_LEAF_OPTICS[tree]), (1.0 - w, PFT_LEAF_OPTICS[grass])]
    elif pft in PFT_LEAF_OPTICS:
        parts = [(1.0, PFT_LEAF_OPTICS[pft])]
    else:
        raise ValueError(f"no two-stream leaf optics for PFT {pft!r}; "
                         f"PFT_LEAF_OPTICS has {sorted(PFT_LEAF_OPTICS)}")
    vals = [sum(wi * (row[:4] + _ts_geometry(row[4]))[k] for wi, row in parts) for k in range(8)]
    return dict(zip(("leaf_rho_vis", "leaf_tau_vis", "leaf_rho_nir", "leaf_tau_nir",
                     "leaf_phi1", "leaf_phi2", "leaf_kd", "leaf_cos2_theta"), vals))


def _ts_beam_extinction(SZA, phi1, phi2):
    """K = G(mu)/mu, mu = cos(min(SZA, 89 deg)); _TS_NIGHT_K beyond 89 deg."""
    mu = jnp.cos(jnp.radians(jnp.minimum(SZA, _TS_NIGHT_SZA)))
    return jnp.where(SZA > _TS_NIGHT_SZA, _TS_NIGHT_K, (phi1 + phi2 * mu) / mu)


def _ts_single_scattering_albedo(mu, phi1, phi2):
    """a_s(mu)/omega of CLM eq. 2.3.14 for the Ross-Goudriaan G (unit omega)."""
    G = phi1 + phi2 * mu
    return (0.5 * G / (mu * phi2 + G)
            * (1.0 - (mu * phi1 / (mu * phi2 + G)) * jnp.log((mu * phi1 + mu * phi2 + G) / (mu * phi1))))


def _ts_fractions(SZA, L, rho, tau, alb_soil, optics, w_sun, clip_width):
    """Fractions of a unit incident flux absorbed by sunlit leaves, shaded leaves
    and the soil, for beam ('b') and diffuse ('d') incidence."""
    phi1, phi2 = optics.phi1, optics.phi2
    mu = jnp.cos(jnp.radians(jnp.minimum(SZA, _TS_NIGHT_SZA)))
    omega = rho + tau
    mubar = 1.0 / optics.k_d
    omega_beta = 0.5 * (rho + tau + (rho - tau) * optics.cos2_theta)   # CLM eq. 2.3.11
    b = 1.0 - omega + omega_beta
    c = jnp.maximum(omega_beta, _TS_OMEGA_BETA_MIN)
    h = jnp.sqrt(b * b - c * c) / mubar
    K = _ts_beam_extinction(SZA, phi1, phi2)
    sigma = (mubar * K) ** 2 + c * c - b * b
    K = jnp.where(jnp.abs(sigma) < _TS_SIGMA_GUARD, K * (1.0 + _TS_K_NUDGE), K)
    sigma = (mubar * K) ** 2 + c * c - b * b
    beta0 = (1.0 + mubar * K) / (mubar * K) * _ts_single_scattering_albedo(mu, phi1, phi2)
    d = omega * mubar * K * beta0
    f = omega * mubar * K * (1.0 - beta0)
    vm = (b + mubar * h) / c
    vp = (b - mubar * h) / c
    eL = jnp.exp(-h * L)
    eK = jnp.exp(-K * L)
    hk = h - K
    near = jnp.abs(hk) < _TS_HK_GUARD
    cross = jnp.where(near, L * eK * (1.0 - 0.5 * hk * L), (eK - eL) / jnp.where(near, 1.0, hk))
    out = {}
    for kind in ("b", "d"):
        if kind == "b":
            p1 = (d * (mubar * K - b) - c * f) / sigma
            p2 = (-f * (b + mubar * K) - c * d) / sigma
            I0, Tb, c0 = 0.0, eK, K * (p2 - p1) + omega * K
        else:
            p1 = p2 = jnp.zeros_like(K)
            I0, Tb, c0 = 1.0, jnp.zeros_like(K), jnp.zeros_like(K)
        a11, a12, r1 = vm, vp * eL, I0 - p2
        a21, a22 = eL * (1.0 - alb_soil * vm), 1.0 - alb_soil * vp
        r2 = alb_soil * (p2 * eK + Tb) - p1 * eK
        det = a11 * a22 - a12 * a21
        A = (r1 * a22 - a12 * r2) / det
        B = (a11 * r2 - a21 * r1) / det
        albedo = p1 + A + B * eL
        I_dn_L = p2 * eK + A * vm * eL + B * vp
        abs_soil = (1.0 - alb_soil) * (I_dn_L + Tb)
        abs_veg = 1.0 - albedo - abs_soil
        sun_diffuse = (c0 * (1.0 - eK * eK) / (2.0 * K)
                       + h * A * (vm - 1.0) * (1.0 - eK * eL) / (K + h)
                       - h * B * (vp - 1.0) * cross)
        beam_sun = (1.0 - omega) * (1.0 - eK) if kind == "b" else 0.0
        # Upstream: clip(raw, 0, abs_veg).  Smoothed in RATIO space so the result
        # stays in [0, abs_veg] exactly (the bands at 0 and 1 cannot overlap) and
        # the gap scales with abs_veg; clip_width = 0 is the hard clip.
        pos = abs_veg > 0.0
        ratio = jnp.where(pos, (beam_sun + w_sun * sun_diffuse) / jnp.where(pos, abs_veg, 1.0), 0.0)
        ratio = smooth_min_c1(smooth_max_c1(ratio, 0.0, clip_width), 1.0, clip_width)
        abs_sun = abs_veg * ratio
        out[kind] = (abs_sun, abs_veg - abs_sun, abs_soil, albedo)
    return out


def _ts_band(I_dir, I_dif, SZA, L, rho, tau, alb_soil, alb_modis, optics, w_sun, clip_width):
    """Absorbed sunlit / shaded / soil flux of one band, rescaled to (1 - alb_modis) I."""
    I_dir = jnp.maximum(I_dir, 0.0)
    I_dif = jnp.maximum(I_dif, 0.0)
    fr = _ts_fractions(SZA, L, rho, tau, alb_soil, optics, w_sun, clip_width)
    sun, sh, soil = (I_dir * fr["b"][i] + I_dif * fr["d"][i] for i in range(3))
    total = sun + sh + soil
    target = (1.0 - alb_modis) * (I_dir + I_dif)
    nz = total > _TS_FLUX_EPS
    scale = jnp.where(nz, target / jnp.where(nz, total, 1.0), 1.0)
    return sun * scale, sh * scale, soil * scale


@functools.partial(jax.jit, static_argnames=("clip_width",))
def canopy_shortwave_two_stream(
    PAR_dir: jax.Array,
    PAR_diff: jax.Array,
    NIR_dir: jax.Array,
    NIR_diff: jax.Array,
    UV: jax.Array,
    SZA: jax.Array,
    LAI: jax.Array,
    CI: jax.Array,
    ALB_VIS: jax.Array,
    ALB_NIR: jax.Array,
    Vcmax25_C3_leaf: jax.Array,
    Vcmax25_C4_leaf: jax.Array,
    kn: jax.Array,
    optics: TwoStreamLeafOptics,
    clip_width: float,
) -> CanopySWOutput:
    """Two-leaf shortwave partition by the Sellers two-stream (see block comment).

    Same inputs and outputs as :func:`canopy_shortwave_rt` plus the per-column
    leaf ``optics``.  Soil lower boundary 0.15 vis / 0.30 nir (upstream
    DEFAULT_SOIL_ALBEDO; the values the Ryu scheme also uses).  fSun is the
    clumped sunlit fraction with the PFT beam extinction, times the same dusk
    ramp as the Ryu scheme; the Vcmax25 split is the Ryu one (spherical kb).
    """
    L = jnp.maximum(LAI * CI, _TS_L_MIN)
    w_sun = CI
    P = _ts_band(PAR_dir, PAR_diff, SZA, L, optics.rho_vis, optics.tau_vis, _RHO_PAR_SOIL,
                 ALB_VIS, optics, w_sun, clip_width)
    N = _ts_band(NIR_dir, NIR_diff, SZA, L, optics.rho_nir, optics.tau_nir, _RHO_NIR_SOIL,
                 ALB_NIR, optics, w_sun, clip_width)
    UV_dir = UV * PAR_dir / (PAR_dir + PAR_diff + 1e-5)   # coeff-ok: /0 guard, as the Ryu scheme
    uv_half = _TS_UV_LEAF_SCATTERING / 2.0
    # UV total = (1 - _RHO_UV) UV, the reflectance broadband_albedo exports for
    # both schemes (upstream rescales UV with ALB_VIS; known difference).
    U = _ts_band(UV_dir, UV - UV_dir, SZA, L, uv_half, uv_half, _RHO_PAR_SOIL,
                 jnp.full_like(ALB_VIS, _RHO_UV), optics, w_sun, clip_width)
    zero = jnp.zeros_like(LAI)
    leafy = LAI > 0
    ASW_Sun = jnp.where(leafy, P[0] + N[0] + U[0], zero)
    ASW_Sh = jnp.where(leafy, P[1] + N[1] + U[1], zero)
    # LAI <= 0: the solver ran on the L floor; the soil takes the whole absorbed
    # total so absorbed SW = (1 - ALB) I (upstream discards the leaf share there).
    ASW_Soil = jnp.where(leafy, P[2] + N[2] + U[2], sum(P) + sum(N) + sum(U))
    APAR_Sun = jnp.where(leafy, P[0] * APAR_CONVERSION, zero)
    APAR_Sh = jnp.where(leafy, P[1] * APAR_CONVERSION, zero)

    K = _ts_beam_extinction(SZA, optics.phi1, optics.phi2)
    fSun = jnp.where(leafy, jnp.clip((1.0 / K) * (1.0 - jnp.exp(-K * LAI * CI))
                                     / jnp.where(leafy, LAI, 1.0), 0.0, 1.0), zero)
    fSun = fSun * _day_weight(PAR_dir, NIR_dir)

    cos_sza = jnp.cos(jnp.radians(SZA))
    night = SZA > 89.0   # coeff-ok: night mask, as the Ryu scheme
    kb = jnp.where(night, 50.0, _KB_BEAM / jnp.where(night, 0.01, cos_sza))   # coeff-ok: Ryu night sentinel
    v3s, v3h, v4s, v4h = _vcmax_sun_shade(LAI, CI, kn, kb, Vcmax25_C3_leaf, Vcmax25_C4_leaf)
    return CanopySWOutput(
        fSun=fSun, APAR_Sun=APAR_Sun, APAR_Sh=APAR_Sh,
        ASW_Sun=ASW_Sun, ASW_Sh=ASW_Sh, ASW_Soil=ASW_Soil,
        Vcmax25_C3Sun=jnp.where(leafy, v3s, zero), Vcmax25_C3Sh=jnp.where(leafy, v3h, zero),
        Vcmax25_C4Sun=jnp.where(leafy, v4s, zero), Vcmax25_C4Sh=jnp.where(leafy, v4h, zero),
    )


# ---------------------------------------------------------------------------
# CLM5 big-leaf two-stream column albedo (canopy over a snowy ground)
# ---------------------------------------------------------------------------
# CTSM SurfaceAlbedoMod.F90 TwoStream (preamble, albedo, the light absorbed by
# sunlit leaves, shaded leaves and ground for one big leaf, nlevcan = 1) and
# clm_varcon.F90 (intercepted-snow optics).  The absorbed parts are read by
# sw_scheme="clm5" only (:func:`clm5_canopy_light`).
_CLM_CHIL_MIN = -0.4         # xl clip range (SurfaceAlbedoMod 1323)
_CLM_CHIL_MAX = 0.6
_CLM_CHIL_ZERO = 0.01        # |chil| <= 0.01 -> 0.01 (1324)
_CLM_PHI1_A = 0.633          # phi1 = 0.5 - 0.633 chil - 0.330 chil^2 (1325)
_CLM_PHI1_B = 0.330
_CLM_PHI2_A = 0.877          # phi2 = 0.877 (1 - 2 phi1) (1326)
_CLM_COSZ_MIN = 0.001        # cosz floor (1322)
_CLM_TEMP0_MIN = 1.0e-6      # temp0 floor, bugzilla 2431 (1334)
_CLM_EXP_MAX = 40.0          # optical-depth cap in exp(-t) (1428-1430)
_CLM_MPE = 1.0e-6            # rho/tau and weight floors (823-831)
_CLM_OMEGA_SNOW = (0.8, 0.4)  # omegas(vis, nir), clm_varcon 207-208
_CLM_BETA_SNOW = 0.5         # betads = betais, clm_varcon 205-206
_CLM_LEAF_N_DECAY = 0.30     # extkn, nitrogen (capacity) decay per unit of leaf area above
# CLM5 counts bare ground 0, trees 1-8, shrubs 9-11, C3 grasses 12-13, C4 grass 14, crops from 15.
_CLM_FIRST_TOP_CAPACITY = 14 # C4 grass and crops: capacity at the canopy top; LUNA's types before it


def _clm5_chil(xl):
    """Leaf orientation index as CLM5 limits it."""
    chil = jnp.clip(xl, _CLM_CHIL_MIN, _CLM_CHIL_MAX)
    return jnp.where(jnp.abs(chil) <= _CLM_CHIL_ZERO, _CLM_CHIL_ZERO, chil)


def _clm5_leaf_angle(xl):
    """``(phi1, phi2)``: leaves and stems project ``phi1 + phi2 cos Z`` of their area."""
    chil = _clm5_chil(xl)
    phi1 = 0.5 - _CLM_PHI1_A * chil - _CLM_PHI1_B * chil * chil
    return phi1, _CLM_PHI2_A * (1.0 - 2.0 * phi1)


def clm5_two_stream_albedo(*args, **kwargs):
    """``(albd, albi)``: direct-beam and diffuse column albedo of
    :func:`clm5_two_stream` (same arguments)."""
    beam, diffuse = clm5_two_stream(*args, **kwargs)
    return beam[0], diffuse[0]


def clm5_two_stream(vai, f_leaf, rhol, taul, rhos, taus, xl, cosz,
                    alb_ground, fcansno=0.0, omega_snow=0.0):
    """CLM5 big-leaf two-stream of a canopy over a ground of albedo ``alb_ground``
    for ONE waveband.  Returns ``(beam, diffuse)``: of a unit of direct light and of
    diffuse light the shares ``(reflected, absorbed by the sunlit leaves and stems, by
    the shaded ones, by the ground)``; each four sum to 1.

    ``vai`` = exposed elai + esai, ``f_leaf`` = elai / vai (CLM ``wl``), the
    leaf/stem reflectance and transmittance of that band, ``xl`` the leaf
    orientation index, ``fcansno`` the snow-covered canopy fraction with
    ``omega_snow`` its scattering (``_CLM_OMEGA_SNOW``).  Where ``vai <= 0`` the
    canopy is absent and the column albedo IS the ground albedo (CLM's
    non-vegetated filter).  Same ground albedo for beam and diffuse (the model
    carries one per band)."""
    veg = vai > 0.0
    vai_s = jnp.where(veg, vai, 1.0)          # keep the masked branch finite
    ws = 1.0 - f_leaf
    rho = jnp.maximum(rhol * f_leaf + rhos * ws, _CLM_MPE)
    tau = jnp.maximum(taul * f_leaf + taus * ws, _CLM_MPE)
    cz = jnp.maximum(cosz, _CLM_COSZ_MIN)
    chil = _clm5_chil(xl)
    phi1, phi2 = _clm5_leaf_angle(xl)
    gdir = phi1 + phi2 * cz
    ext = gdir / cz
    avmu = (1.0 - phi1 / phi2 * jnp.log((phi1 + phi2) / phi1)) / phi2
    temp0 = jnp.maximum(gdir + phi2 * cz, _CLM_TEMP0_MIN)
    temp1 = phi1 * cz
    temp2 = 1.0 - temp1 / temp0 * jnp.log((temp1 + temp0) / temp1)
    # Leaf/stem single-scattering parameters (1381-1385).
    omegal = rho + tau
    asu = 0.5 * omegal * gdir / temp0 * temp2
    betadl = (1.0 + avmu * ext) / (omegal * avmu * ext) * asu
    betail = 0.5 * ((rho + tau) + (rho - tau) * ((1.0 + chil) / 2.0) ** 2) / omegal
    # Intercepted-snow adjustment (1396-1398).
    om = (1.0 - fcansno) * omegal + fcansno * omega_snow
    betad = ((1.0 - fcansno) * omegal * betadl
             + fcansno * omega_snow * _CLM_BETA_SNOW) / om
    betai = ((1.0 - fcansno) * omegal * betail
             + fcansno * omega_snow * _CLM_BETA_SNOW) / om
    # Common terms (1408-1420).
    b = 1.0 - om + om * betai
    c1 = om * betai
    h = jnp.sqrt(b * b - c1 * c1) / avmu
    # K = h is a removable singularity (CLM5 leaves it unguarded): step off it, just as far as
    # keeps the slopes accurate too (round-off grows with 1 / gap^2 there), and keep the
    # derivative with sun height.
    gap = jnp.asarray(jnp.finfo(h.dtype).eps ** (1.0 / 3.0), h.dtype)
    ext = ext + jax.lax.stop_gradient(
        jnp.where(jnp.abs(ext - h) < gap * h, h * (1.0 + gap) - ext, 0.0))
    t0 = avmu * ext
    d = t0 * om * betad
    f = t0 * om * (1.0 - betad)
    sigma = t0 * t0 - (b * b - c1 * c1)
    p1 = b + avmu * h
    p2 = b - avmu * h
    p3 = b + t0
    p4 = b - t0
    s1 = jnp.exp(-jnp.minimum(h * vai_s, _CLM_EXP_MAX))
    s2 = jnp.exp(-jnp.minimum(ext * vai_s, _CLM_EXP_MAX))
    # Direct beam (1434-1462).
    # Floored divisor: alb_ground = 0 would make u1 infinite and, through the
    # jnp.where below, NaN the gradient even where the canopy is absent.
    u1 = b - c1 / jnp.maximum(alb_ground, _CLM_MPE)
    tmp2 = u1 - avmu * h
    tmp3 = u1 + avmu * h
    d1 = p1 * tmp2 / s1 - p2 * tmp3 * s1
    h1 = -d * p4 - c1 * f
    tmp6 = d - h1 * p3 / sigma
    tmp7 = (d - c1 - h1 / sigma * (u1 + t0)) * s2
    h2 = (tmp6 * tmp2 / s1 - p2 * tmp7) / d1
    h3 = -(tmp6 * tmp3 * s1 - p1 * tmp7) / d1
    albd = h1 / sigma + h2 + h3
    # Diffuse (1480-1510): same u1 since the ground albedo is shared.
    h7 = (c1 * tmp2) / (d1 * s1)
    h8 = (-c1 * tmp3 * s1) / d1
    albi = h7 + h8
    # Down-scattered light at the ground and the sunlit leaves' share.
    u2 = b - c1 * alb_ground
    u3 = f + c1 * alb_ground
    tmp4 = u2 + avmu * h
    tmp5 = u2 - avmu * h
    d2 = tmp4 / s1 - tmp5 * s1
    h4 = -f * p3 - c1 * d
    tmp8 = h4 / sigma
    tmp9 = (u3 - tmp8 * (u2 - t0)) * s2
    h5 = -(tmp8 * tmp4 / s1 + tmp9) / d2
    h6 = (tmp8 * tmp5 * s1 + tmp9) / d2
    h9 = tmp4 / (d2 * s1)
    h10 = (-tmp5 * s1) / d2
    beam = (1.0 - s2 * s2) / (2.0 * ext)
    down, up = (1.0 - s2 * s1) / (ext + h), (1.0 - s2 / s1) / (ext - h)
    sun_d = (1.0 - om) * (1.0 - s2 + (
        (h1 + h4) / sigma * beam + (h2 + h5) * down + (h3 + h6) * up) / avmu)
    sun_i = (1.0 - om) / avmu * ((h7 + h9) * down + (h8 + h10) * up)
    ground_d = (1.0 - alb_ground) * (s2 + h4 * s2 / sigma + h5 * s1 + h6 / s1)
    ground_i = (1.0 - alb_ground) * (h9 * s1 + h10 / s1)

    def shares(albedo, sun, ground):
        albedo, sun = jnp.where(veg, albedo, alb_ground), jnp.where(veg, sun, 0.0)
        ground = jnp.where(veg, ground, 1.0 - alb_ground)
        return albedo, sun, jnp.where(veg, 1.0 - albedo - ground - sun, 0.0), ground

    return shares(albd, sun_d, ground_d), shares(albi, sun_i, ground_i)


class CanopyLight(NamedTuple):
    """Sunlight in a canopy as CLM5 divides it (:func:`clm5_canopy_light`)."""
    fSun: jax.Array       # sunlit fraction of the leaves and stems [-]
    par_sun: jax.Array    # visible light absorbed by sunlit leaves and stems [W m-2 ground]
    par_sha: jax.Array    # ... by shaded ones
    sw_sun: jax.Array     # all sunlight absorbed by sunlit leaves and stems [W m-2 ground]
    sw_sha: jax.Array     # ... by shaded ones
    sw_ground: jax.Array  # ... by the ground
    leaf_sun: jax.Array   # sunlit leaf area times its capacity over the plant type's [m2 m-2]
    leaf_sha: jax.Array   # shaded leaf area, likewise


def clm5_canopy_light(sw_down, cos_zenith, alb_vis, alb_nir, ground, share, elai, esai,
                      pft_index, fcansno=0.0):
    """Divide the sunlight a column absorbs between the sunlit leaves, the shaded leaves
    and the ground of its plant types, as CLM5 (SurfaceAlbedoMod TwoStream,
    SurfaceRadiationMod): no clumping, the ground's own brightness ``ground`` = (visible,
    near infrared) under the plants, the leaf and stem area ``elai``, ``esai`` that stands
    above the snow.  ``share``, ``elai``, ``esai``, ``pft_index``: ``(ncol, n)``; the
    rest ``(ncol,)``.  Returns a :class:`CanopyLight` of ``(ncol, n)`` arrays.

    The area mean over the types absorbs exactly ``(1 - alb) S`` in each band: one factor
    per band and column takes up what the light of the step (sun height, diffuse share)
    changed since the albedo was handed to the radiation.  The visible band holds the
    ultraviolet, as :func:`broadband_albedo` reports it for this scheme.

    A leaf's capacity falls with the leaf area above it.  CLM5's plant constants
    (``CanopyConfig.plant_constants = "clm5"``) hold it for the canopy top (C4 grass and
    crops) or, where its nitrogen scheme predicts it, for the mean sunlit leaf."""
    par_dir, par_dif, nir_dir, nir_dif, _ = split_sw_components(sw_down, cos_zenith)
    par_dir, par_dif = (x * (_visible_and_ultraviolet("clm5")[0] / _PAR_FRACTION)
                        for x in (par_dir, par_dif))
    col = lambda x: jnp.broadcast_to(x, sw_down.shape)[:, None]
    vai = elai + esai
    kinds = jnp.clip(jnp.round(pft_index).astype(jnp.int32), 0, _N_CLM_PFT - 1)
    parts = []     # of what a band leaves in the column: sunlit leaves, shaded leaves, ground
    for band, (s_dir, s_dif) in enumerate(((par_dir, par_dif), (nir_dir, nir_dif))):
        xl, optics = _leaf_optics(kinds, band)
        beam, diffuse = clm5_two_stream(
            vai, elai / jnp.maximum(vai, _CLM_MPE), *optics, xl, col(cos_zenith),
            col(ground[band]), col(fcansno), _CLM_OMEGA_SNOW[band])
        lit = s_dir + s_dif > 0.0
        f_dif = col(jnp.where(lit, s_dif / jnp.where(lit, s_dir + s_dif, 1.0), 1.0))
        own = [(1.0 - f_dif) * d + f_dif * i for d, i in zip(beam[1:], diffuse[1:])]
        total = col(jnp.sum(share * sum(own), axis=1))
        some = total > 0.0           # else all is reflected; the ground takes any remainder
        parts.append([jnp.where(some, x / jnp.where(some, total, 1.0), rest)
                      for x, rest in zip(own, (0.0, 0.0, 1.0))])
    in_vis, in_nir = (1.0 - alb_vis) * (par_dir + par_dif), (1.0 - alb_nir) * (nir_dir + nir_dif)
    visible = [col(in_vis) * p for p in parts[0]]
    sun, sha, soil = (v + col(in_nir) * n for v, n in zip(visible, parts[1]))
    phi1, phi2 = _clm5_leaf_angle(xl)
    cz = jnp.maximum(col(cos_zenith), _CLM_COSZ_MIN)
    depth = jnp.minimum((phi1 + phi2 * cz) / cz * vai, _CLM_EXP_MAX)
    f_sun = _decay_mean(depth)
    decay = _CLM_LEAF_N_DECAY * elai
    top_sun = _decay_mean(decay + depth * elai / jnp.maximum(vai, _CLM_MPE))
    per_leaf = elai * jnp.where(kinds < _CLM_FIRST_TOP_CAPACITY, f_sun / top_sun, 1.0)
    return CanopyLight(
        fSun=jnp.where(vai > 0.0, f_sun, 0.0),
        par_sun=visible[0], par_sha=visible[1], sw_sun=sun, sw_sha=sha, sw_ground=soil,
        leaf_sun=per_leaf * top_sun, leaf_sha=per_leaf * (_decay_mean(decay) - top_sun))


# --- CLM5 snow burial of short vegetation (SatellitePhenologyMod.F90 173-188) ---
_CLM_TALL_PFT_MAX = 11       # nbrdlf_dcd_brl_shrub: PFTs 1..11 use the hbot..htop rule
_CLM_SHORT_BEND = 0.8        # grass/crop burial height = 0.8 htop (20% bending)
_CLM_SHORT_HMIN = 0.05       # floor on that burial height [m]
_CLM_VAI_CUT = 0.05          # elai, esai < 0.05 -> 0
_N_CLM_PFT = 17              # natural PFTs 0..16 (surfdata npft, CLM5 order)


def _clm5_pft_optics():
    """Guarded front end of :func:`_clm5_pft_optics_cached`: the tower-site
    override switch is checked on EVERY call, not only when the cache fills."""
    from legoesm.land.canopy.clm_ml_backend.multilayer_canopy import MLclm_varctl
    if MLclm_varctl.pftcon_val != 0:
        raise ValueError("canopy snow albedo needs the CLM default PFT optics; "
                         "pftcon_val is set to a tower-site override")
    return _clm5_pft_optics_cached()


@functools.lru_cache(maxsize=1)
def _clm5_pft_optics_cached():
    """CLM5 default per-PFT leaf/stem optics, rows 0..16, columns (vis, nir):
    ``(xl, rhol, taul, rhos, taus)`` from the repo's port of CLM pftconMod, as
    host NumPy arrays (built eagerly even when first called inside a jit trace,
    so the cache never holds a tracer)."""
    from legoesm.land.canopy.clm_ml_backend.clm_src_main import pftconMod as _pc
    from legoesm.land.canopy.clm_ml_backend.clm_src_main.clm_varpar import inir, ivis
    with jax.ensure_compile_time_eval():
        pc = _pc.InitRead(_pc.InitAllocate())
    from legoesm.land.surface_params import N_PFT_CLM5
    if N_PFT_CLM5 != _N_CLM_PFT:
        raise ValueError(f"surfdata PFT count {N_PFT_CLM5} != CLM5 optics rows {_N_CLM_PFT}")
    rows = slice(0, _N_CLM_PFT)
    two = lambda a: np.stack([np.asarray(a)[rows, ivis], np.asarray(a)[rows, inir]],
                             axis=-1)
    return (np.asarray(pc.xl)[rows], two(pc.rhol), two(pc.taul), two(pc.rhos),
            two(pc.taus))


def clm5_exposed_area(LAI, SAI, htop, hbot, pft_index, f_snow, snow_depth):
    """CLM5 leaf and stem area left exposed above the snow, ``(elai, esai)``
    (SatellitePhenologyMod.F90 173-188): trees and shrubs (PFT 1..11) are
    buried from ``hbot`` up to ``htop``; grasses and crops up to 0.8 ``htop``
    (20% bending, floor 0.05 m); the burial applies on the snow-covered
    fraction ``f_snow``; exposed areas below 0.05 are set to zero."""
    ip = jnp.clip(jnp.round(pft_index).astype(jnp.int32), 0, _N_CLM_PFT - 1)
    tall = (ip > 0) & (ip <= _CLM_TALL_PFT_MAX)
    ol = jnp.clip(snow_depth - hbot, 0.0, htop - hbot)
    fb_tall = 1.0 - ol / jnp.maximum(htop - hbot, 1e-6)
    hb = jnp.maximum(_CLM_SHORT_HMIN, _CLM_SHORT_BEND * htop)
    fb_short = 1.0 - jnp.clip(snow_depth, 0.0, hb) / hb
    fb = jnp.where(tall, fb_tall, fb_short)

    def _exposed(x):
        e = jnp.maximum(x * (1.0 - f_snow) + x * fb * f_snow, 0.0)
        return jnp.where(e < _CLM_VAI_CUT, 0.0, e)

    return _exposed(LAI), _exposed(SAI)


def canopy_masked_snow_albedo(alb_snowfree, alb_snowy, band, LAI, SAI, htop,
                              hbot, pft_index, f_snow, snow_depth, cosz,
                              f_diffuse, fcansno=0.0):
    """Column albedo of one band with the canopy hiding the snow (CLM5).

    DELTA form: the snow-free column albedo is left exactly as supplied and only
    the snow increment is passed through the canopy,

        alb = alb_snowfree + TS(elai, esai; alb_snowy) - TS(tlai, tsai; alb_snowfree)

    with TS the CLM5 two-stream column albedo (:func:`clm5_two_stream_albedo`)
    as the step's light sees it, ``f_diffuse * albi + (1 - f_diffuse) * albd``
    (beam albedo at ``cosz``; the model carries one albedo per band, and the
    canopy RT reflects that one value off both beam and diffuse light, so the
    blend makes the reflected total exact for this step's split), elai/esai the
    CLM5 snow-buried leaf/stem area and ``alb_snowy`` the ground albedo with
    snow already blended on (the unmasked model value).  No exposed plant area
    (none, or all of it buried) -> ``alb_snowy`` exactly; no snow ->
    ``alb_snowfree`` exactly.  ``band`` 0 =
    visible, 1 = near-infrared.  ``fcansno`` is the snow-covered canopy
    fraction of CLM5's intercepted canopy snow (snowveg_flag ON_RAD,
    SurfaceAlbedoMod.F90 1327-1331), applied to the snowy term only (the
    snow-free reference has no canopy snow by construction); 0 = bare
    branches."""
    column = canopy_column_albedo(alb_snowy, band, LAI, SAI, htop, hbot, pft_index,
                                  f_snow, snow_depth, cosz, f_diffuse, fcansno)
    elai, esai = clm5_exposed_area(LAI, SAI, htop, hbot, pft_index, f_snow,
                                   snow_depth)
    tlai = jnp.where(LAI < _CLM_VAI_CUT, 0.0, LAI)
    tsai = jnp.where(SAI < _CLM_VAI_CUT, 0.0, SAI)
    # Parenthesised so a zero increment returns alb_snowfree bit-exactly.  No
    # EXPOSED plant area (none at all, or all buried) returns alb_snowy
    # bit-exactly, the unmasked model value: CTSM puts elai + esai = 0 in its
    # non-vegetated albedo filter (SurfaceAlbedoMod 805-814).
    masked = alb_snowfree + (column - _light_mean_two_stream(
        tlai, tsai, alb_snowfree, band, pft_index, cosz, f_diffuse))
    return jnp.where(elai + esai > 0.0, masked, alb_snowy)


def _light_mean_two_stream(lai, sai, ground, band, pft_index, cosz, f_diffuse,
                           fcansno=0.0):
    """CLM5 two-stream column albedo of one band for the step's mix of beam and
    diffuse light, with the leaf and stem optics of the plant type."""
    xl, optics = _leaf_optics(
        jnp.clip(jnp.round(pft_index).astype(jnp.int32), 0, _N_CLM_PFT - 1), band)
    vai = lai + sai
    albd, albi = clm5_two_stream_albedo(
        vai, lai / jnp.maximum(vai, _CLM_MPE), *optics, xl, cosz, ground,
        fcansno=fcansno, omega_snow=_CLM_OMEGA_SNOW[band])
    return f_diffuse * albi + (1.0 - f_diffuse) * albd


def _leaf_optics(kinds, band):
    """``(xl, (rhol, taul, rhos, taus))`` of the plant types ``kinds`` in one band."""
    xl, *optics = (jnp.asarray(t) for t in _clm5_pft_optics())
    return xl[kinds], tuple(o[kinds, band] for o in optics)


def canopy_column_albedo(ground, band, LAI, SAI, htop, hbot, pft_index, f_snow,
                         snow_depth, cosz, f_diffuse, fcansno=0.0):
    """CLM5's column albedo of one band: the two-stream of the leaves and stems
    that show above the snow over ``ground`` (soil and snow); ``ground`` itself,
    bit for bit, where none does.  Arguments as in
    :func:`canopy_masked_snow_albedo`.  Known difference: ``cosz`` and
    ``f_diffuse`` are those of the step that exports the albedo, CLM's those of
    the coming radiation call."""
    elai, esai = clm5_exposed_area(LAI, SAI, htop, hbot, pft_index, f_snow,
                                   snow_depth)
    return jnp.where(elai + esai > 0.0, _light_mean_two_stream(
        elai, esai, ground, band, pft_index, cosz, f_diffuse, fcansno), ground)


# ---------------------------------------------------------------------------
# Longwave radiative transfer
# ---------------------------------------------------------------------------

@jax.jit
def canopy_longwave_rt(
    LAI: jax.Array,
    CI: jax.Array,
    SZA: jax.Array,
    Ts: jax.Array,
    Tf_Sun: jax.Array,
    Tf_Sh: jax.Array,
    La: jax.Array,
    epsf: float | jax.Array,
    epss: float | jax.Array,
    kd: float | jax.Array = _KD_LW,
) -> CanopyLWOutput:
    """Absorbed longwave radiation by sunlit/shaded leaves and soil.

    Two-big-leaf longwave transfer with Beer-law extinction against the
    **effective LAI** ``L_eff = LAI * CI`` (clumping correction, consistent
    with the shortwave routine), following Ryu et al. (2011) / CABLE / CLM.

    Sunlit and shaded leaves absorb sky and soil longwave through separate
    depth-weighted two-stream kernels (``W_*_sky``, ``W_*_soil``) and emit
    with their own temperature.  By Kirchhoff / detailed balance the same
    kernels weight the canopy emission reaching the soil:

        canopy LW reaching soil = W_sun_soil * Lf_Sun + W_sh_soil * Lf_Sh

    which is exact (under the kd kernel) when ``Tf_Sun != Tf_Sh`` and reduces
    to the bulk ``W_tot * Lf`` form in the isothermal limit.  This replaces
    the earlier ``(1 - exp(-kd LAI)) (Ls + La - 2 Lf_Sh)`` shaded form, whose
    ``2 Lf_Sh`` self-emission term spuriously warmed shaded leaves when
    ``Tf_Sun > Tf_Sh`` over hot soil.  The canopy is always fully coupled to
    the soil (no decoupling option).

    Conservative gray-body emissivity (β = 1/2 isotropic leaf scatter): each
    surface ABSORBS ``eps * incident`` (Kirchhoff: absorptivity = emissivity)
    and REFLECTS ``(1 - eps)``.  The diffuse canopy stream splits into absorbed
    ``a_c = eps_f * W_tot``, back-scattered ``r_c = (1-eps_f) W_tot / 2`` and
    transmitted ``t_c`` (``a_c + r_c + t_c = 1``), and the canopy<->ground
    interreflection is summed in closed form ``1/(1 - rho * r_c)`` (one division;
    ``rho * r_c <= 6e-4`` for physical eps).  This is EXACTLY energy-conserving
    (``ALW_Sun + ALW_Sh + ALW_Soil = La - LW_out``) and gives zero net flux at
    isothermal equilibrium for ANY eps_f, eps_s; it reduces exactly to the
    previous near-black scheme at eps_f = eps_s = 1 (then r_c = 0, t_c = gap_LW).
    ``LW_out`` is the true top-of-canopy upward LW (emission + reflection) for the
    coupler and the LST diagnostic.  Ported from DifferBESS; full derivation in
    docs/canopy_longwave_graybody_conservation.md §5.

    Parameters
    ----------
    LAI     : (ncol,) leaf area index [m2/m2] (one-sided, nominal)
    CI      : (ncol,) clumping index [-]; effective LAI for radiation = LAI*CI
    SZA     : (ncol,) solar zenith angle [degrees]
    Ts      : (ncol,) soil surface temperature [K]
    Tf_Sun  : (ncol,) sunlit leaf temperature [K]
    Tf_Sh   : (ncol,) shaded leaf temperature [K]
    La      : (ncol,) incoming atmospheric longwave [W m-2]
    epsf    : leaf emissivity (scalar or array)
    epss    : soil emissivity (scalar or array)
    kd      : extinction of diffuse longwave per unit of effective leaf area [-]

    Returns
    -------
    CanopyLWOutput NamedTuple (fluxes per unit ground area [W m-2 ground]).
    """
    SZA_clamped = jnp.clip(SZA, 0.0, 89.0)   # coeff-ok: clamp SZA < 90 deg to keep cos(SZA) > 0
    cos_sza     = jnp.cos(jnp.radians(SZA_clamped))

    # Extinction coefficients (Ryu et al. 2011 Table A1)
    kb = _KB_BEAM / jnp.maximum(cos_sza, 0.01)   # coeff-ok: /0 guard on cos(SZA); direct-beam

    # Effective LAI for radiation (clumping correction): clumped canopies
    # have larger gap fractions, so LW transmission uses L_eff, not LAI.
    L_eff    = LAI * CI
    kd_L_eff = kd * L_eff

    # Stefan-Boltzmann emitted flux densities (per unit one-sided leaf face)
    Ls     = epss * constants.sigma_sb * Ts**4
    Lf_Sun = epsf * constants.sigma_sb * Tf_Sun**4
    Lf_Sh  = epsf * constants.sigma_sb * Tf_Sh**4

    # Total one-sided diffuse-LW canopy interception weight.
    W_tot = 1.0 - jnp.exp(-kd_L_eff)

    # Sunlit absorption weights (per unit ground area, dimensionless):
    #   sky-origin : kd * int_0^L exp(-(kb+kd)x) dx
    #                  = kd (1 - exp(-(kb+kd) L_eff)) / (kb + kd)
    #   soil-origin: kd * int_0^L exp(-kb x) exp(-kd (L-x)) dx
    #                  = kd (exp(-kb L_eff) - exp(-kd L_eff)) / (kd - kb)
    #                  (kb -> kd limit is L_eff * exp(-kd L_eff))
    W_sun_sky = kd * (1.0 - jnp.exp(-(kb + kd) * L_eff)) / (kb + kd)

    # The soil-origin integral has a removable singularity at kb = kd
    # (SZA ~ 50°).  Write it via the relative exponential
    #   ratio_soil = (exp(-kb L) - exp(-kd L)) / (kd - kb)
    #              = exp(-kd L) * L * exprel((kd-kb) L),
    #   exprel(y) = (exp(y) - 1) / y,   exprel(0) = 1,
    # which is finite and SMOOTH through kb = kd.  A near-zero Taylor branch
    # (exprel ≈ 1 + y/2) keeps both the value and its kb/SZA derivative correct
    # there (the earlier constant-limit guard zeroed the kb derivative inside
    # the window), with a guarded denominator so AD never sees 0/0.
    y       = (kd - kb) * L_eff
    y_safe  = jnp.where(jnp.abs(y) < 1.0e-6, 1.0, y)
    exprel  = jnp.where(jnp.abs(y) < 1.0e-6, 1.0 + 0.5 * y, jnp.expm1(y) / y_safe)
    W_sun_soil = kd * jnp.exp(-kd_L_eff) * L_eff * exprel

    # Shaded weights are the residual interception weights.
    W_sh_sky  = W_tot - W_sun_sky
    W_sh_soil = W_tot - W_sun_soil

    # Guard tiny negative roundoff outside [0, W_tot].
    W_sun_sky  = jnp.clip(W_sun_sky,  0.0, W_tot)
    W_sun_soil = jnp.clip(W_sun_soil, 0.0, W_tot)
    W_sh_sky   = jnp.clip(W_sh_sky,   0.0, W_tot)
    W_sh_soil  = jnp.clip(W_sh_soil,  0.0, W_tot)

    gap_LW = jnp.exp(-kd_L_eff)

    # ---- Conservative gray-body two-leaf longwave (β = 1/2 isotropic) ----
    # Keeps the physical leaf/soil emissivities εf, εs < 1.  Each surface absorbs
    # ε·incident (Kirchhoff) and reflects (1−ε); the diffuse canopy stream splits
    # into absorbed ``a_c``, back-scattered ``r_c`` (canopy LW reflectance) and
    # transmitted ``t_c``, with ``a_c + r_c + t_c = 1``.  The canopy↔ground
    # interreflection is summed in closed form ``1/(1 − ρ·r_c)`` (one division,
    # ρ·r_c ≤ 6e-4 for physical ε, so the denominator stays ≈1).  This is exactly
    # conservative (``ΣALW = La − LW_out``), zero-net at isothermal equilibrium for
    # any εf, εs, and reduces EXACTLY to the previous near-black scheme at
    # εf=εs=1 (then r_c=0, t_c=gap_LW).  Ported from DifferBESS
    # CanopyLongwaveRadiation; see docs/canopy_longwave_graybody_conservation.md §5.
    a_c = epsf * W_tot                          # absorbed (absorptivity = εf)
    r_c = 0.5 * (1.0 - epsf) * W_tot            # back-scattered (β = 1/2)
    t_c = gap_LW + 0.5 * (1.0 - epsf) * W_tot   # transmitted (gap + forward-scatter)
    rho = 1.0 - epss                            # ground LW reflectance

    # Per-class canopy emission to the sky / ground hemispheres (``Lf`` already
    # carries εf, so ``S_up`` ≡ εf·(W_sun_sky·B_Sun + W_sh_sky·B_Sh)).
    S_up   = W_sun_sky  * Lf_Sun + W_sh_sky  * Lf_Sh
    S_down = W_sun_soil * Lf_Sun + W_sh_soil * Lf_Sh

    # Closed-form canopy↔ground interreflection (note εs·B_g ≡ Ls):
    S_d = t_c * La + S_down                       # primary downward source
    U_g = (Ls + rho * S_d) / (1.0 - rho * r_c)    # upward LW leaving the ground
    D_g = S_d + r_c * U_g                          # downward LW onto the ground

    # Net absorbed LW per leaf class: absorb εf of the sky stream (above) and of
    # the ground upwelling U_g (below); emit εf·B to both hemispheres.
    ALW_Sun = epsf * (W_sun_sky * La + W_sun_soil * U_g) - (W_sun_sky + W_sun_soil) * Lf_Sun
    ALW_Sh  = epsf * (W_sh_sky  * La + W_sh_soil  * U_g) - (W_sh_sky  + W_sh_soil ) * Lf_Sh
    ALW_Soil = epss * D_g - Ls                    # ≡ εs·(D_g − B_g)

    # Top-of-canopy upward LW escaping to the atmosphere: canopy up-emission +
    # ground upwelling transmitted out + sky reflected off the canopy top.
    LW_out = S_up + t_c * U_g + r_c * La

    # Atmosphere-equivalent column representation so the coupler's property-
    # coupling LW boundary ``eps*sigma*T^4 + (1-eps)*La`` reproduces this LW_out
    # EXACTLY.  The column LW reflectance R_col = dLW_out/dLa is the fraction of
    # incident sky LW the canopy+ground column reflects back up — canopy back-
    # scatter r_c PLUS sky LW transmitted to the ground, reflected, and
    # re-transmitted out through the multiple-reflection chain
    # t_c^2*rho/(1-rho*r_c) (differentiate U_g w.r.t. La: dU_g/dLa = rho*t_c/
    # (1-rho*r_c)).  The remaining LW_out - R_col*La is the La-independent
    # emission of the column.  Then eps_col*sigma*T_emit^4 + (1-eps_col)*La
    # = LW_emit + R_col*La = LW_out for any eps_f, eps_s, LAI.
    R_col   = r_c + t_c * t_c * rho / (1.0 - rho * r_c)
    eps_col = 1.0 - R_col
    LW_emit = LW_out - R_col * La

    # Back-compat: kernel-weighted canopy up-emission (≡ S_up).
    Lcanopy_up = S_up

    return CanopyLWOutput(
        ALW_Sun=ALW_Sun,
        ALW_Sh=ALW_Sh,
        ALW_Soil=ALW_Soil,
        Ls=Ls,
        Lcanopy_up=Lcanopy_up,
        gap_LW=gap_LW,
        LW_out=LW_out,
        eps_col=eps_col,
        LW_emit=LW_emit,
    )
