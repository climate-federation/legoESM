"""ICON's upper-atmosphere heating by O2 (Schumann-Runge), extreme UV and nitric oxide.

ORACLE.  ICON release-2026.10-public (7de853356c), ``src/upatmo/physics/``, one function per ICON routine:

* ``mo_upatmo_phy_srbc.f90``: :func:`icon_srbc_heating` (``srbc_heating`` :48).  Sunlight absorbed by O2 in the
  Schumann-Runge continuum and bands (Strobel 1978, HAMMONIA coefficients), with the pressure-dependent efficiency of the
  continuum after Mlynczak and Solomon (1993);
* ``mo_upatmo_phy_euv.f90``: :func:`icon_euv_heating` (``euv_heating`` :153), :func:`icon_euv_flux` (``euv_flux`` :321)
  and :func:`icon_euv_flux_sq` (``euv_flux_sq`` :399).  Absorption between 5 and 105 nm by O2, N2 and O in 37 bands with
  the EUVAC flux model (Richards et al. 1994), and a 23-band flux table that nothing in ICON calls;
* ``mo_upatmo_phy_no.f90``: :func:`icon_no_heating` (``no_heating`` :28).  Cooling by the 5.3 um emission of NO
  (Kockarts 1980).

HARD LIMIT.  With ``IconUpatmoHeatingConfig(**ICON_UPATMO_HEATING_HARD_LIMIT)`` every branch on model state is ICON's, and so
are the arithmetic and its order: bitwise equal to the compiled routines on the banked cases
(``.physics-validator/icon_oracle/upatmo_rad_srbc_euv_no/RULES.md``) in float64 when ``exp``, ``log10`` and ``sin`` are glibc's
and XLA runs with ``--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp``.  One exception: XLA on the CPU sets subnormal
numbers to 0, which turns 20 banked extreme-UV values of at most 2e-296 K/s into 0.  With XLA's own functions and default flags
the same 20 values are 0, and the largest relative difference of the others is 1.5e-12 (Schumann-Runge) and 7e-16 (extreme UV,
NO).

KNOWN DIFFERENCES at the default (CLAUDE.md RULE 5: the smooth form is kept, the gap is recorded).  :func:`icon_no_heating` and
the two flux functions have no branch on state and are the same in both forms.

* ``comparison_rel_width`` 0.01, Schumann-Runge: the efficiency at 1 Pa and 0.01 Pa and the band heating at a slant column of
  1e18 per cm2.  ICON jumps there, by 5e-5 and 1.8e-4 of the continuum and 0.15 % of the bands; the default is ICON up to the
  threshold x0, blends the two sides from x0 to 1.0202 x0 and is ICON again above.  In between it is off by at most 1.3e-4 and
  3.9e-4 of the continuum and 0.22 % of the bands; largest change in the banked columns of realistic pressures and gases 7.5e-3
  K/day of 26 K/day.
* ``limiter_rel_width`` 0.01, Schumann-Runge: ``MAX(1e-10, cos_zenith)`` is C1 within 1 % of 1e-10 and at most 0.25 % larger.
* ``cos_zenith_width`` 1e-3, both solar routines, without a mask ``sunlit``: the tendency rises from 0 over 0 < cos_zenith <
  1e-3 (the last 0.06 degrees above the horizon, 0.1 % of the sunlit half of the Earth), where ICON has the full value at once.
  The factor is between 0 and 1: up to 100 % of a column's heating is missing at the horizon, and the dark is exactly 0.  A given
  mask is taken as it is, as ICON takes its list: a caller who wants a derivative through sunrise passes none.
* ``continuum_expm1`` True, Schumann-Runge: not a branch.  ICON's continuum term ``(exp + exp - exp) / n2`` is a difference of
  nearly equal numbers at small slant columns ``n2`` and 0/0 at 0.  The default writes the same function without the
  cancellation, with a finite value and derivative at 0.  In float64 the two agree to 8e-13 of a
  column's largest heating from 1.6e12 per cm2 on; at 0.1 per cm2 ICON's sum of continuum and bands has the wrong sign.
  In float32 ICON's form is off by up to 0.35 % in the banked columns of realistic gases (at 1.7e12 per cm2, RULES.md) and
  meaningless far below.

The per-column table is ``tests/atmosphere/icon_upatmo_heating_smooth_gaps.json``.

Accuracy of the default against 100-digit arithmetic, at the points of ``test_icon_upatmo_heating_smooth.py`` (O2 columns from 0
to 2e24 per cm2, slant columns to 2e28, the ends and the middle of the bands): values within 5e-16 (float64) and 4e-7 (float32)
relative.  Single precision has less range: extreme-UV values of at most 1.1e-23 K/s become 0, inputs below the range are 0 (a
column with cos_zenith = 1e-300 counts as dark).  The slant O2 column is computed in units of 2**60 per cm2, which rounds nothing.
Per cm2, float32 cannot hold derivatives with respect to it above about 1e26 per cm2 (reverse mode gives 0), nor its own
derivative with respect to cos_zenith next to the horizon; in this unit reverse mode has them up to 1e34 per cm2 (the O2 of the
whole atmosphere is 4.5e24 per cm2).

Conventions.  Arrays ``(..., nlev)``, level 0 = model top; ``cos_zenith`` and ``sunlit`` ``(...)``.  Mixing ratios are
by volume, molar mass in g/mol, ``cp`` in J/(kg K), O2 / N2 / O columns in molecules per cm2 above (and in) the layer,
all tendencies in K/s, positive = warming.  ICON's own caller gives ``srbc_heating`` the O2 column of the LAYER ALONE,
although the routine uses it as the absorber above (finding F1 of RULES.md): the caller of the port has to choose.
At an O2 column of 0 ICON divides 0 by 0, and so does the hard limit; the default gives the limit value.

What is an input here and computed in ICON: the Sun-Earth distance [AU] (``mo_orbit.f90``; the repository's
``radiation/solar.py: earth_sun_distance_factor`` returns ``(a/r)**2``) and the whole seconds since 1990-01-01 00 UTC
(libmtime).  ICON's index list of sunlit columns is the mask ``sunlit``; its column range is not ported.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import Switches, and_, fmax_gf10, if_
from legoesm.core.smooth import max_rel, validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON upper-atmosphere heating rates (release-2026.10): O2 absorption in the Schumann-Runge continuum and bands, "
        "O2, N2 and O absorption of extreme UV in 37 bands (EUVAC), cooling by the 5.3 um emission of NO."
    ),
    "inputs": {
        "pressure": "Pa", "temperature": "K", "cos_zenith": "1", "molar_mass": "g/mol", "cp": "J/(kg K)",
        "vmr_*": "mol/mol", "column_*": "molecules/cm^2 (above and in the layer; >= 0)", "dist_sun": "AU",
        "seconds": "s since 1990-01-01 00 UTC",
    },
    "outputs": {
        "icon_srbc_heating/icon_euv_heating/icon_no_heating": "K/s", "icon_euv_flux": "erg/(cm^2 s) per band at 1 AU",
        "icon_euv_flux_sq": "photons/(cm^2 s) per band",
    },
    "sign_convention": (
        "Tendencies positive = warming. Both solar tendencies are exactly 0 in the dark (cos_zenith <= 0 without a mask) and "
        ">= 0 at the default; at the hard limit ICON's rounding errors can make Schumann-Runge values negative at slant O2 "
        "columns below about 10 per cm2. The NO tendency is <= 0. Level 0 = model top; columns count molecules from the top "
        "downward."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c src/upatmo/physics/mo_upatmo_phy_{srbc,euv,no}.f90; Strobel 1978; Mlynczak "
        "and Solomon 1993; Richards et al. 1994; Kockarts 1980."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_upatmo_heating_oracle.py: bitwise vs the compiled oracle at the hard limit; "
        "tests/atmosphere/test_icon_upatmo_heating_smooth.py: RULE 5 stored gaps, check_grads, signs, darkness."
    ),
}

__param_spec__ = {
    "IconUpatmoHeatingConfig": {
        "scheme_key": "atm.radiation.IconUpatmoHeatingConfig",
        "params": {},
        "excluded": {
            "euv_efficiency": "ICON PARAMETER; training bounds pending, no driver reads this kernel yet",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
            "cos_zenith_width": "RULE 5 smoothing width (numerics), not trainable; 0 = ICON's hard form",
        },
    },
}

_exp = jnp.exp       # hooks: the oracle comparison swaps in glibc's functions (XLA's are not glibc's)
_log10 = jnp.log10
_sin = jnp.sin


def _single(*v):
    """ICON writes these tables as default REAL literals: rounded to single precision, then widened."""
    return np.array(v, np.float32).astype(np.float64)


_ERG_G_PER_J_KG = 10000.0       # 1 J/kg = 1e4 erg/g: the absorption is in erg/(mol s)
# --- Schumann-Runge continuum and bands (mo_upatmo_phy_srbc.f90) ---
_MU0_MIN = 1.0e-10                                     # [-] floor of cos(zenith) (:84)
_P_EFF_HIGH, _P_EFF_LOW = 1.0, 1.0e-2                  # [Pa] the efficiency changes its form here, strict ``>`` (:181)
_EFF_HIGH, _EFF_LOW = 0.7938, 0.8320                   # [-] above 1 Pa, and at 1e-2 Pa and below
_EFF_CHEBYSHEV = (0.75349, 0.0036, 0.059468, -0.022795)          # [-] cho2, in log10(p / Pa) + 1 (:83)
_N2_UNIT = 2.0**60                                     # [1/cm2] unit of slant columns (not ICON): a power of 2 rounds nothing
_SRC1_COEF, _SRC1_SIGMA = 2.716e6, 1.0e-17 * _N2_UNIT  # continuum, first term; ICON's cross sections are in cm2 (:215-219)
_SRC2_COEF = 5.902e23 / _N2_UNIT
_SRC2_WEIGHT = 0.43883429
_SRC2_SIGMAS = tuple(s * _N2_UNIT for s in (2.9e-19, 1.7e-18, 1.15e-17))
_SRB_N2 = 1.0e18 / _N2_UNIT                            # above this slant column the bands are attenuated (:223)
_SRB_LINEAR, _SRB_SQRT = 1.113e-24 * _N2_UNIT, 5.712e-15 * math.sqrt(_N2_UNIT)
_SRB_THIN = 1.463e5                                    # default REAL literal in ICON, exact in single precision
_PHI_SERIES = 3.0e-3                                   # [-] below it (1 - exp(-x)) / x is its series (not ICON)
# solar-activity factors f_svar(1:4) on the three parts of the continuum and on the bands (:150-164)
_SRBC_ACTIVITY = {
    ("low", "rottman"): (1.378, 1.108, 0.951, 0.97),
    ("low", "lean"): (1.384, 1.145, 0.956, 0.949),
    ("high", "rottman"): (1.666, 1.277, 1.045, 1.03),
    ("high", "lean"): (1.717, 1.318, 1.068, 1.021),
    ("norm", "rottman"): (1.0, 1.0, 1.0, 1.0),
    ("norm", "lean"): (1.0, 1.0, 1.0, 1.0),
}
# --- extreme UV, 37 bands (mo_upatmo_phy_euv.f90:90-136); digits copied from the text ---
_EUV_WAVELENGTH = _single(                             # [nm] band centres (al)
    7.5, 12.5, 17.5, 22.5, 25.63, 28.415, 27.5, 30.331, 30.378, 32.5, 36.807, 37.5, 42.5, 46.522, 47.5, 52.5,
    55.437, 58.433, 57.5, 60.976, 62.973, 62.5, 67.5, 70.336, 72.5, 76.515, 77.041, 78.936, 77.5, 82.5, 87.5,
    92.5, 97.702, 97.5, 102.572, 103.191, 102.5)
_EUV_SIGMA_O2 = 1.0e-18 * _single(                     # [cm2] absorption cross sections (so2, sn2, so)
    1.316, 3.806, 7.509, 10.900, 13.370, 15.790, 14.387, 16.800, 16.810, 17.438, 18.320, 18.118, 20.310, 21.910,
    23.101, 24.606, 26.040, 22.720, 26.610, 28.070, 32.060, 26.017, 21.919, 27.440, 28.535, 20.800, 18.910,
    26.668, 22.145, 16.631, 8.562, 12.817, 18.730, 21.108, 1.630, 1.050, 1.346)
_EUV_SIGMA_N2 = 1.0e-18 * _single(
    0.720, 2.261, 4.958, 8.392, 10.210, 10.900, 10.493, 11.670, 11.700, 13.857, 16.910, 16.395, 21.675, 23.160,
    23.471, 24.501, 24.130, 22.400, 22.787, 22.790, 23.370, 23.339, 31.755, 26.540, 24.662, 120.49, 14.180,
    16.487, 33.578, 16.992, 20.249, 9.680, 2.240, 50.988, 0.0, 0.0, 0.0)
_EUV_SIGMA_O = 1.0e-18 * _single(
    0.730, 1.839, 3.732, 5.202, 6.050, 7.080, 6.461, 7.680, 7.700, 8.693, 9.840, 9.687, 11.496, 11.930, 12.127,
    12.059, 12.590, 13.090, 13.024, 13.400, 13.400, 13.365, 17.245, 11.460, 10.736, 4.000, 3.890, 3.749, 5.091,
    3.498, 4.554, 1.315, 0.0, 0.0, 0.0, 0.0, 0.0)
_EUV_F74113 = _single(                                 # [1e9 photons/(cm2 s)] reference spectrum (f74113)
    1.200, 0.450, 4.800, 3.100, 0.460, 0.210, 1.679, 0.800, 6.900, 0.965, 0.650, 0.314, 0.383, 0.290, 0.285,
    0.452, 0.720, 1.270, 0.357, 0.530, 1.590, 0.342, 0.230, 0.360, 0.141, 0.170, 0.260, 0.702, 0.758, 1.625,
    3.537, 3.000, 4.400, 1.475, 3.500, 2.100, 2.467)
_EUV_ACTIVITY_SLOPE = _single(                         # [1/sfu] relative change with the F10.7 proxy (ai)
    1.0017e-02, 7.1250e-03, 1.3375e-02, 1.9450e-02, 2.7750e-03, 1.3768e-01, 2.6467e-02, 2.5000e-02, 3.3333e-03,
    2.2450e-02, 6.5917e-03, 3.6542e-02, 7.4083e-03, 7.4917e-03, 2.0225e-02, 8.7583e-03, 3.2667e-03, 5.1583e-03,
    3.6583e-03, 1.6175e-02, 3.3250e-03, 1.1800e-02, 4.2667e-03, 3.0417e-03, 4.7500e-03, 3.8500e-03, 1.2808e-02,
    3.2750e-03, 4.7667e-03, 4.8167e-03, 5.6750e-03, 4.9833e-03, 3.9417e-03, 4.4167e-03, 5.1833e-03, 5.2833e-03,
    4.3750e-03)
_EUV_F107 = {"norm": 150.0, "low": 68.7, "high": 235.1}          # [sfu] F10.7 index (:347-356)
_EUV_F107_REF = 80.0                                   # [sfu]
_EUV_HC = 1.98648                                      # h c, scaled so that the flux is in erg/(cm2 s) (:387-390)
_CYCLE_AMPLITUDE = 0.1116                              # [-] 27-day cycle of the instantaneous F10.7 (:339)
_CYCLE_OMEGA = 1.0 / 86400.0 / 27.0 * (2.0 * math.pi)  # [1/s] (:340)
_AIR_MASS_MAX, _AIR_MASS_MU2 = 35.0, 1224.0            # [-] air mass 35 / sqrt(1224 mu0**2 + 1) (:298)
# --- 23-band photon flux of FISM2 for the Solomon and Qian scheme (mo_upatmo_phy_euv.f90:410-425), [1/(cm2 s)] ---
_FISM2_SOLAR_MAX = np.array([
    1.44709921e+04, 1.15222235e+06, 1.21106640e+08, 2.73220487e+08, 1.44602408e+09, 2.53516558e+09,
    1.25424453e+10, 1.03335920e+10, 1.21059060e+10, 1.48814303e+10, 8.33721011e+09, 3.86559084e+09,
    2.31308646e+09, 3.84957172e+09, 1.18762137e+10, 5.62317993e+09, 1.14243119e+09, 2.93251071e+09,
    2.40557123e+09, 8.94140031e+09, 8.97489806e+09, 1.00335258e+10, 3.90265311e+10])
_FISM2_SOLAR_MIN = np.array([
    5.37395286e+02, 5.99835055e+04, 7.12665194e+06, 2.11307408e+07, 2.26131979e+08, 8.11129157e+08,
    4.35742747e+09, 2.81266906e+09, 7.49557955e+09, 5.53958386e+09, 5.18417110e+09, 2.94027351e+09,
    1.77309138e+09, 2.29081364e+09, 7.01189850e+09, 3.45398833e+09, 7.24562025e+08, 1.70652711e+09,
    1.37173995e+09, 6.32208799e+09, 5.19554885e+09, 6.14148005e+09, 2.66065659e+10])
_FISM2_MAX_FRACTION = 0.5                              # [-] share of the solar maximum at normal activity
# --- NO cooling (mo_upatmo_phy_no.f90:55-61) ---
_NO_PHOTON_ENERGY = 3.726e-20                          # [J] of a 5.3 um photon (hv)
_NO_K10 = 6.5e-17                                      # [m3/s] quenching of NO(v=1) by O
_NO_A10 = 13.3                                         # [1/s] spontaneous emission
_KG_PER_G = 1.0e-3

_CYCLES = ("std", "day27")


class IconUpatmoHeatingConfig(NamedTuple):
    """Solar options (ICON namelist ``upatmo_nml``, same defaults) and the one coefficient ICON describes as chosen."""

    solar_activity: str = "norm"     # solvar_type: "norm", "low" or "high"
    solar_data: str = "lean"         # solvar_data: "rottman" or "lean"; Schumann-Runge at low and high activity only
    solar_cycle: str = "day27"       # solcyc_type: "day27" = 27-day cycle of F10.7, "std" = none; extreme UV only
    euv_efficiency: float = 0.49     # [-] share of the absorbed extreme UV that heats, with NO cooling separate (euveff)
    # --- smooth forms (CLAUDE.md RULE 5), all Schumann-Runge but cos_zenith_width; ICON = ICON_UPATMO_HEATING_HARD_LIMIT ---
    comparison_rel_width: float = 0.01   # C1 steps at 1 Pa, 0.01 Pa and 1e18 per cm2: from x0 to about (1 + 2 width) x0
    limiter_rel_width: float = 0.01      # MAX(1e-10, cos_zenith): C1 within about width of 1e-10 (relative)
    cos_zenith_width: float = 1.0e-3     # sunrise: both solar tendencies rise over 0 < cos_zenith < width; not with a mask
    continuum_expm1: bool = True         # continuum term without cancellation at small O2 columns; False = as ICON writes it


WIDTH_FIELDS = ("comparison_rel_width", "limiter_rel_width", "cos_zenith_width")
ICON_UPATMO_HEATING_HARD_LIMIT = {**dict.fromkeys(WIDTH_FIELDS, 0.0), "continuum_expm1": False}


def validate_config(cfg: IconUpatmoHeatingConfig) -> None:
    if (cfg.solar_activity, cfg.solar_data) not in _SRBC_ACTIVITY:
        raise ValueError(f"IconUpatmoHeatingConfig: (solar_activity, solar_data) must be one of "
                         f"{sorted(_SRBC_ACTIVITY)}, got {(cfg.solar_activity, cfg.solar_data)!r}")
    if cfg.solar_cycle not in _CYCLES:
        raise ValueError(f"IconUpatmoHeatingConfig.solar_cycle must be one of {_CYCLES}, got {cfg.solar_cycle!r}")
    for k in WIDTH_FIELDS:
        validate_smoothing_width(f"IconUpatmoHeatingConfig.{k}", getattr(cfg, k))
    for k, limit in (("comparison_rel_width", 1.0),      # a step ends at x0 (1 + width) / (1 - width)
                     ("cos_zenith_width", 1.0),          # the ramp ends at cos_zenith = width
                     ("limiter_rel_width", 2.0)):        # a wider band contains the |a| cusp at a = 0
        if getattr(cfg, k) >= limit:
            raise ValueError(f"IconUpatmoHeatingConfig.{k} must be < {limit:g}, got {getattr(cfg, k)!r}")


def _switches(cfg):
    return Switches({k: getattr(cfg, k) for k in WIDTH_FIELDS})


def _levels(nlev, start_level, end_level):
    """ICON's level range: numbers from 1, both ends included, each moved into the grid; empty if start > end."""
    first, last = (min(max(1, k), nlev) for k in (start_level, nlev if end_level is None else end_level))
    k = np.arange(1, nlev + 1)
    return (k >= first) & (k <= last)


def _computed(sw, cos_zenith, sunlit, nlev, start_level, end_level):
    """The cells ICON computes; without a mask, and with ``cos_zenith_width`` > 0, a weight that rises from 0 at the horizon."""
    lit = sw.gt("cos_zenith_width", cos_zenith > 0.0, cos_zenith, 1.0) if sunlit is None else sunlit
    return and_(lit[..., None], _levels(nlev, start_level, end_level))


def _phi(x):
    """``(1 - exp(-x)) / x`` for ``x >= 0``, 1 at 0.  The series keeps the digits of the derivative, which the quotient's
    own derivative loses at small ``x``; the two meet to rounding (3e-16, slopes 6e-13), and both sides of the ``where`` get an
    argument they are finite for."""
    small = x < _PHI_SERIES
    s, q = jnp.where(small, x, 0.0), jnp.where(small, 1.0, x)
    return jnp.where(small, 1.0 - s / 2 * (1.0 - s / 3 * (1.0 - s / 4 * (1.0 - s / 5))), -jnp.expm1(-q) / q)


def icon_srbc_heating(pressure, cos_zenith, molar_mass, cp, vmr_o2, column_o2, *, sunlit=None, start_level=1,
                      end_level=None, config: IconUpatmoHeatingConfig = IconUpatmoHeatingConfig()):
    """ICON ``srbc_heating``: warming [K/s], shape (..., nlev), by O2 in the Schumann-Runge continuum and bands.

    ``pressure`` [ppf] Pa, ``cos_zenith`` [prmu0], ``molar_mass`` [am], ``cp``, ``vmr_o2`` [zo2], ``column_o2`` [tto2].
    ``sunlit`` (boolean, one per column) names the columns to compute; None = those with ``cos_zenith > 0``, with a smooth
    sunrise (``config.cos_zenith_width``).  Levels ``start_level`` to ``end_level`` (static, 1 = model top, None = last level)
    are computed, the others are 0."""
    validate_config(config)
    f1, f2, f3, f4 = _SRBC_ACTIVITY[config.solar_activity, config.solar_data]
    c0, c1, c2, c3 = _EFF_CHEBYSHEV
    sw, width = _switches(config), config.limiter_rel_width
    x = _log10(fmax_gf10(pressure, _P_EFF_LOW)) + 1.0      # the pressure where x is used; no log10(0) elsewhere
    efficiency = if_(sw.cgt(pressure > _P_EFF_HIGH, pressure, _P_EFF_HIGH), _EFF_HIGH, if_(
        sw.cgt(pressure > _P_EFF_LOW, pressure, _P_EFF_LOW), c0 + x * (c1 + x * (c2 + c3 * x)), _EFF_LOW))     # :181-188
    mu0 = max_rel(cos_zenith, _MU0_MIN, width) if width else fmax_gf10(cos_zenith, _MU0_MIN)
    n2 = column_o2 / _N2_UNIT * (1.0 / mu0)[..., None]                                      # slant column, :174, :191
    s1, s2, s3 = _SRC2_SIGMAS
    src1 = _SRC1_COEF * f1 * _exp(-_SRC1_SIGMA * n2)                                       # :215-220
    if config.continuum_expm1:                 # the three weights add up to 0: the same sum without the cancellation
        src2 = (_SRC2_COEF * _SRC2_WEIGHT * f2 * s3 * _phi(s3 * n2) - _SRC2_COEF * f3 * s1 * _phi(s1 * n2)
                - _SRC2_COEF * (_SRC2_WEIGHT * f2 - f3) * s2 * _phi(s2 * n2))
    else:
        src2 = _SRC2_COEF * (f3 * _exp(-s1 * n2) + (_SRC2_WEIGHT * f2 - f3) * _exp(-s2 * n2)
                             - _SRC2_WEIGHT * f2 * _exp(-s3 * n2)) / n2
    src = (src1 + src2) * efficiency
    thick = fmax_gf10(n2, _SRB_N2)             # n2 where it is used; below, the root's derivative stays finite at n2 = 0
    srb = if_(sw.cgt(n2 > _SRB_N2, n2, _SRB_N2), 1.0 / (_SRB_LINEAR * thick + _SRB_SQRT * jnp.sqrt(thick)) * f4, _SRB_THIN * f4)
    heating = vmr_o2 * (src + srb) / (_ERG_G_PER_J_KG * molar_mass * cp)                       # :230
    return if_(_computed(sw, cos_zenith, sunlit, heating.shape[-1], start_level, end_level), heating, 0.0)


def icon_euv_flux(seconds, config: IconUpatmoHeatingConfig = IconUpatmoHeatingConfig()):
    """ICON ``euv_flux``: solar energy flux [erg/(cm2 s)] in the 37 extreme-UV bands at 1 AU, shape (37,).

    ``seconds``: whole seconds since 1990-01-01 00 UTC, a number; it sets the phase of the 27-day cycle, which changes
    the instantaneous F10.7 index but not its mean, and is not used with ``solar_cycle="std"``."""
    validate_config(config)
    if jnp.ndim(seconds) != 0:
        raise ValueError(f"icon_euv_flux: seconds must be one number, got shape {jnp.shape(seconds)}")
    f107a = f107 = _EUV_F107[config.solar_activity]
    if config.solar_cycle == "day27":
        f107 = f107 * (1.0 + _sin(_CYCLE_OMEGA * seconds) * _CYCLE_AMPLITUDE)
    p = _EUV_HC * (0.5 * (f107 + f107a) - _EUV_F107_REF)
    return jnp.asarray(_EUV_F74113 * (_EUV_HC + p * _EUV_ACTIVITY_SLOPE) / _EUV_WAVELENGTH)


def icon_euv_heating(cos_zenith, vmr_o2, vmr_n2, vmr_o, column_o2, column_n2, column_o, molar_mass, cp, *, dist_sun,
                     seconds, sunlit=None, start_level=1, end_level=None,
                     config: IconUpatmoHeatingConfig = IconUpatmoHeatingConfig()):
    """ICON ``euv_heating``: warming [K/s], shape (..., nlev), by extreme UV between 5 and 105 nm.

    ``cos_zenith`` [prmu0]; mixing ratios [zo2, zn2, zo] and columns from the model top [tto2, ttn2, ttox] of O2, N2 and
    O; ``molar_mass`` [amu]; ``cp``; ``dist_sun`` (a number): Sun-Earth distance in AU; ``seconds`` as in
    :func:`icon_euv_flux`; ``sunlit``, ``start_level``, ``end_level`` as in :func:`icon_srbc_heating`."""
    if jnp.ndim(dist_sun) != 0:
        raise ValueError(f"icon_euv_heating: dist_sun must be one number, got shape {jnp.shape(dist_sun)}")
    flux = icon_euv_flux(seconds, config)
    root = jnp.sqrt(_AIR_MASS_MU2 * (cos_zenith * cos_zenith) + 1.0)[..., None]
    dtype = jnp.result_type(vmr_o2, column_o2, root)
    scale = jnp.asarray(config.euv_efficiency * constants.N_A_icon / (_ERG_G_PER_J_KG * (dist_sun * dist_sun)), dtype)  # :280

    def band(total, b):                                                                    # :295-302, in band order
        o2, n2, o, f = b
        s = o2 * column_o2 + n2 * column_n2 + o * column_o
        s1 = f * (o2 * vmr_o2 + n2 * vmr_n2 + o * vmr_o)
        return total + s1 * _exp(-(s * _AIR_MASS_MAX) / root), None

    bands = tuple(jnp.asarray(t, dtype) for t in (_EUV_SIGMA_O2, _EUV_SIGMA_N2, _EUV_SIGMA_O, flux))
    total, _ = jax.lax.scan(band, jnp.zeros(vmr_o2.shape, dtype), bands)
    heating = scale * total / (molar_mass * cp)
    return if_(_computed(_switches(config), cos_zenith, sunlit, heating.shape[-1], start_level, end_level), heating, 0.0)


def icon_euv_flux_sq(config: IconUpatmoHeatingConfig = IconUpatmoHeatingConfig()):
    """ICON ``euv_flux_sq``: photon flux [1/(cm2 s)] in the 23 bands of Solomon and Qian, shape (23,), at solar minimum
    (``"low"``), maximum (``"high"``) or their mean (``"norm"``)."""
    validate_config(config)
    return jnp.asarray({
        "low": _FISM2_SOLAR_MIN, "high": _FISM2_SOLAR_MAX,
        "norm": _FISM2_SOLAR_MIN * (1.0 - _FISM2_MAX_FRACTION) + _FISM2_SOLAR_MAX * _FISM2_MAX_FRACTION,
    }[config.solar_activity])


def icon_no_heating(vmr_o, vmr_no, cp, temperature, pressure, molar_mass, *, start_level=1, end_level=None):
    """ICON ``no_heating``: tendency [K/s, never positive], shape (..., nlev), by the 5.3 um emission of NO.

    ``vmr_o`` [zo], ``vmr_no`` [zno], ``cp``, ``temperature`` [tm1] K, ``pressure`` [apm1] Pa, ``molar_mass`` [amu];
    ``start_level``, ``end_level`` as in :func:`icon_srbc_heating`."""
    inv_t = 1.0 / temperature
    molar = 1.0 / constants.R_gas_icon * inv_t * pressure                                  # [mol/m3], :93
    number = constants.N_A_icon * molar                                                    # [1/m3]
    n_o, n_no = number * vmr_o, number * vmr_no
    density = _KG_PER_G * molar * molar_mass                                               # [kg/m3], :102
    emission = (_NO_PHOTON_ENERGY * _NO_K10 * _NO_A10 * n_no * n_o
                * _exp(-_NO_PHOTON_ENERGY / constants.k_B_icon * inv_t) / (_NO_K10 * n_o + _NO_A10))   # [W/m3]
    heating = -emission / (cp * density)
    return jnp.where(_levels(heating.shape[-1], start_level, end_level), heating, 0.0)
