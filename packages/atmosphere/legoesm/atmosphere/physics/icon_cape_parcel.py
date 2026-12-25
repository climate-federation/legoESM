"""ICON 2026.10 parcel-ascent and column diagnostics (``src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90``).

Output diagnostics only; nothing feeds back on the model state.  One function per ICON routine:

* :func:`icon_parcel_ascent` -- ``ascent`` (:3458): dry, then moist ascent of one parcel per column; CAPE, CIN,
  CAPE up to 3 km, lifting condensation level, level of free convection, lifted index at 500 hPa;
* :func:`icon_cape_cin_ml` -- ``cal_cape_cin`` (:2656): the mean parcel of the lowest 50 hPa;
* :func:`icon_cape_cin_mu` -- ``cal_cape_cin_mu`` (:2866): most unstable parcel, start level from theta_e;
* :func:`icon_cape_cin_mu_cosmo` -- ``cal_cape_cin_mu_COSMO`` (:2976): most unstable parcel, one ascent from
  every level less than 300 hPa above the lowest one;
* :func:`icon_si_sli_swiss` -- ``cal_si_sli_swiss`` (:3095): Showalter index, surface lifted index, SWISS12, SWISS00;
* :func:`icon_cloud_top` -- ``cal_cloudtop`` (:3384); :func:`icon_snowfall_limit` -- ``calsnowlmt`` (:163);
* :func:`icon_vertical_integral` -- ``vert_integral_vec_1d`` (:5933);
* :func:`icon_fqvs` (:3999), :func:`icon_fthetae` (:4022), :func:`icon_esat_water` (:4043),
  :func:`icon_dewpoint_water` (:4061).

Arrays are ``(..., nlev)``, half-level heights ``hhl`` ``(..., nlev + 1)``; index 0 is the model top, heights are
positive upward, pressure increases downward.  Level indices are 0-based and -1 means "not found" (ICON: 1-based, 0).
``kmoist`` is the highest level used, a static integer.  Missing values are ICON's: :data:`ICON_MISSING`,
:data:`ICON_MISSING_SNOWLMT`.

Three properties of ICON a user should know:

* ``icon_cape_cin_mu`` starts from the LOWEST level (up to ``z_limit_m``) at which theta_e increases downward, not from
  the level of maximum theta_e that ICON's comment describes;
* the level nearest to a pressure or height (600 and 650 hPa, 3000 and 6000 m) is never searched for in the
  lowest layer;
* SWISS12 does not test whether the surface lifted index exists: a missing one (-999.9) goes into the sum.

KNOWN DIFFERENCES from ICON at the default widths (RULE 5).  ``config._replace(**ICON_CAPE_PARCEL_HARD_LIMIT)`` is
ICON: bit for bit with glibc's ``exp``, ``log``, ``log10`` and ``pow`` and the XLA flags of the comparison.  With XLA's own
functions and default flags (CPU, double precision) the hard form is within 4e-11 J/kg, 1e-13 K and 2e-11 m of ICON on the
389 banked columns but for four of them, where ICON's own choice rests on round-off (CAPE up to 20 J/kg, CIN 78 J/kg, indices
0.05 K, LFC 425 m).  The values of the default form move by less than 1e-9 between the two sets of flags; in ten columns
whose CAPE is below 1e-24 J/kg an LFC is found with one set only.  Each switch is a C1 ramp on one side of ICON's threshold
(on both sides for ``limiter_rel_width``); outside its band the default is ICON too, except for the iteration (next item).
Largest gaps on the banked columns (tests/atmosphere/icon_cape_parcel_smooth_gaps.json), each width alone, at 0.3 of the band
where a column was built for it:

* ``newton_rel_width`` = 10: ICON stops the moist-adiabat iteration once the residual before the last update was below
  0.03 K; the default runs all 21 updates to round-off.  In every column with a moist ascent, at most CAPE 0.034 J/kg (0.19
  where levels are several times apart in pressure), CIN 0.0066 J/kg, indices 1.6e-4 K.
* ``comparison_rel_width`` = 0.01.  Saturation of the lifted parcel: between 98 and 100 % relative humidity dry and moist
  ascent are mixed; 94 J/kg where the parcel starts there, 295 J/kg in the random columns (385 where levels are several times
  apart in pressure).  Capping inversion (twice the CIN above it exceeds the CAPE below): part of that CAPE is kept; 85 J/kg, CIN
  43 J/kg, LFC 1.4 km, in one random column CIN 633 J/kg and LFC 5.9 km.  Largest CAPE over the start levels: 6 J/kg, and the CIN
  is a mean where two start levels have nearly the same CAPE, 30 J/kg (43 with all widths).  Level nearest to 600 or 650 hPa:
  0.02 K, 9.3 K between a dry and a moist level.  Cloud cover 0.500 to 0.510: the height is a mean with the next cloudy level
  below, 7 km, 8.9 km one ulp above 0.5.
* ``pressure_rel_width`` = 0.01.  A level counts in part within 50 Pa of the limit of the 50 hPa layer (CAPE 229 J/kg), 25 Pa of
  the 25 hPa limit (CIN 1.4 J/kg), 300 Pa of the 300 hPa limit (5.6 kJ/kg, its whole CAPE of 7.2 kJ/kg at the limit
  itself), 850 Pa above 850 hPa (Showalter index 1.1 K, 22 K in a random column) and 500 Pa below 500 hPa (indices 1.8 K, 7.9 K
  in a random column).
* ``temperature_width_K`` = 0.1.  Buoyancy in CAPE and CIN 0.3 J/kg; a level that is buoyant by less than 0.1 K is an
  LFC in part (LFC 860 m; CIN 610 J/kg and LFC 5.7 km in one random column).  theta_e increase by less than 0.1 K: the
  start level is a mean, 240 J/kg, and 4.5 kJ/kg where theta_e is constant with height and ICON's choice rests on round-off.
  Wet bulb up to 0.1 K below ``wbl_C``: 765 m under a warm nose, 5 m elsewhere.  SWISS dew-point spread below 0.1 K: 4.4e-3 K.
* ``limiter_rel_width`` = 0.01: e <= p in :func:`icon_fqvs` 4.0e-3 kg/kg, humidity floor of the wet-bulb formula 0.009 m.
* ``presence_width`` = 1e-9 kg/kg: dew point up to 116 K lower than ICON's just above 1e-16 kg/kg; CAPE and CIN do not
  see it.  The dew point of the SWISS indices has the same ramp from humidity 0 up: SWISS12 34 K, SWISS00 11 K at 1e-10 kg/kg.

At a partly chosen start level one parcel with the mean temperature, humidity and pressure is lifted; CAPE, CIN and heights are
the means of its ascents from these levels (exact if it stays dry; saturated air keeps their mean theta_e).  Where these have
different CAPE below an inversion, or where a second inversion follows a partial restart, one test decides for all.
``k_lcl`` and ``k_lfc`` are labels without a derivative; ``z_lcl`` and ``z_lfc`` carry it.

NOT SMOOTH: whether an output is missing.  -999.9 (snowfall limit -999) is a flag and is never blended with a value (only
SWISS12 adds a missing surface lifted index, as in ICON), so an output jumps where the last level of saturation, of free
convection, near 500, 600 or 650 hPa, warm or cloudy enough disappears, where CAPE falls below 1e-8 J/kg, the surface
pressure below 850 hPa, or the humidity to 0 at every level that counts as 600 or 650 hPa.  On the missing side the
derivative is 0.  Tests on heights (3000 m, 6000 m, ``z_limit_m``) are exact: heights are fixed fields in ICON.  Where the
parcel temperature overflows (levels tens of times apart in pressure) ICON ignores the NaN, and so does the default; it has
no derivative there.

Oracle, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_cape_parcel/RULES.md``.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    and_,
    as_weight,
    fmax_gf10,
    fmin_gf10,
    if_,
    is_bool,
    nonzero,
    not_,
    tetens_vapor_pressure,
)
from legoesm.core.smooth import (
    max_c1,
    max_rel,
    min_rel,
    positive_part_c1,
    stable_div,
    validate_smoothing_width,
)

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON parcel-ascent output diagnostics: CAPE, CIN, LCL and LFC heights of the mixed-layer and most unstable "
        "parcels, Showalter, lifted and SWISS indices, cloud top, snowfall limit, vertical integral"
    ),
    "inputs": {
        "te": "K", "qve": "kg/kg (specific humidity)", "prs": "Pa", "hhl": "m above sea level (half levels)",
        "u": "m/s", "v": "m/s", "clc": "1 (cloud cover 0..1)", "h": "m (full levels)",
        "temp": "K", "pres": "Pa", "qv": "kg/kg", "hhl_ref": "m above sea level (reference half levels)",
        "kstart": "1 (0-based level index, or weights over the levels)", "kmoist": "1 (0-based level index)",
        "te_start": "K", "qvp_start": "kg/kg", "f": "any (vertical integral)", "zlow": "m", "zup": "m",
        "t": "K", "p": "Pa", "q": "kg/kg", "e": "Pa",
    },
    "outputs": {
        "cape": "J/kg", "cape_3km": "J/kg", "cin": "J/kg", "k_lcl": "1 (0-based level index)",
        "k_lfc": "1 (0-based level index)", "z_lcl": "m above ground", "z_lfc": "m above ground",
        "lifted_index": "K", "si": "K", "sli": "K", "swiss12": "K", "swiss00": "K",
        "cloud_top": "m (as h)", "snowfall_limit": "m above sea level", "vertical_integral": "units of f times m",
        "esat_water": "Pa", "fqvs": "kg/kg", "fthetae": "K", "dewpoint_water": "K",
    },
    "sign_convention": (
        "heights positive upward, index 0 is the model top; buoyancy = parcel minus environment, positive upward; "
        "CAPE and CIN are both positive; indices are environment minus parcel (negative = unstable); "
        "-999.9 (snowfall limit -999) = not defined"
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public mo_opt_nwp_diagnostics.f90; Doswell and Rasmussen (1994), The Effect of Neglecting "
        "the Virtual Temperature Correction on CAPE Calculations; Bolton (1980), The Computation of Equivalent Potential "
        "Temperature; Huntrieser et al. (1997), Comparison of Traditional and Newly Developed Thunderstorm Indices for "
        "Switzerland"
    ),
    "idealized_test": (
        "a dry parcel in a dry column of constant potential temperature excess has the analytic CAPE, CIN and lifted index; "
        "a saturated parcel keeps its equivalent potential temperature"
    ),
}

ICON_MISSING = -999.9
ICON_MISSING_SNOWLMT = -999.0

# --- thermodynamic constants (mo_physical_constants.f90:135-151) ---
_P0 = constants.p0ref_icon
_GRAV = constants.g_icon
_TMELT = constants.T_freeze
_KAPPA = constants.R_d_icon / constants.c_pd           # rd_o_cpd
_RDV = constants.R_d_icon / constants.R_v              # rdv
_O_M_RDV = 1.0 - constants.R_d_icon / constants.R_v    # o_m_rdv
_VTMPC1 = constants.R_v / constants.R_d_icon - 1.0     # vtmpc1
_ALVDCP = constants.L_v_icon / constants.c_pd          # alvdcp
# --- saturation over water, (c3les, c4les) per itype_satpres_coeffs: 1 = DWD (ICON default), 2 = IFS ---
_C1ES = 610.78   # satcurve-ok: ICON init_satpres_coeffs c1es
_SATPRES = {1: (17.269, 35.86), 2: (17.502, 32.19)}
_ESAT_T_MARGIN = 1.0e-6      # [K] no vapour pressure at or below c4les + this (:4050)
_DEWPOINT_Q_MIN = 1.0e-16    # up to it the dew point is c4les (:4072)
# --- parcel ascent (:3565-3585, :3865, :3976) ---
_NEWTON_EPS = float(np.float32(0.03))   # [K] ICON's literal has no kind: single precision
_NEWTON_MAX = 21                        # updates; ICON stops at icount > 20
_CC_COMP = 2.0                          # an LFC restarts the search if this times the CIN below it exceeds the CAPE so far
_T_IDLE = 150.0                         # [K] smooth form: where the iteration runs on levels without a moist parcel
_CAPE_MIN = 1.0e-8                      # [J/kg] below it CIN is missing
_P_SI_STOP = 50000.0                    # [Pa] level of the lifted indices
_Z_CAPE_3KM = 3000.0                    # [m above ground]
# --- parcels ---
_ML_DEPTH = 5000.0           # [Pa] mixed layer (:2720)
_MU_DEPTH = 30000.0          # [Pa] COSMO search depth (:3022)
_P_SI_START = 85000.0        # [Pa] start of the Showalter parcel (:3147)
# --- temperature at the LCL, Bolton (1980) Eq. 15 (:2924-2925) ---
_LCL_T_DEW_MIN, _LCL_T_OFFSET, _LCL_LOG_SCALE = 57.0, 56.0, 800.0
# --- SWISS indices (:3252-3375): levels, dew-point fit, weights ---
_P_SWISS00, _P_SWISS12 = 60000.0, 65000.0              # [Pa]
_Z_SWISS_LOW, _Z_SWISS_HIGH = 3000.0, 6000.0           # [m above sea level]
_SW_ES0, _SW_T0, _SW_A, _SW_B = 610.78, 273.16, 17.2693882, 35.86   # satcurve-ok: ICON's own dew-point inversion
_SW00_SHEAR, _SW00_DEWP = 0.4, 0.1
_SW12_SHEAR, _SW12_DEWP = 0.3, 0.3
_SI_DEFINED = -900.0                                   # a Showalter index below it is missing
# --- cloud top (:3447) ---
_CLC_TOP = 0.5
# --- snowfall limit (:194-206, :234), wet-bulb temperature after Egger/Joss ---
_Z_SNOW_TOP = 8000.0         # [m] highest reference half level searched
_HPA, _DECI = 100.0, 10.0
_ZA, _ZB, _ZC, _ZD = 0.78588481, 7.567, 2066.92605, 33.45
_ZE, _ZF = 0.622, 0.378      # const-ok: ICON's literals in calsnowlmt (:198-199), not its rdv; bitwise against the oracle
_ZG, _ZH, _ZI, _ZL, _ZM, _ZN, _ZO = 0.5, 0.6, 700.0, 0.1, 6400.0, 11.564, 1742.0
_WB_FLOOR = 1.0e-10          # humidity and vapour pressure [hPa]
# --- vertical integral (:5983) ---
_DZ_MIN = 1.0e-20            # [m] thinner layers are not divided by

_exp = jnp.exp     # hooks: the oracle comparison swaps in glibc's functions
_log = jnp.log
_log10 = jnp.log10
_pow = jnp.power


class IconCapeParcelConfig(NamedTuple):
    """What ICON's callers set (defaults: ``mo_nwp_diagnosis.f90:1719, 1895``), and the widths of the smooth form."""
    itype_satpres: int = 1       # saturation coefficients: 1 = DWD, 2 = IFS
    z_limit_m: float = 3000.0    # highest start level of icon_cape_cin_mu, above ground
    wbl_C: float = 1.3           # wet-bulb temperature at the snowfall limit
    # --- RULE 5 smoothing widths, 0 = ICON's hard switch ---
    temperature_width_K: float = 0.1     # buoyancy > 0, theta_e increase, wet bulb >= wbl_C, limits of temperatures: C1 over this many K
    comparison_rel_width: float = 0.01   # saturation, capping inversion, larger CAPE, nearer level, cloud cover: C1 step over width*(|a|+|b|)
    pressure_rel_width: float = 0.01     # 50, 25, 300 hPa above the surface, 850 and 500 hPa: C1 step over width*(that pressure)
    limiter_rel_width: float = 0.01      # e <= p and the humidity floors of the wet-bulb formula: C1 band width*(|a|+|b|)
    presence_width: float = 1.0e-9       # humidity of a dew point: C1 step over this many kg/kg above 1e-16 (SWISS indices: 0)
    newton_rel_width: float = 10.0       # stop of the moist-adiabat iteration at 0.03 K: C1 step over width*0.03 K below it (10: a
                                         # weight of at most 0.028 per update, all 21 updates run)


CAPE_PARCEL_WIDTH_FIELDS = ("temperature_width_K", "comparison_rel_width", "pressure_rel_width", "limiter_rel_width",
                            "presence_width", "newton_rel_width")
ICON_CAPE_PARCEL_HARD_LIMIT = dict.fromkeys(CAPE_PARCEL_WIDTH_FIELDS, 0.0)   # config._replace(**this): ICON

__param_spec__ = {
    "IconCapeParcelConfig": {
        "scheme_key": "atm.diag.IconCapeParcelConfig",
        "excluded": {
            "z_limit_m": "diagnostic convention: search height set by ICON's caller, not a closure",
            "wbl_C": "diagnostic convention: definition of the snowfall limit in ICON's caller, not a closure",
            "temperature_width_K": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "pressure_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "presence_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "newton_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
        },
        "params": {},
    },
}


class ParcelAscent(NamedTuple):
    """Result of :func:`icon_parcel_ascent`."""
    cape: jax.Array          # [J/kg]
    cape_3km: jax.Array      # [J/kg] up to the level nearest to 3000 m above ground
    cin: jax.Array           # [J/kg] positive; ICON_MISSING without an LFC or CAPE
    k_lcl: jax.Array         # level where the parcel is first saturated, -1 = none; no derivative
    k_lfc: jax.Array         # level of free convection, -1 = none; no derivative
    lifted_index: jax.Array  # [K] environment minus parcel at 500 hPa; ICON_MISSING if 500 hPa is not crossed
    z_lcl: jax.Array         # [m above ground] ICON_MISSING = none
    z_lfc: jax.Array         # [m above ground] ICON_MISSING = none


class _Parcel(NamedTuple):
    """What the ascent carries from one level to the next.  The three gates are bool in the hard form, weights 0..1 in the
    smooth one.  Where the start level is partly chosen, CAPE, CIN and the gates are sums over the parts that have started."""
    tp: jax.Array            # parcel temperature
    qvp: jax.Array           # parcel specific humidity
    thp: jax.Array           # theta_e held constant above the LCL
    buo: jax.Array           # virtual temperature excess
    cape: jax.Array
    cape_3km: jax.Array
    cin: jax.Array           # negative
    cin_help: jax.Array      # cin since the LFC was found, or since the start without one
    cin_above: jax.Array     # the part of cin_help above an LFC
    lcl: jax.Array           # level index, -1 = none
    lfc: jax.Array
    z_lcl: jax.Array         # height above ground
    z_lfc: jax.Array
    moist: jax.Array         # gate: the parcel is saturated
    free: jax.Array          # gate: an LFC was found
    second_lfc: jax.Array    # gate: an LFC above a capping inversion was found, the search is over
    lifted_index: jax.Array


# ------------------------------------------------------------------------------------------ gates, levels, columns
def _switches(config) -> Switches:
    widths = {k: getattr(config, k) for k in CAPE_PARCEL_WIDTH_FIELDS}
    for k, v in widths.items():
        validate_smoothing_width(f"IconCapeParcelConfig.{k}", v)
    return Switches(widths)


def _plus(gate, new):
    """The gate after ``new``, which is 0 where the gate is already open."""
    if is_bool(gate):
        return gate | new
    total = gate + as_weight(new, gate.dtype)
    return jnp.where(total > 1.0, 1.0, total)


def _without(here, gate):
    """The part of ``here`` that is not in ``gate``, of which every part is in ``here``."""
    if is_bool(gate):
        return here & ~gate
    here = as_weight(here, gate.dtype)
    return jnp.where(here > gate, here - gate, 0.0)


def _share(new, total):
    """``new / total``, 0 where the total is 0: the weight of the newest value in a mean over all found so far, 1 for the
    first one (which therefore replaces a missing value instead of being mixed with it)."""
    if is_bool(total):
        return new
    ok = total > 0.0
    return jnp.where(ok, stable_div(as_weight(new, total.dtype), jnp.where(ok, total, 1.0)), 0.0)


def _at_least(x, limit, hard, width, unit=1.0):
    """MAX of a temperature ``x`` (over ``unit``) and a limit: ``hard`` (ICON's operand order) at width 0, else C1 over the
    first ``width`` K above the limit and exact elsewhere."""
    return hard if width == 0 else max_c1(x, limit, unit / width)


def _check_level(name, k, nlev):
    if not 0 <= k < nlev:
        raise ValueError(f"{name} must be a level index 0..{nlev - 1}, got {k}")


# A level is an integer (-1 = not found) in the hard form.  In the smooth form it is an array of weights over the levels
# which sum to 1 (all 0 = not found): exactly one level outside the bands, so the two forms agree there.
def _is_weights(k):
    return jnp.issubdtype(jnp.asarray(k).dtype, jnp.floating)


def _at(x, k):
    """``x(k)`` on the trailing level axis, the weighted mean for weights."""
    if _is_weights(k):
        return jnp.sum(jnp.where(k > 0.0, x, 0.0) * k, axis=-1)
    return jnp.take_along_axis(x, k[..., None], axis=-1)[..., 0]


def _not_found(k):
    return ~jnp.any(k > 0.0, axis=-1) if _is_weights(k) else k < 0


def _search(test):
    """For tests that are weights: the weight that each level is the first from the top to pass, and that none does."""
    none = jnp.cumprod(1.0 - test, axis=-1)
    return test * jnp.concatenate([jnp.ones_like(none[..., :1]), none[..., :-1]], axis=-1), none[..., -1]


def _first(test, default):
    """The first level from the top where ``test`` holds, ``default`` if there is none."""
    if is_bool(test):
        return jnp.where(jnp.any(test, axis=-1), jnp.argmax(test, axis=-1), default)
    found, none = _search(test)
    if default < 0:
        return _share(found, jnp.sum(found, axis=-1, keepdims=True))
    return found + jnp.where(jnp.arange(test.shape[-1]) == default, none[..., None], 0.0)


def _level_sum(x, reverse=False):
    """Sum over the levels one after the other, from the top (``reverse``: from the surface), as ICON's loops."""
    x = jnp.moveaxis(x, -1, 0)
    return jax.lax.scan(lambda total, layer: (total + layer, None), jnp.zeros_like(x[0]), x, reverse=reverse)[0]


def _sum_below(x):
    """``x`` summed over the level itself and all levels below it."""
    return jnp.cumsum(x[..., ::-1], axis=-1)[..., ::-1]


def _above(x):
    """``x(k-1)``; the top level, which has none above it, gets its own."""
    return jnp.concatenate([x[..., :1], x[..., :-1]], axis=-1)


def _below(x):
    """``x(k+1)``; 0 for the lowest level, which has none below it."""
    return jnp.concatenate([x[..., 1:], jnp.zeros_like(x[..., :1])], axis=-1)


def _full_heights(hhl):
    return 0.5 * (hhl[..., :-1] + hhl[..., 1:])


def _nearest_level(x, target, kmoist, sw=None):
    """The level where ``x``, which increases downward, is nearest to ``target``; the lower one of two at the same
    distance; -1 if ``target`` is not bracketed.  ICON looks at the pairs of neighbours from ``kmoist`` down except
    the lowest pair, and the highest bracketing pair wins (:3253-3294, :3715-3728).  ``sw``: for an ``x`` that is
    model state; the smooth form blends the two levels of the pair near its middle."""
    k, above = jnp.arange(x.shape[-1]), _above(x)
    hit = (x >= target) & (above <= target) & (k > kmoist) & (k < x.shape[-1] - 1)
    lower_nearer = jnp.abs(x - target) <= jnp.abs(above - target)
    if sw is None or sw.w["comparison_rel_width"] == 0:
        nearest = jnp.where(lower_nearer, k, k - 1)
        return jnp.where(jnp.any(hit, axis=-1), _at(nearest, _first(hit, 0)), -1)
    lower = sw.le("comparison_rel_width", lower_nearer, jnp.abs(x - target) - jnp.abs(above - target),
                  jnp.abs(x - target) + jnp.abs(above - target))
    pair = k == _first(hit, -1)[..., None]
    return jnp.where(pair, lower, 0.0) + _below(jnp.where(pair, 1.0 - lower, 0.0))


# ------------------------------------------------------------------------------------------ thermodynamic functions
def _satpres(config):
    if config.itype_satpres not in _SATPRES:
        raise ValueError(f"IconCapeParcelConfig.itype_satpres must be 1 or 2, got {config.itype_satpres!r}")
    return _SATPRES[config.itype_satpres]


def icon_esat_water(t, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Saturation vapour pressure over water [Pa]; 0 at and below ``c4les`` (35.86 K, IFS 32.19 K), and for a NaN."""
    c3, c4 = _satpres(config)
    warm = t > c4 + _ESAT_T_MARGIN
    return jnp.where(warm, tetens_vapor_pressure(_exp, _C1ES, c3, c4, _TMELT, jnp.where(warm, t, _TMELT)), 0.0)


def icon_fqvs(e, p, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Specific humidity at vapour pressure ``e``, which is limited to the pressure ``p``."""
    width = _switches(config).w["limiter_rel_width"]
    e = fmin_gf10(e, p) if width == 0 else min_rel(e, p, width)
    return _RDV * e / (p - _O_M_RDV * e)


def icon_fthetae(t, p, q):
    """Equivalent potential temperature of saturated air [K], Bolton (1980) Eq. 28."""
    return _pow(_P0 / p, _KAPPA) * t * _exp(_ALVDCP * q / (t * (1.0 - q)))


def icon_dewpoint_water(q, p, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Dew point over water [K]; ``c4les`` where ``q <= 1e-16``."""
    c3, c4 = _satpres(config)
    moist = q > _DEWPOINT_Q_MIN
    z = _log(p / (_RDV / jnp.where(moist, q, 1.0) + _O_M_RDV) / _C1ES)
    present = _switches(config).gt("presence_width", moist, q - _DEWPOINT_Q_MIN, 1.0)
    return if_(present, (z * c4 - c3 * _TMELT) / (z - c3), c4)


def _lcl_temperature(t, q, p, config):
    """Temperature at the lifting condensation level [K], Bolton (1980) Eq. 15 with ICON's two limits (:2921-2925)."""
    width = config.temperature_width_K
    t_dew = icon_dewpoint_water(q, p, config)
    t_dew = _at_least(t_dew, _LCL_T_DEW_MIN, fmax_gf10(_LCL_T_DEW_MIN, t_dew), width)
    ratio = t / t_dew
    ratio = _at_least(ratio, 1.0, fmax_gf10(ratio, 1.0), width, unit=t_dew)
    return _LCL_T_OFFSET + 1.0 / (1.0 / (t_dew - _LCL_T_OFFSET) + _log(ratio) / _LCL_LOG_SCALE)


def _virtual_temperature(t, q):
    """ICON's form for this diagnostic: the factor takes the mixing ratio ``q / (1 - q)`` (:3878-3879)."""
    return t * (1.0 + _VTMPC1 * q / (1.0 - q))


# ------------------------------------------------------------------------------------------ parcel ascent
def _moist_adiabat(guess, thp, p, moist, config):
    """Temperature at which saturated air at ``p`` has the equivalent potential temperature ``thp``, and the number
    of updates.  ICON's iteration (:3835-3869): the slope is the difference over 1 K, the residual tested is
    the one BEFORE the update, and the updated value is kept."""
    sw, running = _switches(config), nonzero(moist)
    if sw.diff:
        # finite derivatives on the levels that do not use the result: there thp is 0 and the slope at _T_IDLE is not
        guess = jnp.where(running, guess, _T_IDLE)
    if sw.w["newton_rel_width"] > 0:
        running = as_weight(running, guess.dtype)

    def theta_e(t):
        return icon_fthetae(t, p, icon_fqvs(icon_esat_water(t, config), p, config))

    def update(_, state):
        t, running, count = state
        here = theta_e(t)
        new = t + (here - thp) / (theta_e(t - 1.0) - here)
        residual = jnp.abs(here - thp)
        stop = sw.gt("newton_rel_width", residual < _NEWTON_EPS, _NEWTON_EPS - residual, _NEWTON_EPS)
        return if_(running, new, t), and_(running, not_(stop)), count + nonzero(running)

    t, _, count = jax.lax.fori_loop(0, _NEWTON_MAX, update, (guess, running, jnp.zeros(moist.shape, dtype=int)))
    return t, count


def _ascent(te, qve, prs, hhl, kstart, qvp_start, te_start, kmoist, config, active=True):
    """The ascent and its profile: the :class:`_Parcel` after every level, the levels it visited, and the number of
    Newton updates (level axis first, starting with ``kmoist``)."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    sw, warm_width = _switches(config), config.temperature_width_K
    if _is_weights(kstart):                                  # a level is visited if the start is there or below
        at_start, visited = kstart, _sum_below(kstart)
        higher = _below(visited)
    else:
        kstart = jnp.broadcast_to(jnp.asarray(kstart), te.shape[:-1])
        at_start, visited, higher = (test(jnp.arange(nlev), kstart[..., None])
                                     for test in (jnp.equal, jnp.less_equal, jnp.less))
    visited = jnp.where(jnp.asarray(active)[..., None], visited, jnp.zeros_like(visited))
    tp_start = te_start * _pow(_P0 / _at(prs, kstart), _KAPPA)
    height = _full_heights(hhl) - hhl[..., -1:]
    k_3km = _nearest_level(-height, -_Z_CAPE_3KM, kmoist)

    # the level where the parcel reaches 500 hPa; the lowest level never is (_below gives 0 there)
    at_500 = (prs <= _P_SI_STOP) & (_below(prs) > _P_SI_STOP)
    if config.pressure_rel_width > 0:
        reached = sw.le("pressure_rel_width", prs <= _P_SI_STOP, prs - _P_SI_STOP, _P_SI_STOP)
        at_500 = jnp.where(jnp.arange(nlev) < nlev - 1, _search(reached[..., ::-1])[0][..., ::-1], 0.0)
    at_500 = and_(visited, at_500)
    at_500 = _share(at_500, at_500 if is_bool(at_500) else _sum_below(at_500))

    def step(c, level):
        k, here, start, is_higher, crossed, t_env, q_env, p, dz, z = level

        # dry ascent until the parcel is saturated
        t_dry = tp_start * _pow(p / _P0, _KAPPA)
        q_sat = icon_fqvs(icon_esat_water(t_dry, config), p, config)
        saturated = sw.le("comparison_rel_width", qvp_start >= q_sat, q_sat - qvp_start,
                          jnp.abs(q_sat) + jnp.abs(qvp_start))
        new_lcl = and_(saturated, _without(here, c.moist))
        moist = _plus(c.moist, new_lcl)
        wet = _share(moist, here)                            # among the parts present at this level
        lcl_share = _share(new_lcl, moist)
        thp = if_(lcl_share, icon_fthetae(t_dry, p, qvp_start), c.thp)

        # moist ascent, on the LCL level too; first guess: the temperature so far, on the start level the environment's
        guess = if_(_share(start, here), t_env, if_(_share(c.moist, moist), c.tp, t_dry))
        t_moist, count = _moist_adiabat(guess, thp, p, moist, config)
        tp = if_(wet, t_moist, t_dry)
        qvp = if_(wet, icon_fqvs(icon_esat_water(t_moist, config), p, config), qvp_start)

        tv_env = _virtual_temperature(t_env, q_env)
        buo = _virtual_temperature(tp, qvp) - tv_env

        def work(excess):
            return excess / tv_env * _GRAV * dz

        # LFC: the first level with positive buoyancy.  Where buoyancy turns positive again above it, everything restarts once if
        # _CC_COMP times the CIN in between exceeds the CAPE so far (a capping inversion).  ICON asks "c.buo <= 0" and "no CAPE
        # so far" for the first level too, which is the same; the gate ``free`` cannot miss an LFC when buo is 0 up to round-off,
        # as at every start level (RULES.md, "Round-off")
        if warm_width > 0:
            buo = jnp.where(jnp.isnan(buo), 0.0, buo)        # fails every test in ICON
        inversion = sw.cgt(_CC_COMP * jnp.abs(c.cin_above) > c.cape, _CC_COMP * jnp.abs(c.cin_above), c.cape)
        buoyant = sw.gt("temperature_width_K", buo > 0.0, buo, 1.0)
        first = and_(buoyant, _without(here, c.free))
        # CAPE so far belongs to the part that has an LFC (``c.free``): ``again`` is the share of that part which restarts
        again = and_(buoyant, sw.le("temperature_width_K", c.buo <= 0.0, c.buo, 1.0), inversion,
                     not_(_share(c.second_lfc, c.free)))
        restart = and_(c.free, again)
        free = _plus(c.free, first)
        found = _share(_plus(first, restart), free)          # weight of an LFC here among all found so far
        lfc = jnp.where(nonzero(found), k, c.lfc)

        if warm_width == 0:
            gain = jnp.where((buo >= 0.0) & (k <= lfc), work(buo), 0.0)
            loss = jnp.where(buo < 0.0, work(buo), 0.0)
        else:
            gain = work(positive_part_c1(buo, 1.0 / warm_width))
            loss = -work(positive_part_c1(-buo, 1.0 / warm_width))
        loss_above = if_(c.free, loss, 0.0)
        gain, loss = if_(here, gain, 0.0), if_(is_higher, loss, 0.0)
        above = if_(again, 0.0, c.cin_above)
        new = _Parcel(
            tp=tp, qvp=qvp, thp=thp, buo=buo,
            cape=if_(again, 0.0, c.cape) + gain,
            cape_3km=if_(again, 0.0, c.cape_3km) + jnp.where((k_3km >= 0) & (k >= k_3km), gain, 0.0),
            cin=c.cin + loss,
            cin_help=if_(buoyant, 0.0, c.cin_help - c.cin_above) + above + loss,
            cin_above=above + loss_above,
            lcl=jnp.where(nonzero(new_lcl), k, c.lcl), lfc=lfc,
            z_lcl=if_(lcl_share, z, c.z_lcl), z_lfc=if_(found, z, c.z_lfc),
            moist=moist, free=free, second_lfc=_plus(c.second_lfc, restart),
            lifted_index=if_(crossed, t_env - tp, c.lifted_index))
        new = jax.tree.map(lambda a, b: jnp.where(nonzero(here), a, b), new, c)
        return new, (new, nonzero(here), count)

    fields = (visited, at_start, higher, at_500, te, qve, prs, hhl[..., :-1] - hhl[..., 1:], height)
    levels = (jnp.arange(kmoist, nlev), *(jnp.moveaxis(x[..., kmoist:], -1, 0) for x in fields))
    zero = jnp.zeros_like(te[..., 0])
    none = jnp.full(zero.shape, -1)
    closed = none >= 0 if is_bool(visited) and not sw.diff else zero
    start = _Parcel(tp=zero, qvp=zero, thp=zero, buo=zero, cape=zero, cape_3km=zero, cin=zero, cin_help=zero, cin_above=zero,
                    lcl=none, lfc=none, z_lcl=zero + ICON_MISSING, z_lfc=zero + ICON_MISSING,
                    moist=closed, free=closed, second_lfc=closed, lifted_index=zero + ICON_MISSING)
    c, profile = jax.lax.scan(jax.checkpoint(step), start, levels, reverse=True)
    cin = jnp.where((c.lfc < 0) | (jnp.abs(c.cape) < _CAPE_MIN), ICON_MISSING, _share(jnp.abs(c.cin - c.cin_help), c.free))
    return ParcelAscent(c.cape, c.cape_3km, cin, c.lcl, c.lfc, c.lifted_index, c.z_lcl, c.z_lfc), profile


def icon_parcel_ascent(te, qve, prs, hhl, kstart, qvp_start, te_start, kmoist: int,
                       config: IconCapeParcelConfig = IconCapeParcelConfig()) -> ParcelAscent:
    """Lift a parcel of temperature ``te_start`` and humidity ``qvp_start`` from level ``kstart``: dry adiabatic to
    the first level where it is saturated, then at constant equivalent potential temperature without condensate.
    ``te, qve, prs`` are the environment [K, kg/kg, Pa].  ``kstart`` is an integer, or weights over the levels that sum to 1."""
    return _ascent(te, qve, prs, hhl, kstart, qvp_start, te_start, kmoist, config)[0]


def icon_cape_cin_ml(te, qve, prs, hhl, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``cape_ml, cin_ml, cape_3km, lcl_ml, lfc_ml`` [J/kg, J/kg, J/kg, m, m above ground] of the parcel with the mean
    humidity and potential temperature of the levels in the lowest 50 hPa (every level counts the same), started from
    the highest level in the lowest 25 hPa."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    sw, used = _switches(config), jnp.arange(nlev) >= kmoist
    p_low = prs[..., -1:]

    def closer(hard, depth):                                 # to the lowest level than depth
        return and_(used, sw.gt("pressure_rel_width", hard, prs - (p_low - depth), depth))

    layer = closer(prs > p_low - _ML_DEPTH, _ML_DEPTH)
    kstart = _first(closer(prs > p_low - 0.5 * _ML_DEPTH, 0.5 * _ML_DEPTH), nlev - 1)
    count = nlev - _first(layer, nlev) if is_bool(layer) else jnp.sum(layer, axis=-1)

    def mean(x):
        return _level_sum(if_(layer, x, 0.0), reverse=True) / jnp.where(count > 0, count, 1)

    # no level in the layer (a NaN pressure): the lowest level (:2812-2814)
    t_mean = mean(te * _pow(_P0 / prs, _KAPPA)) * _pow(_at(prs, kstart) / _P0, _KAPPA)
    a = icon_parcel_ascent(te, qve, prs, hhl, kstart, jnp.where(count > 0, mean(qve), qve[..., -1]),
                           jnp.where(count > 0, t_mean, te[..., -1]), kmoist, config)
    return a.cape, a.cin, a.cape_3km, a.z_lcl, a.z_lfc


def icon_cape_cin_mu(te, qve, prs, hhl, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``cape_mu, cin_mu`` [J/kg] of the parcel from the lowest level, not higher than ``z_limit_m`` above ground, whose
    theta_e exceeds that of the level above it (``kmoist`` if there is none)."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    sw, width = _switches(config), config.temperature_width_K
    t_lcl = _lcl_temperature(te, qve, prs, config)
    p_lcl = prs * _pow(t_lcl / te, 1.0 / _KAPPA)
    low = _full_heights(hhl) - hhl[..., -1:] <= config.z_limit_m
    theta_e = jnp.where(low, icon_fthetae(t_lcl, p_lcl, qve), -jnp.inf)       # ICON: -HUGE
    increase = theta_e > _above(theta_e)
    if width > 0:                                            # the highest level below the limit has nothing to be compared with
        pair = low & _above(low)
        excess = jnp.where(pair, theta_e - _above(theta_e), 0.0)
        increase = jnp.where(pair, sw.gt("temperature_width_K", increase, excess, 1.0), as_weight(increase, te.dtype))
    from_below = _first(and_(increase, jnp.arange(nlev) > kmoist)[..., ::-1], nlev - 1 - kmoist)
    kstart = from_below[..., ::-1] if _is_weights(from_below) else nlev - 1 - from_below
    a = icon_parcel_ascent(te, qve, prs, hhl, kstart, _at(qve, kstart), _at(te, kstart), kmoist, config)
    return a.cape, a.cin


def icon_cape_cin_mu_cosmo(te, qve, prs, hhl, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``cape_mu, cin_mu`` [J/kg] of the parcel with the largest CAPE among one ascent from every level less than
    300 hPa above the lowest one; the highest start level wins a tie."""
    _check_level("kmoist", kmoist, te.shape[-1])
    sw = _switches(config)
    te, qve, prs = map(jnp.asarray, (te, qve, prs))     # indexed by a traced level

    def lift(k):
        limit = prs[..., -1] - _MU_DEPTH
        near = sw.gt("pressure_rel_width", prs[..., k] > limit, prs[..., k] - limit, _MU_DEPTH)
        a = _ascent(te, qve, prs, hhl, k, qve[..., k], te[..., k], kmoist, config, active=nonzero(near))[0]
        return if_(near, a.cape, 0.0), a.cin

    cape, cin = jax.vmap(lift)(jnp.arange(kmoist, te.shape[-1]))
    if config.comparison_rel_width == 0:
        best = jnp.argmax(cape, axis=0)[None]
        return tuple(jnp.take_along_axis(x, best, axis=0)[0] for x in (cape, cin))

    def larger(best, new):
        w = sw.cgt(None, new[0], best[0])
        both = (best[1] != ICON_MISSING) & (new[1] != ICON_MISSING)
        return (if_(w, new[0], best[0]),
                jnp.where(both, if_(w, new[1], best[1]), jnp.where(w > 0.0, new[1], best[1]))), None

    return jax.lax.scan(larger, (jnp.zeros_like(cape[0]), jnp.full_like(cin[0], ICON_MISSING)), (cape, cin))[0]


def icon_si_sli_swiss(te, qve, prs, hhl, u, v, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """``si, sli, swiss12, swiss00`` [K]: Showalter index (parcel from the highest level with at least 850 hPa), surface
    lifted index (from the lowest level), and the two SWISS thunderstorm indices (Huntrieser et al. 1997)."""
    nlev = te.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    sw = _switches(config)

    def lifted_index(k):
        return icon_parcel_ascent(te, qve, prs, hhl, k, _at(qve, k), _at(te, k), kmoist, config).lifted_index

    lowest = jnp.full(te.shape[:-1], nlev - 1)
    below_850 = sw.le("pressure_rel_width", prs >= _P_SI_START, _P_SI_START - prs, _P_SI_START)
    k_850 = _first(and_(below_850, jnp.arange(nlev) >= kmoist), nlev - 1)
    si = jnp.where(prs[..., -1] < _P_SI_START, ICON_MISSING, lifted_index(k_850))
    sli = lifted_index(lowest)

    z = _full_heights(hhl)
    k_600, k_650 = (_nearest_level(prs, p, kmoist, sw) for p in (_P_SWISS00, _P_SWISS12))
    k_3km, k_6km = (_nearest_level(-z, -height, kmoist) for height in (_Z_SWISS_LOW, _Z_SWISS_HIGH))

    def speed(k):
        return sw.sqrt(_at(u, k) * _at(u, k) + _at(v, k) * _at(v, k))

    e = prs * qve / (qve + _RDV * (1.0 - qve))
    dry = e <= 0.0                                           # no dew point; the formula tends to _SW_B
    x = _log(jnp.where(dry, 1.0, e) / _SW_ES0)
    spread = te - if_(sw.gt("presence_width", ~dry, qve, 1.0), (_SW_T0 * _SW_A - x * _SW_B) / (_SW_A - x), _SW_B)
    spread = _at_least(spread, 0.0, fmax_gf10(spread, 0.0), config.temperature_width_K)

    def dew_point_depression(k):
        """And where it is missing."""
        return _at(spread, k), _not_found(jnp.where(dry, 0.0, k)) if _is_weights(k) else _not_found(k) | _at(dry, k)

    depression, missing = dew_point_depression(k_600)
    swiss00 = si + _SW00_SHEAR * (speed(k_6km) - speed(k_3km)) + _SW00_DEWP * depression
    swiss00 = jnp.where(missing | (k_3km < 0) | (k_6km < 0) | (si < _SI_DEFINED), ICON_MISSING, swiss00)
    depression, missing = dew_point_depression(k_650)
    swiss12 = sli - _SW12_SHEAR * (speed(k_3km) - speed(lowest)) + _SW12_DEWP * depression
    return si, sli, jnp.where(missing | (k_3km < 0), ICON_MISSING, swiss12), swiss00


# ------------------------------------------------------------------------------------------ other column diagnostics
def icon_cloud_top(clc, h, kmoist: int, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Height ``h`` of the highest level, from ``kmoist`` down, with a cloud cover above 0.5; ICON_MISSING without one."""
    nlev = clc.shape[-1]
    _check_level("kmoist", kmoist, nlev)
    cloudy = _switches(config).cgt(clc > _CLC_TOP, clc, _CLC_TOP)
    k = _first(and_(cloudy, jnp.arange(nlev) >= kmoist), -1)
    return jnp.where(_not_found(k), ICON_MISSING, _at(h, k))


def _wet_bulb_C(t, p, q, config):
    """Wet-bulb temperature after Egger and Joss [deg C] (:254-267).  The operands of the three MAX stand as gfortran
    compiled them, not as ICON writes them (RULES.md C11)."""
    width = config.limiter_rel_width
    fmax = fmax_gf10 if width == 0 else lambda a, b: max_rel(a, b, width)
    p_hpa = p / _HPA
    e = fmax(_WB_FLOOR, q) * p_hpa / (_ZE + _ZF * fmax(q, _WB_FLOOR))
    x = _log10(fmax(_WB_FLOOR, e)) - _ZA
    t_dew = (_ZD * x - _ZC) / (x - _ZB)
    tl, tp = (t - _TMELT) * _DECI, (t_dew - _TMELT) * _DECI      # tenths of a degree
    zt = tp + _ZG * (tl - tp) * (_ZH - tp / _ZI)
    return _ZL * (tp + (tl - tp) / (1.0 + _ZM * _exp(_ZN * zt / (_ZO + zt)) / (p_hpa * _DECI)))


def icon_snowfall_limit(temp, pres, qv, hhl, hhl_ref, config: IconCapeParcelConfig = IconCapeParcelConfig()):
    """Height above sea level [m] where the wet-bulb temperature reaches ``wbl_C``, interpolated upward from the first
    level that is as warm; ICON_MISSING_SNOWLMT without one.  ``hhl_ref`` ``(nlev + 1)`` are the half levels over sea
    level: the search starts one level below the first of them under 8000 m (on the third level if there is none).  If the
    first level searched and the one above it are both as warm, ICON extrapolates from them: any height, infinite if they are
    equally warm."""
    sw, wbl, nlev = _switches(config), config.wbl_C, temp.shape[-1]
    hhl_ref = jnp.asarray(hhl_ref)
    if hhl_ref.shape != (nlev + 1,):
        raise ValueError(f"hhl_ref must have the shape ({nlev + 1},), got {hhl_ref.shape}")
    wet = _wet_bulb_C(temp, pres, qv, config)
    top = _first(hhl_ref < _Z_SNOW_TOP, 1)
    warm = sw.le("temperature_width_K", wet >= wbl, wbl - wet, 1.0)
    k = _first(and_(warm, jnp.arange(nlev) > top), -1)
    z = _full_heights(hhl)
    colder = _above(wet) - wet
    if config.temperature_width_K > 0:       # a level that is not yet as warm gives its own height; no 0 / 0 where it is not used
        colder = jnp.where((colder == 0.0) & ((k <= 0.0) | (wet <= wbl)), 1.0, colder)
        wet = max_c1(wet, wbl, 1.0 / config.temperature_width_K)
    limit = z + (_above(z) - z) * ((wbl - wet) / colder)
    return jnp.where(_not_found(k), ICON_MISSING_SNOWLMT, _at(limit, k))


def icon_vertical_integral(hhl, f, zlow: float, zup: float, above_ground: bool, mean: bool = False,
                           rescale: bool = False, kstart: int = 0):
    """Integral of ``f`` [f m] over the heights ``zlow`` to ``zup`` (above ground, else above sea level).  ``mean``: divided
    by the thickness found inside the column; else ``rescale``: that mean times ``zup - zlow``, so that parts below
    the surface or above the top count with the mean value.  ``kstart`` is the first level summed."""
    _check_level("kstart", kstart, f.shape[-1])
    z = hhl - (hhl[..., -1:] if above_ground else 0.0)
    upper, lower = z[..., :-1], z[..., 1:]
    inside = (lower <= zup) & (upper >= zlow) & (jnp.arange(f.shape[-1]) >= kstart)
    dz = jnp.where(inside, fmin_gf10(upper, zup) - fmax_gf10(lower, zlow), 0.0)
    total, depth = _level_sum(jnp.where(inside, f * dz, 0.0)), _level_sum(dz)
    if not (mean or rescale):
        return total
    thick = depth > _DZ_MIN
    average = total / jnp.where(thick, depth, 1.0)
    return jnp.where(thick, average if mean else average * (zup - zlow), total)
