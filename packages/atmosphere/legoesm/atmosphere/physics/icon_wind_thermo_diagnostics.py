"""ICON 2026.10 wind, thermodynamic and convection diagnostics (``src/atm_phy_nwp/mo_opt_nwp_diagnostics.f90``).

Output diagnostics only; nothing feeds back on the model state.  One function per ICON routine, except where noted:

* :func:`icon_omega` -- ``compute_field_omega`` (:305);
* :func:`icon_lpi_column`, :func:`icon_lpi_environment` -- ``compute_field_lpi`` (:1130), lightning potential index: the
  column integral, and the test on the updrafts of the neighbouring cells.  The average over neighbours is the caller's;
* :func:`icon_ceiling` -- ``compute_field_ceiling`` (:1610);
* :func:`icon_shallow_convection_height` -- ``compute_field_hbas_sc`` (:1718) and ``compute_field_htop_sc`` (:1782);
* :func:`icon_updraft_helicity_max` -- ``compute_field_uh_max`` (:2394);
* :func:`icon_vorticity_ctmax` -- ``compute_field_vorw_ctmax`` (:2493);
* :func:`icon_w_ctmax` -- ``compute_field_w_ctmax`` (:2579);
* :func:`icon_sunshine_duration` -- ``compute_field_dursun`` (:5263);
* :func:`icon_updraft_duration` -- ``compute_updraft_duration`` (:5386);
* :func:`icon_wind_shear` -- ``compute_field_wshear`` (:5555); :func:`icon_lapse_rate` -- ``compute_field_lapserate`` (:5617);
* :func:`icon_storm_relative_helicity` -- ``compute_field_srh`` (:5737);
* :func:`icon_visibility` -- ``compute_field_visibility`` (:6044);
* :func:`icon_inversion_height` -- ``compute_field_inversion_height`` (:6306).

Arrays are ``(..., nlev)``, half-level fields (``z_ifc``, ``w``) ``(..., nlev + 1)``; index 0 is the model top, the last half
level is the surface.  Heights are positive upward and above sea level unless a name says otherwise, ``w`` is positive
upward, pressure increases downward.  Level indices are 0-based (ICON: 1-based).  ``kstart`` is the first level used, a static
integer without a default (ICON's ``kstart_moist`` minus 1, where its moist physics starts).  Vorticity, sun elevation, radiation
and the convection levels are plain inputs.

Properties of ICON a user should know:

* :func:`icon_lapse_rate` is dT/dz: negative where the air cools with height;
* :func:`icon_updraft_duration` counts whole seconds: a time step of 22.5 s adds 22 s;
* ICON's :func:`icon_storm_relative_helicity` has no storm motion without wind shear: NaN (0/0) in the hard form;
* the pieces of the humidity fit in :func:`icon_visibility` (variants 1, 2) do not join: ICON jumps at 40 and 98.2 % humidity.

KNOWN DIFFERENCES from ICON at the default widths (RULE 5).  ``config._replace(**ICON_WIND_THERMO_DIAG_HARD_LIMIT)`` is ICON: bit
for bit with glibc's ``exp``, ``log``, ``sin``, ``asin`` and ``pow`` and the XLA flags of the comparison; with XLA's own functions
and default flags (CPU, double precision) within 1.4e-9 m of visibility, 6.1e-11 s of sunshine and 2.3e-13 m2/s2 of helicity on
the 400 banked columns, and within the last digits elsewhere.  Each switch is a C1 ramp on one side of ICON's threshold; outside its
band the default is ICON too, up to round-off.  ``MAX`` and ``MIN`` are exact at a tie and never pass the larger (smaller) operand, so
a largest w kept over many steps, an accumulated cover that has reached 1 and a ratio of 100 % do not drift.  Gaps on the banked columns
(tests/atmosphere/icon_wind_thermo_diag_smooth_gaps.json) at 0.3 of the band unless noted; just beyond a threshold the gap is the whole
jump that ICON makes there:

* ``temperature_width_K`` = 0.1.  A level up to 0.1 K warmer than 0 C or colder than -20 C counts in part in the lightning index:
  5.0 J/kg, 19 J/kg if it is the only one.
* ``comparison_rel_width`` = 0.01.
  Cover 0.500 to 0.510: the ceiling is a mean with the next cloudy level above it, or with ICON's height for "no ceiling"; 3.2 km
  (10.4 km one ulp above 0.5), 1.2 km in the random columns.  A new maximum of the other sign that is up to 2 % larger in magnitude than
  the old one replaces it in part: 430 m2/s2, 0.016 1/s; the value kept can then be close to 0, and a later, weaker one that ICON would
  ignore takes its place.  Updraft of 9.8 to 10 m/s: a duration of 94 s where ICON has 0.  Updraft of 0.49 to 0.5 m/s: 0.05 J/kg; 0.49 to
  0.5 of the neighbours with an updraft: 4.8 J/kg.  Humidity fit: 56 m at 40 %, 570 m at 99 %.  Net shortwave of 1.00e-4 to 1.02e-4 W/m2:
  16 s of clear-sky sunshine per step of 20 s; the relative sunshine is up to 55 points off (70 just beyond the limit of the net flux)
  until the clear-sky duration has reached 1 % of a step.  Lapse rate, over 1 % of a layer: 3.6e-6 K/m just below a level, 5.3e-3 K/m
  (nearly all of it) where both pressures are close to that of the third-lowest level.  A weak inversion below a strong one: the
  mean of both heights, 630 m.
* ``limiter_rel_width`` = 0.01.  Visibility 320 m (saturation, nearly equal humidities on two levels, the cap of 90 km), lightning
  index 0.7 J/kg, relative sunshine 0.15 points, updraft duration 0.02 s, lapse rate 1.4e-5 K/m.
* ``presence_width`` = 1e-9.  Traces of hydrometeors below 1e-9 kg/m3 dim less: 5 m of visibility.  A water column below 1e-9 of the air
  mass: 0.1 s of clear-sky sunshine.
* ``wind_width_m_s`` = 0.01.  Largest w 1.5 mm/s.  Updrafts below 1 cm/s: 0.08 m2/s2 of helicity.  Wind shear below 1 cm/s: the
  storm moves with the mean wind and a part of the 7.5 m/s to its right, 29 m2/s2; without shear the default is finite, ICON is NaN.

The updraft flag of :func:`icon_lpi_column` and the mask of :func:`icon_updraft_duration` are bools in the hard form and weights 0..1 at
the default.  A level where cloud and rain water add up to less than 0 adds nothing to the default lightning index; ICON's can be NaN.

NOT SMOOTH: whether there is an inversion.  -99.99 is a flag and never mixed into a height, so both heights jump where the last candidate
disappears.  A maximum by magnitude has no derivative at the one point where the new and the stored value are both 0; the one returned
follows the new value.  ``icon_visibility`` with ``qi_grid``: where the total ice is the snow alone (no ice, grid scale or
subgrid) and the graupel is negative, total minus snow is a rounding error whose sign decides whether the derivative is 0.
The old relative sunshine is cut to 0..100 exactly: results of this function are inside.  Exact because they do not
depend on the model state: tests on heights and on the sun's position, level numbers and type of the convection.  ``MAX(ice species, 0)``
in the lightning index is ICON's: at 0 the root that follows has slope 0.

Oracle, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_opt_diag_wind_thermo/RULES.md``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.icon_cape_parcel import (
    IconCapeParcelConfig,
    icon_esat_water,
    icon_vertical_integral,
)
from legoesm.atmosphere.physics.icon_nwp_util_phys import (
    ICON_NWP_UTIL_PHYS_HARD_LIMIT,
    IconNwpUtilPhysConfig,
    inversion_level_weights,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    Switches,
    and_,
    fmax_gf10,
    fmin_gf10,
    if_,
    is_bool,
    or_,
)
from legoesm.core.smooth import (
    max_c1,
    positive_part_c1,
    positive_part_rel,
    sqrt_rel,
    stable_div,
    step_rel,
    validate_smoothing_width,
)

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON output diagnostics of a column: pressure velocity, lightning potential index, ceiling, height of shallow convection, "
        "updraft helicity, low-level vorticity and largest w of a cell track, sunshine and updraft duration, wind shear, lapse rate, "
        "storm-relative helicity, visibility, inversion height"
    ),
    "inputs": {
        "z_ifc": "m above sea level (half levels)", "z_mc": "m above sea level (full levels)", "z_sfc": "m above sea level", "dz": "m",
        "temp": "K", "pres": "Pa", "p_lowest": "Pa", "exner": "1", "theta_v": "K", "rho": "kg/m3", "u": "m/s", "v": "m/s", "wind": "m/s",
        "w": "m/s (half levels)", "vor": "1/s", "qv": "kg/kg", "qc": "kg/kg", "qr": "kg/kg", "qi": "kg/kg", "qs": "kg/kg",
        "qg": "kg/kg", "qh": "kg/kg", "qgl": "kg/kg", "qhl": "kg/kg", "qc_grid": "kg/kg", "qi_grid": "kg/kg",
        "clc": "1 (cloud cover 0..1)", "updraft_fraction": "1", "cosmu0": "1 (cosine of the solar zenith angle)",
        "sw_net_sfc": "W/m2", "sw_up_sfc": "W/m2", "sw_down_diffuse_sfc": "W/m2", "twater": "kg/m2", "dt": "s",
        "solar_constant": "W/m2", "threshold": "W/m2", "threshold_width": "W/m2", "heights": "m above ground", "z_top": "m above ground",
        "p_upper": "Pa", "p_lower": "Pa", "kstart": "1 (0-based level index)", "k950": "1 (0-based level index)",
        "uh_max": "m2/s2", "vorw_ctmax": "1/s", "w_ctmax": "m/s", "dursun": "s", "dursun_m": "s", "dursun_r": "percent", "wdur": "s",
    },
    "outputs": {
        "omega": "Pa/s", "lpi": "J/kg", "updraft": "1 (bool, or weight 0..1)", "ceiling": "m above sea level",
        "shallow_convection_height": "m above sea level", "uh_max": "m2/s2", "vorw_ctmax": "1/s", "w_ctmax": "m/s", "wdur": "s",
        "dursun": "s", "dursun_m": "s", "dursun_r": "percent", "wind_shear": "m/s", "lapse_rate": "K/m", "srh": "m2/s2",
        "visibility": "m", "inversion_height": "m above sea level", "entrainment_zone_base": "m above sea level",
    },
    "sign_convention": (
        "index 0 is the model top, heights and w positive upward, omega positive downward; lapse rate = dT/dz (negative where the air "
        "cools with height); vorticity positive cyclonic on the northern hemisphere; net and diffuse shortwave positive downward, "
        "reflected shortwave positive upward; -99.99 = no inversion"
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public mo_opt_nwp_diagnostics.f90; Lynn and Yair (2010), Prediction of lightning flash density with the "
        "WRF model; Bunkers et al. (2000), Predicting Supercell Motion Using a New Hodograph Technique; Allen et al. (2006), "
        "clear-sky irradiance"
    ),
    "idealized_test": (
        "closed forms in tests/atmosphere/test_icon_wind_thermo_diag_oracle.py: straight shear has the helicity 7.5 m/s times the wind "
        "difference, fully charged water the index w squared, a constant temperature gradient its own lapse rate"
    ),
}

# --- thermodynamic constants (mo_physical_constants.f90) ---
_GRAV = constants.g_icon
_TMELT = constants.T_freeze
_RDV = constants.R_d_icon / constants.R_v              # rdv
_O_M_RDV = 1.0 - constants.R_d_icon / constants.R_v    # o_m_rdv
# --- lightning potential index, Lynn and Yair (2010) (:1195-1222, :1289-1331) ---
_LPI_DEPTH_K = 20.0                                    # charge separation between tmelt - 20 K and tmelt
_LPI_W_MIN = 0.5                                       # [m/s] updraft in the integral, and for the environment test
_LPI_QG_LOW, _LPI_QG_HIGH = 0.0002, 0.001              # [kg/kg] graupel ramp
_LPI_FRACTION_MIN = 0.5                                # share of neighbouring cells with an updraft
_Q_SUM_MIN = 1.0e-20                                   # [kg/kg] floor of the denominators
_LPI_DEPTH_MIN = 1.0e-30                               # [m]
# --- ceiling (:1633, :1642, :1659, :1685) ---
_CLC_BASE = 0.5
_CLC_DECORRELATION = 2000.0                            # [m]
_CLC_EPS = 1.0e-7
_NO_CEILING = 16000.0                                  # [m above ground] variant 2 without a cloud base
_KTYPE_SHALLOW = 2
# --- cell tracks (:2441-2444, :2535, :2617) ---
_UH_LIFT = 500.0                                       # [m] layers from this height on start at least as far above ground
_VORW_TOP_MSL, _VORW_DEPTH = 3000.0, 1500.0            # [m]
_W_CTMAX_TOP = 10000.0                                 # [m above sea level]
# --- sunshine duration; clear-sky sun after Allen et al. (2006) Eq. 17 (:5287, :5351-5355) ---
_COSMU0_DARK = 1.0e-9
_SUN_FLUX_MIN, _SUN_SIN_MIN = 0.0001, 0.0001           # [W/m2], sine of the elevation
_CS_FACTOR, _CS_AIR, _CS_TURBIDITY = 0.94, 0.00146, 0.8
_CS_WATER, _CS_WATER_EXP = 0.075, 0.4
_PA_PER_KPA = 1.0e3
_PERCENT, _PER_PERCENT = 100.0, 0.01
# --- updraft duration (:5428) ---
_W_UPDRAFT = 10.0                                      # [m/s]
# --- lapse rate (:5717) ---
_DZ_LAPSE_MIN = 1.0e-6                                 # [m]
# --- storm motion after Bunkers et al. (2000) (:5768) ---
_BUNKERS_SPEED = 7.5                                   # [m/s] to the right of the shear
# --- visibility (:6072-6078, :6157-6281); C in g/m3, extinction a C**b in 1/km ---
_VIS_LEVELS = 3                                        # hydrometeors: maximum over the lowest levels
_VIS_RH_LOW, _VIS_RH_HIGH = 40.0, 98.2                 # [%] pieces of the humidity fit [m]
_VIS_FIT_LOW = (88950.37269485, 327.73380915)
_VIS_FIT_MID = (2.74158753e-04, 8.04508715e-02, 9.4148139, 5.78127237e+02, 1.82682914e+04, 1.54588988e+05)
_VIS_FIT_HIGH = (1171.04931497, 117111.72541055)
_VIS_FIT_3 = (90.0, 257.44, 471.29, 301.85)            # variant 3: cubic in the relative humidity (0..1) [km]
_VIS_THETA_INV = 5.0                                   # [K] variant 3: haze under an inversion stronger than this
_VIS_HAZE_MIN = 1.0                                    # [km] lower limit of the visibility through haze
_VIS_SHEAR_MIN, _VIS_SHEAR_RANGE, _VIS_SHEAR_TOP = 4.0, 2.0, 10.0   # [m/s], [m/s], [km]
_EXT_CLOUD, _EXT_ICE, _EXT_RAIN, _EXT_GRAUPEL = 144.7, 327.8, 2.24, 4.0
_EXT_SNOW_DRY, _EXT_SNOW_WET, _T_SNOW_DRY = 10.0, 6.0, 271.15       # wet from 1 K above on
_EXP_CLOUD, _EXP_PRECIP = 0.88, 0.75                   # ice and snow: 1
_EXT_MIN = 1.0e-10                                     # [1/km]
_M_PER_KM = _G_PER_KG = 1000.0
_LOG_CONTRAST = float(np.float32(-math.log(np.float32(0.02))))      # -log(0.02): ICON's literal has no kind, single precision
_VIS_MAX = 90.0                                        # [km]
_NIGHT_FACTOR, _KM_PER_MILE, _NIGHT_EXP = 1.69, 1.609, 0.86         # variant 1, Rasmussen
_NIGHT_MIN, _NIGHT_MAX, _NIGHT_REF, _NIGHT_REF_EXP = 1.25, 2.25, 0.05, 0.25
_COSMU0_DAY = 0.1                                      # twilight: cosine of the zenith angle 0 to this
# --- inversion height (:6322) ---
NO_INVERSION = -99.99

_exp = jnp.exp     # hooks: the oracle comparison swaps in glibc's functions
_log = jnp.log
_sin = jnp.sin
_asin = jnp.arcsin
_pow = jnp.power


class IconWindThermoDiagConfig(NamedTuple):
    """ICON's namelist settings of these diagnostics, with ICON's defaults (``mo_nwp_tuning_nml.f90:566-567, 617``), and the widths
    of the smooth form."""
    itype_satpres: int = 1            # saturation coefficients: 1 = DWD, 2 = IFS
    itune_ceiling_diag: int = 1       # 1 = first layer with cover > 1/2; 2 = cover accumulated upwards with overlap
    itune_vis_diag: int = 1           # 1 = first version; 2 = other day-night factor; 3 = 2 with another humidity fit
    tune_dursun_scaling: float = 1.0  # factor on the direct irradiance
    # --- RULE 5 smoothing widths, 0 = ICON's hard switch ---
    temperature_width_K: float = 0.1     # limits 0 and -20 C of the lightning index: C1 step over this many K
    comparison_rel_width: float = 0.01   # other tests: C1 step over width*(|a|+|b|); layer of a pressure, two heights apart: over this
                                         # part of the layer's thickness; first sunshine: of the time step
    limiter_rel_width: float = 0.01      # MAX, MIN and the corners of ICON's ramps: C1 band of this relative width beyond the limit;
                                         # sqrt(a b)/(a+b) in the lightning index: C1 below this value
    presence_width: float = 1.0e-9       # hydrometeors in the visibility [kg/m3], column water of the clear-sky sun [share of the
                                         # air mass]: C1 step above 0
    wind_width_m_s: float = 0.01         # w > 0 in the helicity, largest w, wind shear > 0 in the storm motion: C1 over this many m/s


WIND_THERMO_DIAG_WIDTH_FIELDS = ("temperature_width_K", "comparison_rel_width", "limiter_rel_width", "presence_width",
                                 "wind_width_m_s")
ICON_WIND_THERMO_DIAG_HARD_LIMIT = dict.fromkeys(WIND_THERMO_DIAG_WIDTH_FIELDS, 0.0)   # config._replace(**this): ICON

__param_spec__ = {
    "IconWindThermoDiagConfig": {
        "scheme_key": "atm.diag.IconWindThermoDiagConfig",
        "excluded": {
            "tune_dursun_scaling": "ICON namelist factor of an output diagnostic, not a closure",
            "temperature_width_K": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "presence_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
            "wind_width_m_s": "numerics: RULE 5 smoothing width, 0 = ICON's hard switch",
        },
        "params": {},
    },
}


# ------------------------------------------------------------------------------------------ switches
def _switches(config) -> Switches:
    widths = {k: getattr(config, k) for k in WIND_THERMO_DIAG_WIDTH_FIELDS}
    for k, v in widths.items():
        validate_smoothing_width(f"IconWindThermoDiagConfig.{k}", v)
    return Switches(widths)


def _max(sw, hard, limit, x, scale=None):
    """``MAX(limit, x)``; ``hard`` is the same in ICON's operand order.  Smooth form: exactly ``limit`` while ``x`` does not exceed
    it, C1 over the first ``width * scale`` above it, then exactly ``x``; never above the larger one.  ``scale``: a constant
    limit, the depth of a ramp or the size of the quantity; without one ``|limit| + |x|``, only where both cannot be 0 or where the
    result is used with slope 0 there."""
    width = sw.w["limiter_rel_width"]
    if width == 0:
        return hard
    if scale is None:
        scale = jnp.abs(limit) + jnp.abs(x)
    over = x - limit
    return jnp.where(over >= width * scale, x, limit + positive_part_rel(over, scale, width))


def _min(sw, hard, limit, x, scale=None):
    """``MIN(limit, x)``, the mirror image of :func:`_max`: exactly ``limit`` from there on, never below the smaller one."""
    return hard if sw.w["limiter_rel_width"] == 0 else -_max(sw, None, -limit, -x, scale)


def _ramp(sw, hard, x):
    """``x`` limited to 0..1."""
    return _min(sw, hard, 1.0, _max(sw, hard, 0.0, x, 1.0), 1.0)


def _present(sw, x, unit, exponent=None):
    """``x``, or ``x**exponent``, for ``x >= 0``.  Smooth form: times a step over ``0 < x < presence_width * unit``, so the slope
    at 0 is 0 instead of infinite (``exponent < 1``) or one-sided."""
    if sw.w["presence_width"] == 0:
        return x if exponent is None else _pow(x, exponent)
    some = jnp.where(x > 0.0, x, 1.0)
    return sw.gt("presence_width", None, x, unit) * (some if exponent is None else _pow(some, exponent))


# ------------------------------------------------------------------------------------------ levels and layers
def _to_full(x):
    """Half level to full level."""
    return 0.5 * (x[..., :-1] + x[..., 1:])


def _from(kstart, nlev):
    if not 0 <= kstart < nlev:
        raise ValueError(f"kstart must be a level index 0..{nlev - 1}, got {kstart}")
    return jnp.arange(nlev) >= kstart


def _at(x, k):
    return jnp.take_along_axis(x, jnp.broadcast_to(k, x.shape[:-1])[..., None], axis=-1)[..., 0]


def _first(hit):
    """Weight of each level that it is the first one from the ground up where ``hit``, a weight, holds."""
    none = jnp.cumprod(1.0 - hit[..., ::-1], axis=-1)[..., ::-1]               # from the ground up to and with this level
    return hit * jnp.concatenate([none[..., 1:], jnp.ones_like(none[..., :1])], axis=-1)


def _any(gate):
    """Whether any level (neighbour) counts; for weights 1 minus the product of ``1 - weight``, summed so that a small one is not lost."""
    return jnp.any(gate, axis=-1) if is_bool(gate) else jnp.sum(_first(gate), axis=-1)


def _lowest(hit, x):
    """``x`` at the lowest level where ``hit`` holds, and whether there is one.  If ``hit`` are weights: the mean of ``x``, each level
    with the weight that it is the first from the ground up, and the weight that there is one."""
    if is_bool(hit):
        k = hit.shape[-1] - 1 - jnp.argmax(hit[..., ::-1], axis=-1)
        return _at(x, k), jnp.any(hit, axis=-1)
    first = _first(hit)
    found = jnp.sum(first, axis=-1)
    return jnp.sum(first * x, axis=-1) / jnp.where(found > 0.0, found, 1.0), found


def _larger_magnitude(sw, new, old):
    """ICON's MERGE of the cell tracks: the old value stays if both magnitudes are equal."""
    larger = if_(sw.cgt(jnp.abs(new) > jnp.abs(old), jnp.abs(new), jnp.abs(old)), new, old)
    if sw.w["comparison_rel_width"] == 0:
        return larger
    return jnp.where((new == 0.0) & (old == 0.0), new, larger)                 # a first value grows from 0 with slope 1


# ------------------------------------------------------------------------------------------ convection
def icon_omega(w, rho):
    """Pressure vertical velocity [Pa/s], positive downward: ``-rho g w`` on full levels."""
    return -(rho * _GRAV * _to_full(w))


def icon_lpi_column(temp, w, dz, qc, qr, qi, qs, qg, qh=None, qgl=None, qhl=None, *, kstart: int,
                    config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Lightning potential index [J/kg] of the column, and whether it has an updraft of 0.5 m/s, both between -20 and 0 C.

    The second result is a bool in the hard form and a weight 0..1 in the smooth one.  ``qg``: graupel, always needed (ICON stops the
    run without it).  ``qh``: hail, added to it (two-moment schemes).  ``qgl`` and ``qhl``: liquid water on graupel and on hail
    (ICON's scheme 7), both or none.  ``dz``: layer thickness [m].  ``qc + qr`` should not be negative, see KNOWN DIFFERENCES; the ice
    species may be."""
    if (qgl is None) != (qhl is None):
        raise ValueError("give both qgl and qhl, or none")
    sw, root_width = _switches(config), config.limiter_rel_width ** 2          # of the argument: the root below limiter_rel_width
    layer = and_(_from(kstart, temp.shape[-1]),
                 sw.le("temperature_width_K", temp <= _TMELT, temp - _TMELT, 1.0),
                 sw.le("temperature_width_K", temp >= _TMELT - _LPI_DEPTH_K, (_TMELT - _LPI_DEPTH_K) - temp, 1.0))
    w_c = _to_full(w)
    updraft = and_(layer, sw.le("comparison_rel_width", w_c >= _LPI_W_MIN, _LPI_W_MIN - w_c, _LPI_W_MIN + jnp.abs(w_c)))
    q_liquid = qc + qr
    q_i, q_s = fmax_gf10(0.0, qi), fmax_gf10(0.0, qs)      # no corner in the result: at 0 the roots below have slope 0
    q_g = qg if qh is None else qg + qh
    if qgl is None:
        q_g = fmax_gf10(0.0, q_g)                          # nor here: the graupel ramp starts far above 0
    else:
        q_g = _max(sw, fmax_gf10(0.0, q_g), 0.0, q_g, jnp.abs(q_g) + qgl + qhl) + qgl + qhl

    def overlap(a, b):
        """``sqrt(a b) / (a + b)``, at most 1/2, with an infinite slope where one of them is 0."""
        total = _max(sw, fmax_gf10(a + b, _Q_SUM_MIN), a + b, _Q_SUM_MIN, _Q_SUM_MIN)          # never below a + b: at most 1/2
        if root_width == 0:
            return jnp.sqrt(a * b) / total
        # the product of the shares, not a b: traces and their derivatives stay in the range of float32
        return sqrt_rel(stable_div(a, total) * stable_div(b, total), 1.0, root_width)

    charge = 2.0 * overlap(q_liquid, q_g * (overlap(q_i, q_g) + overlap(q_s, q_g)))
    ramp = (q_g - _LPI_QG_LOW) * (1.0 / (_LPI_QG_HIGH - _LPI_QG_LOW))
    graupel = _ramp(sw, fmax_gf10(0.0, fmin_gf10(ramp, 1.0)), ramp)
    energy = if_(updraft, w_c * w_c * charge * dz * graupel, 0.0)
    terms = jnp.moveaxis(jnp.stack([energy, if_(layer, dz, 0.0)]), -1, 0)
    (energy, depth), _ = jax.lax.scan(lambda total, x: (total + x, None), jnp.zeros_like(terms[0]), terms)     # top down
    deep = depth > _LPI_DEPTH_MIN                          # 1e-30 m, against 0/0 only: no switch of the smooth form
    # the mean over a layer that counts in part does not vanish with it: times the weight that there is a layer
    return if_(deep if is_bool(layer) else _any(layer), energy / jnp.where(deep, depth, 1.0), 0.0), _any(updraft)


def icon_lpi_environment(lpi, updraft_fraction, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """The index of cells in growing storms: 0 where less than half of the neighbouring cells have an updraft.
    ``updraft_fraction``: mean of the second result of :func:`icon_lpi_column` over the neighbourhood."""
    growing = _switches(config).le("comparison_rel_width", jnp.logical_not(updraft_fraction < _LPI_FRACTION_MIN),
                                   _LPI_FRACTION_MIN - updraft_fraction, _LPI_FRACTION_MIN + updraft_fraction)
    return if_(growing, lpi, 0.0)


def icon_ceiling(clc, z_mc, z_sfc, kstart: int, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Height above sea level [m] of the lowest cloud base with a cover above 1/2.  Without one: the height of the top level
    (variant 1), 16 km above ground (variant 2, as in observations)."""
    sw, levels = _switches(config), _from(kstart, clc.shape[-1])
    if config.itune_ceiling_diag == 1:
        cover, none = clc, z_mc[..., 0]
    elif config.itune_ceiling_diag == 2:
        cover, none = _accumulated_cover(sw, clc, z_mc), z_sfc + _NO_CEILING
    else:
        raise ValueError(f"IconWindThermoDiagConfig.itune_ceiling_diag must be 1 or 2, got {config.itune_ceiling_diag!r}")
    height, found = _lowest(and_(levels, sw.cgt(cover > _CLC_BASE, cover, _CLC_BASE)), z_mc)
    return if_(found, height, none)


def _accumulated_cover(sw, clc, z_mc):
    """Cloud cover seen from the ground, of each layer with all layers below it."""
    # alpha: 1 = the layer overlaps the ones below as much as possible, 0 = at random
    decay = _exp(-(z_mc[..., :-1] - z_mc[..., 1:]) / _CLC_DECORRELATION)
    ratio = clc[..., 1:] / _max(sw, fmax_gf10(clc[..., :-1], _CLC_EPS), clc[..., :-1], _CLC_EPS, _CLC_EPS)
    alpha = _min(sw, fmin_gf10(decay, ratio), decay, ratio)

    def add_layer(below, layer):
        cover, a = layer
        largest, random = _max(sw, fmax_gf10(cover, below), below, cover, 1.0), cover + below - cover * below
        total = a * largest + (1.0 - a) * random
        return total, total

    lowest = _max(sw, fmax_gf10(clc[..., -1], 0.0), 0.0, clc[..., -1])         # a cover is not negative; slope 1 at 0
    _, above = jax.lax.scan(add_layer, lowest, (jnp.moveaxis(clc[..., :-1], -1, 0), jnp.moveaxis(alpha, -1, 0)), reverse=True)
    return jnp.concatenate([jnp.moveaxis(above, 0, -1), lowest[..., None]], axis=-1)


def icon_shallow_convection_height(z_mc, k, ktype):
    """Height above sea level [m] of level ``k``, the base or the top of the convection, where it is shallow
    (``ktype`` 2); 0 elsewhere."""
    shallow = ktype == _KTYPE_SHALLOW
    return jnp.where(shallow, _at(z_mc, jnp.where(shallow, k, 0)), 0.0)


# ------------------------------------------------------------------------------------------ cell tracks
def icon_updraft_helicity_max(z_ifc, w, vor, z_low: float, z_high: float, uh_max,
                              config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Updraft helicity [m2/s2], the integral of w times vorticity where w > 0, or ``uh_max`` if that is as large in magnitude.
    Heights above sea level; a layer from 500 m on is moved up as a whole to start at least 500 m above ground."""
    sw, width, ground = _switches(config), config.wind_width_m_s, z_ifc[..., -1]
    bottom = fmax_gf10(ground if z_low < _UH_LIFT else ground + _UH_LIFT, z_low)
    top = bottom + z_high - z_low
    updraft = fmax_gf10(_to_full(w), 0.0) if width == 0 else positive_part_c1(_to_full(w), 1.0 / width)
    helicity = icon_vertical_integral(z_ifc, updraft * vor, bottom[..., None], top[..., None], False)
    return _larger_magnitude(sw, helicity, uh_max)


def icon_vorticity_ctmax(z_ifc, vor, vorw_ctmax, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Mean vorticity [1/s] from the ground to 3000 m above sea level, at least 1500 m deep, or ``vorw_ctmax`` if that is as
    large in magnitude."""
    ground = z_ifc[..., -1]
    top = fmax_gf10(_VORW_TOP_MSL, ground + _VORW_DEPTH)
    mean = icon_vertical_integral(z_ifc, vor, ground[..., None], top[..., None], False) / (top - ground)
    return _larger_magnitude(_switches(config), mean, vorw_ctmax)


def icon_w_ctmax(z_mc, w, w_ctmax, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Largest w [m/s] at the upper edges of the layers whose centre is not above 10 km (sea level), or ``w_ctmax``."""
    width = _switches(config).w["wind_width_m_s"]

    def larger(old, level):
        low, w_k = level
        return jnp.where(low, fmax_gf10(old, w_k) if width == 0 else max_c1(w_k, old, 1.0 / width), old), None

    first = jnp.broadcast_to(jnp.asarray(w_ctmax, w.dtype), w.shape[:-1])
    return jax.lax.scan(larger, first, (jnp.moveaxis(z_mc <= _W_CTMAX_TOP, -1, 0), jnp.moveaxis(w[..., :-1], -1, 0)))[0]


def icon_updraft_duration(w, wdur, updraft, wdur_neighbors, updraft_neighbors, dt: float,
                          config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Duration [s] of an updraft of at least 10 m/s in the cell or handed on by a neighbour, and whether the cell has one now
    (a bool in the hard form, a weight 0..1 in the smooth one).

    ``wdur``, ``updraft``: this function's results of the step before; ``*_neighbors`` ``(..., 3)``: the same of the three
    neighbouring cells.  The duration goes on for one step after the updraft; ICON adds whole seconds of ``dt``."""
    sw, w = _switches(config), w[..., :-1]
    now = _any(sw.le("comparison_rel_width", w >= _W_UPDRAFT, _W_UPDRAFT - w, _W_UPDRAFT + jnp.abs(w)))
    active = or_(or_(now, updraft), _any(updraft_neighbors))
    longest = wdur
    for i in range(wdur_neighbors.shape[-1]):
        longest = _max(sw, jnp.maximum(longest, wdur_neighbors[..., i]), longest, wdur_neighbors[..., i], dt)
    return if_(active, longest + float(math.trunc(dt)), 0.0), now


# ------------------------------------------------------------------------------------------ sunshine
def icon_sunshine_duration(dursun, dursun_m, dursun_r, sw_net_sfc, sw_up_sfc, sw_down_diffuse_sfc, cosmu0, p_lowest, twater, dt: float,
                           solar_constant: float, threshold: float, threshold_width: float,
                           config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Sunshine duration [s], the duration under a clear sky [s], and their ratio [%], each after one more step of ``dt`` seconds.

    The sun shines where the direct irradiance on a plane facing it exceeds ``threshold`` [W/m2]; within half a
    ``threshold_width`` it counts in part.  ICON uses 120 and 0.01 W/m2 (WMO) or 200 and 60 (MeteoSwiss).  Fluxes [W/m2]:
    ``sw_net_sfc`` and ``sw_down_diffuse_sfc`` are positive downward, ``sw_up_sfc`` (reflected) positive upward.  ``p_lowest`` [Pa]:
    pressure of the lowest level; ``twater`` [kg/m2]: total column water."""
    sw, edge = _switches(config), 0.5 * math.pi

    def shine(total, irradiance):
        x = (irradiance - threshold) / (threshold_width / math.pi)
        return jnp.where(x > edge, total + dt, jnp.where(x > -edge, total + dt * 0.5 * (_sin(x) + 1.0), total))

    up = cosmu0 > _COSMU0_DARK
    direct = (sw_net_sfc + sw_up_sfc - sw_down_diffuse_sfc) * config.tune_dursun_scaling / jnp.where(up, cosmu0, 1.0)
    dursun = jnp.where(up, shine(dursun, direct), dursun)

    vertical = jnp.abs(cosmu0) == 1.0                                          # there the slope of asin is infinite
    sine = _sin(fmax_gf10(0.0, _asin(jnp.where(vertical, 0.0, cosmu0))))
    sine = jnp.where(vertical, fmax_gf10(0.0, cosmu0), sine)
    high = sine > _SUN_SIN_MIN
    sine = jnp.where(high, sine, 1.0)
    clear = solar_constant * _CS_FACTOR * _exp(
        -(_CS_AIR * p_lowest / _PA_PER_KPA / _CS_TURBIDITY / sine)
        - _CS_WATER * _present(sw, twater / sine, p_lowest / _GRAV / sine, _CS_WATER_EXP))
    day = and_(high, sw.cgt(sw_net_sfc > _SUN_FLUX_MIN, sw_net_sfc, _SUN_FLUX_MIN))
    dursun_m = if_(day, shine(dursun_m, clear), shine(dursun_m, jnp.zeros_like(clear)))

    def percent(ratio):
        ratio = _max(sw, fmax_gf10(ratio, 0.0), 0.0, ratio, _PERCENT)
        return _min(sw, fmin_gf10(_PERCENT, ratio), _PERCENT, ratio, _PERCENT)

    # the old ratio, a result of this function, is in 0..100 already: a smooth cut would shrink it call after call
    cut = jnp.where(dursun_r < 0.0, 0.0, jnp.where(dursun_r > _PERCENT, _PERCENT, dursun_r))
    kept = percent(dursun_r) if config.limiter_rel_width == 0 else cut
    sunny = dursun_m > 0.0
    ratio = percent(stable_div(_PERCENT * dursun, jnp.where(sunny, dursun_m, 1.0)))
    return dursun, dursun_m, if_(sw.gt("comparison_rel_width", sunny, dursun_m, dt), ratio, kept)


# ------------------------------------------------------------------------------------------ wind and temperature profiles
def icon_wind_shear(z_mc, z_sfc, wind, heights: Sequence[float]):
    """One wind component [m/s] at ``heights`` [m above ground] minus that of the lowest level, ``(..., len(heights))``.
    0 below the lowest level and from the top level on."""
    agl = z_mc - jnp.asarray(z_sfc)[..., None]
    upper, lower = agl[..., :-1], agl[..., 1:]
    slope = (wind[..., :-1] - wind[..., 1:]) / (upper - lower)

    def at(height):
        z = fmax_gf10(agl[..., -1:], height)
        shear, found = _lowest((lower <= z) & (z < upper), wind[..., 1:] + slope * (z - lower) - wind[..., -1:])
        return jnp.where(found, shear, 0.0)

    return jnp.stack([at(h) for h in heights], axis=-1)


def icon_lapse_rate(temp, pres, z_mc, p_upper: float, p_lower: float, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Temperature gradient dT/dz [K/m] between two pressures [Pa], each at most that of the third-lowest level.
    0 where both are the same height or one lies above the model top, and for a column of fewer than four levels."""
    sw = _switches(config)
    if pres.shape[-1] < 4:
        return jnp.zeros_like(pres[..., 0])
    p_above, p_below = pres[..., :-3], pres[..., 1:-2]
    z_above, z_below = z_mc[..., :-3], z_mc[..., 1:-2]
    t_above, t_below = temp[..., :-3], temp[..., 1:-2]
    log_above, log_below = _log(p_above), _log(p_below)
    band, width = p_below - p_above, config.comparison_rel_width
    if width > 0:                                          # the layer above is continued downwards by at most its own thickness
        band = jnp.minimum(band, jnp.concatenate([band[..., :1], band[..., :-1]], axis=-1) / width)

    def at(p):
        """Height and temperature at a pressure, and whether it was found."""
        limit = pres[..., -3:-2]
        p = _min(sw, fmin_gf10(p, limit), limit, p, limit)
        layer = sw.gt("comparison_rel_width", (p_above < p) & (p <= p_below), p - p_above, band)
        if sw.diff:                                        # the same; in float32 a thin layer loses its digits in the difference of two logarithms
            inside = jnp.where(p > p_above, (p - p_above) / p_above, 0.0)                # layers below p have the weight 0
            z = z_above + (z_below - z_above) * (jnp.log1p(inside) / jnp.log1p((p_below - p_above) / p_above))
        else:
            z = z_above + (z_below - z_above) / (log_below - log_above) * (_log(p) - log_above)
        t = t_above + (t_below - t_above) / (z_below - z_above) * (z - z_above)
        return _lowest(layer, z)[0], *_lowest(layer, t)

    (z_u, t_u, found_u), (z_l, t_l, found_l) = at(p_upper), at(p_lower)
    distance = jnp.abs(z_u - z_l)
    apart = distance >= _DZ_LAPSE_MIN
    rate = (t_u - t_l) / jnp.where(apart, z_u - z_l, 1.0)
    apart = sw.gt("comparison_rel_width", apart, distance - _DZ_LAPSE_MIN, z_above[..., -1] - z_below[..., -1])
    return if_(and_(apart, found_u, found_l), rate, 0.0)


def icon_storm_relative_helicity(z_ifc, z_mc, u, v, z_top: Sequence[float], z_mean_wind: float, z_shear_low: float,
                                 z_shear_high: float, dz_shear: float, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Storm-relative helicity [m2/s2] from the ground to each height ``z_top``, ``(..., len(z_top))``; heights above ground [m].

    The storm moves with the mean wind up to ``z_mean_wind`` plus 7.5 m/s to the right of the shear between two layers of
    thickness ``dz_shear`` centred at ``z_shear_low`` and ``z_shear_high`` (Bunkers et al. 2000)."""
    def mean(f, low, high):
        return icon_vertical_integral(z_ifc, f, low, high, True, mean=True)

    def shear(f):
        return (mean(f, z_shear_high - 0.5 * dz_shear, z_shear_high + 0.5 * dz_shear)
                - mean(f, z_shear_low - 0.5 * dz_shear, z_shear_low + 0.5 * dz_shear))

    def across(f):
        """Difference between the levels above and below; one-sided at the top and at the lowest level."""
        padded = jnp.concatenate([f[..., :1], f, f[..., -1:]], axis=-1)
        return padded[..., :-2] - padded[..., 2:]

    u_shear, v_shear = shear(u), shear(v)
    speed = _switches(config).sqrt(u_shear * u_shear + v_shear * v_shear)
    sheared = True                                         # ICON divides 0 by 0 without shear
    if config.wind_width_m_s > 0:
        sheared, speed = step_rel(speed, 1.0, config.wind_width_m_s), jnp.where(speed > 0.0, speed, 1.0)
    u_storm = mean(u, 0.0, z_mean_wind) + if_(sheared, _BUNKERS_SPEED * v_shear / speed, 0.0)
    v_storm = mean(v, 0.0, z_mean_wind) - if_(sheared, _BUNKERS_SPEED * u_shear / speed, 0.0)
    layer = ((v - v_storm[..., None]) * across(u) - (u - u_storm[..., None]) * across(v)) / across(z_mc)
    return jnp.stack([icon_vertical_integral(z_ifc, layer, 0.0, z, True) for z in z_top], axis=-1)


# ------------------------------------------------------------------------------------------ visibility, inversion
def _haze_visibility(sw, rh, theta_v, k950, variant):
    """Visibility [km] through humid air from the relative humidity [%] of the lowest levels."""
    r = _max(sw, fmax_gf10(rh[..., -1], rh[..., -2]), rh[..., -2], rh[..., -1], _PERCENT)
    if variant == 3:
        r = _PER_PERCENT * r
        a, b, c, d = _VIS_FIT_3
        warmer = _at(theta_v, k950) - theta_v[..., -3]
        inversion = _VIS_THETA_INV / _max(sw, fmax_gf10(_VIS_THETA_INV, warmer), _VIS_THETA_INV, warmer, _VIS_THETA_INV)
        return (a - b * r + c * (r * r) - d * (r * (r * r))) * inversion
    square = r * r
    a, b, c, d, e, f = _VIS_FIT_MID
    middle = a * (r * (square * square)) - b * (square * square) + c * (r * square) - d * square + e * r - f
    low = _VIS_FIT_LOW[0] - _VIS_FIT_LOW[1] * r
    high = -_VIS_FIT_HIGH[0] * r + _VIS_FIT_HIGH[1]
    dry, moist = (sw.le("comparison_rel_width", hard, r - limit, r + limit)
                  for hard, limit in ((r <= _VIS_RH_LOW, _VIS_RH_LOW), (r <= _VIS_RH_HIGH, _VIS_RH_HIGH)))
    return if_(dry, low, if_(moist, middle, high)) / _M_PER_KM


def icon_visibility(temp, pres, qv, qc, qi, qr, qs, qg, rho, u, v, cosmu0, *, qc_grid=None, qi_grid=None, theta_v=None,
                    k950=None, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Visibility near the ground [m]: the smaller one through haze and through hydrometeors.

    ``qv``, ``qc``, ``qi`` are totals (grid scale + subgrid), ``qr``, ``qs``, ``qg`` grid-scale rain, snow, graupel (``qg`` None:
    the scheme has none) [kg/kg].  ``qc_grid`` and ``qi_grid``, grid-scale cloud water and ice, are given only where the totals
    also hold the precipitation for the radiation (ICON: ``icpl_rad_reff`` 1 and ``icalc_reff`` not 101): it is taken out again.
    ``theta_v`` [K] and ``k950`` are for variant 3: the level is the highest one less than 540.3130233 m above ground (950 hPa in the
    standard atmosphere, whatever the pressure is), but not the top level."""
    variant = config.itune_vis_diag
    if variant not in (1, 2, 3):
        raise ValueError(f"IconWindThermoDiagConfig.itune_vis_diag must be 1, 2 or 3, got {variant!r}")
    if variant == 3 and (theta_v is None or k950 is None):
        raise ValueError("itune_vis_diag 3 needs theta_v and k950")
    if (qc_grid is None) != (qi_grid is None):
        raise ValueError("give both qc_grid and qi_grid, or none")
    sw, low = _switches(config), slice(-_VIS_LEVELS, None)
    t, p, q, cloud, ice, density = (x[..., low] for x in (temp, pres, qv, qc, qi, rho))
    e_sat = icon_esat_water(t, IconCapeParcelConfig(itype_satpres=config.itype_satpres))
    saturation = p * q / (_RDV + _O_M_RDV * q) / e_sat
    rh = _PERCENT * _min(sw, fmin_gf10(1.0, saturation), 1.0, saturation, 1.0)
    if qc_grid is not None:
        def without(total, falling, grid):
            rest, grid = total - falling[..., low], grid[..., low]
            return _max(sw, fmax_gf10(rest, grid), grid, rest)

        cloud = without(cloud, qr, qc_grid)
        ice = without(ice, qs, qi_grid)
        if qg is not None:
            ice = without(ice, qg, qi_grid)

    haze = _haze_visibility(sw, rh, theta_v, k950, variant)
    haze = _max(sw, fmax_gf10(haze, _VIS_HAZE_MIN), _VIS_HAZE_MIN, haze, _VIS_HAZE_MIN)
    du, dv = u[..., -3] - u[..., -1], v[..., -3] - v[..., -1]
    ramp = (sw.sqrt(du * du + dv * dv) - _VIS_SHEAR_MIN) / _VIS_SHEAR_RANGE
    windy = _ramp(sw, fmin_gf10(1.0, fmax_gf10(0.0, ramp)), ramp)
    short = _VIS_SHEAR_TOP - haze
    haze = haze + _max(sw, jnp.where(haze < _VIS_SHEAR_TOP, short, 0.0), 0.0, short, _VIS_SHEAR_TOP) * windy

    def concentration(x, exponent=None):
        """Largest mass concentration [g/m3] of the lowest levels, not negative, to the power ``exponent``."""
        c, largest = x * density * _G_PER_KG, 0.0
        for k in range(_VIS_LEVELS):
            largest = _max(sw, fmax_gf10(largest, c[..., k]), largest, c[..., k])
        return _present(sw, largest, _G_PER_KG, exponent)

    above = temp[..., -1] - _T_SNOW_DRY
    melting = _ramp(sw, fmin_gf10(1.0, fmax_gf10(above, 0.0)), above)
    extinction = (_EXT_CLOUD * concentration(cloud, _EXP_CLOUD) + _EXT_ICE * concentration(ice)
                  + _EXT_RAIN * concentration(qr[..., low], _EXP_PRECIP)
                  + (_EXT_SNOW_DRY * (1.0 - melting) + _EXT_SNOW_WET * melting) * concentration(qs[..., low]))
    if qg is not None:
        extinction = extinction + _EXT_GRAUPEL * concentration(qg[..., low], _EXP_PRECIP)
    day = _LOG_CONTRAST / (extinction + _EXT_MIN)
    day = _min(sw, fmin_gf10(day, _VIS_MAX), _VIS_MAX, day, _VIS_MAX)
    if variant == 1:
        night = _NIGHT_FACTOR * _pow(day / _KM_PER_MILE, _NIGHT_EXP) * _KM_PER_MILE
    else:
        factor = _pow(day / _NIGHT_REF, _NIGHT_REF_EXP)
        factor = _max(sw, fmax_gf10(_NIGHT_MIN, factor), _NIGHT_MIN, factor, _NIGHT_MIN)
        night = day * _min(sw, fmin_gf10(_NIGHT_MAX, factor), _NIGHT_MAX, factor, _NIGHT_MAX)
    sun = fmin_gf10(_COSMU0_DAY, fmax_gf10(cosmu0, 0.0)) / _COSMU0_DAY
    hydrometeors = sun * day + (1.0 - sun) * night
    return _min(sw, fmin_gf10(hydrometeors, haze), haze, hydrometeors) * _M_PER_KM


def icon_inversion_height(z_mc, z_ifc, qc, temp, exner, kstart: int, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Heights above sea level [m] of the lowest inversion and of the base of its entrainment zone, the upper edges of the
    levels of :func:`~legoesm.atmosphere.physics.icon_nwp_util_phys.inversion_level_weights`; :data:`NO_INVERSION` without one.
    Arrays ``(ncol, nlev)`` with at least four levels, ``kstart`` at most ``nlev - 4``; ``qc`` is the grid-scale cloud water."""
    _switches(config)
    search = IconNwpUtilPhysConfig(**{**ICON_NWP_UTIL_PHYS_HARD_LIMIT, "comparison_rel_width": config.comparison_rel_width})
    inversion, base = inversion_level_weights(search, z_mc, z_ifc[..., -1], qc, temp, exner, jktop=kstart + 1, inversion_only=True,
                                              exact_heights=True)
    inversion = inversion.at[..., -1].set(0.0)             # there: the weight that no inversion was found
    found = jnp.sum(inversion, axis=-1)
    return tuple(jnp.where(found > 0.0, jnp.sum(weight * z_ifc[..., :-1], axis=-1) / jnp.where(found > 0.0, found, 1.0), NO_INVERSION)
                 for weight in (inversion, base))
