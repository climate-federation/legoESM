"""ICON 2026.10 hail growth model HAILCAST (``src/diagnostics/atmosphere/mo_diag_hailcast.f90``).

Output diagnostic, nothing feeds back on the model state: five hail embryos per column start where the air has 265.155 K (1, 2)
or 260.155 K (3 to 5), rise in the updraught and fall, grow on the way, and melt below the cloud (Adams-Selin and Ziegler 2016,
MWR 144, 4919-4939).  :func:`icon_hailcast` returns the largest diameter of each embryo so far [mm]; the six growth routines
have one function each: :func:`terminal_velocity` (``TERMINL`` :572), :func:`vapour_density_difference` (``VAPORCLOSE`` :628),
:func:`mass_growth` (``MASSAGR`` :676), :func:`heat_budget` (``HEATBUD`` :895), :func:`shed_water` (``BREAKUP`` :1002),
:func:`melt_below_cloud` (``MELT`` :1030).

Arrays are ``(..., nlev)``, half levels ``(..., nlev + 1)``, embryos ``(..., 5)``; level 0 is the model top, heights and the
velocity of the stone are positive upward.  Nothing calls this module yet.  An embryo whose temperature no two neighbouring levels
enclose has no start level: ICON then reads variables it never set.  Here it starts at the level that has the temperature, or at
the nearest one if rounding makes ICON's test of the pressure refuse a pair around it, and else gives no hail (votes H4, H13, B2).

HARD FORM.  ``IconHailcastConfig(**ICON_HAILCAST_HARD_LIMIT)`` (all widths 0): bitwise the compiled ICON (gfortran 10.2 -O0) on every
banked number, with x64, ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2 --xla_disable_hlo_passes=algsimp'`` and glibc 2.28's exp, log, log10,
pow and sin (``port/compare_port.py``).  Its derivatives are NaN in many columns.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5, vote D).  Each IF on the state is a weight that rises as a C1 step from 0 to 1 over a band,
exactly 0 or 1 outside it; MIN, MAX and clips are C1 bridges.  Two tests need more than a weight:

* The flight ends in the 5 s step in which the stone passes the cloud base.  The default splits the stone into parts by how close it is to the
  base, measured in the way of one step; parts end in one to three steps in the bank.  Their mass, water and volume are added, their height,
  pressure and fall speed averaged, and the sum melts as one stone.
* The cloud base is the mean over the levels that are "cloudy with nothing cloudy below", weighted by their cloud weights.

KNOWN DIFFERENCES from ICON at the default widths, in the largest diameter of an embryo (``tests/atmosphere/icon_hailcast_smooth_gaps.json``
has every gap, and those of each growth routine and each switch):

=====================  =============  ===========  =========  ============  ==========
banked case            ICON mean, mm  median, mm   90 %, mm   largest, mm   embryos
=====================  =============  ===========  =========  ============  ==========
storm                  19.47          0.0052       0.027      0.22          300
levels65 (65 levels)   14.61          0.016        0.115      0.39          60
regime                 9.12           0.0038       0.033      7.84          170
=====================  =============  ===========  =========  ============  ==========

Largest gap of one width alone, the others 0 [mm]: ``comparison_rel_width`` 0.39, ``temperature_width_K`` 0.22, ``updraught_end_width``
0.21 (7.84 at the threshold), ``positive_part_rel_width`` 0.10, ``flight_end_width`` 0.09, ``limiter_rel_width`` 0.06, ``presence_width``
0.001.

* 900 s threshold.  ICON computes no hail for an updraught time up to ``wdur_min_s`` and full-size hail above it (0 to 11.5 mm in one
  column).  The default rises from the stored value at the threshold to ICON's value 5 s above it: this is the 7.84 mm, a column inside the band.
* A stone that ICON calls dry or wet is both in part inside a 1 % band of the heat balance; freshly rimed stones change by 0.4 mm at most.
* A new diameter takes over from the stored one while it exceeds it by 0 to 2 %: the result never decreases, never exceeds the larger of the
  two, and lacks at most 0.53 % of it, however often it is applied.  A stone is discarded in part from 254 to 259 mm.
* Density of the new ice.  ICON's fit is NaN for a stone below -5 degC whose fitted impact velocity is negative (5 of 600 banked points of
  ``MASSAGR``); the default is a C1 function between ICON's limits 100 and 900 kg/m3 there.  It is NaN too for a dry stone that collects vapour where the
  cloud water is negative: the default takes ICON's 500 kg/m3 for that water and 100 for the vapour.

ICON AS IT IS (RULES.md has the full list).  The height of the stone is above ground and that of the cloud base above sea level, and they are
compared; the heat budget mixes units and its melting term has no time step; the liquid fraction is negative between 235.155 and 237.155 K, so a
cloud base there can have negative cloud water.  The default keeps all of this.

MASS.  The stone's mass is the old mass plus the water, ice and vapour it collected; shedding removes surface water only, the ice stays, and
at most 0.3 % more than ICON's 0.2 g of water stays on the surface.  The smoothing adds and removes nothing.  The air loses nothing: a diagnostic.
HEAT is not conserved exactly by the smoothing: with w = ``positive_part_rel_width`` the clip of the water fraction at 1 raises a fraction above 1 - w
by at most 4/27 w per step (0.0015 at the default), ice that turns to water without heat; the clip at 0
lowers one below w times the size of its terms by at most 4/27 of that.  Between the clips the fraction is that of the heat budget.

NOT SMOOTH.  The start level, which jumps when a level pair starts or stops to enclose the embryo's temperature (also for a level at exactly that
temperature); a stone that comes to rest exactly at the cloud base; the loss through the model top; the end of the flight one step after a
stone has passed the lowest full level, or has fallen or rested between the two uppermost ones, as in ICON; the test in flight for a stone
that is all water; the 7200 s limit; the ground, ``z > 0``; and the corners of the linear interpolation between levels.  A relative band is
empty where both numbers are 0: the pore space of a stone of exactly 900 kg/m3 against the cloud water it collects where there is none.
This corner stays.  A stone within a rounding error of 900 kg/m3 counts as full: the derivative is the one for added water, none of which soaks in.
The derivative is set to 0 in an exact tie at the 900 s threshold, where a square root has an infinite one (fall speed 0), and with respect
to a regime ``wet`` that is handed to a growth routine as exactly 0 or 1 (the weights of a flight arrive there with slope 0).

RANGE OF THE DERIVATIVE.  A flight crosses many narrow bands, so its derivative is exact but local: moving temperature, cloud water and wind by
1e-5 of their values changes it by 10 % or more in 1 embryo of 100, moving them by 1e-4 in 1 of 10 (banked cases, double precision).

Oracle, translation rules, votes and evidence: ``.physics-validator/icon_oracle/nwp_hailcast/RULES.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import (
    SWITCH_WIDTH_FIELDS,
    Switches,
    and_,
    as_weight,
    fmin_gf10,
    if_,
    is_bool,
    nonzero,
    not_,
    or_,
    switch_widths,
    weight_dtype,
)
from legoesm.core.smooth import min_rel, positive_part_rel, validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON NWP (release-2026.10 mo_diag_hailcast) output diagnostic: largest diameter of five hail embryos per column that grow in the "
        "updraught and melt below the cloud."
    ),
    "inputs": {
        "temp": "K", "pres": "Pa", "rho": "kg/m^3", "qv/qc/qi/qs": "kg/kg", "w": "m/s, half levels", "z_ifc": "m above sea level, half levels",
        "topography": "m above sea level", "updraught_time": "s", "dhail": "mm (stored)",
    },
    "outputs": {"dhail": "mm, largest diameter of each embryo so far"},
    "sign_convention": (
        "Heights, w and the velocity of the stone positive upwards, level 0 = model top; collected mass and heat are positive into the stone, "
        "shed water is a loss.  Diagnostic: no tendency, no prognostic state is changed."
    ),
    "conserves": ["mass"],        # of a stone: old + collected - shed; shedding leaves the ice
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c mo_diag_hailcast.f90; Adams-Selin and Ziegler (2016), MWR 144, 4919-4939",
    "idealized_test": (
        "tests/atmosphere/test_icon_hailcast_oracle.py: bitwise vs the compiled oracle at the hard limit (gfortran 10.2 -O0, glibc hooks, XLA ISA "
        "SSE4_2, algsimp off).  test_icon_hailcast_smooth.py: RULE 5 stored gaps, C1 per switch, check_grads, mass budget of a stone."
    ),
}

__param_spec__ = {
    "IconHailcastConfig": {
        "scheme_key": "atm.diag.IconHailcastConfig",
        "params": {},
        "excluded": {
            "wdur_min_s": "ICON namelist setting of an output diagnostic; nothing calls the module yet",
            "flight_end_width": "RULE 5 smoothing width (numerics), not trainable",
            "updraught_end_width": "RULE 5 smoothing width (numerics), not trainable",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable",
            "temperature_width_K": "RULE 5 smoothing width (numerics), not trainable",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "positive_part_rel_width": "RULE 5 smoothing width (numerics), not trainable",
            "comparison_rel_width": "RULE 5 smoothing width (numerics), not trainable",
        },
    },
}

# --- ICON's constants (mo_physical_constants.f90) and the melting point this file uses instead of tmelt ---
_PI = math.pi
_GRAV = constants.g_icon
_RD = constants.R_d_icon
_RV = constants.R_v
_ALV = constants.L_v_icon
_ALS = constants.L_s_icon
_ALF = constants.L_s_icon - constants.L_v_icon
_T0 = 273.155                # [K] const-ok: ICON's literal, not T_freeze; bitwise against the oracle
# --- embryos and time loop (:283-314, :375-383) ---
_EMBRYO_D = (5.0e-3, 7.5e-3, 5.0e-3, 7.5e-3, 1.0e-2)              # [m]
_EMBRYO_T = (265.155, 265.155, 260.155, 260.155, 260.155)         # [K]
_EMBRYO_DENSITY = 500.0      # [kg/m3]
_T_END = 7200.0              # [s] TAU
_DT = 5.0                    # [s] secdel
_N_STEPS = 1440              # working passes of ICON's loop: TAU / secdel
_UPDRAUGHT_MAX = 2000.0      # [s] cap of the updraught time
_UPDRAUGHT_GAIN = 1.2
_WATER_ON_SURFACE = 2.0e-4   # [kg] CRIT
_D_ICE_MIN = 1.0e-8          # [m] a smaller core of ice has melted
_ALL_WATER = 0.001           # a water fraction this close to 1 is a drop
_D_MAX = 0.254               # [m] larger stones are discarded
_MM_PER_M = 1000.0
_VIRTUAL = 0.609
# --- column profiles (:205-257) ---
_CLOUD_MIN = 1.0e-12         # [kg/kg]
_ES0, _ESA, _ESB = 611.2, 17.67, 29.655     # satcurve-ok: ICON's own vapour pressure for the adiabatic water profile
_EPS_COLUMN = 0.62197
_T_WATER, _T_ICE, _ICE_RANGE = 242.155, 235.155, 5.0      # [K] water only above, ice only below; the slope is over 5 K, not 7
# --- exponents, as ICON writes them ---
_THIRD_8, _THIRD_9 = 0.33333333, 0.333333333
# --- TERMINL: viscosity, fits of the Reynolds number in log10 of the Best number X (:592-622) ---
_ANU0, _T_SUTH, _P_SUTH = 0.00001718, 120.0, 1.5
_X1, _X2, _X3 = 550.0, 1800.0, 3.45e8
_FIT_X1 = (-1.7095, 1.33438, 0.11591)
_FIT_X2 = (-1.81391, 1.34671, 0.12427, 0.0063)
_FIT_X3 = (0.4487, 0.5536)
_DRAG, _EIGHT, _TEN = 0.6, 8.0, 10.0
# --- VAPORCLOSE (:648-665) ---
_E0 = 611.0                  # [Pa] satcurve-ok: ICON's own exponential forms in the stone model
# --- MASSAGR: diffusivity, collection of ice, viscosity (c-g-s), ventilation (:702-733) ---
_D0 = 0.226 * 1.0e-4         # [m2/s]
_P_DIFF, _PREF = 1.81, 100000.0
_T_ICE_STICKS, _ICE_STICKS_RANGE = 233.155, 40.0          # [K]
_KG_TO_G, _M3_TO_CM3 = 1.0e3, 1.0e-6
_ANU_CGS, _ANU_T = 1.717e-4, 393.0
_RE1, _RE2 = 6000.0, 20000.0
_VENT1, _VENT2, _VENT3 = (0.78, 0.308), 0.76, (0.57, 9.0e-6)
_SC3 = 0.60 ** _THIRD_9      # cube root of the Schmidt number
_PR3 = 0.71 ** _THIRD_9      # cube root of the Prandtl number (HEATBUD)
# --- MASSAGR: density of the new layer (:769-839); 3e8 cloud drops per m3 ---
_DROP = (0.74, _PI * 1000.0 * 3.0e8, 1.0e6)               # diameter in micrometres
_STOKES = (100.0, 1.0e-4, 9.0, 50.0)
_NS_LOG_MIN, _NS_MAX = 1.0e-12, 10.0
_IMPACT = (                  # Reynolds number above which the row holds, smallest Stokes number, fit in log10, limit of fast drops
    (None, 0.4, (0.1701, 0.7246, 0.2257, -1.13, 0.5756), 0.57),
    (20.0, 0.1, (0.2927, 0.5085, -0.03453, -0.2184, 0.03595), 0.59),
    (65.0, 0.1, (0.3272, 0.4907, -0.09452, -0.1906, 0.07105), 0.61),
    (200.0, 0.1, (0.356, 0.4738, -0.1233, -0.1618, 0.0807), 0.63),
)
_TSC_MAX, _TSC_COLD, _A_WARM = -1.0e-6, -5.0, -1.60
_A_RANGE = (-3.0, 10.0)      # smooth form: outside it the warm fit is far above 900 or far below 100 kg/m3, and can overflow
_RIME_COLD = (0.30, 0.44)
_RIME_WARM = (-0.03115, 1.7030, 0.9116, 0.1224)
_G_CM3 = 1000.0              # [kg/m3] per g/cm3
_RHO_MIN, _RHO_MAX, _RHO_NONE, _RHO_CLOUD_ICE = 100.0, 900.0, 500.0, 700.0       # [kg/m3]
# --- HEATBUD: heats in cal/g and cal/(g K), conductivity (:925-985) ---
_ALF_CAL, _ALV_CAL, _ALS_CAL, _CI, _CW = 79.7, 597.3, 677.0, 0.5, 1.0
_AK = (5.8, 0.0184, 1.0e-5)
_T_WEIGHTS = (0.6, 0.2, 0.2)
_TDIFF_WET, _FW_DRY = 1.0e-6, 1.0e-6
_ROUNDINGS = 8.0             # largest error of the pore space of a full stone, in machine epsilons of its mass (measured on the bank)
# --- MELT (:1050-1132) ---
_EPS_MELT = 0.622            # const-ok: ICON's literal in MELT; bitwise against the oracle
_DEW_A, _DEW_B = 2.53e11, 5.42e3
_B1, _B2W, _B3 = 610.78, 17.2693882, 237.3    # satcurve-ok: ICON's own wet-bulb iteration
_GAMMA, _DELTA = 6.6e-4, 4098.0
_PSYCHRO, _DE1, _DE2 = 0.0006355, 0.0091379024, 6106.396
_N_WET_BULB = 11
_WET_BULB_REL = 0.0001
_HPA = 100.0
_KA, _DV, _RHO_ICE = 0.02, 0.25e-4, 917.0
_P_850, _CM, _MU = 85000.0, 0.01, 1.7e-5
_GOYER, _FOUR_THIRDS, _THREE_QUARTERS = 1.7, 1.33333333, 0.75

_exp = jnp.exp     # hooks: the oracle comparison swaps in glibc's functions
_log = jnp.log
_log10 = jnp.log10
_pow = jnp.power
_sin = jnp.sin


class IconHailcastConfig(NamedTuple):
    """What ICON's namelist sets (``mo_io_nml.f90:242``), and the widths of the smooth form (0 = ICON's test)."""
    wdur_min_s: float = 900.0    # shortest updraught time for which the stones are computed
    # --- smooth form (CLAUDE.md RULE 5); ICON = ICON_HAILCAST_HARD_LIMIT ---
    flight_end_width: float = 1.0           # end at the cloud base: C1 over this share of the way the stone falls in one step
    updraught_end_width: float = 1.0        # end of the updraught, 900 s threshold: C1 over this share of the 5 s step
    presence_width: float = 1.0e-9          # cloud, collected water or ice present: C1 step over floor .. floor + this [kg/kg, kg/m3]
    temperature_width_K: float = 0.1        # temperature limits, dry stone at the melting point, start of melting: C1 over this many K
    limiter_rel_width: float = 0.01         # MIN, MAX and limits: C1 band width*(|a|+|b|)
    positive_part_rel_width: float = 0.01   # clips at 0: C1 band width*(size of the terms)
    comparison_rel_width: float = 0.01      # a > b: C1 step over width*(|a|+|b|)


_STEP_WIDTHS = ("flight_end_width", "updraught_end_width")
ICON_HAILCAST_HARD_LIMIT = dict.fromkeys((*_STEP_WIDTHS, *SWITCH_WIDTH_FIELDS), 0.0)     # config._replace(**this): ICON


class _Switches(Switches):
    """:class:`Switches` with the two widths in time steps and the tests this scheme needs."""

    def lt(self, a, b):
        """Weight of ``a < b``: exactly 0 for ``a >= b``."""
        return self.cgt(a < b, b, a)

    def ge(self, a, b):
        """Weight of ``a >= b``: exactly 1 there."""
        return not_(self.lt(a, b))

    def power(self, x, p):
        """``x**p``, ``0 < p < 1``.  Differentiable mode: 0 with derivative 0 for ``x <= 0`` (ICON: NaN for ``x < 0``)."""
        return jnp.where(x > 0.0, _pow(jnp.where(x > 0.0, x, 1.0), p), 0.0) if self.diff else _pow(x, p)

    def root(self, x, scale, p):
        """``max(x, 0)**p``, ``0 < p < 1``, whose slope at 0 is infinite.  Smooth form: one C1 function, 0 for ``x <= 0``, the power
        from ``b = width*scale`` on, and between them ``b**p t**2 ((3 - p) - (2 - p) t)``, ``t = x/b`` (value and slope match)."""
        w = self.w["positive_part_rel_width"]
        if w == 0:
            return self.power(jnp.where(x < 0.0, 0.0, x), p)
        b = w * scale
        inside, above = (x > 0.0) & (x < b), (x > 0.0) & (x >= b)
        b = jnp.where(inside, b, 1.0)
        t = jnp.where(inside, x, 0.0) / b
        bridge = _pow(b, p) * t * t * ((3.0 - p) - (2.0 - p) * t)
        return jnp.where(above, _pow(jnp.where(above, x, 1.0), p), jnp.where(inside, bridge, 0.0))


def _switches(config) -> _Switches:
    widths = switch_widths(config, "IconHailcastConfig")
    if widths["positive_part_rel_width"] > 1.0:             # the band of the clip at 1 would reach a water fraction of 0
        raise ValueError(f"IconHailcastConfig.positive_part_rel_width must be <= 1, got {widths['positive_part_rel_width']!r}")
    for k in _STEP_WIDTHS:
        widths[k] = getattr(config, k)
        validate_smoothing_width(f"IconHailcastConfig.{k}", widths[k])
    return _Switches(widths)


class _Column(NamedTuple):
    """What the stones see: full levels ``(..., nlev)``, and one value per column ``(..., 1)``."""
    temp: jax.Array
    pres: jax.Array
    qv: jax.Array
    w: jax.Array
    rho: jax.Array
    height: jax.Array        # above sea level
    ice: jax.Array           # cloud ice and snow [kg/kg]
    water: jax.Array         # adiabatic cloud water [kg/kg]
    base: jax.Array          # level of the cloud base in ICON's form; nothing but the comparison with the traces reads it
    base_height: jax.Array   # above sea level
    means: jax.Array         # (..., 3) temperature, pressure, humidity between the cloud base and the ground
    updraught_time: jax.Array


class _Stone(NamedTuple):
    """State of the embryos ``(..., 5)`` between two time steps."""
    time: jax.Array          # [s]; at _T_END the flight is over
    lev: jax.Array           # the stone is between this level and the one above
    frac: jax.Array          # 0 at lev, 1 at the level above, linear in pressure
    outside: jax.Array       # the last step left the range of the levels searched
    p: jax.Array
    z: jax.Array             # above ground
    tc: jax.Array            # air temperature
    densa: jax.Array         # air density
    vt: jax.Array            # fall speed
    d: jax.Array
    dense: jax.Array
    gm: jax.Array            # mass
    fw: jax.Array            # water fraction
    wet: jax.Array           # growth regime
    ts: jax.Array            # temperature of the stone; ICON's TSm1 is the same number whenever a step begins
    ts2: jax.Array           # one step earlier


# ------------------------------------------------------------------------------------------------ growth routines
def terminal_velocity(densa, dense, d, tc, config: IconHailcastConfig = IconHailcastConfig()):
    """Fall speed [m/s] of a stone of density ``dense`` and diameter ``d`` in air of density ``densa`` and temperature ``tc``."""
    sw = _switches(config)
    gmass = (dense * _PI * _pow(d, 3.0)) / 6.0
    anu = _ANU0 * (_T0 + _T_SUTH) / (tc + _T_SUTH) * _pow(tc / _T0, _P_SUTH)
    gx = (_EIGHT * gmass * _GRAV * densa) / (_PI * (anu * anu))
    x = _log10(gx)
    a, b = _FIT_X1, _FIT_X2
    slow = _pow(_TEN, a[0] + a[1] * x - a[2] * _pow(x, 2.0))
    middle = _pow(_TEN, b[0] + b[1] * x - b[2] * _pow(x, 2.0) + b[3] * _pow(x, 3.0))
    fast = _FIT_X3[0] * _pow(gx, _FIT_X3[1])
    re = if_(sw.lt(gx, _X1), slow, if_(sw.lt(gx, _X2), middle, if_(sw.lt(gx, _X3), fast, _pow(gx / _DRAG, 0.5))))
    return anu * re / (d * densa)


def _vapour_density(t, latent):
    """Saturation vapour density [kg/m3]; ``latent`` = latent heat over the gas constant."""
    ratio = 1.0 / _T0
    e = _E0 * _exp(latent * (ratio - 1.0 / t))
    return e / (_RV * t)


def vapour_density_difference(ts, tc, wet):
    """Saturation vapour density [kg/m3] over the stone (water if ``wet``, else ice) minus that over ice in the air.  ``wet`` is a bool
    or, in the smooth form, a weight from 0 to 1."""
    return _vapour_density(ts, if_(wet, _ALV / _RV, _ALS / _RV)) - _vapour_density(tc, _ALS / _RV)


def _ventilation(sw, re, x):
    """Ventilation coefficient from the Reynolds number and ``x`` = cube root of Sc or Pr times its square root."""
    return if_(sw.lt(re, _RE1), _VENT1[0] + _VENT1[1] * x, if_(sw.lt(re, _RE2), _VENT2 * x, (_VENT3[0] + _VENT3[1] * re) * x))


def _impact_velocity(sw, re, ns, vt):
    """Speed at which cloud drops of Stokes number ``ns`` hit the stone [m/s] (Rasmussen and Heymsfield 1985)."""
    x = _log10(jnp.where(ns < _NS_LOG_MIN, 1.0, ns))       # 0 for the smallest drops
    x2, x3, x4 = (_pow(x, n) for n in (2.0, 3.0, 4.0))
    out = None
    for re_min, ns_min, c, fast in _IMPACT:
        fit = (c[0] + c[1] * x + c[2] * x2 + c[3] * x3 + c[4] * x4) * vt
        v = if_(sw.lt(ns, ns_min), 0.0, if_(sw.cgt(ns > _NS_MAX, ns, _NS_MAX), fast * vt, fit))
        out = v if out is None else if_(sw.cgt(re > re_min, re, re_min), v, out)
    return out


def _rime_density(sw, xw, vt, anu, d, re, ts):
    """Density of the layer that cloud drops form on a dry stone [kg/m3] (Heymsfield and Pflaum 1985)."""
    dc = sw.power(_DROP[0] * xw / _DROP[1], _THIRD_8) * _DROP[2]
    ns = 2.0 * vt * _STOKES[0] * _pow(dc * _STOKES[1], 2.0) / (_STOKES[2] * anu * d * _STOKES[3])
    tsc = ts - _T0
    width = sw.w["limiter_rel_width"]
    a = -(dc * _impact_velocity(sw, re, ns, vt) / (min_rel(tsc, _TSC_MAX, width) if width else fmin_gf10(tsc, _TSC_MAX)))
    cold = _RIME_COLD[0] * sw.power(a, _RIME_COLD[1])
    c, b = _RIME_WARM, a
    if width:
        b = sw.min(sw.max(a, _A_RANGE[0]), _A_RANGE[1])
    elif sw.diff:
        b = jnp.clip(a, *_A_RANGE)
    warm = _exp(c[0] - c[1] * b + c[2] * _pow(b, 2.0) - c[3] * _pow(b, 3.0))
    rho = if_(or_(sw.tle(tsc <= _TSC_COLD, tsc - _TSC_COLD), sw.ge(a, _A_WARM)), cold, warm) * _G_CM3
    if width:
        return sw.min(sw.max(rho, _RHO_MIN), _RHO_MAX)
    rho = jnp.where(rho < _RHO_MIN, _RHO_MIN, rho)
    return jnp.where(rho > _RHO_MAX, _RHO_MAX, rho)


class MassGrowth(NamedTuple):
    """Result of :func:`mass_growth`, in ICON's names; masses in kg."""
    d: jax.Array             # new diameter [m]
    dense: jax.Array         # new density [kg/m3]
    gm: jax.Array            # new mass
    gm1: jax.Array           # mass before
    gmw: jax.Array           # water: before, plus the cloud water collected
    gmi: jax.Array           # ice: before, plus the cloud ice collected
    dgm: jax.Array           # mass added: all, cloud water, cloud ice, vapour
    dgmw: jax.Array
    dgmi: jax.Array
    dgmv: jax.Array
    di: jax.Array            # diffusivity [m2/s]
    anu: jax.Array           # viscosity [g/(cm s)]
    re: jax.Array            # Reynolds number, in ICON's units
    ae: jax.Array            # ventilation coefficient of vapour


def mass_growth(*, d, tc, ts, p, dense, densa, fw, vt, xw, xi, dt, wet, delrw, config: IconHailcastConfig = IconHailcastConfig()) -> MassGrowth:
    """Mass a stone collects in ``dt`` seconds from cloud water ``xw``, ice ``xi`` [kg/m3] and vapour, and its new size.  ``wet`` is a
    bool or, in the smooth form, a weight from 0 to 1."""
    sw = _switches(config)
    di = _D0 * _pow(tc / _T0, _P_DIFF) * (_PREF / p)
    ei = if_(sw.tle(tc >= _T0, _T0 - tc), 1.0, if_(sw.tle(tc >= _T_ICE_STICKS, _T_ICE_STICKS - tc), 1.0 - ((_T0 - ts) / _ICE_STICKS_RANGE), 0.0))
    anu = _ANU_CGS * (_ANU_T / (tc + _T_SUTH)) * _pow(tc / _T0, _P_SUTH)
    re = d * vt * (densa * _KG_TO_G * _M3_TO_CM3) / anu
    ae = _ventilation(sw, re, _SC3 * sw.power(re, 0.5))
    gm1 = _PI / 6.0 * _pow(d, 3.0) * dense
    gmw1 = fw * gm1
    gmi1 = gm1 - gmw1
    swept = _PI / 4.0 * _pow(d, 2.0) * vt
    gmw = gmw1 + dt * (swept * xw)
    gmi = gmi1 + dt * (swept * xi * ei)
    dgmw, dgmi = gmw - gmw1, gmi - gmi1
    dgmv = dt * 2.0 * _PI * d * ae * di * delrw
    size = dt * 2.0 * _PI * d * ae * di * _vapour_density(tc, _ALS / _RV) if sw.diff else None
    dgmv = sw.pos(jnp.where(dgmv < 0.0, 0.0, dgmv), dgmv, size)

    # wet growth: water soaks into the stone first, up to 900 kg/m3
    volume = gm1 / dense
    room = _RHO_MAX * volume - gm1
    soaked = sw.min(dgmw, room)
    if sw.diff:     # no room in a stone of 900 kg/m3: the sign of a rounding error must not decide whether the derivative lets water in
        full = jnp.abs(room) <= _ROUNDINGS * jnp.finfo(room.dtype).eps * gm1
        soaked = jnp.where(full & (dgmw >= 0.0), room, soaked)     # ICON's cloud water can be negative: that leaves the pores, as in ICON
    gm = if_(wet, gm1 + soaked, gm1)
    dense = if_(wet, (gm1 + soaked) / volume, dense)
    outer = if_(wet, dgmw - soaked, dgmw)

    rime = _rime_density(sw, xw, vt, anu, d, re, ts)
    if sw.diff:                                 # ICON's cloud water can be negative: such a layer has its 500, and the number of drops no cube root
        negative = sw.pres(dgmw < 0.0, -xw, 0.0)
        from_water = outer / if_(wet, _RHO_MAX, if_(negative, _RHO_NONE, rime)) + dgmv / if_(wet, _RHO_MAX, rime)
    else:
        rime = jnp.where((dgmw > 0.0) | (dgmv > 0.0), rime, _RHO_NONE)
        from_water = (outer + dgmv) / if_(wet, _RHO_MAX, rime)
    from_ice = dgmi / if_(wet, _RHO_MAX, _RHO_CLOUD_ICE)
    water, ice = sw.pres(dgmw > 0.0, xw, 0.0), sw.pres(dgmi > 0.0, xi * ei, 0.0)
    layer = if_(ice, if_(water, from_ice + from_water, from_ice), from_water)    # with ice but no water ICON forgets the vapour's volume
    dense = (gm + dgmi + dgmv + outer) / (layer + gm / dense)
    gm = gm + dgmi + outer + dgmv
    return MassGrowth(_pow((6.0 * gm) / (_PI * dense), _THIRD_8), dense, gm, gm1, gmw, gmi, dgmw + dgmi + dgmv, dgmw, dgmi, dgmv,
                      di, anu, re, ae)


def heat_budget(*, ts, ts1, ts2, fw, tc, delrw, d, gm1, gm, dgm, dgmw, dgmi, di, re, ae, dt, wet, config: IconHailcastConfig = IconHailcastConfig()):
    """New temperature of a dry stone, or new water fraction of a wet one, and the regime: ``(ts, fw, wet)``, the regime a bool or, in
    the smooth form, a weight.  ICON's argument ``DENSA`` is left out: nothing uses it."""
    sw = _switches(config)
    tsc, tcc = ts - _T0, tc - _T0
    delrwc = delrw * _KG_TO_G * _M3_TO_CM3
    ak = (_AK[0] + _AK[1] * tcc) * _AK[2]
    ah = _ventilation(sw, re, _PR3 * sw.power(re, 0.5))
    collected = dgmw / dt * (_ALF_CAL + _CW * tcc)
    ice = dgmi / dt * _CI * tcc
    around = 2.0 * _PI * d

    new = _T_WEIGHTS[0] * (tsc - tsc * dgm / gm1 + dt / (gm1 * _CI) * (
        around * (ah * ak * (tcc - tsc) - ae * _ALS_CAL * di * delrwc) + collected + ice))
    ts_dry = new + _T_WEIGHTS[1] * (ts1 - _T0) + _T_WEIGHTS[2] * (ts2 - _T0) + _T0
    width = sw.w["temperature_width_K"]
    if width:
        below = _T0 - ts_dry
        turns_wet = sw.tle(None, below - _TDIFF_WET)
        ts_dry = _T0 - positive_part_rel(below, 1.0, width)
    else:
        ts_dry = jnp.where(ts_dry >= _T0, _T0, ts_dry)
        turns_wet = jnp.abs(ts_dry - _T0) <= _TDIFF_WET

    freezing = fw - fw * dgm / gm1 + dt / (gm1 * _ALF_CAL) * (
        around * (ah * ak * tcc - ae * _ALV_CAL * di * delrwc) + collected + ice)
    melted = (around * ah * ak * tcc + around * ae * _ALV_CAL * di * delrwc + dgmw / dt * _CW * tcc) / _ALF_CAL
    left = if_(sw.tgt(tcc < 0.0, -tcc), freezing, (fw * gm + melted) / gm)
    per_kelvin = dt / (gm1 * _ALF_CAL) * (around * ah * ak)         # share of the stone that the heat conducted at 1 K melts in a step
    size = fw + per_kelvin / (1.0 + per_kelvin)                     # never 0, also for a stone that has just turned wet
    fw_wet = _fraction(sw, left, size)
    stays_wet = sw.gt("comparison_rel_width", ~(left <= _FW_DRY), left - _FW_DRY, size)
    return if_(wet, ts, ts_dry), if_(wet, fw_wet, fw), _either(wet, stays_wet, turns_wet)


def _either(wet, a, b):
    """The regime ``a`` of a wet and ``b`` of a dry stone: a bool if all three are (the widths of the two tests can be 0 one by one)."""
    if is_bool(wet) and is_bool(a) and is_bool(b):
        return jnp.where(wet, a, b)
    dt = weight_dtype((wet, a, b))
    return if_(wet, as_weight(a, dt), as_weight(b, dt))


def _fraction(sw, x, size):
    """``x`` between 0 and 1; ``size`` of its terms."""
    width = sw.w["positive_part_rel_width"]
    if width:                                                       # below the band x itself: 1 - (1 - x) loses the digits of a small one
        x = jnp.where(x <= 1.0 - width, x, 1.0 - sw.pos(None, 1.0 - x, 1.0))
    else:
        x = jnp.where(x > 1.0, 1.0, x)
    return sw.pos(jnp.where(x < 0.0, 0.0, x), x, size)


def shed_water(dense, gm, fw, crit=_WATER_ON_SURFACE, config: IconHailcastConfig = IconHailcastConfig()):
    """A stone with more than ``crit`` kg of water loses the rest: ``(diameter, mass, water fraction)``.  ICON tests before the call;
    in the smooth form the lost water is a C1 clip, and a stone with less keeps what it has."""
    sw = _switches(config)
    if sw.w["positive_part_rel_width"] == 0:
        gm = gm - (fw * gm - crit)
        return _pow(6.0 * gm / (_PI * dense), _THIRD_9), gm, _fraction(sw, crit / gm, 1.0)
    water = fw * gm
    lost = sw.pos(None, water - crit, water + crit)
    third = if_(sw.cgt(water > crit, water, crit), _THIRD_9, _THIRD_8)        # ICON's 1/3 of MASSAGR where nothing is lost
    gm = gm - lost
    return _pow(6.0 * gm / (_PI * dense), third), gm, (water - lost) / gm


def _vapour_exp(t_C):
    return _exp((_B2W * t_C) / (_B3 + t_C))


def melt_below_cloud(d, tlayer, player, rlayer, ldepth, vt, config: IconHailcastConfig = IconHailcastConfig()):
    """Diameter [m] of a stone of ice after falling ``ldepth`` metres at ``vt`` through a layer of the given mean temperature,
    pressure and humidity (Goyer et al. 1969).  ``vt`` is positive for every stone that flew.  At 0 the smooth form takes 1 m/s to keep the
    derivatives finite; only an embryo that never started has 0, and nothing uses its result."""
    sw = _switches(config)
    tc = tlayer - _T0
    if sw.diff:                                                     # two logarithms: the slope of 1/humidity overflows for a very small one
        dew = _DEW_B / (_log(_DEW_A * _EPS_MELT / player) - _log(sw.safe(rlayer, rlayer > 0.0)))
        dew = jnp.where(rlayer > 0.0, dew, 0.0)                     # its limit without humidity, as ICON's 1/log(inf)
    else:
        dew = _DEW_B / _log(_DEW_A * _EPS_MELT / (rlayer * player))
    p_hpa = player / _HPA
    e = (player * rlayer) / (rlayer + _EPS_MELT) / _HPA
    gamma = _GAMMA * player
    delta = (_DELTA * e) / ((dew + _B3) * (dew + _B3))
    wet_bulb = ((gamma * tc) + (delta * dew)) / (gamma + delta)
    running = jnp.ones(jnp.shape(wet_bulb), bool)
    for _ in range(_N_WET_BULB):
        ew = _B1 / _HPA * _vapour_exp(wet_bulb)
        de = (_PSYCHRO * p_hpa * (tc - wet_bulb)) - (ew - e)
        der = (ew * (_DE1 - (_DE2 / _pow(_T0 + wet_bulb, 2.0)))) - (_PSYCHRO * p_hpa)
        new = wet_bulb - de / der
        wet_bulb, old = if_(running, new, wet_bulb), wet_bulb
        change = jnp.abs(new - old)                                 # ICON leaves the loop while the change is still large
        leaves = and_(sw.tgt(new >= 0.0, new), sw.cgt(change / new > _WET_BULB_REL, change, _WET_BULB_REL * new))
        running = and_(running, not_(leaves))

    r = d / 2.0
    vt = sw.safe(vt, vt > 0.0)
    re = _P_850 / (_RD * tlayer) * r * vt * _CM / _MU
    dsig = _B1 * _vapour_exp(wet_bulb) / (_RV * (wet_bulb + _T0)) - _B1 / (_RV * _T0)
    exchange = _GOYER * _PI * r * sw.power(re, 0.5) / _ALF
    dmdt = -exchange * ((_KA * wet_bulb) + ((_ALV - _ALF) * _DV * dsig))
    width = sw.w["temperature_width_K"]                             # all terms are 0 together: the band is the heat conducted at this wet bulb
    dmdt = -positive_part_rel(-dmdt, exchange * _KA, width) if width else jnp.where(dmdt > 0.0, 0.0, dmdt)
    before = _FOUR_THIRDS * _PI * r * r * r * _RHO_ICE
    mass = before + dmdt * (ldepth / vt)
    return 2.0 * sw.root(_THREE_QUARTERS * mass / (_PI * _RHO_ICE), _THREE_QUARTERS * before / (_PI * _RHO_ICE), _THIRD_9)


# ------------------------------------------------------------------------------------------------------- column
def _at(x, k):
    """``x(k)`` for the levels ``k`` ``(..., n)``."""
    return jnp.take_along_axis(x, k, axis=-1)


def _between(x, lev, frac):
    low = _at(x, lev)
    return low + (_at(x, lev - 1) - low) * frac


def _cloudy(sw, q):
    """Weight of ``q >= 1e-12 kg/kg``: 0 below, in the smooth form 1 from ``presence_width`` above it on."""
    return sw.gt("presence_width", q >= _CLOUD_MIN, q - _CLOUD_MIN, 1.0)


def _column(*, qv, qc, qi, qs, w, rho, temp, pres, z_ifc, updraught_time, config) -> _Column:
    """Cloud base, frozen water and the adiabatic water profile (:188-258), means below the cloud base (:530-540)."""
    sw = _switches(config)
    nlev = temp.shape[-1]
    k = jnp.arange(nlev)
    height = 0.5 * (z_ifc[..., :-1] + z_ifc[..., 1:])
    base = jnp.max(jnp.where(qi + qc >= _CLOUD_MIN, k, 0), axis=-1, keepdims=True)
    es = _ES0 * _exp(_ESA * (temp - _T0) / (temp - _ESB))
    q_sat = _EPS_COLUMN * es / (pres - es)
    width = sw.w["temperature_width_K"]
    if width:                                                       # a corner at _T_WATER, a jump at _T_ICE
        liquid = 1.0 - positive_part_rel(_T_WATER - temp, 1.0, width) / _ICE_RANGE
    else:
        liquid = jnp.where(temp > _T_WATER, 1.0, 1.0 - (_T_WATER - temp) / _ICE_RANGE)
    liquid = if_(sw.tgt(temp > _T_ICE, temp - _T_ICE), liquid, 0.0)
    # the lowest level has no spacing: it is never above the cloud base
    dz = jnp.concatenate([height[..., :-1] - height[..., 1:], jnp.ones_like(height[..., :1])], axis=-1)

    def cloud(base):
        """Cloud water, height of the base and layer means for the cloud base at level ``base``."""
        q_base = _at(qv, base)
        adiabat = if_(sw.cgt(q_base > q_sat, q_base, q_sat), (q_base - q_sat) * liquid, qc)

        def up(below, level):
            k, a, dz, qc = level
            left = a * dz - below
            left = sw.pos(jnp.where(left < 0.0, 0.0, left), left, jnp.abs(a * dz) + jnp.abs(below))
            out = jnp.where(k == base[..., 0], a, jnp.where(k < base[..., 0], if_(_cloudy(sw, a), left, qc), 0.0))
            return out, out

        levels = (k, *(jnp.moveaxis(x, -1, 0) for x in (adiabat, dz, qc)))
        water = jnp.moveaxis(jax.lax.scan(up, jnp.zeros_like(temp[..., 0]), levels, reverse=True)[1], 0, -1)
        return jnp.where(k < base, water / dz, water), _at(height, base), _layer_means(temp, pres, qv, base)

    if sw.w["presence_width"] == 0:
        water, base_height, means = cloud(base)
    else:                                       # mean over the levels that can be the base: cloudy, and no cloud below
        clear = 1.0 - _cloudy(sw, qi + qc)
        none_below = jnp.concatenate([jnp.cumprod(clear[..., :0:-1], axis=-1)[..., ::-1], jnp.ones_like(clear[..., :1])], axis=-1)
        weight = none_below * jnp.where(k == 0, 1.0, 1.0 - clear)               # without a cloud ICON takes the uppermost level

        def add(total, level):
            i, share = level
            return jax.tree.map(lambda x, y: x + share[..., None] * y, total, cloud(jnp.full_like(base, i))), None

        zero = jax.tree.map(jnp.zeros_like, jax.eval_shape(cloud, base))
        (water, base_height, means), _ = jax.lax.scan(add, zero, (k, jnp.moveaxis(weight, -1, 0)))
    return _Column(temp, pres, qv, 0.5 * (w[..., :-1] + w[..., 1:]), rho, height, qi + qs, water, base, base_height, means, updraught_time)


def _layer_means(temp, pres, qv, base):
    """Mean temperature, pressure and humidity ``(..., 3)`` from the cloud base to the lowest level, summed downward (:530-540)."""
    nlev = temp.shape[-1]
    x = jnp.where((jnp.arange(nlev) >= base)[..., None], jnp.stack([temp, pres, qv], axis=-1), 0.0)
    total, _ = jax.lax.scan(lambda s, v: (s + v, None), jnp.zeros_like(x[..., 0, :]), jnp.moveaxis(x, -2, 0))
    return total / (nlev - base)


def _start(c: _Column, topography, active, regime=bool) -> _Stone:
    """The embryos where the air has their temperature: lowest pair of levels around it (:326-372)."""
    nlev = c.temp.shape[-1]
    te = jnp.asarray(_EMBRYO_T, c.temp.dtype)
    t, t_up, p, p_up = (x[..., None, :] for x in (c.temp[..., 1:], c.temp[..., :-1], c.pres[..., 1:], c.pres[..., :-1]))
    e = te[:, None]
    crossing = ((e < t) & (e >= t_up)) | ((e > t) & (e <= t_up))
    share = (t - e) / jnp.where(t == t_up, 1.0, t - t_up)
    p_start = ((1.0 - share) * p) + (share * p_up)
    proper = crossing & (p_start <= p) & (p_start > p_up)
    found = jnp.any(proper, axis=-1)
    lev = nlev - 1 - jnp.argmax(proper[..., ::-1], axis=-1)
    p0 = _at(p_start, lev[..., None] - 1)[..., 0]
    apart = _at(c.pres, lev) - _at(c.pres, lev - 1)
    frac = (_at(c.pres, lev) - p0) / jnp.where(apart == 0.0, 1.0, apart)        # a pair that is not used can have equal pressures

    # no such pair: the level that has the temperature (vote H13), or the nearest one if rounding hides the crossing (vote B2)
    distance = jnp.abs(c.temp[..., None, :] - e)
    near = nlev - 1 - jnp.argmin(distance[..., ::-1], axis=-1)
    touched = jnp.any(crossing, axis=-1) | (jnp.min(distance, axis=-1) == 0.0)
    lev = jnp.where(found, lev, jnp.maximum(near, 1))
    frac = jnp.where(found, frac, jnp.where(near == 0, 1.0, 0.0))
    p0 = jnp.where(found, p0, _at(c.pres, near))

    d = jnp.broadcast_to(jnp.asarray(_EMBRYO_D, te.dtype), lev.shape)
    ts, zero, no = jnp.broadcast_to(te, lev.shape), jnp.zeros_like(d), jnp.zeros(d.shape, bool)
    return _Stone(time=jnp.where(active & (found | touched), 0.0, _T_END), lev=lev, frac=frac, outside=no, p=p0,
                  z=_between(c.height, lev, frac) - topography, tc=ts, densa=_between(c.rho, lev, frac), vt=zero, d=d,
                  dense=jnp.full_like(d, _EMBRYO_DENSITY), gm=zero, fw=zero, wet=jnp.zeros(d.shape, regime), ts=ts, ts2=ts)


def _find_level(p, pres, lev, rising):
    """The pair of levels around ``p``: upward from ``lev`` for a rising stone, downward from the pair above it for any other;
    ``(level, found)``.  A falling stone in the uppermost pair is not looked up, as in ICON (:432)."""
    nlev = pres.shape[-1]
    k, start, p = jnp.arange(1, nlev), lev[..., None], p[..., None]
    inside = (p <= pres[..., None, 1:]) & (p > pres[..., None, :-1])
    up, down = inside & (k <= start), inside & (k >= start - 1) & (start > 1)
    hit = jnp.where(rising[..., None], up[..., ::-1], down)
    first = jnp.argmax(hit, axis=-1)
    return jnp.where(rising, nlev - 1 - first, first + 1), jnp.any(hit, axis=-1)


def _step(c: _Column, s: _Stone, config: IconHailcastConfig):
    """One pass of ICON's time loop (:384-510) for stones still in flight; the second result is what the trace build banks, and the
    weight ``ends`` of a stone that reaches the cloud base in this pass."""
    sw = _switches(config)
    time = jnp.where(s.outside, _T_END, s.time + _DT)
    vu = _between(c.w, s.lev, s.frac) * (0.5 * _sin((_PI * time) / c.updraught_time) + 0.5) * _UPDRAUGHT_GAIN
    in_updraught = sw.gt("updraught_end_width", time < c.updraught_time, c.updraught_time - time, _DT)
    vu = if_(in_updraught, vu, 0.0)
    vt = terminal_velocity(s.densa, s.dense, s.d, s.tc, config)
    v = vu - vt
    p = s.p - s.densa * _GRAV * v * _DT
    z = s.z + v * _DT
    lev, found = _find_level(p, c.pres, s.lev, v > 0.0)
    lev = jnp.where(found, lev, s.lev)
    p_low = _at(c.pres, lev)
    frac = jnp.where(found, (p_low - p) / (p_low - _at(c.pres, lev - 1)), s.frac)

    tc, rs = _between(c.temp, lev, frac), _between(c.qv, lev, frac)
    densa = p / (_RD * (1.0 + _VIRTUAL * rs / (1.0 + rs)) * tc)
    xi = _between(c.ice, lev, frac) * densa * in_updraught
    xw = _between(c.water, lev, frac) * densa * in_updraught
    delrw = vapour_density_difference(s.ts, tc, s.wet)
    g = mass_growth(d=s.d, tc=tc, ts=s.ts, p=p, dense=s.dense, densa=densa, fw=s.fw, vt=vt, xw=xw, xi=xi, dt=_DT, wet=s.wet, delrw=delrw,
                    config=config)
    ts, fw, wet = heat_budget(ts=s.ts, ts1=s.ts, ts2=s.ts2, fw=s.fw, tc=tc, delrw=delrw, d=g.d, gm1=g.gm1, gm=g.gm,
                              dgm=g.dgm, dgmw=g.dgmw, dgmi=g.dgmi, di=g.di, re=g.re, ae=g.ae, dt=_DT, wet=s.wet, config=config)
    shed = shed_water(g.dense, g.gm, fw, config=config)
    if sw.w["positive_part_rel_width"] == 0:
        sheds = fw * g.gm > _WATER_ON_SURFACE
        shed = tuple(jnp.where(sheds, new, old) for new, old in zip(shed, (g.d, g.gm, fw), strict=True))
    d, gm, fw = shed
    melted = (_pow(_ice_cube(gm, fw, g.dense), _THIRD_8) < _D_ICE_MIN) & (tc > _T0)
    landed = z <= c.base_height
    new = _Stone(time=jnp.where(landed | melted, _T_END, time), lev=lev, frac=frac, outside=~found, p=p, z=z, tc=tc, densa=densa,
                 vt=vt, d=d, dense=g.dense, gm=gm, fw=fw, wet=wet, ts=ts, ts2=s.ts)
    flying = s.time < _T_END
    new = jax.tree.map(lambda a, b: jnp.where(flying, a, b), new, s)
    ends = and_(flying, sw.le("flight_end_width", landed, z - c.base_height, jnp.abs(v) * _DT))
    return new, dict(flying=flying, cloudon=in_updraught, rs=rs, vu=vu, xw=xw, xi=xi, delrw=delrw, ends=ends)


def _ice_cube(gm, fw, dense):
    """Third power of the diameter [m3] of the ice of a stone."""
    return (6.0 * gm * (1.0 - fw)) / (_PI * dense)


def _amounts(s: _Stone):
    """What the landing reads, as numbers that can be added over the parts of a stone: mass, water and volume for ``gm``, ``fw`` and ``dense``."""
    return dict(p=s.p, z=s.z, vt=s.vt, gm=s.gm, water=s.fw * s.gm, volume=s.gm / s.dense)


def _fly(c: _Column, first: _Stone, config: IconHailcastConfig) -> _Stone:
    """The stones at the end of their flight.  Smooth form: parts of a stone reach the cloud base in different steps, and the end is
    the sum of the parts; the part that never does ends as the last state."""
    if config.flight_end_width == 0:
        return jax.lax.scan(lambda s, _: (_step(c, s, config)[0], None), first, None, length=_N_STEPS)[0]

    def step(carry, _):
        s, landed, left = carry
        s, more = _step(c, s, config)
        part = left * more["ends"]
        return (s, jax.tree.map(lambda x, y: x + part * y, landed, _amounts(s)), left - part), None

    zero = jax.tree.map(jnp.zeros_like, _amounts(first))
    (last, landed, left), _ = jax.lax.scan(step, (first, zero, jnp.ones_like(first.d)), None, length=_N_STEPS)
    end = jax.tree.map(lambda x, y: x + left * y, landed, _amounts(last))
    flew = end["gm"] > 0.0                                          # not so for an embryo that never started
    water, volume = end.pop("water"), jnp.where(flew, end.pop("volume"), 1.0)
    return last._replace(**end, fw=jnp.where(flew, water / jnp.where(flew, end["gm"], 1.0), last.fw),
                         dense=jnp.where(flew, end["gm"] / volume, last.dense), d=jnp.where(flew, _pow(6.0 * volume / _PI, _THIRD_8), last.d))


def _landing(c: _Column, s: _Stone, config: IconHailcastConfig):
    """Diameter [m] at the ground: 0 for a stone lost through the top or turned to water, else after melting (:517-553)."""
    sw = _switches(config)
    ice = sw.power(_ice_cube(s.gm, s.fw, s.dense), _THIRD_8)       # its slope at 0 is infinite, but a stone with so little ice counts as a drop
    ground = melt_below_cloud(ice, *jnp.moveaxis(c.means[..., None, :], -1, 0), s.z, s.vt, config)
    drop = sw.lt(jnp.abs(s.fw - 1.0), _ALL_WATER)
    return jnp.where(s.p < c.pres[..., :1], 0.0, if_(drop, 0.0, jnp.where(s.z > 0.0, ground, s.d)))


def _larger(sw, d, dhail, counts):
    """The larger of the new diameter ``d`` [m] and the stored one ``dhail`` [mm], in mm, where the embryo ``counts`` (:555-566).  The C1
    form never decreases and never passes the true maximum, call after call (as ``icon_hail_radar_diagnostics``)."""
    d_mm = if_(sw.cgt(d > _D_MAX, d, _D_MAX), 0.0, d) * _MM_PER_M
    if sw.w["limiter_rel_width"] == 0:
        return if_(counts, jnp.where(d_mm > dhail, d_mm, dhail), dhail)
    return if_(and_(counts, sw.gt("limiter_rel_width", None, d_mm - dhail, d_mm + jnp.abs(dhail))), d_mm, dhail)


def icon_hailcast(*, qv, qc, qi, qs, w, rho, temp, pres, z_ifc, topography, updraught_time, dhail,
                  config: IconHailcastConfig = IconHailcastConfig()):
    """Largest diameters [mm] ``(..., 5)`` of the five embryos: ``dhail``, or the new ones where they are larger.

    Humidity ``qv``, cloud water ``qc``, cloud ice ``qi``, snow ``qs`` [kg/kg], density ``rho`` [kg/m3], ``temp`` [K] and
    ``pres`` [Pa] on full levels, vertical wind ``w`` [m/s] and height ``z_ifc`` [m above sea level] on half levels;
    ``topography`` [m] and ``updraught_time`` [s] per column.  Columns with an updraught time up to ``config.wdur_min_s`` keep
    ``dhail`` (smooth form: they count in part up to ``updraught_end_width`` steps above it)."""
    sw = _switches(config)
    active = sw.gt("updraught_end_width", updraught_time > config.wdur_min_s, updraught_time - config.wdur_min_s, _DT)[..., None]
    capped = sw.min(updraught_time, _UPDRAUGHT_MAX)[..., None]
    c = _column(qv=qv, qc=qc, qi=qi, qs=qs, w=w, rho=rho, temp=temp, pres=pres, z_ifc=z_ifc,
                updraught_time=jnp.where(nonzero(active), capped, _UPDRAUGHT_MAX), config=config)
    weights = sw.w["temperature_width_K"] or sw.w["comparison_rel_width"]
    first = _start(c, topography[..., None], nonzero(active), regime=temp.dtype if weights else bool)
    d = _landing(c, _fly(c, first, config), config)
    return _larger(sw, d, dhail, and_(active, first.time < _T_END))
