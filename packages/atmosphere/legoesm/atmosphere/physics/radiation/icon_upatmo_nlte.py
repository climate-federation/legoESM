"""ICON upper atmosphere: non-LTE infrared cooling by CO2 and O3, near-infrared heating by CO2.

ORACLE.  ICON release-2026.10 (7de853356c) ``src/upatmo/physics/mo_upatmo_phy_nlte.f90``, all routines; line numbers
below are of that file.  Records: ``.physics-validator/icon_oracle/upatmo_nlte_co2_o3_ir/RULES.md``.
Scheme: V. Fomichev (1998), rewritten for ECHAM5 (M. Giorgetta) and ICON (G. Zhou).

Vertical coordinate x = ln(1000 hPa / p).  :func:`icon_nlte_heating` adds two independent parts:

* far infrared (CO2 at 15 um, O3 at 9.6 um): a matrix formula for 9.25 <= x <= 12.5 (:func:`nlte_matrix`), a recurrence
  formula up to x = 16.5 (:func:`nlte_recurrence`), cooling to space above (:func:`nlte_escape`).  It fades in between
  x = 9.25 (9.6 Pa) and 10.57; the second output is 1 - this weight: ICON multiplies the heating rate of its standard
  long-wave scheme by it.
* near infrared: solar heating by CO2 for 2 <= x <= 14 in sunlit columns (:func:`nlte_nir`), fading in between x = 2.75
  (64 hPa) and 3.5.  Nothing takes it off the standard short-wave scheme: **a model whose short-wave scheme has the CO2
  near-infrared bands counts this heating twice**.  ICON leaves the question open (:1995).

Standalone: no model calls this module.

HARD LIMIT.  ``IconNlteConfig(**ICON_NLTE_HARD_LIMIT)`` (all widths 0) is ICON bit for bit on every banked fixture in fp64
with fixed XLA flags and glibc's exp and log (``port/compare_port.py``); as shipped, with XLA's exp and log, the largest
difference is 2.4e-15 of the largest value of an array (jaxlib 0.9.1, CPU).

KNOWN DIFFERENCES of the default (CLAUDE.md RULE 5).  ICON's switches on pressure and on the zenith angle are C1; outside
the bands the arithmetic is ICON's.  Sizes: largest difference from compiled ICON over the bank with that width alone
at its default, per case and column in ``tests/atmosphere/icon_upatmo_nlte_smooth_gaps.json``.

* Fade-in weights (``limiter_rel_width``): MIN and MAX act over 1 % of the fade-in range at both ends.  Weights are at
  most 0.0025 smaller than ICON's, never larger: 0.0025 in the long-wave factor, 5.2e-3 K/day.
* End of the near-infrared range (``nir_end_width``): ICON's heating drops to 0 above x = 14 (0.083 Pa); here it fades out
  from x = 14 to 14.01, 1 % in pressure: 0.54 K/day for a level just above 14, 0.28 K/day in the middle of the band.
  :func:`nlte_nir` alone does the same below x = 2 (3.4 K/day at x = 1.995), where the full scheme has weight 0.
* Model top at x = 16.5 (``top_width``): a lower column takes the CO2 column at 16.5 from a tabulated number, a higher one
  from its own levels.  Here the first goes over into the second while the top rises from 16.49 to 16.5: 0.019 K/day.
* Day / night (``cos_zenith_width``): just above the horizon ICON has the full near-infrared heating at once, its
  slant factor ends at 35.  Here it rises over 0 < cos(zenith) < 0.001: 0.22 K/day.  A ``sunlit`` mask that is passed
  switches hard.

Not smoothed, the value is continuous and only the slope jumps: the nodes and the clamped ends of the linear
interpolations, among them a model top that passes x = 16.5 and the changes of formula at x = 12.5 and 16.5, where both
formulas give the same value.  Two tests on x = 9.25 (this level, the model top) are hard too; the far-infrared weight
and its slope are 0 there.  A gas of 0 on levels the scheme does not use has derivative 0 there (ICON takes log 0);
where the scheme uses it, the interpolated amount beside it is 0 or NaN as in ICON, and derivatives can be NaN.

Pressure and CO2 column must increase strictly downward.  Two points of the scheme's grid must not have exactly the same
CO2 column, as they do above a model top whose own column is exactly the tabulated one of x = 16.5: ICON takes log 0 and
the heating can be NaN; the same here, and derivatives can be NaN where the heating is not.  Neither is checked.

Where ICON has no defined result:

* a column whose top is above x = 12.5 (16.5) without a level in 9.25..12.5 (12.5..16.5): ICON uses an index it never
  set.  Here each level takes the formula of its own range.  Only levels more than 3 scale heights apart do this.
* an interpolation whose argument is NaN, which CO2 mixing ratios of 0 lead to (log 0): ICON reads outside an array,
  here the result is NaN.
* a pressure or temperature that is not positive and finite, or a pressure that does not decrease upward: not checked.
  A NaN pressure gives a long-wave factor of NaN, in the hard limit 0 as ICON's MIN does (1 with ``offline``).
"""

from __future__ import annotations

import functools
import os
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10, if_
from legoesm.core.smooth import min_rel, positive_part_rel, step_rel, validate_smoothing_width

from legoesm import constants

__physics_contract__ = {
    "summary": (
        "ICON upper atmosphere: non-LTE infrared cooling by CO2 (15 um) and O3 (9.6 um) above about 65 km, "
        "near-infrared heating by CO2 in sunlit columns above about 19 km (Fomichev)."
    ),
    "inputs": {
        "pres": "Pa (full levels, index 0 = model top)", "temp": "K",
        "vmr_co2/vmr_o3/vmr_o2/vmr_o/vmr_n2": "mol/mol", "co2_column": "molecules/cm^2 (CO2 above the level)",
        "mol_weight": "g/mol", "cp": "J/kg/K", "cos_zenith": "1", "sunlit": "bool (optional)",
    },
    "outputs": {
        "dtdt": "K/s (positive = warming)",
        "lw_factor": "1 (factor for the heating rate of the standard long-wave scheme, 0 to 1)",
    },
    "sign_convention": (
        "Heating rates are positive when they warm. Pressure increases with the level index; inside the module "
        "columns run from the bottom up and x = ln(1000 hPa / p) increases upward."
    ),
    "conserves": ["none"],      # a radiative source: cooling to space leaves the column
    "differentiable": True,
    "reference": (
        "ICON release-2026.10 (7de853356c) src/upatmo/physics/mo_upatmo_phy_nlte.f90: V. Fomichev (1998), rewritten "
        "for ECHAM5 by M. Giorgetta and for ICON by G. Zhou."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_upatmo_nlte_oracle.py: hard limit bitwise equal to compiled ICON on every banked "
        "fixture; a dark column that ends below x = 9.25 is not heated. test_icon_upatmo_nlte_smooth.py: recorded "
        "gaps, continuity where ICON jumps, gradients."
    ),
}

__param_spec__ = {
    "IconNlteConfig": {
        "scheme_key": "atm.radiation.IconNlteConfig",
        "params": {},
        "excluded": {
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MIN and MAX",
            "nir_end_width": "numerics: RULE 5 smoothing width, 0 = ICON's jump",
            "top_width": "numerics: RULE 5 smoothing width, 0 = ICON's jump",
            "cos_zenith_width": "numerics: RULE 5 smoothing width, 0 = ICON's day / night test",
        },
    },
}

# Arrays of the compiled ICON module, byte for byte (port/extract_tables.py of the records)
ICON_NLTE_TABLE_FILE = os.path.join(os.path.dirname(__file__), "data", "icon_upatmo_nlte.npz")
_CO2_BASES = (150, 360, 540, 720)       # in the names of the tables [ppm]; the amounts themselves: co2bas [mol/mol]

# --- grids in x, spacing 0.25 (:83-196) ---
_X_TEMP = 0.25 * np.arange(57)          # 0 to 14: temperatures the matrix formula needs (xmb, xm, xma)
_X_MATRIX = _X_TEMP[37:51]              # 9.25 to 12.5 (xm)
_X_CO2 = 9.25 + 0.25 * np.arange(30)    # 9.25 to 16.5 (xco2)
_X_RECURRENCE = _X_CO2[13:]             # 12.5 to 16.5 (xrf)
_X_NIR = 2.0 + 0.25 * np.arange(49)     # 2 to 14 (xnir)
_N_MATRIX, _N_O3, _N_CORRECTED = 14, 6, 6       # matrix levels; of these with O3; recurrence levels with a correction
_N_NIR_BELOW = 29                       # levels of _X_NIR below _X_CO2

# --- thresholds on x (:108, :1882, :1913, :1950, :200, :2097) ---
_X_FIR_START, _X_MATRIX_END, _X_RECURRENCE_END = 9.25, 12.5, 16.5
_X_FIR_FULL = float(np.float32(10.57))          # a single-precision literal in ICON
_X_NIR_START, _X_NIR_END = 2.0, 14.0
_X_NIR_FADE = (2.75, 3.5)
_LOG_CO2_COLUMN_TOP = float(np.float32(31.725366))      # ln(CO2 column [1/cm2]) at x = 16.5 (:1343), same

# --- matrix formula (:153, :1380-1384, :1537-1541) ---
_OFFSETS = np.array([-25, -12, -7, -3, -1, 0, 1, 3, 6])         # levels that exchange heat with level i (ig)
_I = np.arange(_N_MATRIX)[:, None]
_OTHER = np.maximum(_I + _OFFSETS, 0)           # the other level, on _X_CO2: not below its first level
_SAME_LEVEL = _OTHER == _I                      # these pairs interpolate in the mixing ratio, the others in the column
_UNUSED = (_I < 5) & (np.arange(9) == 1)
_ON_TEMP_GRID = 37 + _I + _OFFSETS              # the other level, on _X_TEMP

# --- radiation and collisions, cgs units as in the source (:1499-1500, :1591-1602, :1621-1626) ---
_CO2_PLANCK_K, _O3_PLANCK_K = -960.217, -1500.0         # -h c nu / k
_BOLTZMANN_ERG_K = 1.38066e-16
_EINSTEIN_A10 = 1.5988                                  # [1/s]
_HEAT, _HEAT_BOUNDARY = 2.55521e11, 8.82325e9           # Na h c nu g'/g A; the same / 28.96
_QUENCH_N2 = (5.5e-17, 6.7e-10, -83.8)                  # [cm3/s] a sqrt(T) + b exp(c T^-1/3)
_QUENCH_O2 = (1.0e-15, 23.37, 230.9, 564.0)             # [cm3/s] a exp(b - (c - d y) y), y = T^-1/3
_QUENCH_O = 3.0e-12                                     # [cm3/s]
_PA_TO_BARYE_1000HPA = 1.0e6                            # 1000 hPa in dyn/cm2
_ONE_THIRD = 1.0 / 3.0
_NEAR, _FAR = 0.75, 0.25                                # weights of the two levels of a recurrence step
_CP_SI_TO_CGS = 1.0e4                                   # J/(kg K) to erg/(g K)

# --- near infrared (:2075, :2092-2093) ---
_SLANT, _SLANT_MU2 = 35.0, 1224.0                       # 35 / sqrt(1224 mu^2 + 1)
_NIR_TAPER = np.array([1.0] * 47 + [0.667, 0.333])      # the two uppermost levels

# libm hooks: the oracle comparison swaps in glibc's functions
_exp, _log = jnp.exp, jnp.log


class IconNlteConfig(NamedTuple):
    """RULE 5 widths, 0 to :data:`_LARGEST_WIDTH`; 0 = ICON's hard form.  x = ln(1000 hPa / p): 0.01 in x is 1 % in pressure."""

    limiter_rel_width: float = 0.01     # MIN and MAX of the two fade-in weights [share of the fade-in range]
    nir_end_width: float = 0.01         # ends of the near-infrared range, x = 2 and 14 [x]
    top_width: float = 0.01             # CO2 column at x = 16.5: a tabulated value or the column's own [x of the model top]
    cos_zenith_width: float = 1.0e-3    # day / night [cosine of the zenith angle]


ICON_NLTE_HARD_LIMIT = dict.fromkeys(IconNlteConfig._fields, 0.0)       # IconNlteConfig(**this): ICON
_LARGEST_WIDTH = IconNlteConfig(1.0, 1.0, 0.25, 1.0)        # top_width: no other point of _X_CO2 within the band


class Co2Coefficients(NamedTuple):
    """Output of :func:`nlte_set_co2` for one column."""

    co2x: jax.Array         # CO2 volume mixing ratio on _X_CO2 [mol/mol]
    co2colx: jax.Array      # CO2 column above, on _X_CO2 [molecules/cm2]
    amat: jax.Array         # (14, 9) matrix coefficients [erg/(g s)]
    bmat: jax.Array         # (14, 9) those of the products of two exponentials [erg/(g s)]
    al: jax.Array           # (17,) coefficients of the recurrence formula


class IconNlteHeating(NamedTuple):
    """Output of :func:`icon_nlte_heating`, (ncol, nlev)."""

    dtdt: jax.Array         # heating rate, positive = warming [K/s]
    lw_factor: jax.Array    # factor for the heating rate of the standard long-wave scheme (sclrlw), 0 to 1


@functools.lru_cache(maxsize=1)
def _tables():
    """ICON's module arrays (NumPy float64) in the order the port uses them, and the sign tests on them (:1274)."""
    with np.load(ICON_NLTE_TABLE_FILE) as z:
        t = {k: z[k] for k in z.files}
    basis = np.broadcast_to(t["co2bas"][:, None, None], (4, _N_MATRIX, 9))
    # nodes of the interpolation in the CO2 amount; ICON leaves the unused pairs unset
    t["nodes"] = np.moveaxis(np.where(_SAME_LEVEL | _UNUSED, basis, t["refcol"]), 0, -1)
    for s in "ab":
        negative = np.sum([np.signbit(t[f"{s}{c}"]) for c in _CO2_BASES], axis=0)
        t[f"sign_{s}"] = np.select([negative == 0, negative == 4], [1.0, -1.0], 0.0)    # 0: the four signs differ
        t[f"values_{s}"] = np.moveaxis(np.where(_UNUSED, 0.0, t[f"co2int{s}"]), 0, -1)
    recurrence = slice(_N_MATRIX - 1, _N_MATRIX - 1 + _N_CORRECTED)
    t["column_ref"] = np.stack([t[f"co2col{c}"][recurrence] for c in _CO2_BASES], axis=-1)
    t["correction"] = np.stack([t[f"cor{c}"] for c in _CO2_BASES], axis=-1)
    return t


# ---------------------------------------------------------------------------
# Interpolation (:2125-2365).  Nodes strictly increasing, on the last axis; arguments broadcast.
# ---------------------------------------------------------------------------

def intp_lin(x, xn, yn, below=None, above=None):
    """Linear interpolation, constant beyond the ends (or ``below``, ``above``).  A node counts to the interval above
    it, so its value comes out to rounding only.  ``jnp.interp`` anchors at the lower node: other rounding."""
    y = _intp_lin(x, xn, yn)
    if below is not None:
        y = jnp.where(x < xn[..., 0], below, y)
    if above is not None:
        y = jnp.where(x > xn[..., -1], above, y)
    return y


@functools.partial(jnp.vectorize, signature="(),(n),(n)->()")
def _intp_lin(x, xn, yn):
    k = jnp.clip(jnp.sum(xn <= x), 1, xn.size - 1)              # first node above x
    # beyond the ends y is not used, but an infinite node (logarithm of a gas that is 0) would make its derivative NaN
    outside = (x <= xn[0]) | (x >= xn[-1])
    y0, y1 = jnp.where(outside, 0.0, yn[k - 1]), jnp.where(outside, 0.0, yn[k])
    y = y1 + (y1 - y0) / (xn[k] - xn[k - 1]) * (x - xn[k])
    return jnp.where(x <= xn[0], yn[0], jnp.where(x >= xn[-1], yn[-1], y))


@functools.partial(jnp.vectorize, signature="(),(n)->(),()")
def intp_coeffs(x, xn):
    """Factor and 0-based index of the first node at or above x, for :func:`intp_with_coeffs`; both 0 at and beyond
    the ends, where they are not used."""
    k = jnp.clip(jnp.sum(xn < x), 1, xn.size - 1)
    inside = (x > xn[0]) & (x < xn[-1])
    return jnp.where(inside, (x - xn[k]) / (xn[k] - xn[k - 1]), 0.0), jnp.where(inside, k, 0)


@functools.partial(jnp.vectorize, signature="(),(n),(n),(),()->()")
def intp_with_coeffs(x, xn, yn, f, k):
    """Linear interpolation with the factor and the index from :func:`intp_coeffs`, constant beyond the ends."""
    y = (yn[k] - yn[k - 1]) * f + yn[k]
    return jnp.where(x <= xn[0], yn[0], jnp.where(x >= xn[-1], yn[-1], y))


@functools.partial(jnp.vectorize, signature="(n),(n),()->()")
def intp_spl(x1, y1, x2):
    """Natural cubic spline; the end intervals are extended beyond the ends."""
    n = x1.size
    h = x1[1:] - x1[:-1]
    e, f, a = [0.0] * n, [0.0] * n, [0.0] * n
    for k in range(n - 2, 0, -1):
        pivot = 1.0 / (h[k] * e[k + 1] + 2.0 * (h[k - 1] + h[k]))
        e[k] = -h[k - 1] * pivot
        f[k] = (3.0 * ((y1[k + 1] - y1[k]) / h[k] - (y1[k] - y1[k - 1]) / h[k - 1]) - h[k] * f[k + 1]) * pivot
    for k in range(1, n - 1):
        a[k] = e[k] * a[k - 1] + f[k]
    a = jnp.stack([jnp.asarray(v, y1.dtype) for v in a])
    i = jnp.clip(jnp.sum(x1 < x2), 1, n - 1) - 1                # interval i..i+1 with x1[i] < x2 <= x1[i+1]
    dx, width = x2 - x1[i], h[i]
    dx2, width2 = dx * dx, width * width
    return y1[i] + dx / width * (y1[i + 1] - y1[i] - _ONE_THIRD * (
        a[i + 1] * (width2 - dx2) + a[i] * (2.0 * width2 - 3.0 * dx * width + dx2)))


# ---------------------------------------------------------------------------
# One column, from the bottom up.  ``config`` is static.
# ---------------------------------------------------------------------------

def _validate_config(config):
    for name, width, largest in zip(config._fields, config, _LARGEST_WIDTH):
        validate_smoothing_width(f"IconNlteConfig.{name}", width)
        if width > largest:
            raise ValueError(f"IconNlteConfig.{name} must be at most {largest}, got {width!r}")


def nlte_set_co2(x, logco2, logco2col, config=IconNlteConfig()):
    """CO2 on the scheme's grid and the coefficients that depend on it (:1328), from the logarithms of mixing ratio
    [mol/mol] and column above [molecules/cm2] on the levels ``x``."""
    _validate_config(config)
    tab, dt = _tables(), x.dtype
    grid = jnp.asarray(_X_CO2, dt)
    co2x = _exp(intp_lin(grid, x, logco2))
    # below x = 16.5 a column gets a point there; the extra slot is without effect in the other columns
    short = x[-1] < _X_RECURRENCE_END
    x_col = jnp.append(x, jnp.where(short, _X_RECURRENCE_END, x[-1] + 1.0))
    own = ~short if config.top_width == 0 else step_rel(
        x[-1] - (_X_RECURRENCE_END - config.top_width), 1.0, config.top_width)
    column = jnp.append(logco2col, if_(own, logco2col[-1], _LOG_CO2_COLUMN_TOP))
    co2colx = _exp(intp_lin(grid, x_col, column))

    co2 = co2x[:_N_MATRIX, None]
    between = jnp.abs(co2colx[:_N_MATRIX, None] - co2colx[_OTHER])
    amount = jnp.where(_SAME_LEVEL, co2, _log(jnp.where(_SAME_LEVEL, 1.0, between)))

    def coefficient(values, sign):
        """Interpolation of the logarithm, or a spline of the value itself where the four signs differ."""
        nodes, spline = jnp.asarray(tab["nodes"], dt), (sign == 0.0)[..., None]
        logs = jnp.asarray(np.where(spline, 0.0, values), dt)
        a = jnp.where(spline[..., 0], intp_spl(nodes, jnp.asarray(values, dt), amount),
                      jnp.asarray(sign, dt) * _exp(intp_lin(amount, nodes, logs)))
        return jnp.where(_UNUSED, 0.0, a * co2)

    above = co2colx[_N_MATRIX - 1:]             # on _X_RECURRENCE
    al = intp_lin(above, jnp.asarray(tab["uco2ro"], dt), jnp.asarray(tab["alo"], dt))
    correction = intp_lin(above[:_N_CORRECTED], jnp.asarray(tab["column_ref"], dt), jnp.asarray(tab["correction"], dt))
    al = _exp(jnp.concatenate([correction + al[:_N_CORRECTED], al[_N_CORRECTED:]]))
    return Co2Coefficients(co2x, co2colx, coefficient(tab["values_a"], tab["sign_a"]),
                           coefficient(tab["values_b"], tab["sign_b"]), al)


def nlte_matrix(amat, bmat, t, o3):
    """Heating by CO2 and O3 [erg/(g s)] on ``_X_MATRIX`` (:1487) from the temperature ``t`` [K] on ``_X_TEMP`` and the
    O3 mixing ratio ``o3`` [mol/mol] on ``_X_MATRIX``, of which the first ``_N_O3`` levels are used."""
    tinv = 1.0 / t
    co2_exp = _exp(tinv * _CO2_PLANCK_K)
    # ICON sets this to 0 from x = 11.25 up (:1532): no effect, the coefficients of all pairs that reach there are 0
    o3_exp = _exp(tinv * _O3_PLANCK_K)
    ao3 = jnp.asarray(_tables()["ao3"], t.dtype)
    here = co2_exp[_ON_TEMP_GRID[:, 5], None]           # offset 0
    h_co2 = sum(((amat + bmat * here) * co2_exp[_ON_TEMP_GRID]).T)      # term by term, in ICON's order
    h_o3 = sum((ao3 * o3_exp[_ON_TEMP_GRID[:_N_O3]]).T) * o3[:_N_O3]
    return jnp.concatenate([h_co2[:_N_O3] + h_o3, h_co2[_N_O3:]])


def _survival_probability(x, t, o2, o, n2):
    """Probability that an excited CO2 molecule emits before a collision takes its energy (lambda, :1614-1629)."""
    y = _exp(-_ONE_THIRD * _log(t))
    density = _PA_TO_BARYE_1000HPA * _exp(-x) / (t * _BOLTZMANN_ERG_K)          # [1/cm3]
    a, b, c = _QUENCH_N2
    by_n2 = a * jnp.sqrt(t) + b * _exp(c * y)
    a, b, c, d = _QUENCH_O2
    by_o2 = a * _exp(b - (c - d * y) * y)
    return _EINSTEIN_A10 / (_EINSTEIN_A10 + (n2 * by_n2 + o2 * by_o2 + o * _QUENCH_O) * density)


def nlte_recurrence(al, hb, x, t, am, o2, o, co2, n2):
    """Heating by CO2 [erg/(g s)] on ``_X_RECURRENCE``, going up from ``hb`` at x = 12.5, and the flux at x = 16.5 for
    :func:`nlte_escape` in units of the Planck exponential (dimensionless) (:1565).  ``am`` molar mass of air [g/mol],
    ``o2``, ``o``, ``co2``, ``n2`` [mol/mol]."""
    source = _exp(_CO2_PLANCK_K / t)
    lam = _survival_probability(x, t, o2, o, n2)

    def step(h1, pair):
        (al0, lam0, s0), (al1, lam1, s1) = pair
        aa1 = 1.0 - lam0 * (1.0 - _FAR * al1 - _NEAR * al0)
        aa2 = 1.0 - lam1 * (1.0 - _NEAR * al1 - _FAR * al0)
        d1 = -_FAR * (al1 + 3.0 * al0)
        d2 = _FAR * (3.0 * al1 + al0)
        h2 = (aa1 * h1 - d1 * s0 - d2 * s1) / aa2
        return h2, h2

    first = hb / (co2[0] * (1.0 - lam[0]) * _HEAT_BOUNDARY)
    levels = (al, lam, source)
    last, h = jax.lax.scan(step, first, (tuple(v[:-1] for v in levels), tuple(v[1:] for v in levels)))
    h = h * co2[1:] * (1.0 - lam[1:]) / am[1:] * _HEAT
    return jnp.append(hb, h), last + source[-1]


def nlte_escape(flux, x, t, am, o2, o, co2, n2):
    """Cooling to space by CO2 above x = 16.5 [erg/(g s)] (:1665)."""
    lam = _survival_probability(x, t, o2, o, n2)
    return _HEAT / am * co2 * (1.0 - lam) * (flux - _exp(_CO2_PLANCK_K / t))


def nlte_nir(cos_zenith, x, logco2, logco2col, co2x, co2colx, hnir=0.0, config=IconNlteConfig()):
    """Near-infrared solar heating by CO2 [K/s] on the levels ``x`` (:2040); ``hnir`` is kept outside 2 <= x <= 14,
    from ``config.nir_end_width`` beyond the ends on."""
    _validate_config(config)
    tab, dt = _tables(), x.dtype
    slant = _SLANT / jnp.sqrt(_SLANT_MU2 * (cos_zenith * cos_zenith) + 1.0)
    low, n = jnp.asarray(_X_NIR[:_N_NIR_BELOW], dt), _X_NIR.size - _N_NIR_BELOW
    co2 = jnp.concatenate([_exp(intp_lin(low, x, logco2)), co2x[:n]])
    column = jnp.concatenate([_exp(intp_lin(low, x, logco2col)), co2colx[:n]])
    heat = intp_lin(column * slant, jnp.asarray(tab["nir_refcol"].T, dt), jnp.asarray(tab["nir_heat"].T, dt)) * co2
    heat = heat * jnp.asarray(_NIR_TAPER, dt)
    if (w := config.nir_end_width) == 0:
        inside = (x >= _X_NIR_START) & (x <= _X_NIR_END)
    else:       # ICON's value up to the end of the range, fading out beyond it
        inside = (1.0 - step_rel(_X_NIR_START - x, 1.0, w)) * (1.0 - step_rel(x - _X_NIR_END, 1.0, w))
    return if_(inside, intp_lin(x, jnp.asarray(_X_NIR, dt), heat), hnir)


def _fade_in(x, start, end, width):
    ratio = (x - start) / (end - start)
    if width == 0:
        return fmax_gf10(0.0, fmin_gf10(ratio, 1.0))        # operand order as compiled
    return positive_part_rel(min_rel(ratio, jnp.ones_like(ratio), width), 1.0, width)


def _log_gas(v):
    """ICON's LOG of an amount that may be 0: -inf there, with derivative 0 instead of infinity."""
    return jnp.where(v == 0.0, -jnp.inf, _log(jnp.where(v == 0.0, 1.0, v)))


def _column_heating(p, t, co2, co2col, o3, o2, o, n2, am, cp, cos_zenith, sunlit, config):
    """Heating rate [K/s] and far-infrared weight of one column, from the bottom up (:1830-2024).
    ``sunlit``: bool, or a weight between 0 and 1."""
    x = _log(constants.p_ref / p)
    dt = x.dtype
    logt, logco2, logco2col = _log(t), _log_gas(co2), _log_gas(co2col)
    c = nlte_set_co2(x, logco2, logco2col, config)

    matrix_grid, recurrence_grid = jnp.asarray(_X_MATRIX, dt), jnp.asarray(_X_RECURRENCE, dt)
    t_grid = _exp(intp_lin(jnp.asarray(_X_TEMP, dt), x, logt))
    h_matrix = nlte_matrix(c.amat, c.bmat, t_grid, _exp(intp_lin(matrix_grid[:_N_O3], x, _log_gas(o3))))

    f, k = intp_coeffs(recurrence_grid, x)
    t_r, am_r, o2_r, o1_r, co2_r, n2_r = (_exp(intp_with_coeffs(recurrence_grid, x, y, f, k)) for y in (
        logt, _log(am), _log_gas(o2), _log(o + 1.0), logco2, _log_gas(n2)))
    h_recurrence, flux = nlte_recurrence(c.al, h_matrix[-1], recurrence_grid, t_r, am_r, o2_r, o1_r - 1.0, co2_r, n2_r)

    hfir = jnp.where(x < _X_FIR_START, 0.0,
                     jnp.where(x <= _X_MATRIX_END, intp_lin(x, matrix_grid, h_matrix),
                               jnp.where(x <= _X_RECURRENCE_END, intp_lin(x, recurrence_grid, h_recurrence),
                                         nlte_escape(flux, x, t, am, o2, o, co2, n2))))
    weight = _fade_in(x, _X_FIR_START, _X_FIR_FULL, config.limiter_rel_width)
    # a column that ends below x = 9.25 has no far-infrared part (:1875), whatever its heat capacity
    heating = jnp.where(x[-1] >= _X_FIR_START, hfir / (_CP_SI_TO_CGS * cp) * weight, 0.0)
    # ICON does not read the CO2 of a dark column here (:2000): the logarithm of a 0 would make its derivative NaN
    lit_logco2 = jnp.where(sunlit > 0, logco2, 0.0)
    hnir = nlte_nir(cos_zenith, x, lit_logco2, logco2col, c.co2x, c.co2colx, config=config)
    hnir = hnir * _fade_in(x, *_X_NIR_FADE, config.limiter_rel_width)
    return if_(sunlit, heating + hnir, heating), weight


def icon_nlte_heating(pres, temp, vmr_co2, co2_column, vmr_o3, vmr_o2, vmr_o, vmr_n2, mol_weight, cp, cos_zenith, *,
                      sunlit=None, offline=False, config: IconNlteConfig = IconNlteConfig()):
    """Heating rate by the infrared bands of CO2 and O3 and the factor for the standard long-wave scheme (:1737).

    Arrays (ncol, nlev), index 0 = model top: ``pres`` [Pa] and ``temp`` [K] at full levels, volume mixing ratios
    ``vmr_*`` [mol/mol], ``co2_column`` CO2 above the level [molecules/cm2], ``mol_weight`` of air [g/mol], ``cp`` heat
    capacity of air at constant pressure [J/(kg K)].  ``cos_zenith`` (ncol,): cosine of the solar zenith angle.
    ``sunlit`` (ncol,) bool: columns with near-infrared heating, whatever the cosine says (ICON: a list of column
    numbers), on or off without a transition; default ``cos_zenith > 0``, smooth over ``config.cos_zenith_width``.
    ``offline`` leaves the factor at 1.  ``offline`` and ``config`` (the smoothing widths) are static.
    """
    _validate_config(config)
    if sunlit is None:
        w = config.cos_zenith_width
        sunlit = cos_zenith > 0.0 if w == 0 else step_rel(cos_zenith, 1.0, w)
    profiles = (pres, temp, vmr_co2, co2_column, vmr_o3, vmr_o2, vmr_o, vmr_n2, mol_weight, cp)
    heating, weight = jax.vmap(functools.partial(_column_heating, config=config))(
        *(a[:, ::-1] for a in profiles), cos_zenith, sunlit)
    return IconNlteHeating(heating[:, ::-1], jnp.ones_like(weight) if offline else 1.0 - weight[:, ::-1])
