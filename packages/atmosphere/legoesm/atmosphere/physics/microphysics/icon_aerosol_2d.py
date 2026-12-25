"""ICON's prognostic 2-D aerosol: sources and sinks of five column optical depths, standalone kernels.

Port of ICON release-2026.10-public (7de853356c), one function per ICON routine:

* ``atm_phy_schemes/mo_aerosol_sources.f90``: dust emission (:func:`aerosol_dust_aod_source` and its parts; Kok et al.
  2014, Shao and Lu 2000, Fecan et al. 1998, Raupach 1993), sea salt (:func:`aerosol_ssa_aod_source`; Grythe et al.
  2014, Jaegle et al. 2011), scaled emission fields (:func:`calc_anthro_aod`), seasonal interpolation
  (:func:`get_time_weights`, :func:`calc_regression`), sulphate nucleation (:func:`calc_so4_nucleation`; Kerminen and
  Wexler 1994);
* ``atm_phy_schemes/mo_aerosol_sources_types.f90``: :func:`init_aerosol_dust_aod_source`, the two dust tables;
* ``atm_phy_schemes/mo_aerosol_util.f90``: :func:`prog_aerosol_2d_anthro`, :func:`prog_aerosol_2d_dust`,
  :func:`prog_aerosol_2d_seas` (one time step: relaxation, sources, washout, floor), :func:`aerosol_2d_diffusion`.

``aerosol`` is the optical depth at 550 nm, ``[ncol, 5]`` in ICON's order sea salt, organics, black carbon, sulphate,
dust.  Rows are columns, level 0 = model top, tiles are the last axis.  Land-use classes (from 1), soil types (from 0),
seasons (1 to 4) and the levels ``kstart``, ``kend`` (from 1, both included) are ICON's own numbers.  Soil water, snow,
plant cover, tiles, land-use class and soil type are plain inputs: no land model is part of this.

The friction velocity and the relative humidity come from the port of ``mo_util_phys.f90`` (``icon_nwp_util_phys``),
the Laplacian from ``core.operators_icon.nabla2_cell``.

HARD LIMIT.  ``IconAerosol2DConfig(**ICON_AEROSOL_2D_HARD_LIMIT)`` (both widths 0) is a bitwise translation: Fortran
evaluation order is kept, and every MAX / MIN has the operand order that gfortran 10.2 -O0 chose at its call site, which
decides what a NaN does (``.physics-validator/icon_oracle/nwp_2d_aerosol_sources/RULES.md``, rules S1 to S13).  In
float64, with glibc's ``exp`` / ``log`` / ``pow`` and the fixed XLA flags of the comparison, it equals the compiled
routines bit for bit on every banked array (a NaN counts as equal to a NaN; the case that shows the memory of ICON's
diffusion coefficients, see below, with all switches on).  It is for comparisons, not for derivatives: these are infinite
or NaN in places, e.g. by the air density where a bare tile is dry and calm.

KNOWN DIFFERENCES of the default (CLAUDE.md RULE 5). Every MAX and MIN on traced values, emissions and climatologies
included, except the two named under "Kept exact", is C1 in a band around its switch point and ICON's outside it
(:data:`_SWITCHES`; corners that remain are named below). Largest change measured
through the whole routine on columns placed inside each band, and in the banked columns
(tests/atmosphere/icon_aerosol_2d_smooth_gaps.json):

* ``positive_part_rel_width`` (0.01), ``MAX(0, x)``: 0 for ``x <= 0``, ICON's ``x`` from 1 % of the size of its terms
  on, and in between lower by at most 0.15 % of that size. Dust emission within 1 % above the threshold friction
  velocity, snow factor between 4.9 and 5 cm, a fire climatology that interpolates to nearly 0, diffusion that nearly
  empties a cell. Soil water within 2 % above Fecan's threshold: there the correction ``x**0.68`` starts with an
  infinite slope in ICON and with slope 0 here; correction 0.030 lower in the bank, dust emission 9 % higher at a wind
  of 12 m/s and more nearer the threshold wind, where ICON's own emission goes to 0 (35 % at 8 m/s; scan in RULES.md).
  Without clay the threshold is 0 and the band empty: the correction is ICON's, but such soils emit nothing;
* ``limiter_rel_width`` (0.01), ``MAX(a, b)`` and ``MIN(a, b)`` within 1 % of each other: 0.25 % beyond the hard limit
  at ``a = b``: caps of the emissions, floor of the optical depth, the two factors of the nucleation, its target
  against the present optical depth. Smallest critical concentration of the levels: 0.25 % lower where two are equal,
  more with every further equal level and never as much as 1 %; the target rises by less than that. Floor of the
  transfer coefficient: friction velocity 0.13 % higher, dust emission 0.8 % at a wind of 20 m/s and more nearer the
  threshold wind (14 % in a banked column).

What the smooth forms keep: no optical depth below ICON's floor, none negative after the diffusion, no emission above
its cap, no negative fire source, no dust below the threshold of this form or under 5 cm of snow. That threshold is not
quite ICON's: inside their bands the lower moisture correction and the higher transfer coefficient let a column emit
that is just below it in ICON. Diffusion that nearly empties a cell loses up to 0.15 % of the terms (ICON's own clip
creates aerosol). Corners that remain, because the relative band is empty where the other operand or all terms are
exactly 0: the floor of a species without climatology that rain removes completely, the diffusion of an optical depth
of 0, the fire climatology of a column without fire in all three seasons. There the derivative is the one of ICON's
MAX(0, x), which returns x: for the fires the weights of the parabola, of which one can be negative.

A NaN soil water, soil ice, transfer coefficient, zenith angle, emission or climatology gives NaN, where ICON's MAX or
MIN hides it. A NaN temperature or humidity on any of the levels means no nucleation; ICON skips such a level unless
it is the first.

Kept exact: the two ``MAX(0, .)`` of the nucleation, whose arguments ``(2 aod - 1)**2`` and ``2 r / (r + c)`` cannot
be negative; selections by land, water and tile masks, tables, seasons and options. The outer ``MAX(0, flux)`` of the
dust emission stays too, but has nothing left to do: the smooth positive part acts inside the flux.

OTHER DIFFERENCES from ICON's routines, at every width: :func:`aerosol_2d_diffusion` has no memory (ICON's coefficients
are SAVEd, so a species switched off after a call with it on is still diffused; ICON never changes its switches during a
run); the dust and sea-salt drivers test their own switch, which in ICON their caller does.

Not wired to any model.  NOT PORTED: ICON's file readers, the mtime library, the horizontal advection of the fields
(``mo_advection_aerosols.f90``).
"""
from __future__ import annotations

import calendar as _calendar
import functools
from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.icon_nwp_util_phys import (
    ICON_NWP_UTIL_PHYS_HARD_LIMIT,
    IconNwpUtilPhysConfig,
    calc_ustar,
    rel_hum,
)
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10
from legoesm.core.operators_icon import nabla2_cell
from legoesm.core.smooth import max_rel, min_rel, positive_part_rel, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON 2026.10 prognostic 2-D aerosol (off by default in ICON): one time step of the column optical depth of "
        "sea salt, organics, black carbon, sulphate and dust: relaxation, emission, sulphate nucleation, washout, "
        "floor, horizontal diffusion."
    ),
    "inputs": {
        "aerosol, aercl_*": "1 (column optical depth at 550 nm; aercl_* its climatology)", "dtime": "s",
        "u, v, sp_10m": "m/s", "rho, rho_a": "kg/m^3", "temp, t_seasfc, sst": "K", "exner, relhum, cosmu0": "1",
        "qv": "kg/kg (specific humidity)", "rr_*, sr_*": "kg/m^2/s (rain and snow at the surface)",
        "emi_*, *fire": "kg/m^2/s", "w_so, w_so_ice": "m H2O (upper soil layer; w_so with the ice)",
        "dzsoil, h_snow": "m",
        "plcov, frac_t, frac_water, rcucov": "1 (area fractions)", "tcm": "1 (momentum transfer coefficient)",
        "soiltyp, lc_class": "ICON's class numbers", "geofac_n2s": "1/m^2", "cell_area": "m^2",
    },
    "outputs": {
        "prog_aerosol_2d_*, aerosol_2d_diffusion, calc_so4_nucleation": "1 (optical depth after the step)",
        "aerosol_dust_aod_source": "1/s (optical depth) and kg/m^2/s (dust emission)",
        "aerosol_ssa_aod_source, calc_anthro_aod": "1/s (optical depth)", "calc_ccrit": "ug/m^3",
    },
    "sign_convention": (
        "Emissions positive upward, from the surface into the atmosphere: they raise the optical depth. Rain and snow "
        "rates positive downward: they lower it. Level 0 = model top."
    ),
    # sources, sinks, relaxation to a climatology, a floor; ICON's diffusion clips and does not conserve either
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10-public 7de853356c mo_aerosol_sources.f90, mo_aerosol_sources_types.f90, "
        "mo_aerosol_util.f90:387-810; Kok et al. (2014), Grythe et al. (2014), Kerminen and Wexler (1994)."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_aerosol_2d_oracle.py: bitwise equal to the compiled ICON routines at the hard "
        "limit (float64, glibc's exp / log / pow, fixed XLA flags); test_icon_aerosol_2d_smooth.py: stored gap and "
        "gradient of every switch at the default."
    ),
}

__param_spec__ = {
    "IconAerosol2DConfig": {
        "scheme_key": "atm.aerosol.IconAerosol2DConfig",
        "excluded": {
            "tau_relax_ss_days": "ICON's number; not trainable until a model runs the scheme",
            "tau_relax_ss_land_days": "ICON's number; not trainable until a model runs the scheme",
            "tau_relax_oc_days": "ICON's number; not trainable until a model runs the scheme",
            "tau_relax_bc_days": "ICON's number; not trainable until a model runs the scheme",
            "tau_relax_so4_days": "ICON's number; not trainable until a model runs the scheme",
            "tau_relax_dust_days": "ICON's number; not trainable until a model runs the scheme",
            "washout_scale_m2_kg": "ICON's number; not trainable until a model runs the scheme",
            "minfrac": "ICON's number; not trainable until a model runs the scheme",
            "atune": "ICON's number; not trainable until a model runs the scheme",
            "k_etot_m2_kg": "ICON's number; not trainable until a model runs the scheme",
            "ssa_tuning": "ICON's number; not trainable until a model runs the scheme",
            "tunefac_carb_m2_kg": "ICON's number; not trainable until a model runs the scheme",
            "tunefac_bcanthro_m2_kg": "ICON's number; not trainable until a model runs the scheme",
            "tunefac_so4_m2_kg": "ICON's number; not trainable until a model runs the scheme",
            "maxemi_kg_m2_s": "ICON's number; not trainable until a model runs the scheme",
            "maxemi_oc_kg_m2_s": "ICON's number; not trainable until a model runs the scheme",
            "aod_so4_target": "ICON's number; not trainable until a model runs the scheme",
            "diff_coeff_ss": "ICON's number; not trainable until a model runs the scheme",
            "diff_coeff_org": "ICON's number; not trainable until a model runs the scheme",
            "diff_coeff_bc": "ICON's number; not trainable until a model runs the scheme",
            "diff_coeff_so4": "ICON's number; not trainable until a model runs the scheme",
            "diff_coeff_dust": "ICON's number; not trainable until a model runs the scheme",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MIN and MAX",
            "positive_part_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MAX(0, x)",
        },
        "params": {},
    },
}

_exp, _log, _pow = jnp.exp, jnp.log, jnp.power        # hooks: the oracle comparison swaps in glibc's

_ISS, _IORG, _IBC, _ISO4, _IDU = range(5)             # species order of ICON (mo_impl_constants.f90:316-320, minus 1)
_SECONDS_PER_DAY = 86400.0
_PERCENT = 100.0

# --- dust: gravimetric soil water, moisture and roughness corrections (Fecan et al. 1998; Raupach 1993) ---
_WGRAV_FACTOR = 150.0                                 # 100 % * bulk soil density 1.5e3 / water density 1e3
_ICE_PENALTY = 9.0                                    # soil ice counts ten times
_FECAN_CLAY2, _FECAN_CLAY = 14.0, 17.0
_FECAN_FACTOR, _FECAN_POWER = 1.21, 0.68
_RAUPACH_LAMBDA, _RAUPACH_BETA = -0.35, 45.0
_SNOW_SLOPE = -20.0                                   # [1/m] no emission above 5 cm of snow
# --- dust: threshold friction velocity (Shao and Lu 2000) ---
_D_0 = 75.0e-6                                        # [m]
_A_N = 0.0123                                         # [1]
_GAMMA = 3.0e-4                                       # [kg/s^2]
_RHO_SOIL = 2650.0                                    # [kg/m^3]
_USTART_CONST = _A_N * (_RHO_SOIL * constants.g_icon * _D_0 + _GAMMA / _D_0)
# --- dust: emission flux (Kok et al. 2014, eqs. 6, 18a, 18b; Kok et al. 2012) ---
_RHO_A0 = 1.225                                       # [kg/m^3]
_C_D0, _C_E, _C_A = 3.9e-5, 2.3, 1.7                  # [1]
_USTARST0 = 0.16                                      # [m/s]
# --- dust tables (mo_aerosol_sources_types.f90:119-134; class numbers mo_ext_data_init.f90:585-624) ---
_N_LANDUSE, _N_SOILTYPE = 23, 10
_F_BARE = {"shrub": 0.25, "bare_soil": 1.0, "sparse": 0.5}
_LANDUSE_CLASS = {"GLC2000": {"shrub": 12, "bare_soil": 19, "sparse": 14},
                  "GLOBCOVER2009": {"shrub": 13, "bare_soil": 20, "sparse": 15}}
_F_CLAY = {3: 0.075, 4: 0.10, 5: 0.125, 6: 0.275, 7: 0.40}    # sand, sandy loam, loam, clay loam, clay
# --- sea salt: weight of the sea temperature in deg C (Jaegle et al. 2011), wind source (Grythe et al. 2014) ---
_JAEGLE = (0.3, 0.1, 0.0076, 0.00021)
_GRYTHE_FAC1, _GRYTHE_FAC2 = 1.0438704354309787e-10, 6.225149737200363e-13
_GRYTHE_POWER = 3.5
# --- sulphate nucleation (Kerminen and Wexler 1994) ---
_KW_FACTOR, _KW_TEMP, _KW_RELHUM, _KW_CONST = 0.16, 0.1, 3.5, 27.7
_T_CCRIT_REF, _RELHUM_CCRIT_REF = 243.0, 1.0          # [K], [1]
# --- seasons: ICON's mid-season is the 15th of January, April, July, October ---
_MID_SEASON_DAY = 15
_DAYS_PER_SEASON = 90.0
_DAYS_360 = 30
_DAYS_MID_MONTH = (31, 30, 31, 31)                    # January, April, July, October
_DAYS_MONTH_BEFORE = (31, 31, 30, 30)                 # December, March, June, September
_NON_LEAP_YEAR = 2023
_CLOCK = (24, 60, 60, 1000)                           # hours, minutes, seconds, milliseconds
_N_SEASON = 4
_CALENDARS = ("proleptic gregorian", "365 day year", "360 day year")


class IconAerosol2DConfig(NamedTuple):
    """ICON's namelist switches (defaults of mo_nwp_phy_nml.f90:319-322) and the numbers its drivers set."""
    # --- switches ---
    i2daero_dust: int = 0             # 1: dust
    i2daero_seas: int = 0             # 1: sea salt
    i2daero_anthro: int = 0           # 1: organics, black carbon, sulphate
    i2daero_fire: int = 0             # with i2daero_anthro: 1 daily fire emissions, 2 seasonal climatology
    itype_satpres: int = 1            # ICON itype_satpres_coeffs: 1 DWD, 2 IFS
    # --- relaxation times [days] ---
    tau_relax_ss_days: float = 5.0
    tau_relax_ss_land_days: float = 1.0
    tau_relax_oc_days: float = 5.0
    tau_relax_bc_days: float = 5.0
    tau_relax_so4_days: float = 5.0
    tau_relax_dust_days: float = 12.0
    # --- washout and floor ---
    washout_scale_m2_kg: float = 0.2  # fraction of the optical depth lost per kg/m^2 of rain and snow
    minfrac: float = 0.025            # smallest optical depth as a fraction of the climatology
    # --- dust ---
    atune: float = 1.0                # factor on the soil-moisture threshold of Fecan (Zender et al. 2003: 5)
    k_etot_m2_kg: float = 225.0       # extinction per mass of emitted dust
    # --- sea salt ---
    ssa_tuning: float = 1.75
    # --- anthropogenic and fire emissions: optical depth per kg/m^2 emitted, largest emission used ---
    tunefac_carb_m2_kg: float = 3.0e4
    tunefac_bcanthro_m2_kg: float = 3.0e4
    tunefac_so4_m2_kg: float = 2.0e3
    maxemi_kg_m2_s: float = 1.0e-10
    maxemi_oc_kg_m2_s: float = 5.0e-11
    # --- sulphate nucleation ---
    aod_so4_target: float = 1.5
    # --- diffusion per step, as a fraction of the cell area ---
    diff_coeff_ss: float = 0.1
    diff_coeff_org: float = 0.1
    diff_coeff_bc: float = 0.05
    diff_coeff_so4: float = 0.05
    diff_coeff_dust: float = 0.05
    # --- RULE 5 widths (field names of the other ICON ports), at most 1; 0 = ICON's hard form ---
    limiter_rel_width: float = 0.01        # MIN, MAX: C1 where |a - b| < width (|a| + |b|) / 2
    positive_part_rel_width: float = 0.01  # MAX(0, x): C1 for x between 0 and width times the size of its terms


ICON_AEROSOL_2D_HARD_LIMIT = {"limiter_rel_width": 0.0, "positive_part_rel_width": 0.0}
_SWITCHES = {               # MAX / MIN on traced values -> its width field
    "soil_moisture": "positive_part_rel_width",      # soil water above Fecan's threshold
    "dust_threshold": "positive_part_rel_width",     # friction velocity above the threshold
    "snow": "positive_part_rel_width",               # snow below 5 cm
    "transfer_coefficient": "limiter_rel_width",     # its floor 5e-4 (icon_nwp_util_phys.calc_ustar)
    "critical_level": "limiter_rel_width",           # smallest critical concentration of the levels
    "present_sulphate": "limiter_rel_width",         # MIN(1, (2 aod - 1)**2)
    "supersaturation": "limiter_rel_width",          # MIN(1, 2 ccritref / (ccritref + ccrit))
    "nucleation": "limiter_rel_width",               # target against the present optical depth
    "emission_cap": "limiter_rel_width",
    "fire": "positive_part_rel_width",               # the parabola through the seasons can be negative
    "floor": "limiter_rel_width",                    # fraction of the climatology, after the washout
    "diffusion": "positive_part_rel_width",
}


def _switch_widths(cfg):
    """The width of every switch (:data:`_SWITCHES`)."""
    for name in ICON_AEROSOL_2D_HARD_LIMIT:
        width = getattr(cfg, name)
        validate_smoothing_width(f"IconAerosol2DConfig.{name}", width)
        if width > 1.0:
            raise ValueError(f"IconAerosol2DConfig.{name} must be at most 1, got {width!r}")
    return {switch: getattr(cfg, field) for switch, field in _SWITCHES.items()}


def _max(a, b, width):
    """Fortran ``MAX(a, b)`` in gfortran 10.2's operand order; C1 for ``width > 0``."""
    return fmax_gf10(a, b) if width == 0 else max_rel(a, b, width)


def _min(a, b, width):
    return fmin_gf10(a, b) if width == 0 else min_rel(a, b, width)


def _positive_part(hard, x, scale, width):
    """``hard`` = ICON's ``MAX(0, x)``; for ``width > 0`` C1, its band relative to ``scale``, the size of the terms of
    ``x``.  All terms 0: ``x`` itself, value 0 with ICON's derivative 1."""
    return hard if width == 0 else jnp.where((scale == 0.0) & (x == 0.0), x, positive_part_rel(x, scale, width))


_SWITCH_VALUES = {"i2daero_dust": (0, 1), "i2daero_seas": (0, 1), "i2daero_anthro": (0, 1), "i2daero_fire": (0, 1, 2)}


def _check(cfg, aerosol):
    for name, allowed in _SWITCH_VALUES.items():
        if getattr(cfg, name) not in allowed:
            raise ValueError(f"IconAerosol2DConfig.{name} must be one of {allowed}, got {getattr(cfg, name)!r}")
    if aerosol.ndim != 2 or aerosol.shape[1] != _IDU + 1:
        raise ValueError(f"aerosol must be [ncol, {_IDU + 1}], got shape {aerosol.shape}")


def _util_config(cfg):
    return IconNwpUtilPhysConfig(itype_satpres=cfg.itype_satpres, **{
        **ICON_NWP_UTIL_PHYS_HARD_LIMIT, "limiter_rel_width": _switch_widths(cfg)["transfer_coefficient"]})


# ---------------------------------------------------------------- mineral dust
class DustSourceConst(NamedTuple):
    """ICON's ``t_dust_source_const``: bare-soil fraction by land-use class (1-23), clay fraction by soil type (0-9)."""
    f_bare: tuple[float, ...]
    f_clay: tuple[float, ...]


def init_aerosol_dust_aod_source(landuse: str) -> DustSourceConst:
    """The dust tables for the land-use data set ``landuse`` ("GLC2000" or "GLOBCOVER2009")."""
    if landuse not in _LANDUSE_CLASS:
        raise ValueError(f"landuse must be one of {tuple(_LANDUSE_CLASS)}, got {landuse!r}")
    bare = {number: _F_BARE[name] for name, number in _LANDUSE_CLASS[landuse].items()}
    return DustSourceConst(tuple(bare.get(i + 1, 0.0) for i in range(_N_LANDUSE)),
                           tuple(_F_CLAY.get(i, 0.0) for i in range(_N_SOILTYPE)))


def calc_wgrav(w_so, w_so_ice, dzsoil):
    """Gravimetric soil water [%] of the upper soil layer, ``dzsoil`` [m] deep; ``w_so`` [m H2O] is liquid water plus
    ice, ``w_so_ice`` the ice alone."""
    return _WGRAV_FACTOR * ((w_so + _ICE_PENALTY * w_so_ice) / dzsoil)


def calc_hsnow_fac(cfg: IconAerosol2DConfig, h_snow):
    """Factor of the snow height [m] on the dust emission: 1 without snow, 0 from 5 cm on."""
    fac = _SNOW_SLOPE * h_snow + 1.0
    return _positive_part(fmax_gf10(0.0, fac), fac, 1.0 - _SNOW_SLOPE * h_snow, _switch_widths(cfg)["snow"])


def calc_aerosol_dust_correta_fecan1998(cfg: IconAerosol2DConfig, wgrav, f_clay):
    """Soil-moisture correction [1] of the threshold friction velocity (Fecan et al. 1998)."""
    wgravt = cfg.atune * (_FECAN_CLAY2 * f_clay * f_clay + _FECAN_CLAY * f_clay)
    x = wgrav - wgravt
    moist = _positive_part(fmax_gf10(x, 0.0), x, wgrav + wgravt, _switch_widths(cfg)["soil_moisture"])
    dry = moist == 0.0                                # 0**0.68 = 0 without the power's infinite slope
    return jnp.sqrt(1.0 + _FECAN_FACTOR * jnp.where(dry, 0.0, _pow(jnp.where(dry, 1.0, moist), _FECAN_POWER)))


def calc_aerosol_dust_corrz0_raupach1993(plcov):
    """Roughness correction [1] of the threshold friction velocity (Raupach 1993).

    NaN for a plant cover above ``1 - exp(-2/0.35)`` = 0.9967015; ICON's cover is at most 0.9."""
    lambda_p = _RAUPACH_LAMBDA * _log(1.0 - plcov)
    return jnp.sqrt((1.0 - 0.5 * lambda_p) * (1.0 + _RAUPACH_BETA * lambda_p))


def calc_aerosol_dust_ustart_shaolu2000(f_eta, f_z0, rho_a):
    """Threshold friction velocity [m/s] (Shao and Lu 2000)."""
    return f_eta * f_z0 * jnp.sqrt(_USTART_CONST / rho_a)


def calc_aerosol_dust_mflux_kok2014(cfg: IconAerosol2DConfig, ustar, ustart, f_bare, f_clay, rho_a):
    """Dust emission [kg/m^2/s], positive upward out of the soil (Kok et al. 2014)."""
    ustarst = ustart * jnp.sqrt(rho_a / _RHO_A0)
    frac = (ustarst - _USTARST0) / _USTARST0
    c_d = _C_D0 * _exp(-_C_E * frac)
    width = _switch_widths(cfg)["dust_threshold"]
    excess, ratio = ustar * ustar - ustart * ustart, ustar / ustart
    if width != 0:                                    # below the threshold no power: its slope is infinite at calm
        excess = positive_part_rel(excess, ustar * ustar + ustart * ustart, width)
        ratio = jnp.where(excess == 0.0, 1.0, ratio)
    flux = c_d * f_bare * f_clay * rho_a * excess / ustarst * _pow(ratio, _C_A * frac)
    return fmax_gf10(0.0, flux)


def calc_dust_aod(cfg: IconAerosol2DConfig, dust_flux):
    """Optical-depth tendency [1/s] of a dust emission [kg/m^2/s]."""
    return cfg.k_etot_m2_kg * dust_flux


def aerosol_dust_aod_source(cfg: IconAerosol2DConfig, this_source: DustSourceConst, dzsoil, w_so, h_snow, w_so_ice,
                            soiltyp, plcov, lc_class, rho_a, tcm, u, v):
    """Dust source ``(optical-depth tendency [1/s], emission [kg/m^2/s])`` of land points.

    ``rho_a`` [kg/m^3], ``u``, ``v`` [m/s] on the lowest level, ``tcm`` momentum transfer coefficient [1]."""
    dt = jnp.asarray(rho_a).dtype
    f_clay = jnp.asarray(this_source.f_clay, dt)[soiltyp]
    f_bare = jnp.asarray(this_source.f_bare, dt)[lc_class - 1]
    f_eta = calc_aerosol_dust_correta_fecan1998(cfg, calc_wgrav(w_so, w_so_ice, dzsoil), f_clay)
    ustart = calc_aerosol_dust_ustart_shaolu2000(f_eta, calc_aerosol_dust_corrz0_raupach1993(plcov), rho_a)
    ustar = calc_ustar(_util_config(cfg), tcm, u, v)
    dust_flux = (calc_aerosol_dust_mflux_kok2014(cfg, ustar, ustart, f_bare, f_clay, rho_a)
                 * calc_hsnow_fac(cfg, h_snow))
    return calc_dust_aod(cfg, dust_flux), dust_flux


# ---------------------------------------------------------------- sea salt
def calc_ssa_sst_weighting(sst_degc):
    """Weight [1] of the sea temperature [deg C] on the sea-salt source (Jaegle et al. 2011)."""
    c0, c1, c2, c3 = _JAEGLE
    return c0 + c1 * sst_degc - c2 * (sst_degc * sst_degc) + c3 * (sst_degc * (sst_degc * sst_degc))


def calc_ssa_aod(u10m):
    """Sea-salt optical-depth tendency [1/s] of the 10 m wind [m/s], without temperature weight (Grythe et al. 2014)."""
    return _GRYTHE_FAC1 * _pow(u10m, _GRYTHE_POWER) + _GRYTHE_FAC2 * (u10m * (u10m * u10m))


def aerosol_ssa_aod_source(cfg: IconAerosol2DConfig, sst, sp_10m):
    """Sea-salt optical-depth tendency [1/s] from the sea temperature [K] and the 10 m wind [m/s]."""
    return cfg.ssa_tuning * calc_ssa_sst_weighting(sst - constants.T_freeze) * calc_ssa_aod(sp_10m)


# ---------------------------------------------------------------- emission fields and seasons
class SeasonWeights(NamedTuple):
    """Seasons before, at and after a date (1 = around 15 January, 2 April, 3 July, 4 October) and the time since the
    middle of the present one in units of 90 days.  May be traced: a new date needs no new compilation."""
    idx_pre: int
    idx_cur: int
    idx_post: int
    time_weight: float


def get_time_weights(date, calendar: str) -> SeasonWeights:
    """Season numbers and weight of a date; host side, never traced.

    ``date`` = seven integers: year, month, day, hour, minute, second, millisecond.  The weight counts whole days since
    mid-season, towards zero, as ICON gets them from the mtime library: mtime makes the months of a time difference
    with one month length and turns them back into days with another, so more than a month from mid-season the count
    can be a day off (-46 on 1 March).
    """
    if calendar not in _CALENDARS:
        raise ValueError(f"calendar must be one of {_CALENDARS}, got {calendar!r}")
    year, month, day, *clock = (int(v) for v in date)
    gregorian, days_360 = calendar == _CALENDARS[0], calendar == _CALENDARS[2]
    if (len(clock) != len(_CLOCK) or not all(0 <= c < n for c, n in zip(clock, _CLOCK, strict=True))
            or not 1 <= month <= 12 or not 1 <= day <= (
            _DAYS_360 if days_360 else _calendar.monthrange(year if gregorian else _NON_LEAP_YEAR, month)[1])):
        raise ValueError(f"no such date in the calendar {calendar!r}: {tuple(date)}")
    quarter, month_of_quarter = divmod(month, 3)      # December, March, June, September open a season
    cur = quarter % 4 + 1
    mid, before = (_DAYS_360,) * 2 if days_360 else (_DAYS_MID_MONTH[cur - 1], _DAYS_MONTH_BEFORE[cur - 1])
    days = day - _MID_SEASON_DAY + (-before, 0, mid)[month_of_quarter]
    if days < 0 and any(clock):
        days += 1
    if days <= -mid:                                  # mtime's month arithmetic
        days -= before - mid
    elif days >= before and not gregorian:
        days += mid - before
    return SeasonWeights((cur - 2) % 4 + 1, cur, cur % 4 + 1, days / _DAYS_PER_SEASON)


def calc_regression(x, val_pre, val_cur, val_post):
    """Parabola through the values of three seasons at -1, 0, 1, taken at ``x``."""
    a = (val_pre - 2.0 * val_cur + val_post) / 2.0
    b = (val_post - val_pre) / 2.0
    return a * (x * x) + b * x + val_cur


def calc_anthro_aod(emi, scale_fac):
    """Optical-depth tendency [1/s] of an emission [kg/m^2/s] times ``scale_fac`` [m^2/kg]."""
    return emi * scale_fac


# ---------------------------------------------------------------- sulphate nucleation
def calc_ccrit(temp, relhum):
    """Critical SO2 concentration [ug/m^3] of temperature [K] and relative humidity [0-1] (Kerminen and Wexler 1994)."""
    return _KW_FACTOR * _exp(_KW_TEMP * temp - _KW_RELHUM * relhum - _KW_CONST)


def _levels(kstart, kend, nlev):
    if not 1 <= kstart <= kend <= nlev:
        raise ValueError(f"1 <= kstart <= kend <= {nlev} is needed, got kstart {kstart}, kend {kend}")
    return slice(kstart - 1, kend)


def calc_so4_nucleation(cfg: IconAerosol2DConfig, kstart: int, kend: int, temp, relhum, cosmu0, aod_so4):
    """Sulphate optical depth after the pull towards the nucleation target.

    The smallest critical concentration of the levels ``kstart`` .. ``kend`` counts; ``temp`` [K] and ``relhum`` [0-1]
    are ``[ncol, nlev]``, ``cosmu0`` the cosine of the solar zenith angle."""
    levels, width = _levels(kstart, kend, temp.shape[1]), _switch_widths(cfg)
    ccritref = calc_ccrit(_T_CCRIT_REF, _RELHUM_CCRIT_REF)
    ccrit = calc_ccrit(temp[:, levels], relhum[:, levels])
    ccrit_min = functools.reduce(lambda low, k: _min(ccrit[:, k], low, width["critical_level"]),
                                 range(1, ccrit.shape[1]), ccrit[:, 0])
    # (2 aod - 1)**2 and a ratio of positive numbers: the two MAX(0, .) act on round-off and NaN only
    aod_fac = _min(1.0, fmax_gf10(0.0, 4.0 * aod_so4 * (aod_so4 - 1.0) + 1.0), width["present_sulphate"])
    ccrit_fac = _min(1.0, fmax_gf10(2.0 * ccritref / (ccritref + ccrit_min), 0.0), width["supersaturation"])
    mu2 = cosmu0 * cosmu0
    return _max(cfg.aod_so4_target * aod_fac * ccrit_fac * (mu2 * mu2), aod_so4, width["nucleation"])


# ---------------------------------------------------------------- the three drivers
def _rate(tau_days):
    return 1.0 / (tau_days * _SECONDS_PER_DAY)


def _washout_and_floor(cfg, aod, dtime, rcucov, rr_gsp, sr_gsp, rr_con, sr_con, aercl):
    """Loss to rain and snow [kg/m^2/s] (convective: times the area fraction ``rcucov``), then ICON's floor."""
    aod = aod - dtime * cfg.washout_scale_m2_kg * (rr_gsp + sr_gsp + rcucov * (rr_con + sr_con)) * aod
    return _max(cfg.minfrac * aercl, aod, _switch_widths(cfg)["floor"])


def prog_aerosol_2d_anthro(cfg: IconAerosol2DConfig, aerosol, dtime, rcucov, exner, temp, qv, cosmu0,
                           rr_gsp, sr_gsp, rr_con, sr_con, aercl_or, aercl_bc, aercl_su,
                           emi_bc, emi_oc, emi_so2, emi_nh3, emi_nox, llsm, kstart: int, kend: int,
                           bcfire=None, ocfire=None, so2fire=None, season: SeasonWeights | None = None):
    """``aerosol`` after one step [s] of organics, black carbon and sulphate; unchanged if ``i2daero_anthro`` is 0.

    ``exner`` [1], ``temp`` [K], ``qv`` [kg/kg, specific]: ``[ncol, nlev]``; ``aercl_*`` climatology of the optical
    depth; ``emi_*`` and ``*fire`` emissions [kg/m^2/s], positive into the atmosphere; ``llsm`` land mask (bool).
    ``*fire`` are ``[ncol]`` for ``i2daero_fire`` 1 and ``[ncol, 4]`` (seasons) for 2, which also needs ``season`` =
    :func:`get_time_weights`."""
    aerosol = jnp.asarray(aerosol)
    _check(cfg, aerosol)
    if cfg.i2daero_anthro == 0:
        return aerosol
    if cfg.i2daero_fire > 0:
        shape = (aerosol.shape[0], _N_SEASON)[:cfg.i2daero_fire]
        if any(x is None or jnp.shape(x) != shape for x in (bcfire, ocfire, so2fire)):
            raise ValueError(f"i2daero_fire = {cfg.i2daero_fire} needs bcfire, ocfire and so2fire of shape {shape}")
    if cfg.i2daero_fire == 2 and season is None:
        raise ValueError("i2daero_fire = 2 needs season = get_time_weights(date, calendar)")
    width = _switch_widths(cfg)
    scalfac_clim = jnp.asarray(llsm, aerosol.dtype)   # MERGE(1, 0, llsm); a product, so a NaN climatology passes

    def relax(i, tau_days, aercl):
        return aerosol[:, i] + dtime * _rate(tau_days) * (scalfac_clim * aercl - aerosol[:, i])

    def fire(aod, emission, scale_fac):
        if cfg.i2daero_fire == 1:
            return aod + dtime * calc_anthro_aod(emission, scale_fac)
        if cfg.i2daero_fire == 2:                     # the parabola can be negative
            seasons = [emission[:, i - 1] for i in (season.idx_pre, season.idx_cur, season.idx_post)]
            now = calc_regression(jnp.asarray(season.time_weight, aerosol.dtype), *seasons)
            daod, size = (dtime * calc_anthro_aod(emi, scale_fac) for emi in (now, sum(seasons)))
            return aod + _positive_part(fmax_gf10(0.0, daod), daod, size, width["fire"])
        return aod

    bc = relax(_IBC, cfg.tau_relax_bc_days, aercl_bc) + dtime * calc_anthro_aod(emi_bc, cfg.tunefac_bcanthro_m2_kg)
    oc = (relax(_IORG, cfg.tau_relax_oc_days, aercl_or)
          + dtime * calc_anthro_aod(_min(emi_oc, cfg.maxemi_oc_kg_m2_s, width["emission_cap"]),
                                  cfg.tunefac_carb_m2_kg))
    so4 = relax(_ISO4, cfg.tau_relax_so4_days, aercl_su)
    for emi in (emi_so2, emi_nh3, emi_nox):
        so4 = so4 + dtime * calc_anthro_aod(_min(emi, cfg.maxemi_kg_m2_s, width["emission_cap"]),
                                            cfg.tunefac_so4_m2_kg)
    bc = fire(bc, bcfire, cfg.tunefac_carb_m2_kg)
    oc = fire(oc, ocfire, cfg.tunefac_carb_m2_kg)
    so4 = fire(so4, so2fire, cfg.tunefac_so4_m2_kg)

    levels = _levels(kstart, kend, temp.shape[1])     # ICON computes the humidity on these levels only
    relhum = rel_hum(_util_config(cfg), temp[:, levels], qv[:, levels], exner[:, levels]) / _PERCENT
    so4 = calc_so4_nucleation(cfg, 1, relhum.shape[1], temp[:, levels], relhum, cosmu0, so4)

    rain = (dtime, rcucov, rr_gsp, sr_gsp, rr_con, sr_con)
    return (aerosol.at[:, _IBC].set(_washout_and_floor(cfg, bc, *rain, aercl_bc))
            .at[:, _IORG].set(_washout_and_floor(cfg, oc, *rain, aercl_or))
            .at[:, _ISO4].set(_washout_and_floor(cfg, so4, *rain, aercl_su)))


def prog_aerosol_2d_dust(cfg: IconAerosol2DConfig, this_source: DustSourceConst, aerosol, dtime, rcucov, dzsoil,
                         u, v, rho, rr_gsp, sr_gsp, rr_con, sr_con, aercl_du, plcov_t, frac_t, w_so_t, w_so_ice_t,
                         h_snow_t, tcm_t, soiltype, lc_class_t, tile_mask):
    """``aerosol`` after one step [s] of dust; unchanged if ``i2daero_dust`` is 0.

    ``u``, ``v`` [m/s], ``rho`` [kg/m^3] on the lowest level; ``*_t`` are ``[ncol, ntiles]`` (soil water and ice of the
    upper layer, whose depth is ``dzsoil`` [m]); ``tile_mask`` (bool) is ICON's index list of the land tiles."""
    aerosol = jnp.asarray(aerosol)
    _check(cfg, aerosol)
    if cfg.i2daero_dust == 0:
        return aerosol
    aod = aerosol[:, _IDU]
    aod = aod - dtime * _rate(cfg.tau_relax_dust_days) * aod
    # what a tile outside the mask holds is not used; 0 keeps a NaN or a plant cover of 1 there out of the derivative
    plcov_t, frac_t, w_so_t, w_so_ice_t, h_snow_t, tcm_t = (
        jnp.where(tile_mask, x, 0.0) for x in (plcov_t, frac_t, w_so_t, w_so_ice_t, h_snow_t, tcm_t))
    col = lambda x: x[:, None]  # noqa: E731
    aod_flux, _ = aerosol_dust_aod_source(cfg, this_source, dzsoil, w_so_t, h_snow_t, w_so_ice_t, col(soiltype),
                                          plcov_t, lc_class_t, col(rho), tcm_t, col(u), col(v))
    for t in range(tile_mask.shape[1]):               # the order of the sum is ICON's
        aod = jnp.where(tile_mask[:, t], aod + aod_flux[:, t] * frac_t[:, t] * dtime, aod)
    return aerosol.at[:, _IDU].set(
        _washout_and_floor(cfg, aod, dtime, rcucov, rr_gsp, sr_gsp, rr_con, sr_con, aercl_du))


def prog_aerosol_2d_seas(cfg: IconAerosol2DConfig, aerosol, dtime, rcucov, sp_10m, t_seasfc,
                         rr_gsp, sr_gsp, rr_con, sr_con, aercl_ss, frac_water, llsm, open_water):
    """``aerosol`` after one step [s] of sea salt; unchanged if ``i2daero_seas`` is 0.

    ``sp_10m`` 10 m wind [m/s], ``t_seasfc`` sea temperature [K], ``frac_water`` open-water fraction, ``llsm`` land mask
    (bool), ``open_water`` (bool) ICON's index list of sea points.  A coastal column can be in both masks."""
    aerosol = jnp.asarray(aerosol)
    _check(cfg, aerosol)
    if cfg.i2daero_seas == 0:
        return aerosol
    # not used without open water; 0 keeps a NaN there out of the derivative
    t_seasfc, frac_water = (jnp.where(open_water, x, 0.0) for x in (t_seasfc, frac_water))
    aod, dt = aerosol[:, _ISS], aerosol.dtype
    relax_ss = _rate(cfg.tau_relax_ss_days)
    relax_merged = jnp.where(llsm, jnp.asarray(_rate(cfg.tau_relax_ss_land_days), dt), jnp.asarray(relax_ss, dt))
    aod = aod + dtime * relax_merged * (0.0 - aod)
    sea = aod + dtime * relax_ss * (aercl_ss - aod)
    sea = sea + aerosol_ssa_aod_source(cfg, t_seasfc, sp_10m) * frac_water * dtime
    aod = jnp.where(open_water, sea, aod)
    return aerosol.at[:, _ISS].set(
        _washout_and_floor(cfg, aod, dtime, rcucov, rr_gsp, sr_gsp, rr_con, sr_con, aercl_ss))


# ---------------------------------------------------------------- horizontal diffusion
def aerosol_2d_diffusion(cfg: IconAerosol2DConfig, aerosol, grid):
    """``aerosol [ncell, 5]`` after ICON's diffusion step ``MAX(0, a + K area Laplacian(a))``.

    ``grid`` holds ``geofac_n2s``, ``c2e2co`` and ``cell_area`` [m^2] (:class:`~legoesm.grids.icon_grid.ICONGrid`).
    A species that is switched off has K = 0; it is still clipped at 0, and a NaN of a neighbour still reaches it, as
    in ICON.  Every row of ``aerosol`` is updated; ICON leaves out the rows at a lateral boundary and the halo of other
    processes, which is the caller's part."""
    aerosol = jnp.asarray(aerosol)
    _check(cfg, aerosol)
    seas, anthro, dust = (float(s > 0) for s in (cfg.i2daero_seas, cfg.i2daero_anthro, cfg.i2daero_dust))
    coeff = jnp.asarray([cfg.diff_coeff_ss * seas, cfg.diff_coeff_org * anthro, cfg.diff_coeff_bc * anthro,
                         cfg.diff_coeff_so4 * anthro, cfg.diff_coeff_dust * dust], aerosol.dtype)
    area = jnp.asarray(grid.cell_area, aerosol.dtype)[:, None]
    change = coeff * area * nabla2_cell(aerosol, grid)
    new = aerosol + change
    return _positive_part(fmax_gf10(0.0, new), new, jnp.abs(aerosol) + jnp.abs(change),
                          _switch_widths(cfg)["diffusion"])
