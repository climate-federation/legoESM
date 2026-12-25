"""ICON NWP ozone climatology for radiation: GEMS/MACC tables and pressure-level files.

ORACLE.  ICON release-2026.10 (7de853356c) ``src/atm_phy_schemes/mo_o3_util.f90``
(:func:`calc_o3_gems` :1097, :func:`o3_pl2ml` :294, :func:`o3_timeint` :258), with the ozone
tuning set-up of ``mo_atm_phy_nwp_config.f90:588-699`` (:func:`ozone_tuning_setup`) and the month
weights of ``mo_bcs_time_interpolation.f90:44-122`` (:func:`time_interpolation_weights`).
Records: ``.physics-validator/icon_oracle/nwp_ozone_gems_macc_climatology/RULES.md``.

Two ways to ozone [kg/kg] on model levels (top to bottom):

* ``irad_o3`` 7 (GEMS), 9 (MACC), 79, 97 (blends), 10 (GEMS for ART): monthly zonal tables.
  Host side, NumPy float64, no model state: :func:`ozone_tuning_setup`,
  :func:`climatology_ozone_table`, :func:`climatology_ozone_columns`.  Traced:
  :func:`calc_o3_gems` puts the climatological column on the model layers, adds DWD's
  stratospheric increment and moves ozone with the thermal tropopause (``icpl_o3_tp``).
* a climatology file on pressure levels: :func:`o3_timeint`, then :func:`o3_pl2ml`.

Pressure must increase strictly downward and there must be at least 3 levels: ICON's level loops with
EXIT are written as masks, which is the same thing for such columns only.  The tropopause coupling
divides by the layer depth, so its temperatures must be positive.

KNOWN DIFFERENCES.  With ``ICON_NWP_OZONE_HARD_LIMIT`` the ozone is ICON's bit for bit (fp64, exact
XLA flags, glibc set-up functions) on every banked fixture.

* RULE 5.  By default the thresholds of the tropopause coupling, its two level choices and the
  two MIN and one MAX are C1 switches 1 % of the threshold wide (:class:`IconOzoneConfig`); outside
  the bands nothing changes.  Largest change in a banked column, relative to its ozone maximum:
  2.1e-1 when the second model level lies at 99.5 hPa (a very low model top), 4.3e-2 otherwise, for a
  column built to sit in the middle of the 2 km band (comparison_rel_width); 3.3e-4
  (limiter_rel_width); 4.2e-5 (positive_part_rel_width); per column in
  ``tests/atmosphere/icon_nwp_ozone_smooth_gaps.json``.  Among 2000 random columns with levels and
  lapse rates crowded into the bands the largest is 2.1e-1 (``port/random_columns.py`` of the records).
  The smooth coupling is a convex combination of the column's own ozone, so it cannot make ozone negative.
* Level picks inside continuous piecewise interpolation stay exact: value continuous, slope jumps.
* Where ICON has no defined result the port returns NaN: layers that touch an interface whose pressure
  is 1100 hPa or more (ICON reads an unassigned variable), and, with the coupling on, columns poleward
  of 25 deg whose second level has a pressure above 100 hPa and in which ICON's (hard) search finds
  a tropopause (ICON aborts the run).  In such a column without a tropopause ozone is left alone, as in ICON;
  so that this is no jump, the smooth coupling fades out while the second level goes from 99 to 100 hPa.
* An unknown ``irad_o3``, ``itune_o3`` or ``icpl_o3_tp`` raises ValueError (ICON runs on), and so does
  an unknown calendar name.  The calendar has no default here; ICON takes the proleptic Gregorian one if
  its namelists name none (``mo_master_nml.f90:218-220``).
* Dates: a month outside 1..12, a day below 1, an hour outside 0..23 or a minute outside 0..59 raises
  ValueError (ICON's mtime refuses such dates), a fractional part TypeError.  Not checked: days past the
  end of the month (mtime accepts a 31 April, the weights are the same), seconds and milliseconds.
* Not ported: the dispatch ``o3_interface``, the uncalled ``o3_zl2ml`` and the deprecated GME
  climatology (``calc_o3_clim``, ``o3_par_t5``, ``legtri_vec``).
"""

from __future__ import annotations

import calendar as _calendar
import functools
import math
import operator
import os
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10
from legoesm.core.smooth import min_rel, positive_part_rel, step_rel, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON NWP ozone mass mixing ratio for radiation: GEMS/MACC monthly zonal climatology put on "
        "model layers as a pressure integral, with DWD tuning and tropopause coupling, or a "
        "pressure-level climatology remapped to model levels."
    ),
    "inputs": {
        "zo3": "kg/kg Pa (climatological ozone times layer thickness)",
        "pres_ifc": "Pa (interfaces, top first)", "pres": "Pa", "dpres_mc": "Pa (layer thickness, positive)",
        "temp": "K", "lat": "rad", "k850": "1-based level index",
        "fac_ozone": "1", "shapefunc_ozone": "1", "ozone_maxinc": "kg/kg",
        "pfoz": "Pa", "phoz": "Pa", "ppf": "Pa", "pph": "Pa", "o3_time_int": "kg/kg",
    },
    "outputs": {"o3": "kg/kg (ozone mass mixing ratio, level index increasing downward)"},
    "sign_convention": (
        "Pressure and level index increase downward; dtdz is dT/dz with z upward (negative in the "
        "troposphere); ozone is a non-negative state, not a tendency."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "ICON release-2026.10 (7de853356c) mo_o3_util.f90, mo_atm_phy_nwp_config.f90:588-699, "
        "mo_bcs_time_interpolation.f90; IFS 37r2 su_ghgclim.F90 and radghg.F90."
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_nwp_ozone_oracle.py: hard limit bitwise equal to compiled ICON on "
        "every banked fixture, recorded smooth gaps per column, gradients through every switch; "
        "without tuning and coupling the layer sum of o3*dp is the climatological column."
    ),
}

__param_spec__ = {
    "IconOzoneConfig": {
        "scheme_key": "atm.radiation.IconOzoneConfig",
        "excluded": {
            "comparison_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's hard comparison",
            "limiter_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MIN",
            "positive_part_rel_width": "numerics: RULE 5 smoothing width, 0 = ICON's MAX(0, x)",
        },
        "params": {},
    },
}

ICON_O3_TABLE_FILE = os.path.join(os.path.dirname(__file__), "data", "icon_o3_gems_macc.npz")

# --- options of the table climatologies (mo_o3_util.f90:1300-1504) ---
_IRAD_GEMS, _IRAD_MACC, _IRAD_BLENDS, _IRAD_ART = 7, 9, (79, 97), 10
_ITUNE_O3 = (0, 1, 2, 3, 4)     # mo_nwp_tuning_nml.f90:292-297
_ICPL_O3_TP = (0, 1, 2)

# --- unit factors (iconmath mo_math_constants.f90:48-74, evaluated as there) ---
_RAD2DEG = 180.0 / math.pi
_DEG2RAD = math.pi / 180.0
_PI_2 = 0.5 * math.pi
_O3_VMR_TO_MMR = constants.M_gas_ecrad["o3"] / constants.M_air_ecrad      # ICON amo3/amd
_RD_OVER_GRAV = constants.R_d_icon / constants.g_icon                     # [m/K]

# --- month selection in minutes (IFS 37r2 su_ghgclim, mo_o3_util.f90:1234-1270) ---
_MINUTES_PER_HOUR = _SECONDS_PER_MINUTE = 60
_HOURS_PER_DAY, _MINUTES_PER_DAY = 24, 1440
_JANUARY_MINUTES = 44640.0
_FEBRUARY_DAY_MINUTES = 1452.8571       # 28.25*1440/28; 29 February counts as the 28th
_YEAR_MINUTES = 525960.0                # 365.25 days
_NEXT_MID_JANUARY_MINUTES = 548280.0    # (365.25 + 15.5) days

# --- climatology grid (mo_o3_util.f90:1273-1295) ---
_P_CLIM_BOTTOM_PA = 110000.0            # last half level; ozone is not defined from this pressure on
_LAT_SPACING_DEG = 180.0 / 64
_CLIM_LAT_RAD = (-90.0 + 0.5 * _LAT_SPACING_DEG + np.arange(-1, 65) * _LAT_SPACING_DEG) * _DEG2RAD

# --- GEMS/MACC blending masks (mo_o3_util.f90:1325-1475): 0 -> 1 -> 1 -> 0 at these points ---
_ANTARCTIC_DEG = (-60.0, -45.0)                         # wfac_lat: 1 south of -60, 0 north of -45
_TROPICS_DEG = (20.0, 30.0)                             # wfac_tr: 1 to 20, 0 from 30 (absolute latitude)
_MACC_TOP_PA = (100.0, 500.0)                           # wfac_p (97 only): 1 above 1 hPa, 0 below 5 hPa
_TROPICS_JAN_MAY_PA = (3000.0, 5000.0, 10000.0, 15000.0)    # wfac_p_tr
_TROPICS_70HPA_PA = (4500.0, 7000.0, 7000.0, 9000.0)        # wfac_p_tr2
_MID_STRATOSPHERE_PA = (700.0, 1000.0, 1000.0, 2000.0)      # wfac_p_mst (itune_o3 >= 2)
_OZONE_HOLE_FILL_PA = (1000.0, 2000.0, 10000.0, 15000.0)    # tuneo3_1
_OZONE_HOLE_FADE_PA = (2500.0, 12500.0)                     # tuneo3_2: 1 above, 0 below
_ANTARCTIC_LOWER_PA = (1500.0, 2000.0, 4500.0, 5000.0)      # wfac_p_ant (itune_o3 == 3)
_ANTARCTIC_LOWER_FALL_PA = 1000.0       # ICON divides by 1000, not 500: wfac_p_ant drops 1 -> 0.5 at 45 hPa
_NOVEMBER, _DECEMBER, _MAY = 11, 12, 5
# (fac_tr70, fac_mst, fac_ant) per itune_o3 (mo_o3_util.f90:1200-1217)
_TABLE_TUNING = {0: (0.0, 0.0, 0.0), 1: (-0.3, 0.1, 0.0), 2: (-0.3, 0.1, 0.0), 3: (-0.3, 0.075, 0.15),
                 4: (-0.4, 0.05, 0.0)}

# --- ozone tuning set-up (mo_atm_phy_nwp_config.f90:588-699) ---
# heights [m] zbot, zmid, zmid2, ztop of the increment, its factor per itune_o3
_GEMS_TUNE_Z_M, _GEMS_TUNE_FAC, _GEMS_TUNE_MAXINC = (10000.0, 15000.0, 15000.0, 30000.0), 0.5, 2.0e-6
_BLEND_TUNE_Z_M = {0: (16000.0, 19000.0, 26000.0, 29000.0), 1: (16000.0, 19000.0, 26000.0, 29000.0),
                   2: (16000.0, 19000.0, 24000.0, 29000.0), 3: (16000.0, 20000.0, 22500.0, 29000.0),
                   4: (16000.0, 19000.0, 24000.0, 29000.0)}
_BLEND_TUNE_FAC, _BLEND_TUNE_MAXINC = {0: 0.0, 1: 0.25, 2: 0.25, 3: 0.2, 4: 0.1}, 1.25e-6
_GEMS_TUNE_LAT_DEG, _BLEND_TUNE_LAT_DEG, _POLE_DEG = 45.0, 30.0, 90.0

# --- ozone-tropopause coupling (mo_o3_util.f90:1662-1796) ---
_P_LOW_PA, _P_100HPA_PA = 37500.0, 10000.0      # search window; also the levels ozone is taken from
_O3_SHIFT_PA = 12500.0                          # largest downward shift of the climatological profile
_LAPSE_K_M = -2.0e-3                            # WMO threshold on dT/dz
_WMO_DEPTH_M = 2000.0
_SHARPNESS_MIN_K_M, _SHARPNESS_SLOPE_M_K = 2.5e-3, 200.0    # weight 0 to 1 between 2.5 and 7.5 K/km
_LAT_MIN_DEG, _LAT_SLOPE = 25.0, 0.2                        # weight 0 to 1 between 25 and 30 deg
_SPLINE_W = 0.75                                # neighbour weights 0.25/0.75 (mo_o3_util.f90:1605-1606)

# --- calendar (mo_bcs_time_interpolation.f90) ---
_SECONDS_PER_DAY, _HALF_DAY_S, _MS_PER_S, _DAYS_360 = 86400, 43200.0, 1000.0, 30
_CALENDARS = ("proleptic_gregorian", "noleap", "360_day")

# libm hooks: the oracle comparison swaps in glibc's functions
_sin, _cos, _pow = np.sin, np.cos, np.power


class IconOzoneConfig(NamedTuple):
    """RULE 5 widths, relative to each threshold; 0 = ICON's hard form."""

    comparison_rel_width: float = 0.01      # pressure, lapse-rate and depth thresholds
    limiter_rel_width: float = 0.01         # MIN: increment cap, sharpness weight, bound of the 100 hPa weight
    positive_part_rel_width: float = 0.01   # MAX(0, sharpness - 2.5 K/km)


ICON_NWP_OZONE_HARD_LIMIT = dict(comparison_rel_width=0.0, limiter_rel_width=0.0, positive_part_rel_width=0.0)


class OzoneTuning(NamedTuple):
    """Output of ICON's ozone tuning set-up for one domain."""

    itune_o3: int                   # after ICON's reset
    fac_ozone: np.ndarray           # (nlev,) [-]
    shapefunc_ozone: np.ndarray     # (ncol,) [-]
    ozone_maxinc: float             # largest increment [kg/kg]


# ---------------------------------------------------------------------------
# Host side: tables, date, options, latitude, reference heights (no model state)
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def load_icon_ozone_tables():
    """``rghg7`` (GEMS), ``rghg7_macc`` [mol/mol] (64 latitudes south to north, 91 levels,
    12 months), ``zrefp`` [Pa], ``zmday`` [day], ``zytime`` [min], and ``zpresh`` [Pa], the 92
    half levels of the climatology (mo_o3_util.f90:1273-1285)."""
    with np.load(ICON_O3_TABLE_FILE) as z:
        tab = {k: z[k] for k in z.files}
    p = tab["zrefp"]
    tab["zpresh"] = np.concatenate(([0.0], (p[:-1] + p[1:]) * 0.5, [_P_CLIM_BOTTOM_PA]))
    for a in tab.values():
        a.setflags(write=False)
    return MappingProxyType(tab)        # one cached copy for every caller


def _check_options(irad_o3, itune_o3):
    known = (_IRAD_GEMS, _IRAD_MACC, *_IRAD_BLENDS, _IRAD_ART)
    if irad_o3 not in known:
        raise ValueError(f"irad_o3 must be one of {known}, got {irad_o3!r}")
    if itune_o3 not in _ITUNE_O3:
        raise ValueError(f"itune_o3 must be one of {_ITUNE_O3}, got {itune_o3!r}")


def _check_date(month, day, hour, minute):          # month 0 would pick a wrong table entry silently
    if not (1 <= month <= _DECEMBER and day >= 1 and 0 <= hour < _HOURS_PER_DAY and 0 <= minute < _MINUTES_PER_HOUR):
        raise ValueError(f"not a date: month {month}, day {day}, {hour} h {minute} min")


def gems_month_interpolation(month, day, hour, minute):
    """``(im1, im2, ztimi)``: the table value is ``t(im2) + ztimi*(t(im1) - t(im2))``, months 1..12."""
    month, day, hour, minute = map(operator.index, (month, day, hour, minute))
    _check_date(month, day, hour, minute)
    tab = load_icon_ozone_tables()
    zytime = tab["zytime"]
    idy, minutes = day - 1, hour * _MINUTES_PER_HOUR + minute
    if month == 1:
        zxtime = float(idy * _MINUTES_PER_DAY + minutes)
    elif month == 2:
        idy = 27 if idy == 28 else idy  # coeff-ok: 29 February is treated as the 28th (:1240)
        zxtime = _JANUARY_MINUTES + idy * _FEBRUARY_DAY_MINUTES + minutes
    else:
        zxtime = (tab["zmday"][month - 2] + idy) * _MINUTES_PER_DAY + minutes
    zxtime = math.fmod(zxtime, _YEAR_MINUTES)
    if zxtime <= zytime[0]:
        return _DECEMBER, 1, (zytime[0] - zxtime) / _JANUARY_MINUTES
    if zxtime > zytime[-1]:
        return _DECEMBER, 1, (_NEXT_MID_JANUARY_MINUTES - zxtime) / _JANUARY_MINUTES
    im1 = int(np.searchsorted(zytime, zxtime, side="left"))     # zytime(im1) < zxtime <= zytime(im1+1)
    return im1, im1 + 1, (zxtime - zytime[im1]) / (zytime[im1 - 1] - zytime[im1])


def _fall(x, one, zero, width=None):
    """1 up to ``one``, ``(zero - x)/width`` up to ``zero``, 0 beyond."""
    return np.select([x <= one, x < zero], [1.0, (zero - x) / (width or zero - one)], 0.0)


def _band(x, start, one, last_one, end, fall_width=None):
    rise = np.where(x > start, (x - start) / (one - start), 0.0)
    return np.where(x < one, rise, _fall(x, last_one, end, fall_width))


def climatology_ozone_table(irad_o3, itune_o3, month, day, hour, minute):
    """Ozone times layer thickness [kg/kg Pa] (``zozn``), 66 latitudes (one pad row at each pole)
    x 91 climatology layers, for one date (mo_o3_util.f90:1300-1513)."""
    _check_options(irad_o3, itune_o3)
    tab = load_icon_ozone_tables()
    im1, im2, ztimi = gems_month_interpolation(month, day, hour, minute)
    gems, macc, p = tab["rghg7"], tab["rghg7_macc"], tab["zrefp"]

    def blend(t1, t2):
        return t2 + ztimi * (t1 - t2)

    if irad_o3 in _IRAD_BLENDS:
        lat = _CLIM_LAT_RAD[1:-1, None]
        antarctic = _fall(lat * _RAD2DEG, *_ANTARCTIC_DEG)
        tropics = _fall(np.abs(lat) * _RAD2DEG, *_TROPICS_DEG)
        p1, p0 = _MACC_TOP_PA
        macc_top = (np.select([p > p0, p > p1], [0.0, 1.0 - (p - p1) / (p0 - p1)], 1.0)
                    if irad_o3 == _IRAD_BLENDS[1] else np.zeros_like(p))
        hole_fill, hole_fade = _band(p, *_OZONE_HOLE_FILL_PA), _fall(p, *_OZONE_HOLE_FADE_PA)
        jan_may = _band(p, *_TROPICS_JAN_MAY_PA)
        mid_strat = _band(p, *_MID_STRATOSPHERE_PA) if itune_o3 >= 2 else np.zeros_like(p)
        ant_lower = (_band(p, *_ANTARCTIC_LOWER_PA, _ANTARCTIC_LOWER_FALL_PA)
                     if itune_o3 == 3 else np.zeros_like(p))

        def macc_month(im):
            t = macc[..., im - 1]
            if im != _NOVEMBER:
                return t
            return t + antarctic * hole_fill * hole_fade * np.maximum(0.0, macc[..., -1] - t)

        def gems_month(im):
            t = gems[..., im - 1]
            return t + tropics * jan_may * np.maximum(0.0, gems[..., -1] - t) if im <= _MAY else t

        fac_tr70, fac_mst, fac_ant = _TABLE_TUNING[itune_o3]
        trfac = (1.0 + fac_tr70 * tropics * _band(p, *_TROPICS_70HPA_PA) + fac_mst * mid_strat
                 + fac_ant * ant_lower * (antarctic * antarctic))
        wfac = np.maximum(antarctic, macc_top)
        zozn = _O3_VMR_TO_MMR * trfac * (wfac * blend(macc_month(im1), macc_month(im2))
                                         + (1.0 - wfac) * blend(gems_month(im1), gems_month(im2)))
    else:
        t = macc if irad_o3 == _IRAD_MACC else gems
        zozn = _O3_VMR_TO_MMR * blend(t[..., im1 - 1], t[..., im2 - 1])
    zozn = zozn * (tab["zpresh"][1:] - tab["zpresh"][:-1])
    return np.concatenate((zozn[:1], zozn, zozn[-1:]))


def climatology_ozone_columns(zozn, lat):
    """``zo3`` (ncol, 91): ``zozn`` interpolated linearly to the latitudes ``lat`` (ncol,) [rad]
    (mo_o3_util.f90:1538-1547)."""
    lat = np.asarray(lat, np.float64)
    zjl = 1.0 + (_RAD2DEG * lat + _POLE_DEG - 0.5 * _LAT_SPACING_DEG) / _LAT_SPACING_DEG
    i = zjl.astype(np.int64)            # INT(): truncation; the pad rows are 0 and 65
    south, zlat = zozn[i], _CLIM_LAT_RAD
    return south + (zozn[i + 1] - south) / (zlat[i] - zlat[i + 1])[:, None] * (zlat[i] - lat)[:, None]


def ozone_tuning_setup(irad_o3, itune_o3, vct_a, lat):
    """ICON's :class:`OzoneTuning` from the reference half-level heights ``vct_a`` (nlev+1,) [m] of
    the domain (top first) and the latitudes ``lat`` (ncol,) [rad]."""
    _check_options(irad_o3, itune_o3)
    lat, vct_a = np.asarray(lat, np.float64), np.asarray(vct_a, np.float64)
    z = 0.5 * (vct_a[:-1] + vct_a[1:])
    if irad_o3 == _IRAD_GEMS:
        on = itune_o3 == 1
        heights, lat_deg = _GEMS_TUNE_Z_M, _GEMS_TUNE_LAT_DEG
        fac, maxinc = (_GEMS_TUNE_FAC, _GEMS_TUNE_MAXINC) if on else (0.0, 0.0)
    elif irad_o3 in _IRAD_BLENDS:
        heights, lat_deg = _BLEND_TUNE_Z_M[itune_o3], _BLEND_TUNE_LAT_DEG
        fac, maxinc = _BLEND_TUNE_FAC[itune_o3], _BLEND_TUNE_MAXINC
    else:                               # ICON resets itune_o3 to 0
        return OzoneTuning(0, np.zeros_like(z), np.ones_like(lat), 0.0)
    zbot, zmid, zmid2, ztop = heights
    rise = _sin((z - zbot) / (zmid - zbot) * _PI_2)
    fall = _cos((z - zmid2) / (ztop - zmid2) * _PI_2)
    fac_ozone = np.select([(z <= zbot) | (z >= ztop), z < zmid, z < zmid2],
                          [0.0, fac * (rise * rise), fac], fac * (fall * fall))
    inside = np.abs(lat) < lat_deg * _DEG2RAD
    c = _cos(np.where(inside, lat, 0.0) * _POLE_DEG / lat_deg)
    shape = (np.where(inside, c * c, 0.0) if irad_o3 == _IRAD_GEMS
             else np.where(inside, 1.0 - _pow(c, 0.25), 1.0))
    return OzoneTuning(itune_o3, fac_ozone, shape, maxinc)


def _month_days(year, month, calendar):
    if calendar == "360_day":
        return _DAYS_360
    days = _calendar.mdays[month]
    return days + (calendar == "proleptic_gregorian" and month == 2 and _calendar.isleap(year))


def time_interpolation_weights(date, calendar):
    """``(w1, w2, m1, m2)`` for :func:`o3_timeint`: monthly means sit in the middle of their month,
    months count 0 (December before) .. 13 (January after).  ``date`` = (year, month, day, hour,
    minute, second, millisecond); ``calendar``: "proleptic_gregorian", "noleap" or "360_day"."""
    if calendar not in _CALENDARS:
        raise ValueError(f"calendar must be one of {_CALENDARS}, got {calendar!r}")
    year, month, day, hour, minute, second, ms = map(operator.index, date)
    _check_date(month, day, hour, minute)
    middle = _HALF_DAY_S * _month_days(year, month, calendar)
    minutes = hour * _MINUTES_PER_HOUR + minute
    now = float((day - 1) * _SECONDS_PER_DAY + minutes * _SECONDS_PER_MINUTE + second) + ms / _MS_PER_S
    if now <= middle:
        before = (year - 1, _DECEMBER) if month == 1 else (year, month - 1)
        w1 = (middle - now) / (middle + _HALF_DAY_S * _month_days(*before, calendar))
        return w1, 1.0 - w1, month - 1, month
    after = (year + 1, 1) if month == _DECEMBER else (year, month + 1)
    w2 = (now - middle) / (middle + _HALF_DAY_S * _month_days(*after, calendar))
    return 1.0 - w2, w2, month, month + 1


# ---------------------------------------------------------------------------
# Traced kernels
# ---------------------------------------------------------------------------

def _running_sum(x):
    """Sums of the leading entries along the last axis, starting with the empty sum 0, added in
    level order as ICON's loops do."""
    def add(total, term):
        total = total + term
        return total, total

    zero = jnp.zeros_like(x[..., 0])
    _, sums = jax.lax.scan(add, zero, jnp.moveaxis(x, -1, 0))
    return jnp.concatenate((zero[..., None], jnp.moveaxis(sums, 0, -1)), axis=-1)


def _min(a, b, width):
    """Fortran ``MIN(a, b)``, C1 for ``width > 0``."""
    return fmin_gf10(a, b) if width == 0 else min_rel(jnp.broadcast_to(a, b.shape).astype(b.dtype), b, width)


def _above(x):
    """Value of the level above at each level of a column (level 0 keeps its own)."""
    return jnp.concatenate((x[:1], x[:-1]))


def ozone_above_interfaces(zo3, pres_ifc):
    """Climatological ozone [kg/kg Pa] above each model interface (mo_o3_util.f90:1560-1631)."""
    half = jnp.asarray(load_icon_ozone_tables()["zpresh"], pres_ifc.dtype)
    last = zo3.shape[1] - 1
    column = _running_sum(zo3)
    # half[jkk] <= p < half[jkk+1]; zo3[:, jkk] is the layer below half level jkk
    jkk = jnp.clip(jnp.searchsorted(half, pres_ifc, side="right") - 1, 0, last)

    def layer(offset):
        return jnp.take_along_axis(zo3, jnp.clip(jkk + offset, 0, last), axis=1)

    zint = (pres_ifc - half[jkk]) / (half[jkk + 1] - half[jkk])
    o = layer(0)
    z1 = 0.25 * layer(-1) + _SPLINE_W * o
    z2 = 0.25 * layer(1) + _SPLINE_W * o
    zgrad = z1 + zint * (3.0 * o - 2.0 * z1 - z2) + zint * zint * (-2.0 * o + z1 + z2)
    interior = (jkk >= 3) & (jkk <= last - 2)
    return jnp.take_along_axis(column, jkk, axis=1) + zint * jnp.where(interior, zgrad, o)


def _tropopause_coupling(o3, temp, pres, k850, latw, icpl_o3_tp, cfg):
    """One column of the ozone-tropopause coupling (mo_o3_util.f90:1662-1796), 0-based levels.

    All comparisons on traced state but two are weights in [0, 1] (0 or 1 at width 0), so the hard form
    is ICON's and the smooth one a convex combination of the column's ozone values.  The two stay hard at
    any width without a jump in finite ozone: the pick of the level pair around 100 hPa (continuous
    interpolation) and the test for its existence (the coupling has faded out by then); RULES.md V28, V40.
    ponytail: O(nlev^2) work arrays per column (90 levels: 65 kB each in float64)."""
    n = o3.shape[0]
    level = jnp.arange(n)
    in_search = (level >= 2) & (level < k850)

    def gt(a, b, threshold, width=cfg.comparison_rel_width):
        return step_rel(a - b, threshold, width)

    dz = -_RD_OVER_GRAV * (temp[:-1] + temp[1:]) * (pres[:-1] - pres[1:]) / (pres[:-1] + pres[1:])
    dtdz = (temp[:-1] - temp[1:]) / dz
    dtdz = jnp.concatenate((dtdz, dtdz[-1:]))       # ICON leaves dtdz(nlev) unassigned (vote V20)

    # WMO check: depth[k, a] = SUM(dz(a:k-1)), added from level a downward as ICON's SUM does
    def deeper(depth, k):
        depth = jnp.where(level < k, depth + dz[k - 1], 0.0)
        return depth, depth

    _, depth = jax.lax.scan(deeper, jnp.zeros_like(o3), jnp.arange(1, n))
    depth = jnp.concatenate((jnp.zeros_like(o3)[None], depth))
    checked = (level >= 1) & (level[:, None] - level >= 2)
    depth = jnp.where(checked, depth, 1.0)
    gamma_scale = -_LAPSE_K_M

    def candidates(width):
        """Weight of each level as a tropopause by ICON's conditions; 0 or 1 at width 0."""
        colder_above = ((1.0 - gt(depth, _WMO_DEPTH_M, _WMO_DEPTH_M, width))
                        * gt(_LAPSE_K_M, (temp - temp[:, None]) / depth, gamma_scale, width))
        wmo = jnp.prod(1.0 - jnp.where(checked, colder_above, 0.0), axis=1)
        weight = (gt(_P_LOW_PA, pres, _P_LOW_PA, width) * gt(pres, _P_100HPA_PA, _P_100HPA_PA, width)
                  * gt(_LAPSE_K_M, dtdz, gamma_scale, width) * gt(_above(dtdz), _LAPSE_K_M, gamma_scale, width) * wmo)
        return jnp.where(in_search, weight, 0.0)

    above_100, below_375 = gt(pres, _P_100HPA_PA, _P_100HPA_PA), gt(pres, _P_LOW_PA, _P_LOW_PA)
    candidate = candidates(cfg.comparison_rel_width)
    # weight of level k as THE tropopause: the first candidate met on the way up from k850
    none_below = jax.lax.cumprod(1.0 - candidate, reverse=True)
    tropopause = candidate * jnp.concatenate((none_below[1:], jnp.ones_like(o3[:1])))

    dtdz_below = jnp.concatenate((dtdz[1:], dtdz[-1:]))
    sharpness = 0.5 * (_above(dtdz) + _above(_above(dtdz))) - 0.5 * (dtdz + dtdz_below)
    excess = sharpness - _SHARPNESS_MIN_K_M
    wp = cfg.positive_part_rel_width
    ramp = _SHARPNESS_SLOPE_M_K * (fmax_gf10(0.0, excess) if wp == 0
                                   else positive_part_rel(excess, _SHARPNESS_MIN_K_M, wp))
    wfac = tropopause * (latw * _min(1.0, ramp, cfg.limiter_rel_width))
    if cfg.comparison_rel_width > 0:    # fades out before the second level reaches 100 hPa (last line below)
        wfac = wfac * gt(_P_100HPA_PA, pres[1], _P_100HPA_PA)

    # ozone just below 375 hPa (at level k850 when that is already above 375 hPa)
    lowest = level == k850 - 1
    w375 = jnp.where(in_search, below_375 - _above(below_375), 0.0) + jnp.where(lowest, 1.0 - below_375, 0.0)
    o3_375 = jnp.sum(w375 * o3)
    in_range = jnp.where(level < k850, 1.0 - _above(below_375), 0.0)

    # ozone interpolated to 100 hPa between levels k100 and k100-1 (continuous when k100 changes)
    first = jnp.argmax(pres > _P_100HPA_PA)
    k100 = jnp.clip(first, 1, n - 1)
    dp = jnp.where(level > 0, pres - _above(pres), 1.0)
    fraction = (pres - _P_100HPA_PA) / dp
    o3_100 = (1.0 - fraction[k100]) * o3[k100] + fraction[k100] * o3[k100 - 1]

    # ozone of the level o3_shift higher up; row k = level whose pressure the shift starts from
    shifted = gt(_O3_SHIFT_PA, pres[:, None] - pres, _O3_SHIFT_PA)
    source = shifted - jnp.concatenate((jnp.zeros_like(shifted[:, :1]), shifted[:, :-1]), axis=1)
    p_shift = _P_100HPA_PA + _O3_SHIFT_PA
    near_100 = gt(p_shift, pres, p_shift)
    profile = o3
    if icpl_o3_tp == 2:
        # ICON reuses the 100 hPa weight for the two source levels; there it jumps when k100 changes.
        # The bracket below k100 starts at a pressure above 100 hPa: its weight is 1, not more.
        bracket = jnp.where(level > 0, above_100 - _above(above_100), 0.0)
        wfac2 = jnp.sum(bracket * _min(1.0, fraction, cfg.limiter_rel_width))
        profile = (1.0 - wfac2) * o3 + wfac2 * _above(o3)
    o3_source = near_100 * o3_100 + (1.0 - near_100) * jnp.sum(source * profile, axis=1)

    ktp_below = level[:, None] > level              # row = tropopause level, column = level changed
    if icpl_o3_tp == 1:
        w_up = above_100 * jnp.sum(jnp.where(ktp_below, wfac[:, None], 0.0), axis=0)
        up = w_up * o3_source
    else:                                           # only within o3_shift of the tropopause
        near = 1.0 - gt(pres[:, None] - pres, _O3_SHIFT_PA, _O3_SHIFT_PA)
        w = jnp.where(ktp_below, wfac[:, None] * near, 0.0)
        w_up = above_100 * jnp.sum(w, axis=0)
        up = above_100 * jnp.sum(w * o3_source[:, None], axis=0)
    w_down = in_range * jnp.sum(jnp.where(ktp_below.T, wfac[:, None], 0.0), axis=0)
    out = (1.0 - (w_up + w_down)) * o3 + (up + w_down * o3_375)
    # No 100 hPa level: ICON stops the run if its own search finds a tropopause (NaN here, votes V19, V38)
    # and leaves ozone alone if not.
    stops = (latw > 0.0) & (candidates(0.0) > 0.0).any()
    return jnp.where(first < 2, jnp.where(stops, jnp.nan, o3), out)


def calc_o3_gems(zo3, tuning, pres_ifc, dpres_mc, pres, temp, k850, lat, *, icpl_o3_tp,
                 cfg: IconOzoneConfig = IconOzoneConfig()):
    """Ozone mass mixing ratio [kg/kg] (ncol, nlev) from the climatology columns ``zo3``.

    ``zo3``: :func:`climatology_ozone_columns`; ``tuning``: :class:`OzoneTuning` built with the same
    options; ``pres_ifc`` (ncol, nlev+1), ``pres``, ``dpres_mc`` [Pa], ``temp`` [K] (ncol, nlev);
    ``k850`` (ncol,): ICON's ``prm_diag%k850`` (mo_nwp_phy_init.f90:1367-1387), the 1-based index of the
    highest level less than 1457.235199 m above ground, at least 2;
    ``lat`` (ncol,) [rad].  ``icpl_o3_tp``: 0 off, 1 or 2 ICON's two coupling variants.

    NaN where ICON's own result is not defined: layers touching an interface whose pressure is
    1100 hPa or more (vote V18), columns with a tropopause but no 100 hPa level (votes V19, V38)."""
    if icpl_o3_tp not in _ICPL_O3_TP:
        raise ValueError(f"icpl_o3_tp must be one of {_ICPL_O3_TP}, got {icpl_o3_tp!r}")
    for name, width in cfg._asdict().items():
        validate_smoothing_width(name, width)
    pres_ifc = jnp.asarray(pres_ifc)
    dtype = pres_ifc.dtype
    zviozo = ozone_above_interfaces(jnp.asarray(zo3, dtype), pres_ifc)
    o3 = (zviozo[:, 1:] - zviozo[:, :-1]) / dpres_mc
    # ICON skips this for itune_o3 = 0; its set-up returns fac_ozone = 0 then, which adds exactly 0
    fac = jnp.asarray(tuning.fac_ozone, dtype)
    shape = jnp.where(fac > 0.0, jnp.asarray(tuning.shapefunc_ozone, dtype)[:, None], 1.0)
    add = o3 * fac * shape
    o3 = o3 + _min(tuning.ozone_maxinc, add, cfg.limiter_rel_width)
    if icpl_o3_tp >= 1:
        poleward = jnp.abs(jnp.asarray(lat, dtype)) * _RAD2DEG - _LAT_MIN_DEG
        latw = jnp.where(poleward > 0.0, fmin_gf10(1.0, _LAT_SLOPE * poleward), 0.0)
        o3 = jax.vmap(_tropopause_coupling, in_axes=(0, 0, 0, 0, 0, None, None))(
            o3, jnp.asarray(temp), jnp.asarray(pres), jnp.asarray(k850), latw, icpl_o3_tp, cfg)
    return jnp.where(pres_ifc[:, 1:] >= _P_CLIM_BOTTOM_PA, jnp.nan, o3)


def o3_timeint(ext_o3, w1, w2, m1, m2):
    """Monthly ozone ``ext_o3`` (..., 14), months 0..13, blended with :func:`time_interpolation_weights`."""
    return w1 * ext_o3[..., m1] + w2 * ext_o3[..., m2]


def o3_pl2ml(pfoz, phoz, ppf, pph, o3_time_int):
    """Ozone (ncol, nlev) on model levels from a climatology on pressure levels.

    ``pfoz`` (n,), ``phoz`` (n+1,): full and half levels of the climatology [Pa], increasing;
    ``ppf`` (ncol, nlev), ``pph`` (ncol, nlev+1): model pressures [Pa]; ``o3_time_int`` (ncol, n).
    The interpolated profile is scaled to the climatology's column.  As in ICON the
    climatology's integral stops at ``pph(:, nlev)``, the interface above the lowest layer,
    and the model's at the surface, so the column is not exactly conserved."""
    ppf, pph, o3 = jnp.asarray(ppf), jnp.asarray(pph), jnp.asarray(o3_time_int)
    pfoz, phoz = jnp.asarray(pfoz, ppf.dtype), jnp.asarray(phoz, ppf.dtype)
    n = pfoz.shape[0]
    jkk = jnp.clip(jnp.searchsorted(pfoz, ppf, side="left"), 1, n - 1)      # ]pfoz(jkk-1), pfoz(jkk)]
    zdp1, zdp2 = pfoz[jkk] - ppf, ppf - pfoz[jkk - 1]
    zozonem = ((zdp1 * jnp.take_along_axis(o3, jkk - 1, axis=1) + zdp2 * jnp.take_along_axis(o3, jkk, axis=1))
               / (zdp1 + zdp2))
    zozonem = jnp.where(ppf <= pfoz[0], o3[:, :1], zozonem)
    zozonem = jnp.where(ppf >= pfoz[-1], o3[:, -1:], zozonem)
    # climatology integral: whole layers, then the part of the layer that holds pph(:, nlev)
    bottom = pph[:, -2:-1]
    whole = phoz[1:] <= bottom
    count = jnp.sum(whole, axis=1, keepdims=True)
    part = jnp.take_along_axis(o3, jnp.minimum(count, n - 1), axis=1) * (bottom - phoz[count])
    zozintc = _running_sum(jnp.where(whole, o3 * (phoz[1:] - phoz[:-1]), 0.0))[:, -1:] + part
    zozintm = _running_sum(zozonem * (pph[:, 1:] - pph[:, :-1]))[:, -1:]
    return zozonem / zozintm * zozintc
