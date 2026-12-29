"""ICON MACv2-SP simple-plume anthropogenic aerosol, NWP and AES variants.

ORACLE.  ICON release-2026.10 (7de853356c), ``src/atm_phy_bcs/mo_bc_aeropt_splumes.f90``
(NWP physics) and ``src/atm_phy_bcs/mo_bc_aeropt_splumes_opt.f90`` (AES physics), compiled
with gfortran 10.2 ``-O0 -ffp-contract=off``; harness, banked fixtures and the translation
rules T1-T22 are in ``.physics-validator/icon_oracle/macv2_sp_simple_plumes/`` (RULES.md).

SCHEME.  Stevens et al. (2017, GMD 10, 433-452): nine plumes, each the sum of two rotated
Gaussians in longitude and latitude, a beta-function profile in height below 15 km, a
52-step annual cycle times a yearly weight, Angstrom scaling in wavelength.  The plume
optics are mixed into a background aerosol, and ``dNovrN = ln(1000 (tau_sp + tau_bg) + 1)
/ ln(1000 tau_bg + 1)`` is the Twomey ratio of droplet number.

ONE FUNCTION PER ICON ROUTINE (vote H2).  The two ICON files hold the same formulas in two
different floating-point orders and pick different weeks for a date, so both are ported:

==============================  =====================================  ==========
port                            ICON routine                           file:line
==============================  =====================================  ==========
nwp_set_time_weight             set_time_weight                        NWP :193
nwp_sp_plume_profile_550        sp_plume_profile_550                   NWP :235
nwp_sp_aop_profile_wavelength   sp_aop_profile_wavelength              NWP :397
nwp_add_bc_aeropt_splumes       add_bc_aeropt_splumes                  NWP :479
nwp_cloud_num_scaling_factor    cloud_num_scaling_factor               NWP :650
aes_set_time_weight             set_time_weight                        AES :200
aes_sp_aop_profile              sp_aop_profile                         AES :239
aes_precalc_sp_aop_profile      precalc_sp_aop_profile                 AES :439
aes_add_bc_aeropt_splumes_opt   add_bc_aeropt_splumes_opt              AES :519
==============================  =====================================  ==========

CONVENTIONS.  Columns first: ``z``, ``dz`` are ``(ncol, nlev)``, plume arrays
``(ncol, nlev, nplumes)``, band arrays ``(ncol, nlev, nbands)``.  The kernels take levels
bottom-up (index 0 = lowest level) and degrees; the interfaces (``*_add_*``,
``nwp_cloud_num_scaling_factor``) take ``zf``/``dz`` top-down and radians as ICON's do,
while their optics arrays are bottom-up (ICON's ``_vr`` arrays).  A date is four static
Python ints ``(year, day_of_year, days_in_year, seconds_in_day)``, 1 January = day 1; the
calendar is the caller's.  The year and week index are computed in Python and a date
outside the table raises ``ValueError`` where ICON stops the model (vote H4); the time
weights then enter the kernels as arrays, so a kernel traces once for all dates.  The
interfaces take the date itself: under ``jit`` it is a static argument, and every new date
compiles again.

HARD LIMIT = ICON.  Every expression keeps ICON's operation order.  With all widths of
:class:`MACv2SPConfig` 0 (``ICON_MACV2SP_HARD_LIMIT``), glibc ``exp``/``log``/``pow``/``sin``/
``cos`` in the hooks below, x64 and ``XLA_FLAGS='--xla_cpu_max_isa=SSE4_2
--xla_disable_hlo_passes=algsimp'`` the port returns the bytes of the compiled ICON routines on
the banked fixtures (``port/compare_port.py``, ``tests/atmosphere/test_icon_macv2sp_oracle.py``),
subnormal values excepted (below).  With XLA's own functions and no flags, as shipped, the hard form
meets the same fixtures to 2.8e-13 relative.

DEFAULT = DIFFERENTIABLE (CLAUDE.md RULE 5).  Each switch on model state is C1 at the default
widths (``tests/atmosphere/test_icon_macv2sp_smooth.py``):

* ``MAX(0, z / 15 km)`` and ``MIN(z / 15 km, 1)`` under the powers of the vertical profile:
  the power is multiplied by a ramp that is 0 at the clip and 1 from 7.5 m above sea level
  (7.5 m below 15 km) on.  Without it the slope at sea level is infinite for ``beta_a < 2``.
  (For ``beta_a`` or ``beta_b`` of exactly 1, not in ICON's table, ICON's power is 1 at the clip);
* ``z >= oro``: weight 1 at and above the orography, ramp to 0 over 7.5 m BELOW it;
* ``x > TINY`` before the divisions by an optical depth: blend of ICON's two branches over
  1e-9 of optical depth;
* the floor 1e-6 and the limits 0.1 and 3 of the droplet-number factor: relative band 0.01.

State independent, ported exactly: the longitude wrap and the east or west widths (functions of
the grid's longitude and latitude, in which they are discontinuous), the year and week index,
``MIN(1, 700 nm / lambda)``, the test ``year > 1850``.

KNOWN DIFFERENCES FROM ICON.
Smooth default against the hard limit, on the banked fixtures (per column in
``tests/atmosphere/icon_macv2sp_smooth_gaps.json``; relative to the largest value of the array):
* a level 2 m above sea level loses plume optical depth, 2.6e-2 of the largest of any level
  (1.2e-2 in the mixed optical depth, 4.4e-2 in the mixed albedo); the other levels of the
  column take it up, the column sum is ICON's;
* a level 2 m below 15 km: 2.2e-2 (mixed 1.1e-2), in a plume given ``beta_b = 1.5``; nothing
  above 1e-15 in ICON's own table, whose ``beta_b`` is 8 and more;
* a level 2 m BELOW the orography, which a model grid does not have, gets plume aerosol where
  ICON gives none: 1.9e-1 of the largest plume optical depth of any level (mixed 8.9e-2) with
  the plumes' albedo and asymmetry instead of 1 and 0, and 4.4e-3 in ``dNovrN``.  There the
  column sum is not ICON's;
* the albedo of levels with an optical depth below 1e-9 and the asymmetry of levels with a
  SCATTERING depth below 1e-9 change by up to their full value; the optical depth, its
  scattered part and its first moment by 3e-10 or less;
* the droplet-number factor differs by at most 0.25 % within 1 % of the floor or a limit and
  stays inside [0.1, 3]; a NaN or infinite ratio becomes NaN, where ICON's MAX and MIN return a limit.

In both forms:
* Subnormal numbers: XLA on CPU flushes them to zero.  Where ICON's Gaussian factor is
  subnormal (a column tens of standard deviations from a plume) the port returns 0.
* A column without a level between 0 and 15 km is outside the scheme: ICON divides 0 by 0 and the
  port keeps the NaN (ICON's NWP variant writes 0 below the orography; the default is NaN up to
  7.5 m below it).  In float32 the profile underflows at every level, with the same result, if
  no level lies below about 14 km, or, at the default widths, if those that do lie within a few
  centimetres of sea level.
* ICON's AES geometry factors are cached in model memory and recomputed only while
  ``f1(jcs, 1) < 0``; here the caller keeps them (``f`` argument, vote H7).
* For ``year <= 1850`` ICON's AES interface leaves ``x_cdnc`` undefined; the port returns
  ``None`` (vote H6).
* The table's length sets the number of years in both variants (ICON's AES variant has
  the PARAMETER ``nyears = 251``, the length of ICON's file).
* ICON's file has the netCDF fill value for the years 2017-2100 and ICON multiplies with
  it; so does this port (the table is the caller's).
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.atmosphere.physics.microphysics.icon_switches import as_weight, fmax_gf10, fmin_gf10, if_
from legoesm.atmosphere.physics.radiation.ecrad_ifs.mcica_solvers import seqsum
from legoesm.core.smooth import max_rel, min_rel, stable_div, step_rel, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "ICON MACv2-SP simple plumes: analytic anthropogenic aerosol optics (nine plumes, two rotated "
        "Gaussians each, beta-function profile below 15 km, annual cycle times yearly weight, Angstrom "
        "scaling) mixed into a background aerosol, and the Twomey droplet-number ratio."
    ),
    "inputs": {
        "z/zf": "m above sea level (full levels)", "dz": "m", "oro/z_sfc": "m", "lon/lat": "deg (kernels)",
        "lon_rad/lat_rad": "rad (interfaces)", "lam": "nm", "sw_wv1/sw_wv2": "1/cm",
        "aod/ssa/asy": "1 (optical depth, single-scattering albedo, asymmetry per layer and band)",
        "date": "(year, day of year, days in year, s in the day)",
    },
    "outputs": {
        "aod/ssa/asy": "1 (background plus plumes)", "dNovrN/x_cdnc": "1 (droplet-number ratio)",
        "cloud_num_fac": "1 (droplet-number factor between two dates, 0.1 to 3)",
    },
    "sign_convention": (
        "Optical depths are positive amounts added to the background. Kernels and optics arrays: index 0 "
        "= lowest level; interface heights zf, dz: index 0 = model top, as in ICON."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Stevens et al. (2017), GMD 10, 433-452; ICON release-2026.10-public 7de853356c "
        "mo_bc_aeropt_splumes.f90 and mo_bc_aeropt_splumes_opt.f90"
    ),
    "idealized_test": (
        "tests/atmosphere/test_icon_macv2sp_oracle.py: bitwise vs the compiled ICON routines at the hard "
        "limit with glibc's math functions and fixed XLA flags, 1e-11 relative without them; column optical "
        "depth at a plume centre = weights times the plume maximum. "
        "tests/atmosphere/test_icon_macv2sp_smooth.py: RULE 5 gaps, check_grads per switch."
    ),
}

__param_spec__ = {
    "MACv2SPConfig": {
        "scheme_key": "atm.radiation.MACv2SPConfig",
        "params": {},
        "excluded": {
            "sea_level_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote W10)",
            "plume_top_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote W10)",
            "orography_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote W10)",
            "presence_width": "RULE 5 smoothing width (numerics), not trainable (vote W10)",
            "limiter_rel_width": "RULE 5 smoothing width (numerics), not trainable (vote W10)",
        },
    },
}

# --- time axis of the table (NWP :33-36, :209-212; AES :218-219, :582-586) ---
NTIMES = 52                    # steps of the annual cycle
_FIRST_YEAR = 1850             # year_weight(1, :) is the year 1850
_NO_PLUME_YEAR = 1850          # the interfaces add plumes only for year > 1850
_SECONDS_PER_DAY = 86400.0
# --- horizontal shape (NWP :339-340; AES :485-486) ---
_LON_WRAP_PLUME1_DEG = 260.0   # wrap threshold of plume 1
_LON_WRAP_DEG = 180.0          # wrap threshold of the other plumes
_FULL_CIRCLE_DEG = 360.0
# --- vertical profile and Twomey ratio (NWP :291, :313, :381; AES :314, :323, :429) ---
_PLUME_TOP_M = 15000.0         # height that normalises the beta profile [m]
_CAOD_BG_0 = 0.02              # start value of the background column optical depth
_CAOD_TO_NUMBER = 1000.0
# --- wavelength (NWP :433-441, :602; AES :376-385, :623) ---
_LAMBDA_REF_NM = 550.0
_LAMBDA_SSA_NM = 700.0
_NM_PER_CM = 1.0e7             # wavelength [nm] = 1e7 / wavenumber [cm-1]
# --- cloud-number factor (NWP :773-774) ---
_CDNC_REF_FLOOR = 1.0e-6
_CDNC_FAC_MIN = 0.1
_CDNC_FAC_MAX = 3.0

# Hooks: the oracle comparison swaps in glibc's functions (XLA's differ by 1 ulp).
_exp, _log, _pow, _sin, _cos = jnp.exp, jnp.log, jnp.power, jnp.sin, jnp.cos


class MACv2SPConfig(NamedTuple):
    """Smoothing widths of the switches on model state (RULE 5).  0 is ICON's hard switch."""

    # --- height switches, in units of the 15 km that normalise the height ---
    sea_level_rel_width: float = 5.0e-4   # MAX(0, z / 15 km): ramp above z = 0 (7.5 m)
    plume_top_rel_width: float = 5.0e-4   # MIN(z / 15 km, 1): ramp below 15 km
    orography_rel_width: float = 5.0e-4   # z >= oro: ramp below the orography
    # --- optical depth ---
    presence_width: float = 1.0e-9        # x > TINY before a division by x: ramp above TINY
    # --- droplet-number factor ---
    limiter_rel_width: float = 0.01       # floor 1e-6 and limits 0.1 and 3, relative


ICON_MACV2SP_HARD_LIMIT = dict.fromkeys(MACv2SPConfig._fields, 0.0)     # ICON's hard switches


def _validated(config: MACv2SPConfig) -> MACv2SPConfig:
    for name, width in config._asdict().items():
        validate_smoothing_width(f"MACv2SPConfig.{name}", width)
    return config


class MACv2SPTable(NamedTuple):
    """The MACv2-SP parameter table (``MACv2.0-SP_v1.nc``) in ICON's index order, 0-based."""

    # --- per plume, (nplumes,) ---
    plume_lat: jnp.ndarray     # latitude of the plume centre [deg N]
    plume_lon: jnp.ndarray     # longitude of the plume centre [deg E]
    beta_a: jnp.ndarray        # beta-function parameters of the vertical profile
    beta_b: jnp.ndarray
    aod_spmx: jnp.ndarray      # 550 nm optical depth of the plume at its maximum
    aod_fmbg: jnp.ndarray      # 550 nm fine-mode background optical depth (Twomey effect)
    ssa550: jnp.ndarray        # single-scattering albedo at 550 nm
    asy550: jnp.ndarray        # asymmetry parameter at 550 nm
    angstrom: jnp.ndarray      # Angstrom exponent
    # --- per feature, (nfeatures, nplumes) ---
    sig_lat_w: jnp.ndarray     # widths [deg] west and east of the centre
    sig_lat_e: jnp.ndarray
    sig_lon_w: jnp.ndarray
    sig_lon_e: jnp.ndarray
    theta: jnp.ndarray         # rotation angle [rad]
    ftr_weight: jnp.ndarray    # feature weight
    # --- time ---
    year_weight: jnp.ndarray   # (nyears, nplumes), index 0 = 1850
    ann_cycle: jnp.ndarray     # (nfeatures, NTIMES, nplumes)


# ---------------------------------------------------------------------------------------
# Time weights (T6-T8)
# ---------------------------------------------------------------------------------------

def _time_weights(table: MACv2SPTable, iyear: int, iweek: int, stop_message: str):
    """``time_weight`` and ``time_weight_bg``, each (nfeatures, nplumes), for ICON's
    1-based year and week index (NWP :220-223, AES :224-227)."""
    if iweek > NTIMES or iweek < 1 or iyear > table.year_weight.shape[0] or iyear < 1:
        raise ValueError(f"{stop_message} (year index {iyear}, week index {iweek})")
    cycle = table.ann_cycle[:, iweek - 1, :]
    return table.year_weight[iyear - 1] * cycle, cycle


def nwp_set_time_weight(table: MACv2SPTable, date):
    """NWP: the year index from the calendar year, the week from (day of year - 1)."""
    year, day_of_year, days_in_year = (int(v) for v in date[:3])
    iyear = year - (_FIRST_YEAR - 1)
    iweek = 1 + math.floor(float(day_of_year - 1) / float(days_in_year) * NTIMES)
    return _time_weights(table, iyear, iweek,
                         "mo_bc_aeropt_splumes:set_time_weight: time index out of bounds")


def aes_year_fraction(date) -> float:
    """AES interface (:582-585): year + (day of year + seconds / 86400) / days in year.
    1 January 00:00 is year + 1/365, and any time on 31 December lies in the next year."""
    year, day_of_year, days_in_year, seconds_in_day = (int(v) for v in date)
    return float(year) + ((float(day_of_year) + float(seconds_in_day) / _SECONDS_PER_DAY)
                          / float(days_in_year))


def aes_set_time_weight(table: MACv2SPTable, year_fr: float):
    """AES: year and week index from the fractional year."""
    year_fr = float(year_fr)
    whole = math.floor(year_fr)
    iyear = whole - (_FIRST_YEAR - 1)
    iweek = math.floor((year_fr - whole) * NTIMES) + 1
    return _time_weights(table, iyear, iweek, "Time out of bounds in set_time_weight")


# ---------------------------------------------------------------------------------------
# Shared pieces (the same floating-point expression in both variants)
# ---------------------------------------------------------------------------------------

def _seqsum_from(init: float, x, axis: int):
    """Fortran ``s = init; DO i; s = s + x(i)`` along ``axis`` (``init + x(1)`` is executed)."""
    pad = [(0, 0)] * x.ndim
    pad[axis] = (1, 0)
    return seqsum(jnp.pad(x, pad, constant_values=init), axis)


def _feature_gaussians(table: MACv2SPTable, lon, lat):
    """``EXP(-(a lon'**2 + b lat'**2))`` of every feature: (ncol, nfeatures, nplumes).
    ``lon``, ``lat`` in degrees (T9-T11; NWP :337-352, AES :483-498)."""
    delta_lat = lat[:, None] - table.plume_lat
    delta_lon = lon[:, None] - table.plume_lon
    wrap = jnp.where(jnp.arange(table.plume_lon.shape[0]) == 0, _LON_WRAP_PLUME1_DEG, _LON_WRAP_DEG)
    delta_lon = jnp.where(jnp.abs(delta_lon) > wrap,
                          delta_lon - jnp.copysign(_FULL_CIRCLE_DEG, delta_lon), delta_lon)
    delta_lat, delta_lon = delta_lat[:, None, :], delta_lon[:, None, :]
    east = delta_lon > 0.0
    sig_lon = jnp.where(east, table.sig_lon_e, table.sig_lon_w)
    sig_lat = jnp.where(east, table.sig_lat_e, table.sig_lat_w)
    a_plume = 0.5 / (sig_lon * sig_lon)
    b_plume = 0.5 / (sig_lat * sig_lat)
    cos_theta, sin_theta = _cos(table.theta), _sin(table.theta)
    lon1 = cos_theta * delta_lon + sin_theta * delta_lat
    lat1 = -(sin_theta * delta_lon) + cos_theta * delta_lat
    return _exp(-(a_plume * (lon1 * lon1) + (b_plume * (lat1 * lat1))))


def _clipped_power(x, exponent, rel_width: float):
    """``x**exponent`` (T1) of a height already clipped to [0, 1].  ``rel_width > 0``: times a
    C1 ramp over ``0 < x < rel_width``, which removes the kink of the clip at ``x = 0`` and
    the infinite slope of the power there for an exponent below 1; exactly 0 at ``x = 0``.
    A NaN stays NaN, as in ICON."""
    if rel_width == 0:
        return _pow(x, exponent)
    clipped = x <= 0.0
    return jnp.where(clipped, 0.0, _pow(jnp.where(clipped, 1.0, x), exponent) * step_rel(x, 1.0, rel_width))


def _beta_profile(table: MACv2SPTable, eta, dz, config: MACv2SPConfig):
    """The unnormalised beta profile (ncol, nlev, nplumes) and its sum from the lowest
    level up, levels below the orography included (T1, T15; NWP :314-315, AES :343-344)."""
    eta = eta[..., None]
    prof = (_clipped_power(eta, table.beta_a - 1.0, config.sea_level_rel_width)
            * _clipped_power(1.0 - eta, table.beta_b - 1.0, config.plume_top_rel_width)) * dz[..., None]
    return prof, _seqsum_from(0.0, prof, 1)


def _above_orography(z, oro, rel_width: float):
    """``z >= oro`` (bool), or its weight: exactly 1 for ``z >= oro``, a C1 ramp to 0 below;
    0 for a NaN operand, as ICON's comparison."""
    if rel_width == 0:
        return z >= oro[:, None]
    return step_rel(z - oro[:, None] + rel_width * _PLUME_TOP_M, _PLUME_TOP_M, rel_width)


def _ratio_if_present(num, den, absent, width: float):
    """``num / den`` where ``den > TINY``, else ``absent`` (T19, T21); ``width > 0``: a C1
    blend over ``TINY < den < TINY + width``."""
    tiny = jnp.finfo(den.dtype).tiny
    present = den > tiny
    ratio = stable_div(num, jnp.where(present, den, 1.0))
    return if_(present if width == 0 else step_rel(den - tiny, 1.0, width), ratio, absent)


def _dnovrn(aod_550, aod_bg):
    """The Twomey ratio from the per-level, per-plume optical depths (ncol, nlev, nplumes);
    ICON sums with the plume loop outside and the level loop inside (T16, T17)."""
    def column(x, init):
        return _seqsum_from(init, jnp.moveaxis(x, 2, 1).reshape(x.shape[0], -1), 1)
    caod_sp, caod_bg = column(aod_550, 0.0), column(aod_bg, _CAOD_BG_0)
    return (_log((_CAOD_TO_NUMBER * (caod_sp + caod_bg)) + 1.0)
            / _log((_CAOD_TO_NUMBER * caod_bg) + 1.0))


def _pow4(x):
    """``x**4`` as gfortran lowers it: libgcc ``__powidf2(x, 4)`` = (x*x)*(x*x) (T3)."""
    x2 = x * x
    return x2 * x2


def _wavelength_profile(table: MACv2SPTable, lam, aod_550, config: MACv2SPConfig):
    """Optical depth, single-scattering albedo and asymmetry at ``lam`` [nm] from the
    550 nm optical depth per plume (T18, T19; NWP :432-465, AES :376-420).  ``lam`` is a
    scalar (ICON's argument) or an array of bands, which becomes a trailing axis (vote H12)."""
    lam = jnp.asarray(lam, dtype=aod_550.dtype)
    nplumes = aod_550.shape[-1]

    def per_plume(v):          # (nplumes,) -> (nplumes, 1, ..., 1) + lam.shape
        return jnp.reshape(v, (nplumes,) + (1,) * (aod_550.ndim - 1) + (1,) * lam.ndim) * jnp.ones_like(lam)

    lfactor = fmin_gf10(_LAMBDA_SSA_NM / lam, 1.0)
    ssa550 = per_plume(table.ssa550)
    ssa = (ssa550 * _pow4(lfactor)) / ((ssa550 * _pow4(lfactor)) + ((1.0 - ssa550) * lfactor))
    asy = per_plume(table.asy550) * jnp.sqrt(lfactor)
    aod_lmd = (jnp.reshape(jnp.moveaxis(aod_550, -1, 0), (nplumes,) + aod_550.shape[:-1] + (1,) * lam.ndim)
               * _exp(-per_plume(table.angstrom) * _log(lam / _LAMBDA_REF_NM)))
    asy_prof = _seqsum_from(0.0, aod_lmd * ssa * asy, 0)
    ssa_prof = _seqsum_from(0.0, aod_lmd * ssa, 0)
    aod_prof = _seqsum_from(0.0, aod_lmd, 0)
    asy_prof = _ratio_if_present(asy_prof, ssa_prof, 0.0, config.presence_width)
    ssa_prof = _ratio_if_present(ssa_prof, aod_prof, 1.0, config.presence_width)
    return aod_prof, ssa_prof, asy_prof


def _interface_geometry(lon_rad, lat_rad, zf, dz):
    """Degrees and bottom-up levels for the kernels (T20; NWP :562-574, AES :592-603)."""
    return lon_rad * constants.RAD_TO_DEG, lat_rad * constants.RAD_TO_DEG, zf[:, ::-1], dz[:, ::-1]


def _mix(aod, ssa, asy, sp_aod, sp_ssa, sp_asy, config: MACv2SPConfig):
    """Add the plume optics to the background (T21; NWP :620-635, AES :633-648)."""
    asy = asy * ssa * aod + sp_asy * sp_ssa * sp_aod
    ssa = ssa * aod + sp_ssa * sp_aod
    aod = aod + sp_aod
    asy = _ratio_if_present(asy, ssa, asy, config.presence_width)
    ssa = _ratio_if_present(ssa, aod, ssa, config.presence_width)
    return aod, ssa, asy


def _band_wavelength(sw_wv1, sw_wv2):
    """Wavelength [nm] at the central wavenumber [cm-1] of each band."""
    return _NM_PER_CM / (0.5 * (sw_wv1 + sw_wv2))


# ---------------------------------------------------------------------------------------
# NWP variant (mo_bc_aeropt_splumes.f90)
# ---------------------------------------------------------------------------------------

def nwp_sp_plume_profile_550(table: MACv2SPTable, time_weight, time_weight_bg, z, dz, oro, lon, lat,
                             config: MACv2SPConfig = MACv2SPConfig()):
    """550 nm optical depth per level and plume (ncol, nlev, nplumes) and ``dNovrN`` (ncol,).
    ``z`` [m above sea level], ``dz`` [m]: (ncol, nlev), index 0 = lowest level;
    ``oro`` [m], ``lon``, ``lat`` [deg]: (ncol,)."""
    eta = fmin_gf10(1.0, fmax_gf10(0.0, z / _PLUME_TOP_M))
    config = _validated(config)
    prof, beta_sum = _beta_profile(table, eta, dz, config)
    above = _above_orography(z, oro, config.orography_rel_width)
    prof = if_(above[..., None], stable_div(prof, beta_sum[:, None, :]), 0.0)
    gauss = _feature_gaussians(table, lon, lat)
    f_an = (time_weight * table.ftr_weight) * gauss
    f_bg = (time_weight_bg * table.ftr_weight) * gauss
    cw_an = f_an[:, 0] * table.aod_spmx + f_an[:, 1] * table.aod_spmx
    cw_bg = f_bg[:, 0] * table.aod_fmbg + f_bg[:, 1] * table.aod_fmbg
    aod_550 = prof * cw_an[:, None, :]
    return aod_550, _dnovrn(aod_550, prof * cw_bg[:, None, :])


def nwp_sp_aop_profile_wavelength(table: MACv2SPTable, lam, aod_550, config: MACv2SPConfig = MACv2SPConfig()):
    """``(aod_prof, ssa_prof, asy_prof)`` at wavelength ``lam`` [nm], each (ncol, nlev)
    (plus a trailing band axis if ``lam`` is an array)."""
    return _wavelength_profile(table, lam, aod_550, _validated(config))


def nwp_add_bc_aeropt_splumes(table: MACv2SPTable, date, lon_rad, lat_rad, zf, dz, z_sfc,
                              sw_wv1, sw_wv2, aod_sw_vr, ssa_sw_vr, asy_sw_vr,
                              config: MACv2SPConfig = MACv2SPConfig()):
    """Add the plumes to the shortwave aerosol optics ``(ncol, nlev, nbands)`` (index 0 =
    lowest level); returns ``(aod, ssa, asy)``, unchanged for ``year <= 1850``.
    ``zf``, ``dz`` (ncol, nlev) top-down; ``lon_rad``, ``lat_rad`` [rad]; band limits [cm-1]."""
    if int(date[0]) <= _NO_PLUME_YEAR:
        return aod_sw_vr, ssa_sw_vr, asy_sw_vr
    time_weight, time_weight_bg = nwp_set_time_weight(table, date)
    lon, lat, z_vr, dz_vr = _interface_geometry(lon_rad, lat_rad, zf, dz)
    aod_550, _ = nwp_sp_plume_profile_550(table, time_weight, time_weight_bg, z_vr, dz_vr, z_sfc, lon, lat,
                                          config)
    sp = nwp_sp_aop_profile_wavelength(table, _band_wavelength(sw_wv1, sw_wv2), aod_550, config)
    return _mix(aod_sw_vr, ssa_sw_vr, asy_sw_vr, *sp, config)


def nwp_cloud_num_limits(x_cdnc, x_cdnc_ref, config: MACv2SPConfig = MACv2SPConfig()):
    """``x_cdnc / x_cdnc_ref`` with the floor 1e-6 on the reference and the limits 0.1 and 3
    (T22; NWP :773-774)."""
    width = _validated(config).limiter_rel_width
    if width == 0:
        cloud_num_fac = x_cdnc / fmax_gf10(x_cdnc_ref, _CDNC_REF_FLOOR)
        return fmin_gf10(_CDNC_FAC_MAX, fmax_gf10(cloud_num_fac, _CDNC_FAC_MIN))
    cloud_num_fac = stable_div(x_cdnc, max_rel(x_cdnc_ref, _CDNC_REF_FLOOR, width))
    return min_rel(max_rel(cloud_num_fac, _CDNC_FAC_MIN, width), _CDNC_FAC_MAX, width)


def nwp_cloud_num_scaling_factor(table: MACv2SPTable, date_ref, date_local, lon_rad, lat_rad,
                                 zf, dz, z_sfc, config: MACv2SPConfig = MACv2SPConfig()):
    """Scaling factor (ncol,) of the droplet number: ``dNovrN`` of ``date_local`` over that
    of ``date_ref``, limited by :func:`nwp_cloud_num_limits`.  No year test."""
    lon, lat, z_vr, dz_vr = _interface_geometry(lon_rad, lat_rad, zf, dz)

    def dnovrn(date):
        weights = nwp_set_time_weight(table, date)
        return nwp_sp_plume_profile_550(table, *weights, z_vr, dz_vr, z_sfc, lon, lat, config)[1]

    return nwp_cloud_num_limits(dnovrn(date_local), dnovrn(date_ref), config)


# ---------------------------------------------------------------------------------------
# AES variant (mo_bc_aeropt_splumes_opt.f90)
# ---------------------------------------------------------------------------------------

def aes_precalc_sp_aop_profile(table: MACv2SPTable, lon, lat):
    """Geometry factors ``(f1, f2, f3, f4)``, each (ncol, nplumes): feature weight times
    Gaussian (T13).  ``f3``, ``f4`` are ICON's copies of ``f1``, ``f2`` for the background."""
    f = table.ftr_weight * _feature_gaussians(table, lon, lat)
    return f[:, 0], f[:, 1], f[:, 0], f[:, 1]


def aes_sp_aop_profile(table: MACv2SPTable, lam, oro, time_weight, time_weight_bg,
                       f1, f2, f3, f4, z, dz, config: MACv2SPConfig = MACv2SPConfig()):
    """``(dNovrN, aod_prof, ssa_prof, asy_prof)`` at wavelength ``lam`` [nm]; arguments as
    in :func:`nwp_sp_plume_profile_550`, the time weights from :func:`aes_set_time_weight`
    (ICON's routine takes the fractional year and looks them up itself, vote H5)."""
    config = _validated(config)
    z_beta = as_weight(_above_orography(z, oro, config.orography_rel_width), z.dtype)
    eta = fmax_gf10(0.0, fmin_gf10(1.0, z / _PLUME_TOP_M))
    prof, beta_sum = _beta_profile(table, eta, dz, config)
    prof = stable_div(prof, beta_sum[:, None, :]) * z_beta[..., None]
    cw_an = (time_weight[0] * f1) * table.aod_spmx + (time_weight[1] * f2) * table.aod_spmx
    cw_bg = (time_weight_bg[0] * f3) * table.aod_fmbg + (time_weight_bg[1] * f4) * table.aod_fmbg
    aod_550 = prof * cw_an[:, None, :]
    return (_dnovrn(aod_550, prof * cw_bg[:, None, :]), *_wavelength_profile(table, lam, aod_550, config))


def aes_add_bc_aeropt_splumes_opt(table: MACv2SPTable, date, lon_rad, lat_rad, zf, dz, z_sfc,
                                  sw_wv1, sw_wv2, aod_sw_vr, ssa_sw_vr, asy_sw_vr, f=None,
                                  config: MACv2SPConfig = MACv2SPConfig()):
    """AES interface: returns ``(aod, ssa, asy, x_cdnc, f)``.  ``f`` are the geometry
    factors of :func:`aes_precalc_sp_aop_profile`: computed when ``None``, otherwise used
    as given (ICON keeps them in model memory).  For ``year <= 1850`` the optics are
    returned unchanged and ``x_cdnc`` is ``None`` (ICON leaves it undefined)."""
    if int(date[0]) <= _NO_PLUME_YEAR:
        return aod_sw_vr, ssa_sw_vr, asy_sw_vr, None, f
    time_weight, time_weight_bg = aes_set_time_weight(table, aes_year_fraction(date))
    lon, lat, z_vr, dz_vr = _interface_geometry(lon_rad, lat_rad, zf, dz)
    if f is None:
        f = aes_precalc_sp_aop_profile(table, lon, lat)
    x_cdnc, *sp = aes_sp_aop_profile(table, _band_wavelength(sw_wv1, sw_wv2), z_sfc, time_weight,
                                     time_weight_bg, *f, z_vr, dz_vr, config)
    return (*_mix(aod_sw_vr, ssa_sw_vr, asy_sw_vr, *sp, config), x_cdnc, f)
