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
* :func:`icon_storm_relative_helicity` has no storm motion without wind shear: it is NaN (0/0) there;
* the pieces of the humidity fit in :func:`icon_visibility` (variants 1, 2) do not join: it jumps at 40 and 98.2 % humidity.

HARD FORM ONLY so far: this is ICON's arithmetic and evaluation order, not yet the differentiable default of CLAUDE.md RULE 5.
Bit for bit ICON on the banked columns with glibc's ``exp``, ``log``, ``sin``, ``asin`` and ``pow`` and the XLA flags of
the comparison.  Oracle, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_opt_diag_wind_thermo/RULES.md``.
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
from legoesm.atmosphere.physics.icon_nwp_util_phys import inversion_height_index
from legoesm.atmosphere.physics.microphysics.icon_switches import fmax_gf10, fmin_gf10

from legoesm import constants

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
# --- lapse rate (:5715) ---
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
_VIS_RH_MIN = 1.0                                      # [km]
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
    """ICON's namelist settings of these diagnostics, with ICON's defaults (``mo_nwp_tuning_nml.f90:566-567, 617``)."""
    itype_satpres: int = 1            # saturation coefficients: 1 = DWD, 2 = IFS
    itune_ceiling_diag: int = 1       # 1 = first layer with cover > 1/2; 2 = cover accumulated upwards with overlap
    itune_vis_diag: int = 1           # 1 = first version; 2 = other day-night factor; 3 = 2 with another humidity fit
    tune_dursun_scaling: float = 1.0  # factor on the direct irradiance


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


def _lowest(hit, x, none):
    """``x`` at the lowest level where ``hit`` holds, ``none`` without one."""
    k = hit.shape[-1] - 1 - jnp.argmax(hit[..., ::-1], axis=-1)
    return jnp.where(jnp.any(hit, axis=-1), _at(x, k), none)


def _larger_magnitude(new, old):
    """ICON's MERGE of the cell tracks: the old value stays if both magnitudes are equal."""
    return jnp.where(jnp.abs(new) > jnp.abs(old), new, old)


# ------------------------------------------------------------------------------------------ convection
def icon_omega(w, rho):
    """Pressure vertical velocity [Pa/s], positive downward: ``-rho g w`` on full levels."""
    return -(rho * _GRAV * _to_full(w))


def icon_lpi_column(temp, w, dz, qc, qr, qi, qs, qg, qh=None, qgl=None, qhl=None, *, kstart: int):
    """Lightning potential index [J/kg] of the column, and whether it has an updraft of 0.5 m/s, both between -20 and 0 C.

    ``qg``: graupel, always needed (ICON stops the run without it).  ``qh``: hail, added to it (two-moment schemes).  ``qgl`` and
    ``qhl``: liquid water on graupel and on hail (ICON's scheme 7), both or none.  ``dz``: layer thickness [m].  ``qc + qr`` must
    not be negative; the ice species may be."""
    if (qgl is None) != (qhl is None):
        raise ValueError("give both qgl and qhl, or none")
    layer = _from(kstart, temp.shape[-1]) & (temp <= _TMELT) & (temp >= _TMELT - _LPI_DEPTH_K)
    w_c = _to_full(w)
    q_liquid = qc + qr
    q_i, q_s = fmax_gf10(0.0, qi), fmax_gf10(0.0, qs)
    q_g = fmax_gf10(0.0, qg if qh is None else qg + qh)
    if qgl is not None:
        q_g = q_g + qgl + qhl

    def overlap(a, b):
        return jnp.sqrt(a * b) / fmax_gf10(a + b, _Q_SUM_MIN)

    q_solid = q_g * (overlap(q_i, q_g) + overlap(q_s, q_g))
    charge = 2.0 * jnp.sqrt(q_liquid * q_solid) / fmax_gf10(q_liquid + q_solid, _Q_SUM_MIN)
    updraft = w_c >= _LPI_W_MIN
    graupel = fmax_gf10(0.0, fmin_gf10((q_g - _LPI_QG_LOW) * (1.0 / (_LPI_QG_HIGH - _LPI_QG_LOW)), 1.0))
    energy = jnp.where(layer & updraft, w_c * w_c * charge * dz * graupel, 0.0)
    terms = jnp.moveaxis(jnp.stack([energy, jnp.where(layer, dz, 0.0)]), -1, 0)
    (energy, depth), _ = jax.lax.scan(lambda total, x: (total + x, None), jnp.zeros_like(terms[0]), terms)     # top down
    deep = depth > _LPI_DEPTH_MIN
    return jnp.where(deep, energy / jnp.where(deep, depth, 1.0), 0.0), jnp.any(layer & updraft, axis=-1)


def icon_lpi_environment(lpi, updraft_fraction):
    """The index of cells in growing storms: 0 where less than half of the neighbouring cells have an updraft.
    ``updraft_fraction``: mean of the second result of :func:`icon_lpi_column` over the neighbourhood."""
    return jnp.where(updraft_fraction < _LPI_FRACTION_MIN, 0.0, lpi)


def icon_ceiling(clc, z_mc, z_sfc, kstart: int, config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Height above sea level [m] of the lowest cloud base with a cover above 1/2.  Without one: the height of the top level
    (variant 1), 16 km above ground (variant 2, as in observations)."""
    levels = _from(kstart, clc.shape[-1])
    if config.itune_ceiling_diag == 1:
        return _lowest(levels & (clc > _CLC_BASE), z_mc, z_mc[..., 0])
    if config.itune_ceiling_diag != 2:
        raise ValueError(f"IconWindThermoDiagConfig.itune_ceiling_diag must be 1 or 2, got {config.itune_ceiling_diag!r}")
    # alpha: 1 = the layer overlaps the ones below as much as possible, 0 = at random
    alpha = fmin_gf10(_exp(-(z_mc[..., :-1] - z_mc[..., 1:]) / _CLC_DECORRELATION),
                      clc[..., 1:] / fmax_gf10(clc[..., :-1], _CLC_EPS))

    def add_layer(below, layer):
        cover, a = layer
        largest, random = fmax_gf10(cover, below), cover + below - cover * below
        total = a * largest + (1.0 - a) * random
        return total, total

    lowest = fmax_gf10(clc[..., -1], 0.0)
    _, above = jax.lax.scan(add_layer, lowest, (jnp.moveaxis(clc[..., :-1], -1, 0), jnp.moveaxis(alpha, -1, 0)), reverse=True)
    total = jnp.concatenate([jnp.moveaxis(above, 0, -1), lowest[..., None]], axis=-1)
    return _lowest(levels & (total > _CLC_BASE), z_mc, z_sfc + _NO_CEILING)


def icon_shallow_convection_height(z_mc, k, ktype):
    """Height above sea level [m] of level ``k``, the base or the top of the convection, where it is shallow
    (``ktype`` 2); 0 elsewhere."""
    shallow = ktype == _KTYPE_SHALLOW
    return jnp.where(shallow, _at(z_mc, jnp.where(shallow, k, 0)), 0.0)


# ------------------------------------------------------------------------------------------ cell tracks
def icon_updraft_helicity_max(z_ifc, w, vor, z_low: float, z_high: float, uh_max):
    """Updraft helicity [m2/s2], the integral of w times vorticity where w > 0, or ``uh_max`` if that is as large in magnitude.
    Heights above sea level; a layer from 500 m on is moved up as a whole to start at least 500 m above ground."""
    ground = z_ifc[..., -1]
    bottom = fmax_gf10(ground if z_low < _UH_LIFT else ground + _UH_LIFT, z_low)
    top = bottom + z_high - z_low
    helicity = icon_vertical_integral(z_ifc, fmax_gf10(_to_full(w), 0.0) * vor, bottom[..., None], top[..., None], False)
    return _larger_magnitude(helicity, uh_max)


def icon_vorticity_ctmax(z_ifc, vor, vorw_ctmax):
    """Mean vorticity [1/s] from the ground to 3000 m above sea level, at least 1500 m deep, or ``vorw_ctmax`` if that is as
    large in magnitude."""
    ground = z_ifc[..., -1]
    top = fmax_gf10(_VORW_TOP_MSL, ground + _VORW_DEPTH)
    mean = icon_vertical_integral(z_ifc, vor, ground[..., None], top[..., None], False) / (top - ground)
    return _larger_magnitude(mean, vorw_ctmax)


def icon_w_ctmax(z_mc, w, w_ctmax):
    """Largest w [m/s] at the upper edges of the layers whose centre is not above 10 km (sea level), or ``w_ctmax``."""
    def larger(old, level):
        low, w_k = level
        return jnp.where(low, fmax_gf10(old, w_k), old), None

    first = jnp.broadcast_to(jnp.asarray(w_ctmax, w.dtype), w.shape[:-1])
    return jax.lax.scan(larger, first, (jnp.moveaxis(z_mc <= _W_CTMAX_TOP, -1, 0), jnp.moveaxis(w[..., :-1], -1, 0)))[0]


def icon_updraft_duration(w, wdur, updraft, wdur_neighbors, updraft_neighbors, dt: float):
    """Duration [s] of an updraft of at least 10 m/s in the cell or handed on by a neighbour, and whether the cell has one now.

    ``wdur``, ``updraft``: this function's results of the step before; ``*_neighbors`` ``(..., 3)``: the same of the three
    neighbouring cells.  The duration goes on for one step after the updraft; ICON adds whole seconds of ``dt``."""
    now = jnp.any(w[..., :-1] >= _W_UPDRAFT, axis=-1)
    active = now | updraft | jnp.any(updraft_neighbors, axis=-1)
    longest = jnp.maximum(wdur, jnp.max(wdur_neighbors, axis=-1))
    return jnp.where(active, longest + float(math.trunc(dt)), 0.0), now


# ------------------------------------------------------------------------------------------ sunshine
def icon_sunshine_duration(dursun, dursun_m, dursun_r, sw_net_sfc, sw_up_sfc, sw_down_diffuse_sfc, cosmu0, p_lowest, twater, dt: float,
                           solar_constant: float, threshold: float, threshold_width: float,
                           config: IconWindThermoDiagConfig = IconWindThermoDiagConfig()):
    """Sunshine duration [s], the duration under a clear sky [s], and their ratio [%], each after one more step of ``dt`` seconds.

    The sun shines where the direct irradiance on a plane facing it exceeds ``threshold`` [W/m2]; within half a
    ``threshold_width`` it counts in part.  ICON uses 120 and 0.01 W/m2 (WMO) or 200 and 60 (MeteoSwiss).  Fluxes [W/m2]:
    ``sw_net_sfc`` and ``sw_down_diffuse_sfc`` are positive downward, ``sw_up_sfc`` (reflected) positive upward.  ``p_lowest`` [Pa]:
    pressure of the lowest level; ``twater`` [kg/m2]: total column water."""
    edge = 0.5 * math.pi

    def shine(total, irradiance):
        x = (irradiance - threshold) / (threshold_width / math.pi)
        return jnp.where(x > edge, total + dt, jnp.where(x > -edge, total + dt * 0.5 * (_sin(x) + 1.0), total))

    up = cosmu0 > _COSMU0_DARK
    direct = (sw_net_sfc + sw_up_sfc - sw_down_diffuse_sfc) * config.tune_dursun_scaling / jnp.where(up, cosmu0, 1.0)
    dursun = jnp.where(up, shine(dursun, direct), dursun)

    sine = _sin(fmax_gf10(0.0, _asin(cosmu0)))
    day = (sw_net_sfc > _SUN_FLUX_MIN) & (sine > _SUN_SIN_MIN)
    sine = jnp.where(day, sine, 1.0)
    clear = solar_constant * _CS_FACTOR * _exp(-(_CS_AIR * p_lowest / _PA_PER_KPA / _CS_TURBIDITY / sine)
                                               - _CS_WATER * _pow(twater / sine, _CS_WATER_EXP))
    dursun_m = shine(dursun_m, jnp.where(day, clear, 0.0))

    sunny = dursun_m > 0.0
    dursun_r = jnp.where(sunny, _PERCENT * dursun / jnp.where(sunny, dursun_m, 1.0), dursun_r)
    return dursun, dursun_m, fmin_gf10(_PERCENT, fmax_gf10(dursun_r, 0.0))


# ------------------------------------------------------------------------------------------ wind and temperature profiles
def icon_wind_shear(z_mc, z_sfc, wind, heights: Sequence[float]):
    """One wind component [m/s] at ``heights`` [m above ground] minus that of the lowest level, ``(..., len(heights))``.
    0 below the lowest level and from the top level on."""
    agl = z_mc - jnp.asarray(z_sfc)[..., None]
    upper, lower = agl[..., :-1], agl[..., 1:]
    slope = (wind[..., :-1] - wind[..., 1:]) / (upper - lower)

    def at(height):
        z = fmax_gf10(agl[..., -1:], height)
        return _lowest((lower <= z) & (z < upper), wind[..., 1:] + slope * (z - lower) - wind[..., -1:], 0.0)

    return jnp.stack([at(h) for h in heights], axis=-1)


def icon_lapse_rate(temp, pres, z_mc, p_upper: float, p_lower: float):
    """Temperature gradient dT/dz [K/m] between two pressures [Pa], each at most that of the third-lowest level.
    0 where both are the same height or one lies above the model top, and for a column of three levels."""
    if pres.shape[-1] < 4:
        return jnp.zeros_like(pres[..., 0])
    p_above, p_below = pres[..., :-3], pres[..., 1:-2]
    z_above, z_below = z_mc[..., :-3], z_mc[..., 1:-2]
    t_above, t_below = temp[..., :-3], temp[..., 1:-2]
    log_above, log_below = _log(p_above), _log(p_below)

    def at(p):
        p = fmin_gf10(p, pres[..., -3:-2])
        layer = (p_above < p) & (p <= p_below)
        z = z_above + (z_below - z_above) / (log_below - log_above) * (_log(p) - log_above)
        t = t_above + (t_below - t_above) / (z_below - z_above) * (z - z_above)
        return _lowest(layer, z, jnp.nan), _lowest(layer, t, jnp.nan)

    (z_u, t_u), (z_l, t_l) = at(p_upper), at(p_lower)
    apart = jnp.abs(z_u - z_l) >= _DZ_LAPSE_MIN           # false for a NaN: a pressure that was not found
    return jnp.where(apart, (t_u - t_l) / jnp.where(apart, z_u - z_l, 1.0), 0.0)


def icon_storm_relative_helicity(z_ifc, z_mc, u, v, z_top: Sequence[float], z_mean_wind: float, z_shear_low: float,
                                 z_shear_high: float, dz_shear: float):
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
    speed = jnp.sqrt(u_shear * u_shear + v_shear * v_shear)
    u_storm = mean(u, 0.0, z_mean_wind) + _BUNKERS_SPEED * v_shear / speed
    v_storm = mean(v, 0.0, z_mean_wind) - _BUNKERS_SPEED * u_shear / speed
    layer = ((v - v_storm[..., None]) * across(u) - (u - u_storm[..., None]) * across(v)) / across(z_mc)
    return jnp.stack([icon_vertical_integral(z_ifc, layer, 0.0, z, True) for z in z_top], axis=-1)


# ------------------------------------------------------------------------------------------ visibility, inversion
def _haze_visibility(rh, theta_v, k950, variant):
    """Visibility [km] through humid air from the relative humidity [%] of the lowest levels."""
    r = fmax_gf10(rh[..., -1], rh[..., -2])
    if variant == 3:
        r = _PER_PERCENT * r
        a, b, c, d = _VIS_FIT_3
        inversion = _VIS_THETA_INV / fmax_gf10(_VIS_THETA_INV, _at(theta_v, k950) - theta_v[..., -3])
        return (a - b * r + c * (r * r) - d * (r * (r * r))) * inversion
    square = r * r
    a, b, c, d, e, f = _VIS_FIT_MID
    middle = a * (r * (square * square)) - b * (square * square) + c * (r * square) - d * square + e * r - f
    low = _VIS_FIT_LOW[0] - _VIS_FIT_LOW[1] * r
    high = -_VIS_FIT_HIGH[0] * r + _VIS_FIT_HIGH[1]
    return jnp.where(r <= _VIS_RH_LOW, low, jnp.where(r <= _VIS_RH_HIGH, middle, high)) / _M_PER_KM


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
    low = slice(-_VIS_LEVELS, None)
    t, p, q, cloud, ice, density = (x[..., low] for x in (temp, pres, qv, qc, qi, rho))
    e_sat = icon_esat_water(t, IconCapeParcelConfig(itype_satpres=config.itype_satpres))
    rh = _PERCENT * fmin_gf10(1.0, p * q / (_RDV + _O_M_RDV * q) / e_sat)
    if qc_grid is not None:
        cloud = fmax_gf10(cloud - qr[..., low], qc_grid[..., low])
        ice = fmax_gf10(ice - qs[..., low], qi_grid[..., low])
        if qg is not None:
            ice = fmax_gf10(ice - qg[..., low], qi_grid[..., low])

    haze = fmax_gf10(_haze_visibility(rh, theta_v, k950, variant), _VIS_RH_MIN)
    du, dv = u[..., -3] - u[..., -1], v[..., -3] - v[..., -1]
    windy = fmin_gf10(1.0, fmax_gf10(0.0, (jnp.sqrt(du * du + dv * dv) - _VIS_SHEAR_MIN) / _VIS_SHEAR_RANGE))
    haze = jnp.where(haze < _VIS_SHEAR_TOP, haze + (_VIS_SHEAR_TOP - haze) * windy, haze)

    def concentration(x):
        """Largest mass concentration [g/m3] of the lowest levels, not negative."""
        c, largest = x * density * _G_PER_KG, 0.0
        for k in range(_VIS_LEVELS):
            largest = fmax_gf10(largest, c[..., k])
        return largest

    melting = fmin_gf10(1.0, fmax_gf10(temp[..., -1] - _T_SNOW_DRY, 0.0))
    extinction = (_EXT_CLOUD * _pow(concentration(cloud), _EXP_CLOUD) + _EXT_ICE * concentration(ice)
                  + _EXT_RAIN * _pow(concentration(qr[..., low]), _EXP_PRECIP)
                  + (_EXT_SNOW_DRY * (1.0 - melting) + _EXT_SNOW_WET * melting) * concentration(qs[..., low]))
    if qg is not None:
        extinction = extinction + _EXT_GRAUPEL * _pow(concentration(qg[..., low]), _EXP_PRECIP)
    day = fmin_gf10(_LOG_CONTRAST / (extinction + _EXT_MIN), _VIS_MAX)
    if variant == 1:
        night = _NIGHT_FACTOR * _pow(day / _KM_PER_MILE, _NIGHT_EXP) * _KM_PER_MILE
    else:
        night = day * fmin_gf10(_NIGHT_MAX, fmax_gf10(_NIGHT_MIN, _pow(day / _NIGHT_REF, _NIGHT_REF_EXP)))
    sun = fmin_gf10(_COSMU0_DAY, fmax_gf10(cosmu0, 0.0)) / _COSMU0_DAY
    return fmin_gf10(sun * day + (1.0 - sun) * night, haze) * _M_PER_KM


def icon_inversion_height(z_mc, z_ifc, qc, temp, exner, kstart: int):
    """Heights above sea level [m] of the lowest inversion and of the base of its entrainment zone, the upper edges of the
    levels of :func:`~legoesm.atmosphere.physics.icon_nwp_util_phys.inversion_height_index`; :data:`NO_INVERSION` without one.
    Arrays ``(ncol, nlev)`` with at least four levels, ``kstart`` at most ``nlev - 4``; ``qc`` is the grid-scale cloud water."""
    nlev = z_mc.shape[-1]
    inversion, base = inversion_height_index(z_mc, z_ifc[..., -1], qc, temp, exner, jktop=kstart + 1)    # 1-based
    found = inversion < nlev
    return tuple(jnp.where(found, _at(z_ifc, k - 1), NO_INVERSION) for k in (inversion, base))
