"""ICON 2026.10 hail growth model HAILCAST (``src/diagnostics/atmosphere/mo_diag_hailcast.f90``).

Output diagnostic, nothing feeds back on the model state: five hail embryos per column start where the air has 265.155 K (1, 2)
or 260.155 K (3 to 5), grow for as long as they stay in the updraught, and melt below the cloud (Adams-Selin and Ziegler 2016,
MWR 144, 4919-4939).  :func:`icon_hailcast` returns the largest diameter of each embryo so far [mm]; the six growth routines
have one function each: :func:`terminal_velocity` (``TERMINL`` :572), :func:`vapour_density_difference` (``VAPORCLOSE`` :628),
:func:`mass_growth` (``MASSAGR`` :676), :func:`heat_budget` (``HEATBUD`` :895), :func:`shed_water` (``BREAKUP`` :1002),
:func:`melt_below_cloud` (``MELT`` :1030).

Arrays are ``(..., nlev)``, half levels ``(..., nlev + 1)``, embryos ``(..., 5)``; level 0 is the model top, heights and the
velocity of the stone are positive upward.  This is ICON's hard form.  An embryo whose temperature no two neighbouring levels
enclose has no start level: ICON then reads variables it never set.  Here it starts at the level that has the temperature, and
gives no hail if there is none (votes H4, H13).

Oracle, translation rules and evidence: ``.physics-validator/icon_oracle/nwp_hailcast/RULES.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm.atmosphere.physics.microphysics.icon_switches import fmin_gf10

from legoesm import constants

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
_RIME_COLD = (0.30, 0.44)
_RIME_WARM = (-0.03115, 1.7030, 0.9116, 0.1224)
_G_CM3 = 1000.0              # [kg/m3] per g/cm3
_RHO_MIN, _RHO_MAX, _RHO_NONE, _RHO_CLOUD_ICE = 100.0, 900.0, 500.0, 700.0       # [kg/m3]
# --- HEATBUD: heats in cal/g and cal/(g K), conductivity (:925-985) ---
_ALF_CAL, _ALV_CAL, _ALS_CAL, _CI, _CW = 79.7, 597.3, 677.0, 0.5, 1.0
_AK = (5.8, 0.0184, 1.0e-5)
_T_WEIGHTS = (0.6, 0.2, 0.2)
_TDIFF_WET, _FW_DRY = 1.0e-6, 1.0e-6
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
    """What ICON's namelist sets (``mo_io_nml.f90:242``)."""
    wdur_min_s: float = 900.0    # shortest updraught time for which the stones are computed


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
    base: jax.Array          # level of the cloud base
    base_height: jax.Array   # above sea level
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
def terminal_velocity(densa, dense, d, tc):
    """Fall speed [m/s] of a stone of density ``dense`` and diameter ``d`` in air of density ``densa`` and temperature ``tc``."""
    gmass = (dense * _PI * _pow(d, 3.0)) / 6.0
    anu = _ANU0 * (_T0 + _T_SUTH) / (tc + _T_SUTH) * _pow(tc / _T0, _P_SUTH)
    gx = (_EIGHT * gmass * _GRAV * densa) / (_PI * (anu * anu))
    x = _log10(gx)
    a, b = _FIT_X1, _FIT_X2
    slow = _pow(_TEN, a[0] + a[1] * x - a[2] * _pow(x, 2.0))
    middle = _pow(_TEN, b[0] + b[1] * x - b[2] * _pow(x, 2.0) + b[3] * _pow(x, 3.0))
    fast = _FIT_X3[0] * _pow(gx, _FIT_X3[1])
    re = jnp.where(gx < _X1, slow, jnp.where(gx < _X2, middle, jnp.where(gx < _X3, fast, _pow(gx / _DRAG, 0.5))))
    return anu * re / (d * densa)


def vapour_density_difference(ts, tc, wet):
    """Saturation vapour density [kg/m3] over the stone (water if ``wet``, else ice) minus that over ice in the air."""
    ratio = 1.0 / _T0
    stone = _E0 * _exp(jnp.where(wet, _ALV / _RV, _ALS / _RV) * (ratio - 1.0 / ts))
    air = _E0 * _exp(_ALS / _RV * (ratio - 1.0 / tc))
    return stone / (_RV * ts) - air / (_RV * tc)


def _ventilation(re, x):
    """Ventilation coefficient from the Reynolds number and ``x`` = cube root of Sc or Pr times its square root."""
    return jnp.where(re < _RE1, _VENT1[0] + _VENT1[1] * x, jnp.where(re < _RE2, _VENT2 * x, (_VENT3[0] + _VENT3[1] * re) * x))


def _impact_velocity(re, ns, vt):
    """Speed at which cloud drops of Stokes number ``ns`` hit the stone [m/s] (Rasmussen and Heymsfield 1985)."""
    x = jnp.where(ns < _NS_LOG_MIN, 0.0, _log10(ns))
    x2, x3, x4 = (_pow(x, n) for n in (2.0, 3.0, 4.0))
    out = None
    for re_min, ns_min, c, fast in _IMPACT:
        v = jnp.where(ns < ns_min, 0.0, jnp.where(ns <= _NS_MAX, (c[0] + c[1] * x + c[2] * x2 + c[3] * x3 + c[4] * x4) * vt, fast * vt))
        out = v if out is None else jnp.where(re > re_min, v, out)
    return out


def _rime_density(xw, vt, anu, d, re, ts):
    """Density of the layer that cloud drops form on a dry stone [kg/m3] (Heymsfield and Pflaum 1985)."""
    dc = _pow(_DROP[0] * xw / _DROP[1], _THIRD_8) * _DROP[2]
    ns = 2.0 * vt * _STOKES[0] * _pow(dc * _STOKES[1], 2.0) / (_STOKES[2] * anu * d * _STOKES[3])
    tsc = ts - _T0
    a = -(dc * _impact_velocity(re, ns, vt) / fmin_gf10(tsc, _TSC_MAX))
    cold = _RIME_COLD[0] * _pow(a, _RIME_COLD[1])
    c = _RIME_WARM
    warm = _exp(c[0] - c[1] * a + c[2] * _pow(a, 2.0) - c[3] * _pow(a, 3.0))
    rho = jnp.where((tsc <= _TSC_COLD) | (a >= _A_WARM), cold, warm) * _G_CM3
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


def mass_growth(*, d, tc, ts, p, dense, densa, fw, vt, xw, xi, dt, wet, delrw) -> MassGrowth:
    """Mass a stone collects in ``dt`` seconds from cloud water ``xw``, ice ``xi`` [kg/m3] and vapour, and its new size."""
    di = _D0 * _pow(tc / _T0, _P_DIFF) * (_PREF / p)
    ei = jnp.where(tc >= _T0, 1.0, jnp.where(tc >= _T_ICE_STICKS, 1.0 - ((_T0 - ts) / _ICE_STICKS_RANGE), 0.0))
    anu = _ANU_CGS * (_ANU_T / (tc + _T_SUTH)) * _pow(tc / _T0, _P_SUTH)
    re = d * vt * (densa * _KG_TO_G * _M3_TO_CM3) / anu
    ae = _ventilation(re, _SC3 * _pow(re, 0.5))
    gm1 = _PI / 6.0 * _pow(d, 3.0) * dense
    gmw1 = fw * gm1
    gmi1 = gm1 - gmw1
    swept = _PI / 4.0 * _pow(d, 2.0) * vt
    gmw = gmw1 + dt * (swept * xw)
    gmi = gmi1 + dt * (swept * xi * ei)
    dgmw, dgmi = gmw - gmw1, gmi - gmi1
    dgmv = dt * 2.0 * _PI * d * ae * di * delrw
    dgmv = jnp.where(dgmv < 0.0, 0.0, dgmv)

    # wet growth: water soaks into the stone first, up to 900 kg/m3
    volume = gm1 / dense
    room = _RHO_MAX * volume - gm1
    soaked = jnp.where(dgmw > room, room, dgmw)
    gm = jnp.where(wet, gm1 + soaked, gm1)
    dense = jnp.where(wet, gm / volume, dense)
    outer = jnp.where(wet, dgmw - soaked, dgmw)

    rime = jnp.where((dgmw > 0.0) | (dgmv > 0.0), _rime_density(xw, vt, anu, d, re, ts), _RHO_NONE)
    from_water = (outer + dgmv) / jnp.where(wet, _RHO_MAX, rime)
    from_ice = dgmi / jnp.where(wet, _RHO_MAX, _RHO_CLOUD_ICE)
    layer = jnp.where(dgmi <= 0.0, from_water, jnp.where(dgmw <= 0.0, from_ice, from_ice + from_water))
    dense = (gm + dgmi + dgmv + outer) / (layer + gm / dense)
    gm = gm + dgmi + outer + dgmv
    return MassGrowth(_pow((6.0 * gm) / (_PI * dense), _THIRD_8), dense, gm, gm1, gmw, gmi, dgmw + dgmi + dgmv, dgmw, dgmi, dgmv,
                      di, anu, re, ae)


def heat_budget(*, ts, ts1, ts2, fw, tc, delrw, d, gm1, gm, dgm, dgmw, dgmi, di, re, ae, dt, wet):
    """New temperature of a dry stone, or new water fraction of a wet one, and the regime: ``(ts, fw, wet)``.  ICON's
    argument ``DENSA`` is left out: nothing uses it."""
    tsc, tcc = ts - _T0, tc - _T0
    delrwc = delrw * _KG_TO_G * _M3_TO_CM3
    ak = (_AK[0] + _AK[1] * tcc) * _AK[2]
    ah = _ventilation(re, _PR3 * _pow(re, 0.5))
    collected = dgmw / dt * (_ALF_CAL + _CW * tcc)
    ice = dgmi / dt * _CI * tcc
    around = 2.0 * _PI * d

    new = _T_WEIGHTS[0] * (tsc - tsc * dgm / gm1 + dt / (gm1 * _CI) * (
        around * (ah * ak * (tcc - tsc) - ae * _ALS_CAL * di * delrwc) + collected + ice))
    ts_dry = new + _T_WEIGHTS[1] * (ts1 - _T0) + _T_WEIGHTS[2] * (ts2 - _T0) + _T0
    ts_dry = jnp.where(ts_dry >= _T0, _T0, ts_dry)
    turns_wet = jnp.abs(ts_dry - _T0) <= _TDIFF_WET

    freezing = fw - fw * dgm / gm1 + dt / (gm1 * _ALF_CAL) * (
        around * (ah * ak * tcc - ae * _ALV_CAL * di * delrwc) + collected + ice)
    melted = (around * ah * ak * tcc + around * ae * _ALV_CAL * di * delrwc + dgmw / dt * _CW * tcc) / _ALF_CAL
    fw_wet = _fraction(jnp.where(tcc < 0.0, freezing, (fw * gm + melted) / gm))
    return jnp.where(wet, ts, ts_dry), jnp.where(wet, fw_wet, fw), jnp.where(wet, ~(fw_wet <= _FW_DRY), turns_wet)


def _fraction(x):
    x = jnp.where(x > 1.0, 1.0, x)
    return jnp.where(x < 0.0, 0.0, x)


def shed_water(dense, gm, fw, crit=_WATER_ON_SURFACE):
    """A stone with more than ``crit`` kg of water loses the rest: ``(diameter, mass, water fraction)``."""
    gm = gm - (fw * gm - crit)
    return _pow(6.0 * gm / (_PI * dense), _THIRD_9), gm, _fraction(crit / gm)


def _vapour_exp(t_C):
    return _exp((_B2W * t_C) / (_B3 + t_C))


def melt_below_cloud(d, tlayer, player, rlayer, ldepth, vt):
    """Diameter [m] of a stone of ice after falling ``ldepth`` metres at ``vt`` through a layer of the given mean temperature,
    pressure and humidity (Goyer et al. 1969)."""
    tc = tlayer - _T0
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
        wet_bulb, old = jnp.where(running, new, wet_bulb), wet_bulb
        running &= ~(jnp.abs(new - old) / new > _WET_BULB_REL)      # ICON leaves the loop while the change is still large

    r = d / 2.0
    re = _P_850 / (_RD * tlayer) * r * vt * _CM / _MU
    dsig = _B1 * _vapour_exp(wet_bulb) / (_RV * (wet_bulb + _T0)) - _B1 / (_RV * _T0)
    dmdt = -(_GOYER * _PI * r * _pow(re, 0.5) / _ALF) * ((_KA * wet_bulb) + ((_ALV - _ALF) * _DV * dsig))
    dmdt = jnp.where(dmdt > 0.0, 0.0, dmdt)
    mass = _FOUR_THIRDS * _PI * r * r * r * _RHO_ICE + dmdt * (ldepth / vt)
    mass = jnp.where(mass < 0.0, 0.0, mass)
    return 2.0 * _pow(_THREE_QUARTERS * mass / (_PI * _RHO_ICE), _THIRD_9)


# ------------------------------------------------------------------------------------------------------- column
def _at(x, k):
    """``x(k)`` for the levels ``k`` ``(..., n)``."""
    return jnp.take_along_axis(x, k, axis=-1)


def _between(x, lev, frac):
    low = _at(x, lev)
    return low + (_at(x, lev - 1) - low) * frac


def _column(*, qv, qc, qi, qs, w, rho, temp, pres, z_ifc, updraught_time) -> _Column:
    """Cloud base, frozen water and the adiabatic water profile (:188-258)."""
    nlev = temp.shape[-1]
    k = jnp.arange(nlev)
    height = 0.5 * (z_ifc[..., :-1] + z_ifc[..., 1:])
    base = jnp.max(jnp.where(qi + qc >= _CLOUD_MIN, k, 0), axis=-1, keepdims=True)
    es = _ES0 * _exp(_ESA * (temp - _T0) / (temp - _ESB))
    q_base, q_sat = _at(qv, base), _EPS_COLUMN * es / (pres - es)
    liquid = jnp.where(temp > _T_WATER, 1.0, jnp.where(temp > _T_ICE, 1.0 - (_T_WATER - temp) / _ICE_RANGE, 0.0))
    adiabat = jnp.where(q_base > q_sat, (q_base - q_sat) * liquid, qc)
    # the lowest level has no spacing: it is never above the cloud base
    dz = jnp.concatenate([height[..., :-1] - height[..., 1:], jnp.ones_like(height[..., :1])], axis=-1)

    def up(below, level):
        k, a, dz, qc = level
        above = jnp.where(a >= _CLOUD_MIN, jnp.where(a * dz - below < 0.0, 0.0, a * dz - below), qc)
        out = jnp.where(k == base[..., 0], a, jnp.where(k < base[..., 0], above, 0.0))
        return out, out

    levels = (k, *(jnp.moveaxis(x, -1, 0) for x in (adiabat, dz, qc)))
    _, water = jax.lax.scan(up, jnp.zeros_like(temp[..., 0]), levels, reverse=True)
    water = jnp.moveaxis(water, 0, -1)
    return _Column(temp, pres, qv, 0.5 * (w[..., :-1] + w[..., 1:]), rho, height, qi + qs, jnp.where(k < base, water / dz, water),
                   base, _at(height, base), updraught_time)


def _start(c: _Column, topography, active) -> _Stone:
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
    frac = (_at(c.pres, lev) - p0) / (_at(c.pres, lev) - _at(c.pres, lev - 1))

    # no such pair: the level that has the temperature (vote H13)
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
                  dense=jnp.full_like(d, _EMBRYO_DENSITY), gm=zero, fw=zero, wet=no, ts=ts, ts2=ts)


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


def _step(c: _Column, s: _Stone):
    """One pass of ICON's time loop (:384-510) for stones still in flight; the second result is what the trace build banks."""
    time = jnp.where(s.outside, _T_END, s.time + _DT)
    vu = _between(c.w, s.lev, s.frac) * (0.5 * _sin((_PI * time) / c.updraught_time) + 0.5) * _UPDRAUGHT_GAIN
    in_updraught = time < c.updraught_time
    vu = jnp.where(in_updraught, vu, 0.0)
    vt = terminal_velocity(s.densa, s.dense, s.d, s.tc)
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
    g = mass_growth(d=s.d, tc=tc, ts=s.ts, p=p, dense=s.dense, densa=densa, fw=s.fw, vt=vt, xw=xw, xi=xi, dt=_DT, wet=s.wet, delrw=delrw)
    ts, fw, wet = heat_budget(ts=s.ts, ts1=s.ts, ts2=s.ts2, fw=s.fw, tc=tc, delrw=delrw, d=g.d, gm1=g.gm1, gm=g.gm,
                              dgm=g.dgm, dgmw=g.dgmw, dgmi=g.dgmi, di=g.di, re=g.re, ae=g.ae, dt=_DT, wet=s.wet)
    sheds = fw * g.gm > _WATER_ON_SURFACE
    d, gm, fw = (jnp.where(sheds, new, old) for new, old in zip(shed_water(g.dense, g.gm, fw), (g.d, g.gm, fw), strict=True))
    melted = (_ice_diameter(gm, fw, g.dense) < _D_ICE_MIN) & (tc > _T0)
    new = _Stone(time=jnp.where((z <= c.base_height) | melted, _T_END, time), lev=lev, frac=frac, outside=~found, p=p, z=z, tc=tc, densa=densa,
                 vt=vt, d=d, dense=g.dense, gm=gm, fw=fw, wet=wet, ts=ts, ts2=s.ts)
    flying = s.time < _T_END
    new = jax.tree.map(lambda a, b: jnp.where(flying, a, b), new, s)
    return new, dict(flying=flying, cloudon=in_updraught, rs=rs, vu=vu, xw=xw, xi=xi, delrw=delrw)


def _ice_diameter(gm, fw, dense):
    return _pow((6.0 * gm * (1.0 - fw)) / (_PI * dense), _THIRD_8)


def _layer_means(c: _Column):
    """Mean temperature, pressure and humidity from the cloud base to the lowest level, summed downward (:530-540)."""
    nlev = c.temp.shape[-1]
    x = jnp.where(jnp.arange(nlev) >= c.base, jnp.stack([c.temp, c.pres, c.qv]), 0.0)
    total, _ = jax.lax.scan(lambda s, v: (s + v, None), jnp.zeros_like(x[..., 0]), jnp.moveaxis(x, -1, 0))
    return (total / (nlev - c.base[..., 0]))[..., None]


def _landing(c: _Column, s: _Stone):
    """Diameter [m] at the ground: 0 for a stone lost through the top or turned to water, else after melting (:517-553)."""
    ground = melt_below_cloud(_ice_diameter(s.gm, s.fw, s.dense), *_layer_means(c), s.z, s.vt)
    lost = (s.p < c.pres[..., :1]) | (jnp.abs(s.fw - 1.0) < _ALL_WATER)
    return jnp.where(lost, 0.0, jnp.where(s.z > 0.0, ground, s.d))


def icon_hailcast(*, qv, qc, qi, qs, w, rho, temp, pres, z_ifc, topography, updraught_time, dhail,
                  config: IconHailcastConfig = IconHailcastConfig()):
    """Largest diameters [mm] ``(..., 5)`` of the five embryos: ``dhail``, or the new ones where they are larger.

    Humidity ``qv``, cloud water ``qc``, cloud ice ``qi``, snow ``qs`` [kg/kg], density ``rho`` [kg/m3], ``temp`` [K] and
    ``pres`` [Pa] on full levels, vertical wind ``w`` [m/s] and height ``z_ifc`` [m above sea level] on half levels;
    ``topography`` [m] and ``updraught_time`` [s] per column.  Columns with an updraught time up to ``config.wdur_min_s`` keep
    ``dhail``."""
    active = (updraught_time > config.wdur_min_s)[..., None]
    capped = jnp.where(updraught_time < _UPDRAUGHT_MAX, updraught_time, _UPDRAUGHT_MAX)[..., None]
    c = _column(qv=qv, qc=qc, qi=qi, qs=qs, w=w, rho=rho, temp=temp, pres=pres, z_ifc=z_ifc,
                updraught_time=jnp.where(active, capped, _UPDRAUGHT_MAX))
    first = _start(c, topography[..., None], active)
    last, _ = jax.lax.scan(lambda s, _: (_step(c, s)[0], None), first, None, length=_N_STEPS)
    d = _landing(c, last)
    d_mm = jnp.where(d > _D_MAX, 0.0, d) * _MM_PER_M
    return jnp.where((first.time < _T_END) & (d_mm > dhail), d_mm, dhail)
