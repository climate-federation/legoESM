"""ICON 2026.10 CUCALCLPI and CUCALCMLPI (mo_cucalclpi.f90).

Profiles have one unused leading slot, as in CUMASTRN. The diagnostics
integrate in increasing ICON level order. The supplied IfsSmooth selects the
hard oracle or the C1 form for temperature, pressure and MLPI switches.
KNOWN DIFFERENCES at the default widths: maximum absolute LPI/KOI/MLPI
gaps on the 192 traced ICON columns are 2.73e-6 J/kg, 0 K and 1.78e-15 J/kg.
The 80 synthetic edge columns reach 3.35 J/kg, 13.98 K and 39.22 J/kg,
respectively. The smooth pressure means and surface overrides can change KOI
where a pressure band acquires or loses a layer. The root and power bridges
keep their derivatives finite at zero. IfsSmooth(hard=True) reproduces the
binary64 Fortran oracle with the test-only pow and tanh hooks.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import sqrt_c1, stable_div

from .. import _ifs_thermo as thermo
from .._ifs_smooth import IfsSmooth

__physics_contract__ = {
    "summary": "ICON updraft lightning potential and equivalent-potential-temperature index.",
    "inputs": {"T": "K", "p": "Pa", "q": "kg/kg", "snow flux": "kg m-2 s-1"},
    "outputs": {"lpi": "J/kg", "mlpi": "J/kg", "koi": "K"},
    "sign_convention": "KOI is the middle-band mean minus the lower-band mean.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_cucalclpi.f90",
    "idealized_test": "tests/atmosphere/test_icon_tb_remaining.py",
}

# mo_cucalclpi.f90 and mo_cucalclfd.f90, Lopez (2016) solid flux split.
_BETA_LAND, _BETA_SEA = 0.7, 0.45
_VGRAUP, _VSNOW = 3.0, 0.5                 # m/s
_DENSITY_EPS, _MIX_EPS = 1.0e-10, 1.0e-20
# mo_cucalclpi.f90, LPI mixed-phase window and fitted MLPI parameters.
_T_LPI_LOW = constants.T_freeze - 20.0
_FE, _FD, _FG, _FH, _FI, _FJ = 0.2960515, 4.548663, 15.52337, 0.3845962, 0.04240491, 1.709239
_LPI_CONST = 86.15723
_P_REFERENCE, _P_LOW, _P_MID_TOP, _P_MID_BOTTOM = 100000.0, 80000.0, 50000.0, 70000.0

# C3/R4: 0.01 times the fixture P2, or 0.01 times an O(1) threshold.
_S_T_LPI_LOW, _S_T_LPI_HIGH = 2.09082280745, 0.873817658143
_S_P_800, _S_P_500, _S_P_700 = 2085.83686501, 2048.2750088, 2188.38444061
_S_PS_800, _S_PS_500 = 0.125, 1000.0
_S_SNOW, _S_ICE, _S_LIQUID = 3.02400886538e-11, 2.62145121821e-11, 1.12596293831e-11
_S_AB, _S_POWER, _S_LPI = 7.73290762339e-5, 1.0e-4, 0.04277
_W_REL = 0.01
_W_T_LPI_LOW, _W_T_LPI_HIGH = _W_REL * _S_T_LPI_LOW, _W_REL * _S_T_LPI_HIGH
_W_P_800, _W_P_500, _W_P_700 = _W_REL * _S_P_800, _W_REL * _S_P_500, _W_REL * _S_P_700
_W_PS_800, _W_PS_500 = _W_REL * _S_PS_800, _W_REL * _S_PS_500
_W_SNOW, _W_ICE, _W_LIQUID = _W_REL * _S_SNOW, _W_REL * _S_ICE, _W_REL * _S_LIQUID
_W_AB, _W_POWER, _W_LPI = _W_REL * _S_AB, _W_REL * _S_POWER, _W_REL * _S_LPI

# Test-only T2 hooks. XLA supplies sqrt with the oracle's rounding in x64.
_pow, _tanh = jnp.power, jnp.tanh


def frozen_flux_mixing_ratios(th, zmflxs, zten, pap, ldland):
    """Shared Lopez (2016) density and snow/graupel split, in Fortran order."""
    rho = pap / (zten * th.RD + _DENSITY_EPS)
    beta = jnp.where(ldland, _BETA_LAND, _BETA_SEA).astype(zten.dtype)
    graupel = beta * zmflxs / rho / _VGRAUP
    snow = (1.0 - beta) * zmflxs / rho / _VSNOW
    return rho, graupel, snow


def icon_cucalclpi(
    th, ktype, ztu, zlu, zkineu, zmflxs, zten, pap, zdgeoh, ldland, *,
    sm=None, t_low_width=_W_T_LPI_LOW, t_high_width=_W_T_LPI_HIGH,
    snow_root_width=_W_SNOW, ice_root_width=_W_ICE, liquid_root_width=_W_LIQUID,
):
    """Column lightning potential index (Lynn and Yair 2010)."""
    sm = IfsSmooth(False) if sm is None else sm
    t = ztu[1:]
    deep = ktype == 1
    if sm.hard:
        active = deep & (t <= constants.T_freeze) & (t >= _T_LPI_LOW)
    else:
        weight = sm.le(t, constants.T_freeze, t_high_width) * sm.ge(t, _T_LPI_LOW, t_low_width)
        active = deep & (weight > 0.0)
        weight = jnp.where(deep, weight, 0.0)
    _, graupel, snow = frozen_flux_mixing_ratios(
        th, jnp.where(active, zmflxs[1:-1], 0.0), zten[1:], pap[1:], ldland,
    )
    condensate = jnp.where(active, zlu[1:], 0.0)
    fraction = thermo.foealfa(th, t, sm=sm)
    liquid = condensate * fraction
    ice = condensate * (1.0 - fraction)
    if sm.hard:
        snow_root = jnp.sqrt(snow * graupel)
        ice_root = jnp.sqrt(ice * graupel)
    else:
        snow_root = sqrt_c1(snow * graupel, snow_root_width)
        ice_root = sqrt_c1(ice * graupel, ice_root_width)
    # With an empty phase or window, the oracle epsilon is small enough to
    # underflow when squared in a float32 tangent. Keep its primal value.
    divide = jnp.divide if sm.hard else stable_div
    qi = graupel * (divide(snow_root, snow + graupel + _MIX_EPS)
                    + divide(ice_root, ice + graupel + _MIX_EPS))
    mixed_root = jnp.sqrt(qi * liquid) if sm.hard else sqrt_c1(qi * liquid, liquid_root_width)
    eps = divide(2.0 * mixed_root, qi + liquid + _MIX_EPS)
    dz = zdgeoh[1:] / th.RG
    integrand = eps * 2.0 * zkineu[1:] * dz

    def add(j, acc):
        value, depth = acc
        if sm.hard:
            return (jnp.where(active[j], value + integrand[j], value),
                    jnp.where(active[j], depth + dz[j], depth))
        return value + weight[j] * integrand[j], depth + weight[j] * dz[j]

    zero = jnp.zeros((), zten.dtype)
    value, depth = jax.lax.fori_loop(0, t.size, add, (zero, zero))
    return divide(value, depth + _MIX_EPS)


def _power_c1(x, exponent, width):
    """Monotone Hermite bridge from zero slope at 0 to x**exponent at width."""
    above = x >= width
    t = jnp.clip(x / width, 0.0, 1.0)
    bridge = width ** exponent * t ** 2 * ((3.0 - exponent) + (exponent - 2.0) * t)
    return jnp.where(above, _pow(jnp.where(above, x, width), exponent), bridge)


def icon_cucalcmlpi(
    th, lpi, zten, zqen, pap, paph, *, sm=None,
    p800_width=_W_P_800, p500_width=_W_P_500, p700_width=_W_P_700,
    surface800_width=_W_PS_800, surface500_width=_W_PS_500,
    lpi_width=_W_LPI, min_width=_W_AB, power_width=_W_POWER,
):
    """Return (koi, mlpi) in the order of the ICON output arguments."""
    sm = IfsSmooth(False) if sm is None else sm
    p, t = pap[1:], zten[1:]
    te = t + thermo.foeldcpm(th, t + _MIX_EPS, sm=sm) * zqen[1:]
    theta = te * _pow(_P_REFERENCE / (p + _DENSITY_EPS), th.RD / th.RCPD)
    dp = paph[2:] - paph[1:-1]
    if sm.hard:
        b900 = p > _P_LOW
        b600 = (p < _P_MID_BOTTOM) & (p > _P_MID_TOP) & ~b900
    else:
        b900 = sm.gt(p, _P_LOW, p800_width)
        b600 = (1.0 - b900) * sm.lt(p, _P_MID_BOTTOM, p700_width) * sm.gt(p, _P_MID_TOP, p500_width)

    def add(j, acc):
        theta900, dp900, theta600, dp600 = acc
        if sm.hard:
            return (
                jnp.where(b900[j], theta900 + dp[j] * theta[j], theta900),
                jnp.where(b900[j], dp900 + dp[j], dp900),
                jnp.where(b600[j], theta600 + dp[j] * theta[j], theta600),
                jnp.where(b600[j], dp600 + dp[j], dp600),
            )
        d900, d600 = b900[j] * dp[j], b600[j] * dp[j]
        return theta900 + d900 * theta[j], dp900 + d900, theta600 + d600 * theta[j], dp600 + d600

    zero = jnp.zeros((), zten.dtype)
    t900, dp900, t600, dp600 = jax.lax.fori_loop(0, p.size, add, (zero,) * 4)
    divide = jnp.divide if sm.hard else stable_div
    t900, t600 = divide(t900, dp900 + _MIX_EPS), divide(t600, dp600 + _MIX_EPS)
    if sm.hard:
        t900 = jnp.where(p[-1] <= _P_LOW, theta[-1], t900)
        t600 = jnp.where(p[-1] <= _P_MID_TOP, theta[-1], t600)
        fa = _FG * _pow(lpi, _FH)
        fb = jnp.minimum(fa, _FI * _pow(lpi, _FJ))
    else:
        t900 = sm.sel(sm.le(p[-1], _P_LOW, surface800_width), theta[-1], t900)
        t600 = sm.sel(sm.le(p[-1], _P_MID_TOP, surface500_width), theta[-1], t600)
        fa = _FG * _power_c1(lpi, _FH, power_width)
        candidate = _FI * _power_c1(lpi, _FJ, power_width)
        fb = sm.min(fa, candidate, min_width)
    koi = t600 - t900
    mlpi = fb + (1.0 + _tanh(-_FE * (koi + _FD))) / 2.0 * (fa - fb)
    if sm.hard:
        return koi, jnp.where(lpi >= _LPI_CONST, lpi, mlpi)
    return koi, sm.sel(sm.ge(lpi, _LPI_CONST, lpi_width), lpi, mlpi)
