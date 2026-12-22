"""ICON 2026.10 CUCALCLFD (mo_cucalclfd.f90), one padded column.

KNOWN DIFFERENCES: the smooth mode rounds the temperature window, cloud-base
height cap and the positive CAPE square root. Cloud type and existence of a
cloud base are structural. At the default widths, LFD is unchanged on all
192 traced ICON columns and differs by up to 0.519 flashes/day/km² across
the 80 synthetic edge columns. In the smoothing window the height cap can
exceed 1.8 km by up to 2.67 m. IfsSmooth(hard=True) recovers the binary64
oracle bitwise.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.smooth import sqrt_c1

from .._ifs_smooth import IfsSmooth
from ._icon_cucalclpi import frozen_flux_mixing_ratios

__physics_contract__ = {
    "summary": "Lopez lightning flash density from convective graupel, CAPE and cloud-base height.",
    "inputs": {"T": "K", "p": "Pa", "cape": "J/kg", "geopotential": "m2/s2"},
    "outputs": {"lfd": "flashes day-1 km-2"},
    "sign_convention": "Nonnegative flash density for physical inputs.",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON 2026.10 mo_cucalclfd.f90",
    "idealized_test": "tests/atmosphere/test_icon_tb_remaining.py",
}

# mo_cucalclfd.f90, Lopez (2016) window and fit.
_T_LFD_LOW = constants.T_freeze - 25.0
_ALPHA, _METRES_PER_KM, _BASE_CAP = 32.4, 1000.0, 1.8
# C3/R4 widths.
_S_T_LFD_LOW, _S_T_LFD_HIGH, _S_CAPE = 2.49243384763, 0.873817658143, 0.1
_S_BASE = _BASE_CAP
_W_REL = 0.01
_W_T_LFD_LOW, _W_T_LFD_HIGH = _W_REL * _S_T_LFD_LOW, _W_REL * _S_T_LFD_HIGH
_W_CAPE, _W_BASE = _W_REL * _S_CAPE, _W_REL * _S_BASE


def icon_cucalclfd(
    th, ktype, ztu, zlu, kcbot, zcape, zmflxs, zten, pap, zdgeoh, zgeoh, ldland, *,
    sm=None, t_low_width=_W_T_LFD_LOW, t_high_width=_W_T_LFD_HIGH,
    base_width=_W_BASE, cape_width=_W_CAPE,
):
    """Column lightning flash density, with the cloud base indexed as in ICON."""
    sm = IfsSmooth(False) if sm is None else sm
    t = ztu[1:]
    active = (ktype == 1) & (kcbot > 0)
    if sm.hard:
        in_window = active & (t <= constants.T_freeze) & (t >= _T_LFD_LOW)
    else:
        weight = sm.le(t, constants.T_freeze, t_high_width) * sm.ge(t, _T_LFD_LOW, t_low_width)
        weight = jnp.where(active, weight, 0.0)
        in_window = weight > 0.0
    rho, graupel, snow = frozen_flux_mixing_ratios(
        th, jnp.where(in_window, zmflxs[1:-1], 0.0), zten[1:], pap[1:], ldland,
    )
    dz = zdgeoh[1:] / th.RG
    integrand = graupel * (zlu[1:] + snow) * rho * dz

    def add(j, total):
        if sm.hard:
            return jnp.where(in_window[j], total + integrand[j], total)
        return total + weight[j] * integrand[j]

    qr = jax.lax.fori_loop(0, t.size, add, jnp.zeros((), zten.dtype))
    base = zgeoh[jnp.where(active, kcbot, 1)] / th.RG / _METRES_PER_KM
    if sm.hard:
        speed = jnp.sqrt(jnp.maximum(zcape, 0.0))
        base = jnp.minimum(base, _BASE_CAP)
    else:
        # sqrt_c1 includes the nonnegative CAPE clamp and has slope zero at CAPE=0.
        speed = sqrt_c1(zcape, cape_width)
        base = sm.min(base, _BASE_CAP, base_width)
    return jnp.where(active, _ALPHA * qr * speed * base ** 2, 0.0)
