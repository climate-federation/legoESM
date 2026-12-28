"""CAM6 dew limiter (``qneg4``): a downward surface water flux may not take
the lowest model layer below ``qmin`` in one step.

ORACLE.  CAM ``cam_cesm2_1_rel_60`` ``src/physics/cam/qneg_module.F90``
``qneg4`` (called in ``tphysac``); JAX translation
``cesm_jax/cam/physics/qneg_module.py``:
``excess = qflx - (qmin - qbot)/(dt*g*rpdel)``; where ``excess < 0`` the flux
is raised to the limit, ``lhflx -= excess*latvap``, ``shflx += excess*latvap``.

This module returns the column's water-flux increase ``delta = E_new - E >= 0``
only; the turbulence lane routes it (non-land tiles, latent heat moved to
sensible at each tile's own latent heat, exports updated), so the surface the
water comes from is debited exactly what the atmosphere receives (RULE 0).

RULE 5.  The max acts on traced state, so the default is the C1 smooth max of
``core.smooth.smooth_max_c1`` (written inline: its band is traced and may be
0), half-band ``rel_width*|limit|``: exactly ``E`` above ``limit + band``
(an inactive limiter changes nothing, bitwise), exactly ``limit`` below
``limit - band``, and inside never below ``max(E, limit)`` -- it never lowers
the flux, and gives at most ``rel_width*|limit|/4`` more water than CAM (at
``E = limit``).  ``rel_width = 0`` is CAM's max.  (The one-sided ``max_c1``
was voted first and replaced: inside its band it lowers the flux.)

KNOWN DIFFERENCES from CAM.
* The water is routed to the non-land share only (the land model debits its
  own flux); a column with no non-land fraction is left unlimited.  CAM tells
  no surface model at all, so its surface keeps dew the atmosphere never lost.
* ``dt`` is the turbulence kernel's own step (the macro/micro substep that
  applies the flux), not CAM's full physics step: the bound holds for each
  application, and the limit is n_macmic times looser than CAM's (voted B/B,
  author A).
* Measured on a July day-180 state, 4096 columns, dt 1800 s: binds in 0
  columns; closest approach 10 % of the limit (p99.9 4 %).
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from legoesm import constants

__physics_contract__ = {
    "summary": "CAM qneg4: raise a downward surface water flux to the limit that keeps the lowest layer at qmin.",
    "inputs": {"evap": "kg/m^2/s (+up)", "q_bot": "kg/kg", "dp_bot": "Pa", "dt": "s"},
    "outputs": {"delta": "kg/m^2/s (>= 0, water-flux increase)"},
    "sign_convention": "surface water flux positive upward (evaporation); dew negative",
    "conserves": ["moisture", "energy"],
    "differentiable": True,
    "reference": "CAM cam_cesm2_1_rel_60 src/physics/cam/qneg_module.F90 qneg4",
    "idealized_test": "tests/atmosphere/test_dew_limiter.py: hard limit vs the cesm-jax qneg4; routed budgets close",
}

# --- qneg_module.F90 / constituents (qmin of water vapour) ---
_QMIN_VAPOUR = 1.0e-12   # cnst_add qmin of Q [kg/kg]


def dew_limit_increase(evap, q_bot, dp_bot, dt, rel_width):
    """``E_new - E`` [kg/m^2/s], ``>= 0``: CAM's ``max(E, limit)`` minus ``E``,
    ``limit = (qmin - q_bot) dp_bot / (g dt)``; smooth at ``rel_width > 0``."""
    if not (isinstance(rel_width, float) and 0.0 <= rel_width < 1.0):
        raise ValueError(f"cam_dew_limiter_rel_width must be a float in [0, 1), got {rel_width!r}")
    limit = (_QMIN_VAPOUR - q_bot) * dp_bot / (constants.g * dt)
    if rel_width == 0.0:
        return jnp.maximum(evap, limit) - evap
    w = 2.0 * rel_width * jnp.abs(limit)          # full band, centred on the limit
    y = limit - evap + 0.5 * w
    # a band below sqrt(tiny) is the hard max: its square underflows
    # (core.smooth.validate_smoothing_width's bound; voted A/A/A)
    w_min = math.sqrt(float(jnp.finfo(jnp.result_type(limit)).tiny))
    inside = (y > 0.0) & (y < w) & (w >= w_min)
    # safe operands off the band, so neither branch's gradient sees 0/0
    y_in, w_in = jnp.where(inside, y, 0.0), jnp.where(inside, w, 1.0)
    return jnp.where(inside, y_in * y_in / (2.0 * w_in), jnp.maximum(evap, limit) - evap)
