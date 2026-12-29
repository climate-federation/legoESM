"""Filter of sound waves: the 3-D divergence damping of Klemp, Skamarock & Ha
(2018), shared by the MPAS and spectral nonhydrostatic cores.

At the end of a sound substep the substep's change of rho theta acts on the
wind like a pressure, ``p_d * width`` [Pa] with
``p_d = -sound_damping * c_s * d(rho theta)/dt / theta``.  It vanishes in steady
flow and moves no mass and no rho theta.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants


def reference_sound_speed(height_coord):
    """``c_s`` [m/s] of the reference state, per level."""
    return jnp.sqrt(constants.c_pd / constants.c_vd * constants.R_d
                    * height_coord.theta_ref * height_coord.exner_ref)


def filtered_substep_max(crossing_time, damping):
    """Longest stable substep [s] with the filter: ``crossing_time`` (the limit
    without it) times ``sqrt(1 + damping^2) - damping``."""
    return crossing_time * (np.sqrt(1.0 + damping ** 2) - damping)


def vertical_sound_substep_max(sound_damping, height_coord, jacobian) -> float:
    """Longest stable sound substep [s] of the explicit vertical: the shortest
    wave in the layer that sound crosses fastest.  Infinite for traced grids."""
    grid = (height_coord.dz, height_coord.theta_ref, height_coord.exner_ref, jacobian)
    if any(isinstance(x, jax.core.Tracer) for x in grid):
        return float("inf")
    dz, theta, exner, J = (np.asarray(x, dtype=np.float64) for x in grid)
    crossing = J[..., None] * dz / np.sqrt(
        constants.c_pd / constants.c_vd * constants.R_d * theta * exner)
    return filtered_substep_max(float(crossing.min()), sound_damping)


def sound_filter_w(p_d, rho_air, dz, dt_s):
    """Increment of w at the inner interfaces [m/s]: ``p_d * dz`` as a pressure
    on the air of half of both layers (levels top to bottom)."""
    p_dz, m = p_d * dz, rho_air * dz
    return dt_s * (p_dz[..., :-1] - p_dz[..., 1:]) / (0.5 * (m[..., :-1] + m[..., 1:]))
