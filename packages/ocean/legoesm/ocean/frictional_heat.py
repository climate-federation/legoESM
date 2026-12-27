"""Kinetic energy removed by friction, returned to the water as heat.

A momentum operator that dissipates hands over the column kinetic energy it
removed [m^3/s^2 per rho_0]; divided by the heat capacity it is added to the
state's ``heat_residual`` [K m, positive warms the column].  At the end of the
step :func:`flush_heat_residual` moves it into ``T`` as far as the storage
precision resolves it.  Heat content plus mechanical energy is then unchanged
by friction, to round-off, on every grid.
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.ocean.vertical import compute_layer_thickness

__all__ = ["add_heat_to_column", "face_friction_loss", "flush_heat_residual",
           "friction_heat_on_cells", "resolve_frictional_heating",
           "warn_if_friction_is_lost"]


def face_friction_loss(vel_old, vel_new, dvel, h_face):
    """Column kinetic energy [m^3/s^2 per rho_0] each face loses to friction.

    ``dvel`` is the velocity change [m/s] friction alone made while the
    velocity went from ``vel_old`` to ``vel_new``.
    At the step's fixed thickness ``h (u_new^2 - u_old^2)/2`` is
    ``h (u_old + u_new)/2`` times the SUM of all velocity changes, so this
    product is friction's exact share: no pressure, Coriolis, wind or
    transport work enters it.  Positive heats; a local gain cools.
    """
    return -jnp.sum(h_face * dvel * 0.5 * (vel_old + vel_new), axis=-1)


def friction_heat_on_cells(kinetic_energy, *face_loss, c_sw=constants.c_sw):
    """Heat [K m] of each water column from the losses at its faces.

    ``kinetic_energy`` is the core's own cell kinetic energy of ``(*faces, 1)``
    velocities, the one its energy budget integrates.  It is a quadratic form,
    so its derivative at unit velocity along ``q`` is each face's weight times
    ``q``: the heat lands with the budget's own face-to-cell shares and areas.
    """
    q = tuple(f[..., None] for f in face_loss)
    ones = tuple(jnp.ones_like(f) for f in q)
    return jax.jvp(kinetic_energy, ones, q)[1][..., 0] / c_sw


def add_heat_to_column(state, heat, z_coord, config, dtype):
    """Warm each wet column by ``heat`` [K m].  With a ``heat_residual`` slot
    the part ``dtype`` (the storage precision) cannot resolve stays there;
    without one it is rounded with ``T``."""
    slot = state.heat_residual
    old = 0.0 if slot is None else slot.data
    field = state.eta.replace(data=heat + old) if slot is None else slot.replace(data=heat + old)
    out = flush_heat_residual(state._replace(heat_residual=field), z_coord, config, dtype)
    if slot is None:
        return out._replace(heat_residual=None)
    return out._replace(heat_residual=slot.replace(
        data=out.heat_residual.data.astype(slot.data.dtype)))   # stable scan carry


def flush_heat_residual(state, z_coord, config, dtype):
    """Move ``heat_residual`` [K m] into ``T`` as far as ``dtype`` (the
    storage dtype ``T`` is about to be cast to) resolves it, uniformly over
    each wet column, and keep the unresolved rest:
    ``sum_k h_k T + heat_residual`` is unchanged to round-off.  Returns
    ``state`` with ``T`` already in ``dtype``."""
    if state.heat_residual is None:
        return state
    f64 = jnp.result_type(float)
    wet = jnp.asarray(state.land_mask.data, f64)
    h = compute_layer_thickness(
        jnp.asarray(state.eta.data, f64), jnp.asarray(state.H_bathy.data, f64),
        z_coord, min_water_column_m=config.min_water_column_m)
    col = jnp.sum(h, axis=-1)
    q = jnp.asarray(state.heat_residual.data, f64) * wet
    T = jnp.asarray(state.T.data, f64)
    dT = jnp.where(wet > 0.0, q / jnp.where(wet > 0.0, col, 1.0), 0.0)
    T_st = (T + dT[..., None]).astype(dtype)
    q_left = (q - jnp.sum(h * (T_st.astype(f64) - T), axis=-1)) * wet
    return state._replace(
        T=state.T.replace(data=T_st),
        heat_residual=state.heat_residual.replace(data=q_left))


def _unaccounted(config) -> str | None:
    """What keeps a lat-lon C-grid step from accounting for its friction."""
    if config.outer_integrator != "forward_euler":
        return f"outer_integrator={config.outer_integrator!r}"
    if config.momentum_time_integrator not in ("euler", "rk3"):
        return f"momentum_time_integrator={config.momentum_time_integrator!r}"
    if config.surface_stress_implicit or config.implicit_ice_ocean_top_drag:
        return "a surface stress inside the implicit vertical solve"
    if config.adaptive_implicit_vertadv and config.vertical_momentum_scheme != "upwind_perturbation":
        return f"adaptive_implicit_vertadv with {config.vertical_momentum_scheme!r}"
    if config.barotropic_drag_substep or config.zdf_drag_in_matrix:
        return "bottom drag inside the barotropic substeps or the implicit solve"
    if config.ab2_scope == "advective":
        return "ab2_scope='advective'"
    if config.prescribed_flow is not None:
        return "a prescribed flow"
    return None


def resolve_frictional_heating(config) -> bool:
    """Whether a lat-lon C-grid configuration returns friction as heat
    (``LatLonCGridOceanConfig.frictional_heating``: None = wherever the step
    can account for it)."""
    reason = _unaccounted(config)
    if config.frictional_heating and reason is not None:
        raise ValueError(f"frictional_heating=True cannot account for {reason}; "
                         "leave it None (off there) or False")
    return reason is None if config.frictional_heating is None else bool(config.frictional_heating)


def warn_if_friction_is_lost(config) -> None:
    """Name the setting that switched the default heating off (RULE 0)."""
    if config.frictional_heating is None and not resolve_frictional_heating(config):
        warnings.warn(
            f"ocean friction is not returned as heat: {_unaccounted(config)}. The kinetic "
            "energy it removes leaves the budget; frictional_heating=False states "
            "that on purpose.", stacklevel=3)
