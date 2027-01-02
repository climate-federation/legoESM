"""Kinetic energy removed by friction, returned to the water as heat.

A momentum operator that dissipates hands over the column kinetic energy it
removed [m^3/s^2 per rho_0], and so do the surface-wave solver and the
first-order time stepping (:func:`free_surface_loss`); every mixing scheme takes
what it lifts (:func:`potential_energy_of_mixing`).  Divided by the heat
capacity (:func:`column_heat_capacity`) the sum is added to the state's ``heat_residual`` [K m, positive
warms the column].  At the end of the step :func:`flush_heat_residual` moves
it into ``T`` as far as the storage precision resolves it.  Heat content plus
mechanical energy is then unchanged by friction, to round-off, on every grid
(outer AB2, opt-in, returns friction and the surface-wave solver only).
"""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp

from legoesm import constants
from legoesm.core.precision import round_to
from legoesm.ocean.vertical import compute_layer_thickness

__all__ = ["add_heat_to_column", "add_shares", "check_friction_history", "column_heat_capacity", "face_friction_loss", "flush_heat_residual",
           "free_surface_loss", "friction_heat_on_cells",
           "potential_energy_of_mixing", "resolve_frictional_heating",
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


def free_surface_loss(ubar_old, ubar_new, force, transport, depth,
                      pressure_gradient, dt):
    """Energy [m^3/s^2 per rho_0] a surface-wave solver damps, at each face.

    The depth mean goes from ``ubar_old`` to ``ubar_new`` under ``force``
    [m/s^2] (rotation, taken at the mean of the two, included) and moves
    ``transport`` [m^2/s], which changes the surface height;
    ``pressure_gradient`` is ``g grad(eta)`` at the mean of its old and new
    height.  Energy gained is ``H u_m (u_new - u_old)`` in the flow and
    ``-dt transport . g grad(eta)`` in the surface, energy supplied is
    ``dt H u_m . force``.  What is missing the solver has damped, whatever its
    time filter, off-centring or smoothing."""
    u_m = 0.5 * (ubar_old + ubar_new)
    return (depth * u_m * (dt * force - (ubar_new - ubar_old))
            - dt * transport * pressure_gradient)


def potential_energy_of_mixing(T, S, dT, dS, h, depth, eos_fn, rho_0, g):
    """Potential energy [m^3/s^2 per rho_0] a mixing exchange raises, by column.

    ``dT``, ``dS`` [tracer m]: layer contents the exchange moved, within the
    column or between columns; each pays for its own water, so the exchange
    carries ``c_sw T`` and no energy besides.  ``h`` holds the contents; ``depth``
    [m, positive] is that of the layer centres (``vertical.layer_depth``).  At the
    resting sea level's depth, 1 m of sea level left 2e-6 W/m^2 under background
    mixing.  The water's energy changes by ``-g depth drho``, ``drho`` the mean
    over the water above it (:func:`_potential_energy_change`).  ``T``, ``S`` are the
    values before the exchange; the density is linearised halfway through it,
    which is exact for a density quadratic in them.
    """
    gap = jnp.where(h > 0.0, h, 1.0)
    return _potential_energy_change(
        T + 0.5 * dT / gap, S + 0.5 * dS / gap, dT, dS, h, depth, eos_fn, rho_0, g)


def column_heat_capacity(T, S, h, depth, eos_fn, rho_0, g, c_sw=constants.c_sw):
    """Energy [J/kg/K] that warms a whole water column by 1 K.

    Warm water expands, which raises the column: about 1e-3 of ``c_sw`` at
    4 km (``alpha g H / 2``).  Divided by ``c_sw`` alone, the energy friction
    removes came back 0.1 % too large."""
    raised = _potential_energy_change(T, S, h, jnp.zeros_like(h), h, depth, eos_fn, rho_0, g)
    column = jnp.sum(h, axis=-1)
    return c_sw + raised / jnp.where(column > 0.0, column, 1.0)


def _potential_energy_change(T, S, dT, dS, h, depth, eos_fn, rho_0, g):
    """Energy [m^3/s^2 per rho_0] that small content changes ``dT``, ``dS`` add.

    ``-g / rho_0`` times the density change summed over the water above, averaged
    over the layer ``h`` thick around ``depth``.  Two Gauss points for each: exact for
    a density quadratic in pressure.  Half the centre's depth alone left 1e-6 W/m^2
    under background mixing.
    """
    dtype = jnp.result_type(T, S, dT, dS)      # jvp wants equal dtypes
    T, S, dT, dS = (q.astype(dtype) for q in (T, S, dT, dS))
    S = jnp.maximum(S, 1e-10)      # S**1.5 of two EOSs: slope 0 * inf in fresh water
    g0 = 0.5 - 12**-0.5
    g1 = 0.5 + 12**-0.5
    h0 = depth + (g0 - 0.5) * h
    h1 = depth + (g1 - 0.5) * h
    # Map over the 4 Gauss (height, pressure) points with (t, s) unmapped so
    # custom EOS callables keep identically shaped (t, s, p) inputs, 1-D vertical
    # h/depth profiles broadcast cleanly inside vmap, and pressure-independent
    # EOS subexpressions (e.g. Wright al0/p0/lam) are evaluated once instead of 4x.
    z4 = jnp.stack((h0, h0, h1, h1), axis=0)
    p4 = (rho_0 * g) * jnp.stack((h0 * g0, h0 * g1, h1 * g0, h1 * g1), axis=0)
    _, change = jax.jvp(
        lambda t, s: 0.25 * jnp.sum(
            jax.vmap(lambda zz, pp: zz * eos_fn(t, s, pp), in_axes=(0, 0))(z4, p4),
            axis=0,
        ),
        (T, S),
        (dT, dS),
    )
    return -g / rho_0 * jnp.sum(change, axis=-1)


def add_shares(a: tuple | None, b: tuple | None) -> tuple | None:
    """Sum of two tuples of tendency shares; None (or Nones) = no share."""
    if b is None or b[0] is None:
        return a
    return b if a is None else tuple(x + y for x, y in zip(a, b))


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
    # a state with ``T_lo`` takes the heat there: ``settle`` stores T
    into = "T" if state.T_lo is None else "T_lo"
    field = getattr(state, into)
    dtype = dtype if state.T_lo is None else field.data.dtype
    old = jnp.asarray(field.data, f64)
    dT = jnp.where(wet > 0.0, q / jnp.where(wet > 0.0, col, 1.0), 0.0)
    warmed = round_to(old + dT[..., None] * (h > 0.0), dtype)    # no water below the floor
    q_left = (q - jnp.sum(h * (warmed.astype(f64) - old), axis=-1)) * wet
    return state._replace(
        **{into: field.replace(data=warmed)},
        heat_residual=state.heat_residual.replace(data=q_left))


def check_friction_history(state, heats: bool) -> None:
    """AB2's increment history must come with friction's share of it, both faces."""
    have = [q is not None for q in (
        state.T_incr_prev, state.S_incr_prev, state.u_incr_prev, state.v_incr_prev,
        state.u_friction_incr_prev, state.v_friction_incr_prev)]
    if heats and len(set(have)) > 1:
        raise ValueError(
            "AB2 with frictional_heating=True needs u_friction_incr_prev and "
            "v_friction_incr_prev exactly when it resumes T/S/u/v_incr_prev; start from a "
            "restart written with the heating on.")


def _unaccounted(config) -> str | None:
    """What keeps a lat-lon C-grid step from accounting for its friction."""
    if config.outer_integrator == "ab2":
        if config.frictional_heating is not True:
            return "outer_integrator='ab2' (heating is opt-in)"
        if config.momentum_time_integrator != "euler":
            return f"AB2 with momentum_time_integrator={config.momentum_time_integrator!r}"
        if config.momentum_friction_additive:
            return "AB2 with additive friction (momentum_friction_additive)"
        if config.adaptive_implicit_vertadv:
            return "AB2 with adaptive_implicit_vertadv"
        if config.polar_filter.use_polar_filter:
            return "AB2 with use_polar_filter"
        if config.barotropic.barotropic_solver != "explicit_substep":
            return f"AB2 with barotropic_solver={config.barotropic.barotropic_solver!r}"
    elif config.outer_integrator == "leapfrog" and config.frictional_heating:
        # the surface solver starts at Nbb, heat_residual has no before level
        return ("outer_integrator='leapfrog' (the surface work from the before level and "
                "the time filter's share of heat_residual)")
    elif config.outer_integrator != "forward_euler":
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
        return "a prescribed flow (held by hand, it has no energy budget)"
    if config.dt_mom_ratio != 1.0:
        return "different time steps for momentum and tracers (dt_mom_ratio)"
    if config.barotropic.barotropic_slow_forcing_ab2:
        return "friction extrapolated in time (barotropic_slow_forcing_ab2)"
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


def warn_if_friction_is_lost(config, z_coord) -> None:
    """Name the setting that switched the default heating off, or the part of
    the accounting it leaves out (RULE 0)."""
    if config.frictional_heating is None and not resolve_frictional_heating(config):
        warnings.warn(
            f"ocean friction is not returned as heat: {_unaccounted(config)}. The kinetic "
            "energy it removes leaves the budget; frictional_heating=False states "
            "that on purpose.", stacklevel=3)
    elif resolve_frictional_heating(config) and config.tracer_advection != "centered" and (
            config.tracer_time_integrator != "euler" or config.tracer_advection == "som"
            or getattr(z_coord, "linear_free_surface", False)):
        warnings.warn(
            "the potential energy that the tracer limiter's vertical mixing raises is "
            "only taken from the heat with tracer_time_integrator='euler' and a moving "
            f"surface; here: {config.tracer_time_integrator!r}, tracer_advection="
            f"{config.tracer_advection!r}.", stacklevel=3)
    if config.outer_integrator == "ab2":
        if resolve_frictional_heating(config):
            warnings.warn(
                "AB2 returns the work of friction and of the surface-wave solver only: the "
                "potential energy that mixing raises and the pressure exchange are not "
                "taken from the heat.", stacklevel=3)
        return
    pressure = (config.pgf_scheme, config.pgf_quadrature, config.eos_depth)
    if resolve_frictional_heating(config) and pressure != ("adcroft", "trapezoid", "insitu"):
        warnings.warn(
            "the pressure force does not give the flow the energy that the water releases "
            "(about a tenth of the exchange is left over) with pgf_scheme="
            f"{pressure[0]!r}, pgf_quadrature={pressure[1]!r}, eos_depth={pressure[2]!r}; "
            "the default setting does.", stacklevel=3)
    if (resolve_frictional_heating(config) and config.gm_redi is not None
            and config.gm_redi.gm_bolus_advection == "through_fct"):
        warnings.warn(
            "the potential energy that the eddies' transport releases is not returned "
            "as heat with gm_bolus_advection='through_fct'; 'centred' returns it.",
            stacklevel=3)
