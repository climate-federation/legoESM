"""SAM deck operators shared by the BOMEX and ASTEX spectral LES drivers."""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.atmosphere.dynamics.les import spectral_les_plane as sl
from legoesm.atmosphere.forcing.idealized.large_scale_forcing import (
    subsidence_tendency_top2bottom,
)
from legoesm.atmosphere.forcing.sam_case_forcing import (
    interp_sounding_to_levels,
    us_standard_atmosphere_temperature,
)
from legoesm.atmosphere.les_suite.scm_coupling import liquid_water_theta
from legoesm.core.tracers import make_full_moisture_registry


DECK_RECORD_VERSION = 4
UPPER_BOUNDARY_NUDGING_SETUP = {
    "rule": "SAM upperbound.f90 dolargescale",
    "levels": "top two centres",
    "fields": ["theta_l", "q_t"],
    "tau_s": 3600.0,
    "target": "deck snd (time-interpolated)",
}
_SECONDS_PER_DAY = 86400.0
_SOUNDING_MOISTURE_SCALE_HEIGHT_M = 3000.0  # SAM forcing.f90:86
SPONGE_SETUP = {
    "rule": "SAM damping.f90",
    "tau_min_s": 60.0,
    "tau_max_s": 1800.0,
    "damp_depth_fraction": 0.3,
    "fields": ("u and v fluctuations", "w"),
}
TRACER_NAMES = make_full_moisture_registry().names
WATER_SPECIES = TRACER_NAMES[:sl.N_WATER_SLOTS]
SUBSIDENCE_SETUP = {
    "form": "theta_l_qt",
    "operator": "sam_local_upwind_interior",
    "momentum": True,
    "fields": ("u", "v", "theta_l", "q_t", *TRACER_NAMES[1:]),
    "q_c": "own_gradient",
    "q_v": "q_t_remainder",
}


def interp_lsf_tendency(z_c, z_lsf, values, *, left=None):
    """Interpolate a SAM scalar or subsidence forcing, zero above the table."""
    return np.interp(z_c, z_lsf, values, left=left, right=0.0)


def subsidence_record(w_table, n_tracers):
    # q_t is the operator field for the q_v slot. The three other fields
    # preceding the tracers are u, v, and theta_l.
    fields = list(SUBSIDENCE_SETUP["fields"][:3 + n_tracers])
    fields.extend(f"tracer_slot_{slot}" for slot in range(len(TRACER_NAMES), n_tracers))
    return {
        **SUBSIDENCE_SETUP,
        "fields": fields,
        "lsf_w_table": {
            "z_m": w_table[0].tolist(),
            "w_m_s": w_table[1].tolist(),
            "above_top": "zero",
        },
    }


def record_subsidence_momentum(dycore_budget, ls_columns):
    """Include the split subsidence impulse in the emitter's body-force terms."""
    u = sl.BUDGET_TERMS.index("body_force_u")
    v = sl.BUDGET_TERMS.index("body_force_v")
    return dycore_budget.at[u].add(ls_columns[1]).at[v].add(ls_columns[2])


def sam_sponge_rates(z_c):
    """SAM damping.f90:24–40, including the first level below the cutoff."""
    z_grid = np.asarray(z_c)
    n_damp = np.count_nonzero(
        z_grid[-1] - z_grid < SPONGE_SETUP["damp_depth_fraction"] * z_grid[-1])
    base = z_grid.size - 1 - n_damp
    if base < 0:
        raise ValueError("SAM sponge base falls below the lowest level")
    depth = z_c[-1] - z_c
    depth_base = depth[base]
    fraction = depth / jnp.where(depth_base > 0, depth_base, 1.0)
    tau_min = SPONGE_SETUP["tau_min_s"]
    tau_max = SPONGE_SETUP["tau_max_s"]
    rates = jnp.where(depth <= depth_base, 1.0 / (tau_min * (tau_max / tau_min) ** fraction), 0.0)
    # SAM index k is the lower face of centre cell k. legoESM also stores
    # the extra rigid lid face, where w is already zero.
    return rates, jnp.pad(rates, (0, 1))


def sponge_step(state, dt, g, rc, rf):
    """Apply the centre and face damping fractions, then restore continuity."""
    u = state.u - rc * (state.u - state.u.mean((0, 1), keepdims=True))
    v = state.v - rc * (state.v - state.v.mean((0, 1), keepdims=True))
    w = state.w - rf * state.w
    u, v, w = sl.project(u, v, w, dt=dt, g=g)
    return state._replace(u=u, v=v, w=w)


def sam_subsidence_step(state, dt, w_ls, dz, exner):
    """SAM subsidence.f90:23–69 adapted to the LES prognostic variables."""
    if w_ls.size < 3:
        return state
    # The LES stores columns bottom-up with uniform spacing. The shared
    # stencil takes top-down coordinates and floors spacing at 1, so pass
    # unit-spaced level coordinates and supply the physical spacing separately.
    levels = jnp.arange(w_ls.size - 1, -1, -1, dtype=w_ls.dtype)

    def tendency(field):
        return subsidence_tendency_top2bottom(
            field[..., ::-1], levels, w_ls[::-1])[..., ::-1] / dz

    tr = state.tracers
    q_v, q_c = tr[..., 0], tr[..., 1]
    theta_l = liquid_water_theta(state.theta, q_c, exner)
    dq_c = tendency(q_c)
    dq_v = tendency(q_v + q_c) - dq_c
    # Invert the linear theta_l relation for the tendency at fixed Exner.
    dtheta = liquid_water_theta(tendency(theta_l), -dq_c, exner)
    other_tracers = tr[..., 2:]
    d_other = jnp.moveaxis(tendency(jnp.moveaxis(other_tracers, -1, 0)), 0, -1)
    tr = tr.at[..., 0].add(dt * dq_v)
    tr = tr.at[..., 1].add(dt * dq_c)
    tr = tr.at[..., 2:].add(dt * d_other)
    return state._replace(
        u=state.u + dt * tendency(state.u), v=state.v + dt * tendency(state.v),
        theta=state.theta + dt * dtheta, tracers=tr,
    )


def upper_boundary_sounding(days, soundings, z_c, exner, dtype):
    """Precompute the targets and require a single profile for the deck record."""
    z_c, exner = np.asarray(z_c), np.asarray(exner)
    profiles = []
    for snd in soundings:
        profile = interp_sounding_to_levels(snd, z_c)
        theta_l, q_t = profile["theta"], profile["q_v"]
        first_above = np.searchsorted(z_c, snd.z[-1], side="right")
        if first_above < z_c.size:
            if first_above == 0:
                raise ValueError("SAM upper-boundary sounding must cover the lowest centre")
            # forcing.f90:81–86 extrapolates from the last in-range model level.
            base = first_above - 1
            above = slice(first_above, None)
            t_std = us_standard_atmosphere_temperature(z_c[base:])
            theta_l[above] = (theta_l[base] * exner[base] * (t_std[1:] / t_std[0])
                              / exner[above])
            q_t[above] = q_t[base] * np.exp(
                -(z_c[above] - z_c[base]) / _SOUNDING_MOISTURE_SCALE_HEIGHT_M)
        profiles.append((theta_l[-2:], q_t[-2:]))
    targets = jnp.asarray(np.stack(profiles), dtype)
    host_targets = np.asarray(targets)
    if not np.all(host_targets == host_targets[0]):
        raise ValueError("LES setup record requires identical upper-boundary targets "
                         "in all sounding blocks")
    return jnp.asarray(days, dtype), targets


def upper_boundary_record(g, sounding):
    """Record the validated targets supplied to the upper-boundary operator."""
    if sounding is None:
        return None
    _, targets = sounding
    theta_l, q_t = np.asarray(targets)[0]
    return {
        **UPPER_BOUNDARY_NUDGING_SETUP,
        "z_m": np.asarray(g.z_c)[-2:].tolist(),
        "theta_l_K": theta_l.tolist(),
        "q_t_kg_kg": q_t.tolist(),
        "z_low_face_m": float(g.z_f[-3]),
        "z_top_m": float(g.z_f[-1]),
    }


def sam_upper_boundary_step(state, dt, time_s, exner, sounding, *, day0):
    """SAM upperbound.f90:24–38 at fixed Exner with cloud water held fixed."""
    days, targets = sounding
    target = targets[0]
    if days.size > 1:
        # Use elapsed days on both sides to retain substep precision when day0 is large.
        days = days - day0
        day = time_s / _SECONDS_PER_DAY
        # forcing.f90:36–41,96–100 uses the end pair outside the time table.
        k = jnp.clip(jnp.searchsorted(days, day, side="left") - 1, 0, days.size - 2)
        fraction = (day - days[k]) / (days[k + 1] - days[k])
        target = targets[k] + fraction * (targets[k + 1] - targets[k])
    theta_target, qt_target = target

    theta = state.theta[..., -2:]
    q_v = state.tracers[..., -2:, 0]
    q_c = state.tracers[..., -2:, 1]
    theta_l = liquid_water_theta(theta, q_c, exner[-2:])
    coef = dt / UPPER_BOUNDARY_NUDGING_SETUP["tau_s"]
    # At fixed Exner and q_c, Δtheta = Δtheta_l and Δq_v = Δq_t.
    return state._replace(
        theta=state.theta.at[..., -2:].add(coef * (theta_target - theta_l)),
        tracers=state.tracers.at[..., -2:, 0].add(coef * (qt_target - (q_v + q_c))),
    )


def sam_uniform_noise(shape, dtype):
    """The SAM perturbation draw, using the reference drivers' JAX seed."""
    return 1.0 - 2.0 * jax.random.uniform(jax.random.PRNGKey(0), shape, dtype)
