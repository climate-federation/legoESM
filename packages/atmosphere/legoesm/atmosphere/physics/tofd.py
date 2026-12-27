"""CAM6 Beljaars turbulent orographic form drag, CAM a03b84b7c4.

Reference: beljaars_drag.F90:102–145, diffusion_solver.F90:554–578,680–692.
KNOWN DIFFERENCES: smooth wind sqrt(u²+v²+width²), width=0 recovers CAM.
Per-fixture maximum rate gaps are 1.9005612801565675e-8,
5.251469587525394e-8, 8.856313448465762e-8 s^-1 (Slurm 29171614). Isolated backward Euler follows
macmic, before radiation/GWD (not CAM order: CAM radiation precedes Beljaars;
physpkg.F90:2272,1434 and vertical_diffusion.F90:943). CAM's residual solver
can also include ksrfmin; the coupled-vs-isolated magnitude is UNMEASURED.
Combined-physics intermediate masses precede the host water-mass update;
moist-host budget mismatch is UNMEASURED. At macmic N=1, enabling TOFD also
moves radiation/GWD onto the post-macmic state (see CONFIG.md).
MPAS uses its mass-adjoint cell/edge projection, not an inverse reconstruction.
Heat is allocated locally by energy-adjoint work, exactly closing global native
TRiSK KE, rather than changing heat to match reconstructed cell-vector KE.
Applied surface stress measures actual reconstructed native momentum change;
CAM old-wind atmospheric stress and intended source stress remain distinct.
SGH30 is a bilinear variance remap of an FV product, not native MPAS terrain.
"""
import math
from typing import NamedTuple

import jax.numpy as jnp

from legoesm import constants
from legoesm.core.field import Field
from legoesm.core.state import HydrostaticTendencies
from legoesm.atmosphere.physics._shared import (
    compute_heights_from_sigma, ke_dissipation_heating, mpas_midpoint_work_heating,
    validate_height_form,
)
from legoesm.grids.voronoi import reconstruct_cell_velocity, cell_vector_to_edge_normal
from legoesm.core.operators_voronoi import kinetic_energy_cell_3d

__physics_contract__ = {
    "summary": "CAM6 Beljaars all-level form drag, isolated implicit momentum step",
    "inputs": {"wind": "m/s", "z": "m above ground", "SGH30": "m"},
    "outputs": {"wind tendency": "m/s2", "heat": "K/s", "surface sink": "Pa"},
    "sign_convention": "positive stress is surface gain; positive heat warms air",
    "conserves": ["mass", "energy", "momentum"],
    "differentiable": True,
    "reference": "CAM a03b84b7c4 beljaars_drag.F90:102-145",
    "idealized_test": "tests/unit/test_tofd.py",
}


class TOFDParameters(NamedTuple):
    """CAM empirical fit and voted differentiable wind regularization."""
    alpha: float = 12.0
    beta: float = 1.0
    cmd: float = 0.005
    ccorr: float = 3.0  # CAM .6*5: retain the factor five
    n1: float = -1.9
    n2: float = -2.8
    kflt: float = 0.00035
    k1: float = 0.003
    ih: float = 0.00102
    fit: float = 2.109
    height_scale_m: float = 1500.0
    height_power: float = -1.2
    wind_width_ms: float = 0.1


__param_spec__ = {
    "TOFDParameters": {
        "scheme_key": "atm.tofd.TOFDParameters",
        "excluded": {
            "alpha": "pinned CAM empirical fit coefficient",
            "beta": "pinned CAM empirical fit coefficient",
            "cmd": "pinned CAM empirical fit coefficient",
            "ccorr": "pinned CAM empirical fit coefficient",
            "n1": "pinned CAM empirical fit coefficient",
            "n2": "pinned CAM empirical fit coefficient",
            "kflt": "pinned CAM empirical fit coefficient",
            "k1": "pinned CAM empirical fit coefficient",
            "ih": "pinned CAM empirical fit coefficient",
            "fit": "pinned CAM empirical fit coefficient",
            "height_scale_m": "pinned CAM empirical fit coefficient",
            "height_power": "pinned CAM empirical fit coefficient",
            "wind_width_ms": "voted RULE 5 wind norm width; zero is CAM hard limit",
        },
        "params": {},
    },
}

TOFD_DIAGNOSTICS = (
    "tauu_tofd", "tauv_tofd", "tofd_ke_heat", "drag_tofd",
    "du_tofd", "dv_tofd", "dT_tofd", "tofd_energy_residual",
    "tofd_momentum_u_residual", "tofd_momentum_v_residual",
    "tauu_tofd_cam_old", "tauv_tofd_cam_old",
    "tauu_tofd_source", "tauv_tofd_source",
)


def validate_tofd_parameters(params):
    """Single factory/driver domain check; negative prefactors are anti-drag."""
    if not isinstance(params, TOFDParameters):
        raise ValueError("tofd must be typed TOFDParameters")
    for key, value in params._asdict().items():
        if not math.isfinite(value):
            raise ValueError(f"tofd.{key} must be finite")
    for key in ("alpha", "beta", "cmd", "ccorr", "fit", "wind_width_ms"):
        if getattr(params, key) < 0:
            raise ValueError(f"tofd.{key} must be nonnegative")
    for key in ("ih", "kflt", "k1", "height_scale_m"):
        if getattr(params, key) <= 0:
            raise ValueError(f"tofd.{key} must be positive")


def refresh_tofd_state(state, halo_exchange):
    """Refresh the full intermediate native state, preserving owned values.

    Used at split boundaries so the next module receives owner-computed winds,
    thermodynamics and every tracer, not locally evaluated outer-halo columns.
    The existing halo primitives handle the transpose for autodiff.
    """
    if halo_exchange is None:
        return state
    T, ps = state.T.data, state.p_s.data
    pack = halo_exchange.exchange_cell_field(jnp.concatenate((T, ps[:, None]), axis=-1))
    tracers = state.tracers
    if tracers:
        keys = sorted(tracers)
        values = halo_exchange.exchange_cell_field(jnp.stack([tracers[k].data for k in keys], axis=-1))
        tracers = {k: tracers[k].replace(data=values[..., i]) for i, k in enumerate(keys)}
    return state._replace(u=state.u.replace(data=halo_exchange.exchange_edge_field(state.u.data)),
                          T=state.T.replace(data=pack[:, :-1]),
                          p_s=state.p_s.replace(data=pack[:, -1]), tracers=tracers)


def beljaars_drag(u, v, z, sgh30, params=TOFDParameters()):
    """Signed CAM rate [s^-1]; positive full-level heights; no land multiplier."""
    p = params
    a1 = sgh30[..., None] ** 2 / (p.ih * p.kflt ** p.n1)
    a2 = a1 * p.k1 ** (p.n1 - p.n2)
    speed = jnp.sqrt(u*u + v*v + p.wind_width_ms*p.wind_width_ms)
    zz = z / p.height_scale_m
    return (-p.alpha * p.beta * p.cmd * p.ccorr * speed * p.fit
            * jnp.exp(-zz * jnp.sqrt(zz)) * z ** p.height_power * a2)


def tofd_column_step(u, v, z, sgh30, dt, params=TOFDParameters()):
    """Isolated frozen-rate BE tendencies, with exact finite-step KE heating."""
    drag = beljaars_drag(u, v, z, sgh30, params)
    # Algebraic delta avoids cancellation in very weak drag / high levels.
    factor = dt * drag / (1.0 - dt * drag)
    du, dv = factor * u / dt, factor * v / dt
    heat = ke_dissipation_heating(u, v, du, dv, dt)
    return du, dv, heat, drag


def make_tofd_physics(dt, params=TOFDParameters(), halo_exchange=None,
                      height_form="pressure_thickness"):
    """MPAS bridge. Horizontally coupled R->P->R; exchanges are AD-safe.

    The driver passes the existing MPI halo object. Refresh post-macmic inputs,
    then cell increments and native edge increments before midpoint work.
    None is the serial path. No halo data is integrated twice in a global budget.
    """
    validate_tofd_parameters(params)
    validate_height_form(height_form)

    def physics(state, mesh, sigma_coord):
        if state.v is not None or not hasattr(mesh, "edgesOnCell"):
            raise ValueError("tofd_beljaars requires native hydrostatic MPAS edge winds")
        if getattr(mesh, "tofd_sgh30", None) is None:
            raise ValueError("tofd_beljaars requires validated separate SGH30 data")
        state = refresh_tofd_state(state, halo_exchange)
        ue = state.u.data
        T, ps = state.T.data, state.p_s.data
        q = (state.tracers["q_v"].data if state.tracers and "q_v" in state.tracers
             else jnp.zeros_like(T))
        ph = sigma_coord.pressure_at_half(ps)
        mass = jnp.diff(ph, axis=-1) / constants.g
        z, _ = compute_heights_from_sigma(T, ph, q, form=height_form)
        u, v = reconstruct_cell_velocity(ue, mesh)
        du, dv, _, drag = tofd_column_step(u, v, z, mesh.tofd_sgh30, dt, params)
        if halo_exchange is not None:
            pair = halo_exchange.exchange_cell_field(jnp.stack((du, dv), axis=-1))
            du, dv = pair[..., 0], pair[..., 1]
        de = cell_vector_to_edge_normal(du, dv, mesh, dp_cell=mass)
        if halo_exchange is not None:
            de = halo_exchange.exchange_edge_field(de)
        # P = M_e^-1 R^T M_c. Midpoint work includes the quadratic finite-step
        # term and allocates native projection work to its source cell/level.
        heat = mpas_midpoint_work_heating(ue, du, dv, de, mesh, dt)
        applied_u, applied_v = reconstruct_cell_velocity(de, mesh)
        tx = -jnp.sum(mass * applied_u, axis=-1)
        ty = -jnp.sum(mass * applied_v, axis=-1)
        # Local KE-storage minus adjoint heat is a horizontal energy transfer,
        # not a defect to erase locally: its area-weighted global sum is zero.
        dke = (kinetic_energy_cell_3d(ue + dt*de, mesh)
               - kinetic_energy_cell_3d(ue, mesh)) / dt
        u_after, v_after = reconstruct_cell_velocity(ue + dt * de, mesh)
        diag = dict(
            tauu_tofd=tx, tauv_tofd=ty,
            tofd_ke_heat=jnp.sum(mass * constants.c_pd * heat, axis=-1),
            drag_tofd=drag, du_tofd=applied_u, dv_tofd=applied_v, dT_tofd=heat,
            tofd_energy_residual=jnp.sum(mass * (dke + constants.c_pd * heat), axis=-1),
            tofd_momentum_u_residual=tx+jnp.sum(mass*(u_after-u)/dt, axis=-1),
            tofd_momentum_v_residual=ty+jnp.sum(mass*(v_after-v)/dt, axis=-1),
            tauu_tofd_cam_old=jnp.sum(mass*drag*u, axis=-1),
            tauv_tofd_cam_old=jnp.sum(mass*drag*v, axis=-1),
            tauu_tofd_source=-jnp.sum(mass*du, axis=-1),
            tauv_tofd_source=-jnp.sum(mass*dv, axis=-1),
        )
        units = {k: ("s^-1" if k == "drag_tofd" else "K/s" if k == "dT_tofd"
                     else "m/s2" if k in ("du_tofd", "dv_tofd")
                     else "W/m2" if k in ("tofd_ke_heat", "tofd_energy_residual") else "Pa")
                 for k in diag}
        extra = {k: Field(data=x, name=k, dims=(state.T.dims if x.ndim == 2 else state.p_s.dims),
                          units=units[k]) for k, x in diag.items()}
        return HydrostaticTendencies(
            du_dt=state.u.replace(data=de, name="du_dt_tofd", units="m/s^2"), dv_dt=None,
            dT_dt=state.T.replace(data=heat, name="dT_dt_tofd", units="K/s"),
            dp_s_dt=state.p_s.replace(data=jnp.zeros_like(state.p_s.data),
                                     name="dp_s_dt_tofd", units="Pa/s"),
            dphis_dt=state.phis.replace(data=jnp.zeros_like(state.phis.data),
                                      name="dphis_dt_tofd", units="m^2/s^3"), **extra)
    physics._has_mpi_exchange = halo_exchange is not None
    physics._projects_cell_winds = True
    return physics
