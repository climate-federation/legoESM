"""Mountain flows on a small Earth (radius/20) for the MPAS Voronoi mesh.

* :func:`dcmip2025_gap_flow_init_mpas` and :func:`dcmip2025_gap_flow_damping`:
  the DCMIP-2025 gap flow (case 2a) as published by Andrews et al. (2026),
  Geosci. Model Dev., 19, 12089-12119.
* :func:`legoesm_tc2_init_mpas`: our own case with a gap ("a") or an isolated
  mountain ("b").  Same idea, other values, no pressure balance with the wind:
  not comparable with the paper (#3119).
"""

from __future__ import annotations

import jax.numpy as jnp

from legoesm.core.field import Field
from legoesm.core.sponge import sponge_profile
from legoesm.core.state import MPASNonHydrostaticState, MPASNonHydrostaticTendencies
from legoesm.grids.voronoi import VoronoiMesh, create_voronoi_mesh
from legoesm.grids.vertical import (
    HeightCoordinate,
    TerrainMetric,
    create_height_coordinate,
    create_height_coordinate_from_z_half,
    compute_terrain_metric,
    compute_base_state_3d,
    BaseState3D,
)
from legoesm.atmosphere.dynamics.gcm.dcmip2025_ic import (
    DCMIP2025_GAP_FLOW_PARAMS,
    LEGOESM_TC2_PARAMS,
    dcmip2025_gap_flow_orography,
    dcmip2025_gap_flow_z_half,
    isothermal_solid_body_pressure,
    isothermal_theta_ref,
)
from legoesm.atmosphere.physics._shared import exner_function
from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
    cross_surface_velocity,
)


def _mountain_chain_with_gap_mpas(
    lat: jnp.ndarray,
    lon: jnp.ndarray,
    radius: float,
    h0: float,
    chain_halfwidth_lon: float,
    chain_halfwidth_lat: float,
    gap_halfwidth: float,
    lon0: float,
    lat0: float,
) -> jnp.ndarray:
    """Mountain chain with gap of our own case on unstructured grid."""
    dlon = lon - lon0
    dlon = jnp.mod(dlon + jnp.pi, 2 * jnp.pi) - jnp.pi
    x_dist = dlon * radius * jnp.cos(lat)
    y_dist = (lat - lat0) * radius
    chain = jnp.exp(-(x_dist / chain_halfwidth_lon) ** 2)
    lat_envelope = jnp.exp(-(y_dist / chain_halfwidth_lat) ** 4)
    gap = 1.0 - jnp.exp(-(y_dist / gap_halfwidth) ** 2)
    return h0 * chain * lat_envelope * gap


def _gaussian_mountain_mpas(
    lat: jnp.ndarray,
    lon: jnp.ndarray,
    radius: float,
    h0: float,
    d: float,
    lat0: float,
    lon0: float,
) -> jnp.ndarray:
    """Gaussian mountain of our own case on unstructured grid."""
    dlat = lat - lat0
    dlon = lon - lon0
    a = (jnp.sin(dlat / 2) ** 2
         + jnp.cos(lat) * jnp.cos(lat0) * jnp.sin(dlon / 2) ** 2)
    angular_dist = 2.0 * jnp.arcsin(jnp.sqrt(jnp.clip(a, 0.0, 1.0)))
    dist = angular_dist * radius
    return h0 * jnp.exp(-(dist / d) ** 2)


def _small_earth_omega(p: dict) -> float:
    # An explicit ``rotating`` override must reach the mesh.
    return constants.Omega * p["small_earth_factor"] if p["rotating"] else 0.0


def _small_earth_mesh(mesh: VoronoiMesh, p: dict) -> VoronoiMesh:
    level = round(jnp.log2(jnp.sqrt(mesh.nCells / 12.0)).item())
    return create_voronoi_mesh(
        level, radius=constants.R_earth / p["small_earth_factor"],
        omega=_small_earth_omega(p))


def _solid_body_state(u0, theta_prime, rho_prime, z_s, mesh, height_coord,
                      terrain_metric, base_state) -> MPASNonHydrostaticState:
    """Dry state with ``u = u0 cos(lat)`` on the edges and w = 0 above ground."""
    n_levels = height_coord.n_levels
    # Edge-normal velocity: u_n = u0 * cos(lat_edge) * cos(angleEdge)
    u_edge_2d = u0 * jnp.cos(mesh.latEdge) * jnp.cos(mesh.angleEdge)
    u_data = jnp.broadcast_to(u_edge_2d[:, None], (mesh.nEdges, n_levels))
    # Ground w is kinematic, u.grad(z_s) (MPAS-A init, "for including terrain").
    w_data = jnp.zeros((mesh.nCells, n_levels + 1))
    _, w_sfc, _ = cross_surface_velocity(
        u_data, w_data, base_state.rho + rho_prime, terrain_metric.z_half_3d,
        height_coord.dz, mesh)
    return MPASNonHydrostaticState(
        u=Field(data=u_data, name="u", dims=("nEdges", "level"), units="m/s"),
        w=Field(data=w_data.at[:, -1].set(w_sfc), name="w",
                dims=("nCells", "level_half"), units="m/s"),
        theta_prime=Field(data=theta_prime, name="theta_prime",
                          dims=("nCells", "level"), units="K"),
        rho_prime=Field(data=rho_prime, name="rho_prime",
                        dims=("nCells", "level"), units="kg/m^3"),
        phis=Field(data=constants.g * z_s, name="phis", dims=("nCells",),
                   units="m^2/s^2"),
        tracers=Field(data=jnp.zeros((mesh.nCells, n_levels, 0)), name="tracers",
                      dims=("nCells", "level", "tracer"), units="kg/kg"),
    )


def legoesm_tc2_init_mpas(
    mesh: VoronoiMesh,
    n_levels: int = 48,
    subcase: str = "a",
    params: dict | None = None,
) -> tuple[MPASNonHydrostaticState, HeightCoordinate, TerrainMetric, VoronoiMesh, BaseState3D]:
    """Our own mountain flow on an MPAS Voronoi mesh (NOT the published
    DCMIP-2025 case, see :func:`dcmip2025_gap_flow_init_mpas`).

    Parameters
    ----------
    mesh : VoronoiMesh
        Original Earth-sized mesh.
    n_levels : int
        Number of vertical levels.
    subcase : str
        "a" for gap flow, "b" for vortex shedding.
    params : dict, optional
        Override default parameters.

    Returns
    -------
    state : MPASNonHydrostaticState
    height_coord : HeightCoordinate
    terrain_metric : TerrainMetric
    small_mesh : VoronoiMesh
        Mesh with small-Earth scaling applied.
    base_state : BaseState3D
        Physical-height base state; theta'=rho'=0 is relative to it.
    """
    p = {**LEGOESM_TC2_PARAMS, **(params or {})}

    small_mesh = _small_earth_mesh(mesh, p)

    # Isothermal reference state
    theta_fn = isothermal_theta_ref(T0=p["T0"])
    height_coord = create_height_coordinate(n_levels, p["H"], theta_fn)

    # Topography (nCells,)
    if subcase == "a":
        z_s = _mountain_chain_with_gap_mpas(
            small_mesh.latCell, small_mesh.lonCell, small_mesh.radius,
            h0=p["chain_h0"],
            chain_halfwidth_lon=p["chain_halfwidth_lon"],
            chain_halfwidth_lat=p["chain_halfwidth_lat"],
            gap_halfwidth=p["gap_halfwidth"],
            lon0=p["chain_lon"],
            lat0=p["gap_lat"],
        )
    elif subcase == "b":
        z_s = _gaussian_mountain_mpas(
            small_mesh.latCell, small_mesh.lonCell, small_mesh.radius,
            h0=p["mountain_h0"],
            d=p["mountain_d"],
            lat0=p["mountain_lat"],
            lon0=p["mountain_lon"],
        )
    else:
        raise ValueError(f"Unknown subcase: {subcase!r}. Use 'a' or 'b'.")

    terrain_metric = compute_terrain_metric(z_s, height_coord)

    # theta' = rho' = 0: the wind starts without a balancing pressure field.
    base_state = compute_base_state_3d(height_coord, terrain_metric, theta_fn)
    zeros = jnp.zeros((small_mesh.nCells, n_levels))
    state = _solid_body_state(p["u0"], zeros, zeros, z_s, small_mesh,
                              height_coord, terrain_metric, base_state)
    return state, height_coord, terrain_metric, small_mesh, base_state


def dcmip2025_gap_flow_init_mpas(
    mesh: VoronoiMesh,
    params: dict | None = None,
) -> tuple[MPASNonHydrostaticState, HeightCoordinate, TerrainMetric, VoronoiMesh, BaseState3D]:
    """DCMIP-2025 gap flow (case 2a) as published, with the outputs of
    :func:`legoesm_tc2_init_mpas`.

    Isothermal atmosphere in solid-body rotation, in balance with its pressure,
    over a mountain chain with a gap; ``params`` overrides
    ``DCMIP2025_GAP_FLOW_PARAMS`` (``{"rotating": False}`` is the paper's second
    configuration).  Run it with the model's own sponge off
    (``sponge_coeff=0``) and :func:`dcmip2025_gap_flow_damping` as
    ``physics_fn``.

    Known differences to the CAM-MPAS runs of the paper: levels follow the
    terrain linearly in height (as GungHo's, Eq. B7), not with a cos^6 decay;
    w starts at 0 except at the ground, where this core diagnoses it from u;
    R_d is 287.05 instead of 287.04 J/(kg K).
    """
    p = {**DCMIP2025_GAP_FLOW_PARAMS, **(params or {})}
    small_mesh = _small_earth_mesh(mesh, p)
    theta_fn = isothermal_theta_ref(T0=p["T0"])
    height_coord = create_height_coordinate_from_z_half(
        dcmip2025_gap_flow_z_half(p), theta_fn, T_anchor=p["T0"])
    z_s = dcmip2025_gap_flow_orography(
        small_mesh.latCell, small_mesh.lonCell, small_mesh.radius, p)
    terrain_metric = compute_terrain_metric(z_s, height_coord)
    base_state = compute_base_state_3d(
        height_coord, terrain_metric, theta_fn, T_anchor=p["T0"])

    pressure = isothermal_solid_body_pressure(
        small_mesh.latCell[:, None], terrain_metric.z_full_3d,
        small_mesh.radius, _small_earth_omega(p), p)
    state = _solid_body_state(
        p["u0"], p["T0"] / exner_function(pressure) - base_state.theta,
        pressure / (constants.R_d * p["T0"]) - base_state.rho, z_s, small_mesh,
        height_coord, terrain_metric, base_state)
    return state, height_coord, terrain_metric, small_mesh, base_state


def dcmip2025_gap_flow_damping(
    initial_state: MPASNonHydrostaticState,
    mesh: VoronoiMesh,
    terrain_metric: TerrainMetric,
    params: dict | None = None,
):
    """``physics_fn`` with the published Rayleigh damping, Eqs. 11 and 13.

    ``du/dt = -k_R (u - u(t=0))`` on the edge-normal wind above 10 km, which
    damps u and v towards the initial zonal wind; w, theta and rho are not
    touched, so mass is not either.  This is an external force: the energy and
    momentum it takes out or puts in leave or enter the atmosphere (the core's
    energy fixer counts the work and does not return it as heat).

    The core integrates it with its Runge-Kutta stages.  The paper steps the
    same equation backward in time every 45 s, which at the lid takes out 1 -
    1/1.45 = 31 % of a deviation where the equation itself takes out 36 %.
    """
    p = {**DCMIP2025_GAP_FLOW_PARAMS, **(params or {})}
    c1, c2 = mesh.cellsOnEdge
    z = terrain_metric.z_full_3d
    k_R = sponge_profile(0.5 * (z[c1] + z[c2]), p["H"],
                         p["H"] - p["damping_base"], 1.0 / p["damping_time"])
    u_ref = initial_state.u.data

    def physics_fn(state, *_):
        def zero(field, name):
            return field.replace(data=jnp.zeros_like(field.data), name=name)

        return MPASNonHydrostaticTendencies(
            du_dt=state.u.replace(data=-k_R * (state.u.data - u_ref), name="du_dt"),
            dw_dt=zero(state.w, "dw_dt"),
            dtheta_prime_dt=zero(state.theta_prime, "dtheta_prime_dt"),
            drho_prime_dt=zero(state.rho_prime, "drho_prime_dt"),
            dphis_dt=zero(state.phis, "dphis_dt"),
            dtracers_dt=zero(state.tracers, "dtracers_dt"),
        )

    return physics_fn
