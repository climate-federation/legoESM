"""Prescribed-wind tracer transport on MPAS Voronoi meshes.

Advects an arbitrary number of passive tracers using analytically
prescribed wind fields. The transport equation in sigma coordinates
uses the advective form on the unstructured C-grid:

    dq_i/dt = -(div(q_i * u) - q_i * div(u)) - sigma_dot dq_i/dsigma

The horizontal advection uses the identity:

    u . grad(q) = div(q * u) - q * div(u)

which is exact for constant q and avoids computing explicit gradients
on the Voronoi mesh. Divergence is computed via the TRiSK operator
(Ringler et al. 2010) and q at edges is obtained by simple averaging
of the two adjacent cell values.

Time is embedded in the TracerState pytree so that SSP-RK3 evaluates
the prescribed wind function at the correct intermediate times for
each Runge-Kutta stage.
"""

from __future__ import annotations

from functools import partial
from typing import Callable, NamedTuple

import math

import jax
import jax.numpy as jnp

from legoesm.core.flux_limiters import grad_safe_ratio, ratio_grad_floor
from legoesm.core.state import TracerState
from legoesm.core.operators_voronoi import (
    divergence_cell_3d,
    cell_to_edge_avg_3d,
)
from legoesm.grids.voronoi import VoronoiMesh
from legoesm.grids.vertical import (
    SigmaCoordinate,
    create_hybrid_coordinate,
    vertical_advection,
    vertical_advection_hybrid_van_leer_face_flux,
)
from legoesm.timestepping.dispatch import dispatch_integrator
from legoesm.timestepping.integration import IntegrationMixin


# Type alias for prescribed wind functions on MPAS meshes.
# Signature: (time, mesh, sigma_coord) -> (u_edge, sigma_dot)
#   u_edge:      shape (nEdges, nlev) — normal velocity at edges
#   sigma_dot:   shape (nCells, nlev+1) — vertical velocity at interfaces
WindFnMPAS = Callable[
    [float, VoronoiMesh, SigmaCoordinate],
    tuple[jax.Array, jax.Array],
]


class TracerTransportMPASConfig(NamedTuple):
    """Configuration for MPAS tracer transport model."""
    hyperdiff_coeff: float = 0.0
    time_integrator: str = "ssp_rk3"  # "ssp_rk3" | "ssp_rk34"/"ssp34" | "ssp_rk54"/"ssp45"
    # Horizontal tracer transport, mirroring
    # ``MPASPrimitiveEquationConfig.horizontal_tracer_advection``:
    # "centred" (default, the advective form below, unchanged) | "fct_pd"
    # (flux form + positive-definite Zalesak FCT, :func:`fct_pd_tracer_tendency`).
    horizontal_tracer_advection: str = "centred"
    # Smooth-minimum exponent k of the FCT limiter (``inf`` = hard Zalesak).
    fct_limiter_sharpness: float = 8.0


# ============================================================================
# Flux-form, positive-definite FCT (Zalesak 1979) horizontal + vertical
# ============================================================================

HORIZONTAL_TRACER_ADVECTION_SCHEMES = ("centred", "fct_pd")

# Integrators under which a limiter built for ONE forward-Euler step of size
# ``tau = dt`` keeps every stage positive: Shu-Osher form with non-negative
# weights whose every forward-Euler sub-step is <= dt.
#   ssp_rk3  (``timestepping/ssp_rk3.py`` docstring lines 8-10): sub-steps dt.
#   ssp_rk34 (``timestepping/ssp_rk34.py`` docstring lines 8-11): sub-steps dt/2.
#   ssp_rk54 (``timestepping/ssp_rk54.py`` coefficients lines 54-82, and the
#            scan tables ``_SHU_OSHER_A/B`` it folds): stage 1 sub-step
#            0.392 dt, later beta/alpha <= 0.663.
# ``tests/unit/test_tracer_fct_mpas.py`` asserts the ssp_rk54 ratios and runs
# every listed integrator on a test that goes negative if a sub-step exceeds dt.
FCT_POSITIVE_INTEGRATORS = frozenset({
    "ssp_rk3", "ssp3", "rk3", "ssp_rk3_scan", "ssp3_scan", "rk3_scan",
    "ssp_rk34", "ssp34", "rk34",
    "ssp_rk54", "ssp54", "ssp45", "rk54",
    "ssp_rk54_scan", "ssp54_scan", "rk54_scan",
})


def validate_horizontal_tracer_advection(scheme, sharpness, time_integrator,
                                         hybrid=True):
    """Fail-early guard on the STATIC tracer-advection selection.

    Raises ``ValueError`` for an unknown scheme, and for ``"fct_pd"`` with a
    limiter exponent that is not ``>= 1`` (``inf`` = hard limit), an
    integrator outside :data:`FCT_POSITIVE_INTEGRATORS` (the positivity proof
    is void there), or a non-hybrid vertical coordinate (``hybrid=False``).
    """
    if scheme not in HORIZONTAL_TRACER_ADVECTION_SCHEMES:
        raise ValueError(
            f"unknown horizontal_tracer_advection {scheme!r}; expected one of "
            f"{HORIZONTAL_TRACER_ADVECTION_SCHEMES}")
    if scheme == "centred":
        return
    k = float(sharpness)
    if not (k >= 1.0):          # also rejects NaN
        raise ValueError(
            f"fct_limiter_sharpness must be >= 1 (inf = hard Zalesak limit); "
            f"got {sharpness!r}")
    if time_integrator not in FCT_POSITIVE_INTEGRATORS:
        raise ValueError(
            f"horizontal_tracer_advection='fct_pd' needs an SSP integrator whose "
            f"forward-Euler sub-steps are <= dt; time_integrator="
            f"{time_integrator!r} is not one of {sorted(FCT_POSITIVE_INTEGRATORS)}")
    if not hybrid:
        raise ValueError(
            "horizontal_tracer_advection='fct_pd' is wired into the HYBRID "
            "vertical coordinate only (its vertical high-order flux is the "
            "hybrid van-Leer face flux); on the sigma lane it would not run. "
            "Use a hybrid vertical_coord or 'centred'.")


def smooth_min_one(r, sharpness):
    """Smooth ``min(1, r)`` for ``r >= 0``: ``r / (1 + r**k)**(1/k)``.

    ``<= min(1, r)`` for every finite ``k`` (so positivity survives the
    smoothing), ``-> min(1, r)`` as ``k -> inf``.  ``sharpness = inf`` (a
    STATIC Python float) selects the hard ``min(1, r)``.  Evaluated as
    ``min(1, r) / (1 + min(r, 1/r)**k)**(1/k)`` (algebraically identical) so
    ``r**k`` cannot overflow for large ``r``; both ``where`` operands are
    finite, so no NaN reaches the gradient.
    """
    if math.isinf(sharpness):
        return jnp.minimum(1.0, r)
    k = float(sharpness)
    big = r > 1.0
    s = jnp.where(big, 1.0 / jnp.where(big, r, 1.0), r)       # min(r, 1/r)
    m = jnp.where(big, 1.0, r)                                # min(1, r)
    return m / (1.0 + s ** k) ** (1.0 / k)


def tracer_edge_fluxes(q, mass_flux_edge, mesh):
    """Flux-form horizontal tracer fluxes on the MPAS C-grid.

    ``F_high = M_e (q1 + q2)/2`` (the centred cell-to-edge average the
    advective form uses) and the donor-cell ``F_low = max(M_e,0) q1 +
    min(M_e,0) q2``, with ``q1, q2`` the values in ``cellsOnEdge[0]`` and
    ``cellsOnEdge[1]`` (``M_e > 0`` flows 1 -> 2).

    Parameters
    ----------
    q : (nCells, nlev, n_tracers)
    mass_flux_edge : (nEdges, nlev)  ``M_e = u_e * dp_edge`` [Pa m/s]

    Returns
    -------
    (F_high, F_low), each (nEdges, nlev, n_tracers), per unit edge length.
    """
    nCells, nlev, n_tracers = q.shape
    q_flat = q.reshape(nCells, nlev * n_tracers)
    q1 = q_flat[mesh.cellsOnEdge[0]].reshape(-1, nlev, n_tracers)
    q2 = q_flat[mesh.cellsOnEdge[1]].reshape(-1, nlev, n_tracers)
    M = mass_flux_edge[..., None]
    f_high = M * (0.5 * (q1 + q2))
    f_low = jnp.maximum(M, 0.0) * q1 + jnp.minimum(M, 0.0) * q2
    return f_high, f_low


def fct_pd_tracer_tendency(q, dp, mass_flux_edge, mass_flux_vert,
                           flux_vert_high, mesh, tau, sharpness):
    """Flux-form tracer tendency with a positive-definite 3-D Zalesak FCT.

    ::

        dq/dt = [-(div_h F + delta_k G) + q (div_h M + delta_k mdot)] / dp

    with ``F, G`` the limited horizontal and vertical tracer fluxes, so a
    constant ``q`` has zero tendency and ``sum(dp q area)`` telescopes.

    Limiter (per cell, level, tracer; one call per RK stage on that stage's
    own ``q`` and ``dp``): low order = donor cell in both directions; the
    antidiffusive fluxes ``A = F_high - F_low`` are scaled by
    ``R = smin_k(1, Q/P)`` of their SENDING cell, where
    ``Q = dp (q + tau dq_low/dt) >= 0`` is the low-order forward-Euler update
    (the q-update the integrator performs, including its ``q (div M + delta
    mdot)`` term) and ``P = tau * (outgoing antidiffusive flux)`` in the same
    units.  Then ``q + tau dq/dt >= 0`` for any step ``<= tau``, provided the
    donor-cell inflow Courant number is <= 1 (``Q >= 0``; where it is not,
    ``Q`` is floored at 0 for ``R`` so ``R`` stays in [0, 1]).

    KNOWN DIFFERENCE (RULE 5): the reference (Zalesak 1979, positive-definite
    variant) uses the hard ``min(1, Q/P)``.  The default smooth minimum
    ``r/(1+r**k)**(1/k)`` (k = ``sharpness`` = 8) is everywhere ``<=`` the
    hard factor: it limits MORE (extra diffusion where ``Q/P`` is near 1) and
    keeps positivity; it breaks no invariant.  ``sharpness = inf`` recovers
    the reference (``tests/unit/test_tracer_fct_mpas.py`` matches it to a
    numpy Zalesak at rtol 1e-12 and pins the per-case smooth-vs-hard gap).

    Parameters
    ----------
    q : (nCells, nlev, n_tracers)
    dp : (nCells, nlev)  layer mass [Pa], > 0
    mass_flux_edge : (nEdges, nlev)  ``u_e * dp_edge`` [Pa m/s], > 0 from
        ``cellsOnEdge[0]`` to ``cellsOnEdge[1]``
    mass_flux_vert : (nCells, nlev+1)  interface mass flux [Pa/s], > 0
        downward, zero at the top and surface (index 0 = model top)
    flux_vert_high : (nCells, nlev+1, n_tracers)  high-order vertical tracer
        flux on the interfaces [Pa/s * q] (the van-Leer face flux)
    tau : scalar  forward-Euler step the limiter protects [s] (= dt)
    sharpness : static float  smooth-minimum exponent k (inf = hard)

    Returns
    -------
    (nCells, nlev, n_tracers) tendency [q/s].
    """
    nCells, nlev, n_tracers = q.shape
    nlt = nlev * n_tracers
    dtype = q.dtype

    # --- horizontal fluxes and the low-order divergences (one batched call) ---
    f_high, f_low = tracer_edge_fluxes(q, mass_flux_edge, mesh)
    n_edges = f_high.shape[0]
    a_h = (f_high - f_low).reshape(n_edges, nlt)               # antidiffusive
    _div = divergence_cell_3d(
        jnp.concatenate([mass_flux_edge, f_low.reshape(n_edges, nlt)], axis=-1),
        mesh)
    div_m = _div[:, :nlev]                                      # (nCells, nlev)
    div_f_low = _div[:, nlev:].reshape(nCells, nlev, n_tracers)

    # --- vertical donor-cell flux (interface i: cell above i-1, below i) ---
    mdot = mass_flux_vert[..., None]                            # (nCells, nlev+1, 1)
    q_above = jnp.concatenate([q[:, :1], q], axis=1)
    q_below = jnp.concatenate([q, q[:, -1:]], axis=1)
    g_low = jnp.maximum(mdot, 0.0) * q_above + jnp.minimum(mdot, 0.0) * q_below
    a_v = flux_vert_high - g_low                                # (nCells, nlev+1, ntr)
    dmdot = (mass_flux_vert[:, 1:] - mass_flux_vert[:, :-1])[..., None]
    conv_m = (div_m[..., None] + dmdot)                         # div_h M + delta mdot

    # --- low-order provisional update Q (Pa * q) ---
    dp3 = dp[..., None]
    dq_low_num = -(div_f_low + (g_low[:, 1:] - g_low[:, :-1])) + q * conv_m
    Q = dp3 * q + tau * dq_low_num

    # --- outgoing antidiffusive flux P (same units) ---
    eoc = mesh.edgesOnCell                                      # (maxEdges, nCells)
    eoc_safe = jnp.maximum(eoc, 0)
    w = (mesh.edgeSignOnCell * (eoc >= 0) * mesh.dvEdge[eoc_safe])  # (maxEdges, nCells)
    a_g = a_h[eoc_safe]                                         # (maxEdges, nCells, nlt)
    out_h = jnp.sum(jnp.maximum(w[..., None] * a_g, 0.0), axis=0) / mesh.areaCell[:, None]
    out_v = jnp.maximum(-a_v[:, :-1], 0.0) + jnp.maximum(a_v[:, 1:], 0.0)
    P = tau * (out_h.reshape(nCells, nlev, n_tracers) + out_v)

    # --- limiter factor R in [0, 1] (1 where nothing flows out) ---
    pos = P > 0.0
    r = grad_safe_ratio(jnp.maximum(Q, 0.0), jnp.where(pos, P, 1.0),
                        P > ratio_grad_floor(dtype))
    R = jnp.where(pos, smooth_min_one(r, sharpness), 1.0)

    # --- scale each antidiffusive flux by its SENDING cell's R ---
    R_flat = R.reshape(nCells, nlt)
    a_h_lim = a_h * jnp.where(a_h > 0.0, R_flat[mesh.cellsOnEdge[0]],
                              R_flat[mesh.cellsOnEdge[1]])
    R_above = jnp.concatenate([R[:, :1], R], axis=1)
    R_below = jnp.concatenate([R, R[:, -1:]], axis=1)
    a_v_lim = a_v * jnp.where(a_v > 0.0, R_above, R_below)

    div_a = divergence_cell_3d(a_h_lim, mesh).reshape(nCells, nlev, n_tracers)
    g = g_low + a_v_lim
    num = -(div_f_low + div_a + (g[:, 1:] - g[:, :-1])) + q * conv_m
    return num / dp3


def tracer_horizontal_advection(q, u_edge, mesh):
    """Advective-form horizontal tracer tendency ``-(div(q u) - q div(u))``
    on the MPAS C-grid.

    SHARED, vertical-coordinate-INDEPENDENT kernel: reused by BOTH the sigma
    standalone ``tracer_advection_tendency`` AND the hybrid coupled PE
    (``primitive_eq_mpas.mpas_hydrostatic_tendencies``), each of which then
    adds its OWN matching vertical advection (``vertical_advection`` for
    sigma, ``vertical_advection_hybrid_van_leer`` for the hybrid dycore).  Keeping the
    horizontal numerics in one place avoids duplicating the gather +
    divergence across the two paths.

    Parameters
    ----------
    q : (nCells, nlev, n_tracers)
    u_edge : (nEdges, nlev)   edge-normal advecting velocity
    mesh : VoronoiMesh

    Returns
    -------
    (nCells, nlev, n_tracers) horizontal advective tendency.
    """
    nCells, nlev, n_tracers = q.shape

    # ``divergence_cell_3d`` and ``cell_to_edge_avg_3d`` accept any trailing
    # axis as passive, so fold tracers into the level axis to run the
    # gather + divergence ONCE for all tracers instead of n_tracers
    # vmap'd graphs.
    q_flat = q.reshape(nCells, nlev * n_tracers)
    q_edge_flat = cell_to_edge_avg_3d(q_flat, mesh)               # (nEdges, nlev*n_tracers)
    n_edges = q_edge_flat.shape[0]
    # Multiply by u_edge via reshape→multiply→reshape so u_edge (nEdges, nlev)
    # broadcasts against the tracer axis without materializing a tile.
    q_edge = q_edge_flat.reshape(n_edges, nlev, n_tracers)
    flux = q_edge * u_edge[..., None]                              # (nEdges, nlev, n_tracers)
    flux_flat = flux.reshape(n_edges, nlev * n_tracers)

    # Batch ``div(u)`` (shared across tracers) with the per-tracer
    # ``div(q*u)`` flux divergences into a single ``divergence_cell_3d``
    # call by concatenating along the trailing axis.  ``div(u)`` claims
    # the first ``nlev`` slots; the per-tracer ``div(q*u)`` claims the
    # rest.  ``n_tracers + 1`` divergences → 1.
    _u_and_flux = jnp.concatenate(
        [u_edge, flux_flat], axis=-1,
    )  # (nEdges, nlev*(1 + n_tracers))
    _u_flux_div = divergence_cell_3d(_u_and_flux, mesh)
    div_u_3d = _u_flux_div[:, :nlev]                # (nCells, nlev)
    div_qu_flat = _u_flux_div[:, nlev:]             # (nCells, nlev*n_tracers)
    div_qu = div_qu_flat.reshape(nCells, nlev, n_tracers)
    return -(div_qu - q * div_u_3d[..., None])


def tracer_advection_tendency(q, u_edge, sigma_dot, mesh, sigma_coord):
    """Full sigma-coordinate advective tracer tendency = shared horizontal
    (:func:`tracer_horizontal_advection`) + sigma vertical advection.  Used by
    the standalone prescribed-wind model; the hybrid PE builds its own
    (horizontal + ``vertical_advection_hybrid_van_leer``)."""
    horiz_adv = tracer_horizontal_advection(q, u_edge, mesh)

    # Vertical advection — local stencil along axis -1, no halo cost.
    # ``vertical_advection`` hard-codes axis -1 as nlev, so vmap over
    # the trailing tracer axis (with sigma_dot/sigma_coord captured).
    def _vert_one(q_one):
        return vertical_advection(q_one, sigma_dot, sigma_coord)

    vert_adv = jax.vmap(_vert_one, in_axes=-1, out_axes=-1)(q)

    return horiz_adv + vert_adv


def tracer_tendencies_mpas(
    state: TracerState,
    mesh: VoronoiMesh,
    sigma_coord: SigmaCoordinate,
    wind_fn: WindFnMPAS,
    config: TracerTransportMPASConfig = TracerTransportMPASConfig(),
    dt=None,
) -> TracerState:
    """Compute tracer transport tendencies on an MPAS Voronoi mesh.

    Thin prescribed-wind wrapper around the shared
    :func:`tracer_advection_tendency` kernel.  Returns a TracerState-shaped
    pytree of tendencies for use with ssp_rk3_step (which requires
    tendency_fn to return the same pytree structure as the state).

    Parameters
    ----------
    state : TracerState
        Current state with tracers shape (nCells, nlev, n_tracers) and
        scalar time.
    mesh : VoronoiMesh
        Voronoi mesh.
    sigma_coord : SigmaCoordinate
        Vertical coordinate.
    wind_fn : WindFnMPAS
        Prescribed wind function: (t, mesh, sigma_coord) -> (u_edge, sigma_dot).
    config : TracerTransportMPASConfig
        Optional configuration.
    dt : float, optional
        Time step [s]; REQUIRED for ``horizontal_tracer_advection="fct_pd"``
        (the limiter protects a forward-Euler step of this size).

    Returns
    -------
    TracerState
        Tendency pytree: dtracers_dt and dtime_dt = 1.0.
    """
    t = state.time.data  # scalar time
    q = state.tracers.data  # (nCells, nlev, n_tracers)

    # Get prescribed winds at current time
    u_edge, sigma_dot = wind_fn(t, mesh, sigma_coord)  # (nEdges, nlev), (nCells, nlev+1)

    validate_horizontal_tracer_advection(
        config.horizontal_tracer_advection, config.fct_limiter_sharpness,
        config.time_integrator)
    if config.horizontal_tracer_advection == "fct_pd":
        if dt is None:
            raise ValueError(
                "horizontal_tracer_advection='fct_pd' needs the time step: "
                "pass dt= to tracer_tendencies_mpas")
        # The sigma coordinate at a constant surface pressure p_ref is the
        # hybrid coordinate A = 0, B = sigma: layer mass dp = dsigma * p_ref,
        # interface mass flux sigma_dot * p_ref.  Built from the closed-over
        # (constant) coordinate at trace time.
        with jax.ensure_compile_time_eval():
            hyb = create_hybrid_coordinate(
                sigma_coord.n_levels, jnp.zeros_like(sigma_coord.sigma_half),
                sigma_coord.sigma_half, dtype=q.dtype)
        p_s = jnp.full((q.shape[0],), hyb.p_ref, dtype=q.dtype)
        dp = jnp.broadcast_to(hyb.dB * hyb.p_ref, q.shape[:2])
        mdot = sigma_dot * hyb.p_ref
        g_high = jax.vmap(
            lambda qk: vertical_advection_hybrid_van_leer_face_flux(
                qk, mdot, p_s, hyb),
            in_axes=-1, out_axes=-1)(q)
        dq_dt = fct_pd_tracer_tendency(
            q, dp, u_edge * cell_to_edge_avg_3d(dp, mesh), mdot, g_high, mesh,
            dt, config.fct_limiter_sharpness)
    else:
        dq_dt = tracer_advection_tendency(q, u_edge, sigma_dot, mesh, sigma_coord)

    # Hyperdiffusion placeholder — MPAS scalar hyperdiffusion is not yet
    # available in operators_voronoi; tendency contribution is zero.
    return TracerState(
        tracers=state.tracers.replace(data=dq_dt),
        time=state.time.replace(data=jnp.ones_like(t)),  # dtime/dt = 1.0
    )


class TracerTransportMPASModel(IntegrationMixin):
    """Prescribed-wind tracer transport model on an MPAS Voronoi mesh.

    Parameters
    ----------
    mesh : VoronoiMesh
        Voronoi mesh.
    sigma_coord : SigmaCoordinate
        Vertical coordinate.
    wind_fn : WindFnMPAS
        Prescribed wind function: (t, mesh, sigma_coord) -> (u_edge, sigma_dot).
    config : TracerTransportMPASConfig, optional
        Model configuration.

    Example
    -------
    >>> mesh = create_voronoi_mesh(2562)
    >>> sigma = create_sigma_coordinate(30)
    >>> model = TracerTransportMPASModel(mesh, sigma, prescribed_wind)
    >>> state = init_tracers(mesh, sigma)
    >>> state_new = model.step(state, dt=1800.0)
    """

    def __init__(
        self,
        mesh: VoronoiMesh,
        sigma_coord: SigmaCoordinate,
        wind_fn: WindFnMPAS,
        config: TracerTransportMPASConfig | None = None,
    ):
        self.mesh = mesh
        self.sigma_coord = sigma_coord
        self.wind_fn = wind_fn
        self.config = config or TracerTransportMPASConfig()

    def tendencies(self, state: TracerState) -> TracerState:
        """Compute tendencies (pure function wrapper)."""
        return tracer_tendencies_mpas(
            state, self.mesh, self.sigma_coord, self.wind_fn, self.config
        )

    @partial(jax.jit, static_argnums=(0,))
    def step(self, state: TracerState, dt: float) -> TracerState:
        """Advance one time step.

        Parameters
        ----------
        state : TracerState
            Current state.
        dt : float
            Time step [seconds].

        Returns
        -------
        TracerState : State after one time step.
        """
        def tendency_fn(s):
            return tracer_tendencies_mpas(
                s, self.mesh, self.sigma_coord, self.wind_fn, self.config,
                dt=dt,
            )

        return dispatch_integrator(
            state, tendency_fn, dt, self.config.time_integrator,
        )

    # integrate() and integrate_scan() inherited from IntegrationMixin
