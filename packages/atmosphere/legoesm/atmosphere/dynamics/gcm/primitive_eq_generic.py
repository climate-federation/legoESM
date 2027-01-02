"""Hydrostatic primitive equations written once over the grid operator contract.

One form per term, shared by the lat-lon C-grid and the MPAS / TRiSK mesh.
The lat-lon and MPAS primitive-equation models (serial, lat-band SPMD, MPI,
sharded MPAS) compute their tendencies here, with the form named by their
config's ``vertical_form``::

    dvel/dt = -grad(Phi + KE) - R_d T_face grad(L) + vorticity term
              + vertical momentum advection + dissipation
    dT/dt   = -div(T_face vel) + T div(vel)                 (horizontal)
              + theta-form vertical transport                (includes kappa T F / p)
              + kappa T omega_ps / (p + eps) + kappa T vel.grad(L)
    dp_s/dt = -sum_k div(dp_face vel) / (B or sigma range)  (raw continuity)

``L`` is the Simmons-Burridge (1981) full-level ``ln p_k`` on a hybrid
coordinate and ``ln p_s`` on sigma; the pressure gradient and ``vel.grad(L)``
use differences of the SAME discrete ``L``.  ``omega_ps`` is the surface-pressure
part of omega (``B_k dp_s/dt`` or ``sigma_k dp_s/dt``); the vertical-motion part
sits inside the theta-form vertical term, so it is not counted twice.  There is
no in-tendency temperature floor (the ``"legacy"`` lat-lon form keeps its
50 K floor, below).

Grid-specific numerics are plug-ins (:class:`PEOperators`): face interpolation,
kinetic energy, the Coriolis / PV-flux term, ``vel.grad(L)`` (lat-lon averages
face products to cells; MPAS uses ``div(vel L_face) - L div(vel)``), the
optional lat-lon PPM temperature flux, damping, tracers, the surface-pressure
post-hook (lat-lon zero-mean, MPAS del-4) and the velocity boundary condition.
Lat-lon SPMD packed exchanges are not used: the plain operators are called.

Vertical form, chosen by ``vertical_form``; when a caller passes none, the
config's own ``vertical_form`` is used (user decision 2026-11-10; the model
configs default to ``"legacy"``).  Validated, raises on unknown:

* ``"sb81_theta"`` -- the form above (SB81 ``ln p_k`` PGF, theta-form vertical
  T, omega_ps split).  Not energy-conserving: the upwind theta transport
  creates energy (6-day JW drift +4.6e-4 lat-lon, +5.5e-4 MPAS).
* ``"as83"`` -- Arakawa-Suarez (1983), hybrid coordinate only: layer Exner
  ``pi_k``, PGF ``-grad(Phi + K) - c_p theta_f grad(pi)``, hydrostatic
  ``Phi_k - Phi_{k+1} = c_p theta_{k+1/2} (pi_{k+1} - pi_k)``, mass-weighted
  theta transport with the SAME face theta, centred vertical transports, and on
  lat-lon the TRiSK-form kinetic energy and an energy-neutral Coriolis term.
  The semi-discrete total energy is conserved to round-off.
  KNOWN DIFFERENCE (#1029): an isothermal atmosphere at rest over terrain is
  not exactly at rest -- the hybrid column quadrature is not isothermal-exact
  (measured on the DCMIP 2-0-0 mountain, hybrid L20: max |dv/dt| 9.1e-6 m/s^2
  MPAS, 1.3e-5 lat-lon; the ``"sb81_theta"`` form: 2e-16 / 2e-15).
* ``"as83_logmean"`` -- ``"as83"`` with the log-mean face theta (exact for
  isothermal pairs; same energy identity).
* ``"legacy"`` -- TEMPORARY, kept so production runs stay comparable with past
  ones; retired after the A/B of the forms above.  Each grid's pre-core body,
  moved unchanged (``latlon_legacy_pe_tendencies``,
  ``mpas_legacy_pe_tendencies``), with every parallel-lane option.  KNOWN
  DEFECTS, fixes pending the A/B: #930 on lat-lon (split vertical temperature
  transport: 2dz dry-adiabat residual 6.3e-3 K/s, 24 levels); #1029 on MPAS
  (analytic ``B p_s / p`` factor: spurious max |du/dt| 5.9e-5 m/s^2 at rest
  over the DCMIP mountain, hybrid L20); the lat-lon in-tendency ``T_min``
  (50 K) floor, a hard clip that neither conserves nor is smooth.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from legoesm.grids.operator_adapters import latlon_sw_grid_operators, mpas_neighbour_operators
from legoesm.grids.vertical import (
    VERTICAL_ADVECTION_SCHEMES,
    HybridSigmaPressureCoordinate,
    as83_geopotential,
    as83_interface_theta,
    as83_layer_exner,
    as83_logmean_face_weight,
    as83_vertical_theta_flux,
    compute_geopotential,
    compute_geopotential_hybrid,
    compute_mass_flux_from_cumsum,
    compute_omega_hybrid,
    compute_pressure_velocity,
    compute_sigma_dot_from_cumsum,
    dp_from_hybrid,
    pressure_from_hybrid,
    pressure_from_sigma,
    sb81_full_level_ln_p,
    sigma_as_hybrid,
    vertical_advection,
    vertical_advection_hybrid,
    vertical_advection_hybrid_ppm,
    vertical_advection_hybrid_sb,
    vertical_advection_theta,
    vertical_advection_theta_hybrid,
)

from legoesm import constants
from legoesm.core.precision import round_to
from legoesm.thermo import density_temperature

Edge = tuple[jax.Array, ...]
Ctx = dict[str, Any]

# Smooth 1/p protection of the explicit omega/p term (kept from the lat-lon core).
_P_EPS = 1e-10


class PEOperators(NamedTuple):
    """Grid operator contract plus the grid plug-ins around the shared core."""

    grid_ops: Any
    to_face: Callable[[jax.Array], Edge]          # cell (..., k) -> faces
    kinetic_energy: Callable[[Edge], jax.Array]
    vorticity_term: Callable[[Ctx, Edge], Edge]   # (ctx, dvel) -> dvel
    v_dot_grad_L: Callable[[Ctx], jax.Array]
    horizontal_T: Callable[[Ctx], jax.Array] | None   # None -> shared flux form
    dissipation: Callable[[Ctx, Edge, jax.Array], tuple[Edge, jax.Array]]
    tracers: Callable[[Ctx], Any]
    ps_post: Callable[[Ctx, jax.Array], jax.Array]
    boundary: Callable[[Edge], Edge]
    vert_scheme: str
    p_floor: float
    p_ceil: float
    vertical_form: str
    face_pairs: Callable[[jax.Array], tuple]      # cell -> ((f1, f2) per face family)
    # as83: d theta/dt [K/s] by vertical transport, (theta, mass_flux, p_s, coord);
    # None = the form's own centred, energy-conserving face theta.
    vertical_theta: Callable[..., jax.Array] | None = None
    # hybrid: dv/dt [m/s2] of one face family by vertical transport, (vel, face mass
    # flux, face p_s, coord); None = vertical_momentum_advection.
    vertical_wind: Callable[..., jax.Array] | None = None
    # as83: face theta of the sideways transport, (theta, vel) -> Edge; None = the
    # face theta of the pressure force, which closes the column energy.
    transport_theta: Callable[..., Edge] | None = None


VERTICAL_FORMS = ("as83", "as83_logmean", "sb81_theta", "legacy")


def resolve_latlon_vertical_form(config: Any) -> str:
    """The lat-lon config's concrete vertical form: ``"auto"`` -> ``"as83"``,
    or ``"legacy"`` when ``config.vert_advection_scheme`` is set explicitly
    (it selects the legacy / sb81_theta vertical T transport only, so such a
    config keeps the form it ran before the default moved; vote 2026-11-29,
    codex A, author A -- the driver's ``resolve_vertical_form`` rule).  Any
    other value is returned unchanged."""
    form = config.vertical_form
    if form != "auto":
        return form
    return "as83" if config.vert_advection_scheme == "auto" else "legacy"


def _resolve_form(vertical_form: str | None, config: Any) -> str:
    """An explicit ``vertical_form`` wins; ``None`` means the config's own
    (``"auto"`` resolved by :func:`resolve_latlon_vertical_form`)."""
    form = config.vertical_form if vertical_form is None else vertical_form
    if form == "auto":   # lat-lon only (the MPAS config has no "auto")
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationConfig)
        if isinstance(config, CGridLatLonPrimitiveEquationConfig):
            form = resolve_latlon_vertical_form(config._replace(vertical_form="auto"))
    _check_vertical_form(form)
    return form


def _check_vertical_form(vertical_form: str) -> None:
    if vertical_form not in VERTICAL_FORMS:
        raise ValueError(f"unknown vertical_form {vertical_form!r}; expected one of "
                         f"{VERTICAL_FORMS}")


def _as_tuple(x: Any) -> tuple:
    return x if isinstance(x, tuple) else (x,)


def vertical_momentum_advection(vel: jax.Array, vv_face: jax.Array, ps_face: jax.Array,
                                sigma_coord: Any, hybrid: bool, scheme: str,
                                centred: bool = False) -> jax.Array:
    """Column vertical advection of one velocity family at its faces; ``centred``
    selects the Simmons-Burridge centred form (conserves kinetic energy)."""
    if hybrid:
        if centred:
            return vertical_advection_hybrid_sb(vel, vv_face, ps_face, sigma_coord)
        return vertical_advection_hybrid(vel, vv_face, ps_face, sigma_coord)
    return vertical_advection(vel, vv_face, sigma_coord, scheme=scheme)


def theta_form_vertical_conversion(f, vert_vel, p_s, coord, hybrid, scheme):
    """The conversion part ``kappa f F / p`` of the theta-form vertical
    temperature transport (``vertical_advection_theta[_hybrid]``, which holds
    ``-F df/dp + kappa f F/p``), as that operator applied to ``f`` minus the
    plain vertical advection it wraps (same scheme, same lane).  Used on
    ``f = T_v - T`` so the vertical omega-alpha conversion carries ``T_v``.
    ``vert_vel``: the interface mass flux (hybrid) or sigma-dot (sigma)."""
    if hybrid:
        sb = scheme == "sb"
        adv = vertical_advection_hybrid_sb if sb else vertical_advection_hybrid
        return (vertical_advection_theta_hybrid(f, vert_vel, p_s, coord, conservative=sb)
                - adv(f, vert_vel, p_s, coord))
    if scheme == "sb":
        plain = vertical_advection_hybrid_sb(f, p_s[..., None] * vert_vel, p_s,
                                             sigma_as_hybrid(coord))
    else:
        plain = vertical_advection(f, vert_vel, coord, scheme=scheme)
    return vertical_advection_theta(f, vert_vel, p_s, coord, scheme=scheme) - plain


def _tracer_array(t):
    from legoesm.core.field import Field
    return t.data if isinstance(t, Field) else t


def moist_density_temperature(T: jax.Array, tracers: Any, condensate=None) -> jax.Array:
    """The temperature the hydrostatics, PGF and omega-alpha conversion use:
    the density temperature ``T_rho = T (1 + (R_v/R_d - 1) q_v - q_cond)``
    (``legoesm.thermo.density_temperature``) with ``q_v`` and the condensate
    ``q_cond`` = sum of the condensate-MASS species the state carries
    (``condensate``: the microphysics scheme's declaration, default
    ``CONDENSATE_TRACERS``), all
    mass fractions of the moist air (``p_s`` is the total surface pressure:
    exact); an absent species is zero.  Returns ``T`` itself (the same array)
    when the state carries no water species at all: the dry path bit for
    bit; all water zero is exact too."""
    from legoesm.core.conservation import CONDENSATE_TRACERS
    if condensate is None:
        condensate = CONDENSATE_TRACERS
    if not tracers or not any(nm in tracers for nm in ("q_v",) + tuple(condensate)):
        return T
    q_v = (jnp.asarray(_tracer_array(tracers["q_v"]), dtype=T.dtype)
           if "q_v" in tracers else 0.0)
    q_c = 0.0
    for nm in condensate:
        if nm in tracers:
            q_c = q_c + jnp.asarray(_tracer_array(tracers[nm]), dtype=T.dtype)
    return density_temperature(T, q_v, q_c)


def primitive_equation_tendencies(
    T: jax.Array, vel: Edge, p_s: jax.Array, phis: jax.Array,
    sigma_coord: Any, ops: PEOperators, tracers: Any = None, condensate=None,
    *, minimal_ctx: bool = False,
) -> tuple[Edge, jax.Array, jax.Array, Any, Ctx]:
    """``(dvel, dT, dp_s, tracer_tends, ctx)`` for any grid; ``vel`` is a tuple of
    face families with the level axis last.

    Moisture enters buoyancy (user rule; CAM-EUL/CAM-FV, Collins et al. 2004
    sec. 3.1, with the condensate loading of the user rule): with the water
    mass fractions in ``tracers`` (``p_s`` total) the hydrostatic geopotential,
    the PGF and the omega-alpha conversion use the density temperature
    ``T_v = T (1 + (R_v/R_d - 1) q_v - q_cond)`` (:func:`moist_density_temperature`;
    as83: ``theta_v = T_v/pi`` in the hydrostatic relation and the PGF), with
    the DRY ``c_p``.  The
    transported variable stays ``T`` (``theta``).  On the Arakawa-Suarez form
    the moist conversion is added as the ``delta = theta_v - theta`` part of
    each AS83 energy pair -- horizontal ``div(X pi_bar) - pi div(X)``,
    ``X = F_f delta_f`` (summation by parts against the face PGF), the
    interface ``F delta_{k+1/2} (pi_{k+1} - pi_k)`` split at the interface
    Exner ``P_{k+1/2}`` between the two layers, and ``delta dpi/dp_s dp_s/dt`` -- so the semi-discrete energy
    ``sum (c_pd T + K) dp/g + phis p_s/g`` stays conserved to round-off.
    No ``q_v`` tracer is the dry path bit for bit."""
    R_d, kappa = constants.R_d, constants.kappa
    hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    _check_vertical_form(ops.vertical_form)
    if ops.vertical_form == "legacy":
        raise ValueError("the legacy form has no shared skeleton; call "
                         "cgrid_latlon_pe_tendencies / mpas_pe_tendencies")
    as83 = ops.vertical_form != "sb81_theta"
    if as83 and not hybrid:
        raise ValueError("the Arakawa-Suarez vertical form needs a hybrid coordinate; "
                         "use vertical_form=\"sb81_theta\" on sigma")
    vert_scheme = ops.vert_scheme
    if vert_scheme == "auto":   # the lat-lon default, resolved on the coordinate
        vert_scheme = resolve_latlon_vert_scheme(vert_scheme, ops.vertical_form, hybrid)
    gops = ops.grid_ops
    # In mixed the state is fp32 and carries p_s in fp64 (#1675).  Here p_s is
    # rounded, or every layer mass would turn fp64; the continuity below sums
    # the (fp32) mass fluxes in fp64, so they still cancel between cells.
    acc, p_s = p_s.dtype, round_to(p_s, T.dtype)
    p_s = jnp.clip(p_s, ops.p_floor, ops.p_ceil)
    Tv = moist_density_temperature(T, tracers, condensate)
    moist = Tv is not T
    if hybrid:
        dp = dp_from_hybrid(sigma_coord, p_s)
        p_full = None if (as83 and minimal_ctx) else pressure_from_hybrid(sigma_coord, p_s)
        if as83:   # Arakawa-Suarez (1983): Exner pi replaces ln p, c_p theta replaces R T
            P_half, pi, dpi_dps = as83_layer_exner(sigma_coord, p_s)
            theta = T / pi
            theta_half = as83_interface_theta(theta, P_half, pi)
            if moist:
                theta_v = Tv / pi
                theta_v_half = as83_interface_theta(theta_v, P_half, pi)
            else:
                theta_v, theta_v_half = theta, theta_half
            Phi = as83_geopotential(theta_v, theta_v_half, P_half, pi, phis)
            L = pi
        else:
            Phi = compute_geopotential_hybrid(Tv, p_s, sigma_coord, phis)
            L = sb81_full_level_ln_p(sigma_coord, p_s)            # (..., nlev)
    else:
        p_full = pressure_from_sigma(sigma_coord.sigma_full, p_s)
        dp = p_s[..., None] * sigma_coord.dsigma.astype(p_s.dtype)
        Phi = compute_geopotential(Tv, p_s, sigma_coord, phis)
        L = jnp.log(p_s)[..., None]                           # (..., 1)
    nlev = T.shape[-1]

    # Pressure gradient: grad(Phi + KE) + R_d T_face grad(L).
    # On distributed halo backends, batch [B, L] and cell->face fields to
    # minimize MPI/SPMD exchanges; on the local backend, keep 32-level tensors
    # separate so intermediates stay in cache (faster on both GPU and CPU).
    from legoesm.grids.halo import get_halo_backend
    _local_halo = get_halo_backend() == "local"
    ke = ops.kinetic_energy(vel)
    B = Phi + ke
    if _local_halo:
        _bl_dt = jnp.result_type(B, L)
        dB = _as_tuple(gops.gradient(B.astype(_bl_dt)))
        dL = _as_tuple(gops.gradient(L.astype(_bl_dt)))
    else:
        grads = _as_tuple(gops.gradient(jnp.concatenate([B, L], axis=-1)))
        dB = tuple(g[..., :nlev] for g in grads)
        dL = tuple(g[..., nlev:] for g in grads)
    if as83:
        T_face = None if minimal_ctx else ops.to_face(T)
        pi_f = None
        if ops.vertical_form == "as83":
            _can_pack_faces = (
                (not _local_halo)
                and len({
                    x.dtype
                    for x in (dp, theta, *((theta_v, pi) if moist else ()), p_s)
                }) == 1
            )
            if not _can_pack_faces:
                dp_face = ops.to_face(dp)
                theta_f = ops.to_face(theta)
                theta_v_f = ops.to_face(theta_v) if moist else theta_f
                pi_f = ops.to_face(pi) if moist else None
                ps_face = tuple(f[..., 0] for f in ops.to_face(p_s[..., None]))
            else:
                face_parts = [dp, theta]
                if moist:
                    face_parts.extend([theta_v, pi])
                face_parts.append(p_s[..., None])
                packed_f = ops.to_face(jnp.concatenate(face_parts, axis=-1))
                dp_face = tuple(f[..., :nlev] for f in packed_f)
                theta_f = tuple(f[..., nlev:2 * nlev] for f in packed_f)
                if moist:
                    theta_v_f = tuple(f[..., 2 * nlev:3 * nlev] for f in packed_f)
                    pi_f = tuple(f[..., 3 * nlev:4 * nlev] for f in packed_f)
                    ps_face = tuple(f[..., 4 * nlev] for f in packed_f)
                else:
                    theta_v_f = theta_f
                    ps_face = tuple(f[..., 2 * nlev] for f in packed_f)
        else:
            def _face_theta(th):
                return tuple(
                    as83_logmean_face_weight(p1, p2) * (t1 - t2) + t2
                    for (t1, t2), (p1, p2) in zip(ops.face_pairs(th), ops.face_pairs(pi)))
            theta_f = _face_theta(theta)
            theta_v_f = _face_theta(theta_v) if moist else theta_f
            dp_face = ops.to_face(dp)
            ps_face = tuple(f[..., 0] for f in ops.to_face(p_s[..., None]))
        pgf_coef = tuple(constants.c_pd * f for f in theta_v_f)
    else:
        T_face = ops.to_face(T)
        Tv_face = ops.to_face(Tv) if moist else T_face
        pgf_coef = tuple(R_d * f for f in Tv_face)
        dp_face = ops.to_face(dp)
        ps_face = tuple(f[..., 0] for f in ops.to_face(p_s[..., None]))
    dvel = tuple(-(db + c * dl) for db, c, dl in zip(dB, pgf_coef, dL))

    ctx: Ctx = dict(T=T, vel=vel, p_s=p_s, p_full=p_full, dp=dp, dp_face=dp_face,
                    L=L, dL=dL, T_face=T_face, pgf_coef=pgf_coef, hybrid=hybrid, sigma_coord=sigma_coord,
                    Phi=Phi, phis=phis, ke=ke)
    # Each additive term, for budget attribution (unused outputs are dead code under jit).
    terms: Ctx = {"pgf": dvel}
    dvel_in = dvel
    dvel = ops.vorticity_term(ctx, dvel)
    terms["coriolis"] = tuple(a - b for a, b in zip(dvel, dvel_in))

    # Raw continuity (no global correction here).
    mass_flux_horiz = tuple(df * v for df, v in zip(dp_face, vel))
    div_dp = gops.divergence(*(mf.astype(acc) for mf in mass_flux_horiz))
    cumsum = jnp.cumsum(div_dp, axis=-1)
    D = cumsum[..., -1:]
    dps_acc = -D[..., 0] / (sigma_coord.B_range if hybrid
                            else 1.0 - sigma_coord.sigma_half[0])
    div_dp, cumsum, D, dps = (x.astype(T.dtype)
                              for x in (div_dp, cumsum, D, dps_acc))
    if hybrid:
        vv = compute_mass_flux_from_cumsum(cumsum, D, sigma_coord)
        vert_T = None if as83 else vertical_advection_theta_hybrid(
            T, vv, p_s, sigma_coord, conservative=(vert_scheme == "sb"))
        omega_ps = sigma_coord.B_full * dps[..., None]
    else:
        vv = compute_sigma_dot_from_cumsum(cumsum, D, p_s, sigma_coord)
        vert_T = vertical_advection_theta(T, vv, p_s, sigma_coord, scheme=vert_scheme)
        omega_ps = sigma_coord.sigma_full * dps[..., None]
    ctx.update(div_dp=div_dp, vert_vel=vv, dps_raw=dps, cumsum_dp=cumsum,
               mass_flux_horiz=mass_flux_horiz)

    mom_coord, mom_hybrid = sigma_coord, hybrid
    if not hybrid and vert_scheme == "sb":
        # sigma + 'sb' (MPAS; sigma IS hybrid with A = 0): the hybrid lane's
        # upwind face-wind operator on the A = 0 view, face-averaged interface
        # mass flux p_s * sigma_dot -- the legacy lane's routing.
        mom_coord, mom_hybrid = sigma_as_hybrid(sigma_coord), True
        vv_face = ops.to_face(p_s[..., None] * vv)
    else:
        vv_face = ops.to_face(vv)
    if ops.vertical_wind is not None and not hybrid:
        raise ValueError("wind_vertical_scheme='ppm' is hybrid-only")
    terms["vert_mom"] = tuple(
        vertical_momentum_advection(v, vf, pf, mom_coord, mom_hybrid, vert_scheme,
                                    centred=as83)
        if ops.vertical_wind is None else ops.vertical_wind(v, vf, pf, mom_coord)
        for v, vf, pf in zip(vel, vv_face, ps_face))
    dvel = tuple(d + a for d, a in zip(dvel, terms["vert_mom"]))

    if (not as83) or (not minimal_ctx):
        div_u = gops.divergence(*vel)
        ctx["div_u"] = div_u
        if not minimal_ctx:
            ctx["v_grad_ps"] = (
                gops.divergence(*(f[..., None] * v for f, v in zip(ps_face, vel)))
                - p_s[..., None] * div_u
            )
    if as83:   # mass-weighted theta transport, same face theta as the PGF (unless ops.transport_theta / vertical_theta)
        theta_x = theta_f if ops.transport_theta is None else ops.transport_theta(theta, vel)
        flux = gops.divergence(*(mf * t for mf, t in zip(mass_flux_horiz, theta_x)))
        horiz_T = pi * (-flux + theta * div_dp) / dp
        if ops.vertical_theta is None:
            vert_T = pi * as83_vertical_theta_flux(theta, theta_half, vv) / dp
        else:   # limited face theta: column sum of dp * theta still telescopes
            vert_T = pi * ops.vertical_theta(theta, vv, p_s, sigma_coord)
        conv_ps = theta * dpi_dps * dps[..., None]
        conv_vgl = jnp.zeros_like(T)
        if moist:
            # The delta = theta_v - theta part of each AS83 energy pair (the
            # PGF and Phi above carry theta_v): c_p sum dp * (these) equals
            # the extra PGF / geopotential work exactly.
            X = tuple(mf * (tv - t) for mf, tv, t in
                      zip(mass_flux_horiz, theta_v_f, theta_f))
            if pi_f is None:
                pi_f = ops.to_face(pi)
            if _local_halo:
                conv_vgl = (
                    gops.divergence(*(x * pf for x, pf in zip(X, pi_f)))
                    - pi * gops.divergence(*X)
                ) / dp
            else:
                div_X_both = gops.divergence(*(
                    jnp.concatenate([x * pf, x], axis=-1) for x, pf in zip(X, pi_f)
                ))
                conv_vgl = (div_X_both[..., :nlev] - pi * div_X_both[..., nlev:]) / dp
            # interface work F delta_{k+1/2} (pi_{k+1} - pi_k), split at the
            # interface Exner P_{k+1/2} (the AS83 interface-theta weights):
            # layer k takes (P_{k+1/2} - pi_k), layer k+1 (pi_{k+1} - P_{k+1/2})
            Fd = vv[..., 1:-1] * (theta_v_half - theta_half)
            P_in = P_half[..., 1:-1]
            pad = ((0, 0),) * (Fd.ndim - 1)
            conv_vgl = conv_vgl + (
                jnp.pad(Fd * (P_in - pi[..., :-1]), (*pad, (0, 1)))
                + jnp.pad(Fd * (pi[..., 1:] - P_in), (*pad, (1, 0)))) / dp
            conv_ps = conv_ps + (theta_v - theta) * dpi_dps * dps[..., None]
    else:
        if ops.horizontal_T is None:
            horiz_T = -gops.divergence(*(tf * v for tf, v in zip(T_face, vel))) + T * div_u
        else:
            horiz_T = ops.horizontal_T(ctx)
        conv_ps = kappa * Tv * omega_ps / (p_full + _P_EPS)
        conv_vgl = kappa * Tv * ops.v_dot_grad_L(ctx)
        if moist:
            # vert_T (theta form) holds kappa T F/p; add kappa (T_v - T) F/p as
            # the same theta-form operator minus its plain advection, on delta.
            conv_vert = theta_form_vertical_conversion(
                Tv - T, vv, p_s, sigma_coord, hybrid, vert_scheme)
            conv_vgl = conv_vgl + conv_vert
    dT = horiz_T + vert_T + (conv_ps + conv_vgl)
    terms.update(horiz_T=horiz_T, vert_T=vert_T, conv_ps=conv_ps, conv_vgl=conv_vgl,
                 dps=dps)
    ctx["terms"] = terms

    dvel, dT = ops.dissipation(ctx, dvel, dT)
    tracer_tends = ops.tracers(ctx)
    dps = ops.ps_post(ctx, dps_acc)
    return ops.boundary(dvel), dT, dps, tracer_tends, ctx


# ============================================================================
# Lat-lon C-grid plug-ins
# ============================================================================

def latlon_face_metrics(grid: Any, gops: Any) -> tuple[jax.Array, ...]:
    """``(l_u, d_u, l_v, d_v)``: face length and centre distance of the u faces
    ``(n_lat,)`` and v faces ``(n_lat+1,)``, read off the divergence and gradient
    operators themselves so ``A_f = l_f d_f`` is exactly their summation-by-parts
    weight.  Pole v faces have ``l_v = d_v = 0``.

    On a regular lat-lon geometry the metrics are the operators' own closed
    forms (:func:`primitive_eq_latlon_cgrid.latlon_face_metrics_local`),
    evaluated in the widest float (fp64 under x64, as the probe below
    effectively was on an fp32 grid): the SAME expressions on every
    decomposition (a band cut gets its true metric through the backend-aware
    pad), so serial and lat-band / tiled / MPI runs agree to round-off (vote
    2026-11-29: codex closed forms everywhere; author agreed after a serial
    probe vs band closed-form pair disagreed by 1e-7 rel near the poles).
    The probe remains for tripolar / stored-metric grids, serial only."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_face_metrics_local)
    from legoesm.grids.halo import get_halo_backend
    from legoesm.grids.operators_latlon_cgrid import (
        is_tripolar,
        reads_stored_vface_metric,
    )
    if not (is_tripolar(grid) or reads_stored_vface_metric(grid)):
        return latlon_face_metrics_local(grid, dtype=jnp.result_type(float))
    if get_halo_backend() != "local":
        raise NotImplementedError(
            "latlon_face_metrics: tripolar / stored-metric grids are serial only "
            "(the probe metrics are not band-aware)")
    nj, ni = jnp.shape(grid.area)[:2]   # static even when the grid is traced
    area = jnp.asarray(grid.area)[:, 0]
    col = jnp.broadcast_to(jnp.arange(ni + 1.0), (nj, ni + 1))
    l_u = area * gops.divergence(col, jnp.zeros((nj + 1, ni)))[:, 0]
    d_u = 1.0 / gops.gradient(jnp.broadcast_to(jnp.arange(ni * 1.0), (nj, ni)))[0][:, 1]
    div_v = gops.divergence(jnp.zeros((nj, ni + 1)), jnp.ones((nj + 1, ni)))[:, 0]
    l_v = jnp.concatenate([jnp.zeros(1), jnp.cumsum(area * div_v)])
    g = gops.gradient(jnp.broadcast_to(jnp.arange(nj * 1.0)[:, None], (nj, ni)))[1][:, 0]
    d_v = jnp.where(g != 0, 1.0 / jnp.where(g != 0, g, 1.0), 0.0)
    l_v = l_v.at[0].set(0.0).at[-1].set(0.0)
    return l_u, d_u, l_v, d_v


def latlon_trisk_kinetic_energy(u, v, A_u, A_v, area):
    """Cell kinetic energy ``K_c = sum_f A_f u_f^2 / (4 A_c)`` (the TRiSK /
    Arakawa-Lamb form) from C-grid face winds ``u (n_lat, n_lon+1[, nlev])``,
    ``v (n_lat+1, n_lon[, nlev])``; ``A_u (n_lat,)``, ``A_v (n_lat+1,)`` the
    face summation-by-parts weights (``latlon_face_metrics``, pole v faces
    0) and ``area (n_lat, n_lon)`` the cell areas.  ``sum_c A_c h_c K_c`` is
    ``sum_f A_f hbar_f u_f^2 / 2`` with ``hbar_f`` the mean of the two cells
    sharing the face (the Arakawa-Lamb face-weighted energy; conserved only
    when the momentum and mass discretizations are compatible with it)."""
    # Metrics are built in the default float (fp64 under x64): cast to the
    # wind dtype so an fp32 state stays fp32 (no-op for fp64 states).
    ex = (None,) * (u.ndim - 1)
    A_u_, A_v_ = A_u.astype(u.dtype), A_v.astype(u.dtype)
    ku = A_u_[(slice(None),) + ex] * (u[:, :-1] ** 2 + u[:, 1:] ** 2)
    kv = (A_v_[(slice(-1),) + ex] * v[:-1] ** 2
          + A_v_[(slice(1, None),) + ex] * v[1:] ** 2)
    a = area.astype(u.dtype)[(Ellipsis,) + (None,) * (u.ndim - 2)]
    return (ku + kv) / (4.0 * a)


def latlon_energy_vorticity_flux(grid: Any, gops: Any = None) -> Callable:
    """Energy-neutral lat-lon C-grid vorticity (PV-flux) term (Sadourny 1975
    energy form, Arakawa & Lamb 1981 eq. 3.5 on the C grid).

    Returns ``cor(u, v, h_u, h_v, h) -> (cor_u, cor_v)`` with ``u (n_lat,
    n_lon+1, ...)``, ``v (n_lat+1, n_lon, ...)``, the face thicknesses ``h_u``,
    ``h_v`` (the ones the centred mass flux uses) and the cell thickness ``h``
    (``(n_lat, n_lon, ...)``; any trailing axes, e.g. levels).  Vertex PV
    ``Q = (zeta + f) / h_vertex`` multiplies the face mass transports
    ``U = l_u h_u u``, ``V = l_v h_v v``::

        cor_u = (1 / 4 d_u) sum Q V,   cor_v = -(1 / 4 d_v) sum Q U

    over the four (face, vertex) pairs.  Each (u-face, vertex, v-face) triple
    enters ``cor_u`` and ``cor_v`` with opposite sign and the summation-by-
    parts weights ``A_f = l_f d_f`` (:func:`latlon_face_metrics`), so
    ``sum_f A_f hbar_f u_f cor_f = 0`` for ANY state (no kinetic-energy work).
    Pole v faces have zero length (``V = 0``) and their tendency is removed by
    the wall, so the pole-vertex PV never enters.  Decomposition-aware: every
    cross-row / cross-column access goes through the backend-aware pads
    (lat-band MPI sendrecv / SPMD ppermute at cuts, the lon ring under a 2-D
    split, the pole constants only at PHYSICAL poles), the face metrics are
    band-local (:func:`latlon_face_metrics`) and the planetary vorticity is
    the legacy Coriolis' own band-aware
    ``latlon_vertex_planetary_vorticity``; serial is bit-identical to the
    pre-band form.

    The neutrality holds for ANY vertex PV; ``h_vertex`` is the plain mean of
    the four cells (measured, W2 72x144 day 1: the TRiSK kite-area weighting
    lowers the alpha = 0 error 5.3e-5 -> 3.1e-5 but raises alpha = 45 / 90 deg
    2.3e-4 -> 2.5e-4 / 6.9e-5 -> 7.7e-5, so the as83 core's mean is kept)."""
    if gops is None:
        from legoesm.grids.operator_adapters import latlon_sw_grid_operators
        gops = latlon_sw_grid_operators(grid)
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        latlon_vertex_planetary_vorticity,
    )
    from legoesm.grids.halo_latlon import pad_with_pole_bc_lat
    from legoesm.grids.operators_latlon_cgrid import (
        interp_cell_to_uface,
        interp_cell_to_vface_halo,
        pad_lon_cgrid,
    )
    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, gops)
    inv_dv = jnp.where(d_v > 0, 1.0 / jnp.where(d_v > 0, d_v, 1.0), 0.0)
    f_row, f_2d = latlon_vertex_planetary_vorticity(grid)
    f_vert = f_row[:, None] if f_2d is None else f_2d    # (n_lat+1, 1 | n_lon+1)

    def cor(u, v, h_u, h_v, h):
        ex = (None,) * (u.ndim - 2)               # trailing (level) axes
        col = (slice(None), None) + ex            # (n,) -> (n, 1, ...)
        dt_ = u.dtype  # metrics -> wind dtype (no-op for fp64 states)
        U = l_u.astype(dt_)[col] * h_u * u
        V = l_v.astype(dt_)[col] * h_v * v
        zeta = gops.vorticity(u, v)                               # (n_lat+1, n_lon+1, ...)
        # ``h_u`` is already ``interp_cell_to_uface(h)``; reuse it directly.
        hv = interp_cell_to_vface_halo(h_u)                       # (n_lat+1, n_lon+1, ...)
        Q = (zeta + f_vert.astype(dt_)[(Ellipsis,) + ex]) / hv
        Vp = pad_lon_cgrid(V, halo=1)                             # west / east v cells
        sV = Vp[:, :-1] + Vp[:, 1:]                               # (n_lat+1, n_lon+1, ...)
        cor_u = (Q[:-1] * sV[:-1] + Q[1:] * sV[1:]) / (4.0 * d_u.astype(dt_)[col])
        Up = pad_with_pole_bc_lat(U, halo=1, south_value=0.0, north_value=0.0)
        sU = Up[:-1] + Up[1:]                                     # (n_lat+1, n_lon+1, ...)
        cor_v = -(Q[:, :-1] * sU[:, :-1] + Q[:, 1:] * sU[:, 1:]) * (inv_dv.astype(dt_)[col] / 4.0)
        return cor_u, cor_v

    return cor


def latlon_pe_operators(grid: Any, config: Any, tracers: Any = None, dt: Any = None, *,
                        vertical_form: str | None = None,
                        sigma_lane: Any = None,
                        return_damping: bool = False) -> PEOperators:
    """Lat-lon C-grid plug-ins (fields ``(n_lat, n_lon(+1), nlev)``).  The
    Arakawa-Suarez forms use the TRiSK-form kinetic energy and the
    energy-neutral Coriolis term; ``"sb81_theta"`` keeps the current ones.

    ``sigma_lane``: the run's own :class:`SigmaCoordinate` when the core
    integrates its ``A = 0`` hybrid view (the Arakawa-Suarez forms on sigma).
    The dissipation and the tracer transport then keep the SIGMA lane's
    operators exactly as the other forms select them (the sigma upwind tracer
    scheme with ``sigma_dot = F / p_s``, the sigma damping), on the same layer
    masses ``sigma * p_s``; only the dry dynamics run on the view."""
    vertical_form = _resolve_form(vertical_form, config)
    if not vertical_form == "sb81_theta":
        from legoesm.grids.halo_latlon import (get_meridionally_flat,
                                               get_meridionally_periodic)
        from legoesm.grids.operators_latlon_cgrid import (
            is_tripolar, reads_stored_vface_metric)
        if is_tripolar(grid) or reads_stored_vface_metric(grid):
            raise ValueError(
                f"vertical_form={vertical_form!r}: the Arakawa-Suarez lat-lon "
                "plug-ins need the regular lat-lon face metrics (1-D in "
                "latitude); a tripolar / stored 2-D metric grid takes "
                "vertical_form='legacy' or 'sb81_theta'.")
        if get_meridionally_periodic() or get_meridionally_flat():
            raise ValueError(
                f"vertical_form={vertical_form!r}: the Arakawa-Suarez lat-lon "
                "plug-ins (vertex-PV Coriolis, pole-terminated face metrics) "
                "assume pole walls; a meridionally periodic / flat topology "
                "takes vertical_form='legacy' or 'sb81_theta'.")
    _check_latlon_vert_scheme(config.vert_advection_scheme, vertical_form, None)
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        latlon_dissipation,
        latlon_pole_bc,
        latlon_tracer_tendencies,
    )
    from legoesm.atmosphere.dynamics.gcm.shallow_water_latlon_cgrid import (
        absolute_vorticity_coriolis,
        latlon_cell_ke,
    )
    from legoesm.core.conservation import zero_mean_tendency
    from legoesm.core.operators_fv_latlon_3d import cgrid_fv_scalar_advection_latlon_3d
    from legoesm.grids.operators_latlon_cgrid import (
        cell_winds_cgrid,
        interp_cell_to_uface,
        interp_cell_to_vface_halo,
        pad_lon_cgrid,
    )
    from legoesm.grids.halo_latlon import pad_with_pole_bc_lat, zero_polar_lat_ends

    gops_ll = latlon_sw_grid_operators(grid)

    def to_face(f):
        return (interp_cell_to_uface(f), interp_cell_to_vface_halo(f))

    def face_pairs(f):
        # (west, east) cells of each u face via the lon pad (ring under a 2-D
        # split); (south, north) cells of each v face via the backend-aware lat
        # pad (neighbour rows at a band cut), a PHYSICAL pole face pairing its
        # row with itself (its v tendency is zeroed by the wall).
        fx = pad_lon_cgrid(f, halo=1)
        fy = pad_with_pole_bc_lat(f, halo=1, south_value=0.0, north_value=0.0)
        edge = jnp.concatenate([f[:1], jnp.zeros_like(fy[1:-2]), f[-1:]], axis=0)
        keep = zero_polar_lat_ends(jnp.ones_like(fy[:-1]))   # 0 at physical poles
        south = keep * fy[:-1] + (1.0 - keep) * edge
        north = keep * fy[1:] + (1.0 - keep) * edge
        return ((fx[:, :-1], fx[:, 1:]), (south, north))

    def vorticity_term_current(ctx, dvel):
        cor_u, cor_v = absolute_vorticity_coriolis(ctx["vel"][0], ctx["vel"][1], grid)
        return (dvel[0] + cor_u, dvel[1] + cor_v)

    l_u, d_u, l_v, d_v = latlon_face_metrics(grid, gops_ll)
    A_u, A_v = l_u * d_u, l_v * d_v
    area = jnp.asarray(grid.area)
    energy_cor = latlon_energy_vorticity_flux(grid, gops_ll)

    def kinetic_energy_dual(vel):
        """K_c = sum_f A_f u_f^2 / (4 A_c) (the TRiSK form)."""
        return latlon_trisk_kinetic_energy(vel[0], vel[1], A_u, A_v, area)

    def vorticity_term_energy(ctx, dvel):
        """Vertex-PV Coriolis on the layer mass transports
        (:func:`latlon_energy_vorticity_flux`): zero kinetic-energy work."""
        cor_u, cor_v = energy_cor(*ctx["vel"], *ctx["dp_face"], ctx["dp"])
        return (dvel[0] + cor_u, dvel[1] + cor_v)

    as83 = vertical_form != "sb81_theta"
    _vort = vorticity_term_energy if as83 else vorticity_term_current

    def vorticity_term(ctx, dvel):
        # The coordinate is known only here: the lat-lon lane keeps refusing
        # "sb" on sigma (the shared core would now run it, as the ico lane does).
        _check_latlon_vert_scheme(config.vert_advection_scheme, vertical_form,
                                  ctx["hybrid"])
        return _vort(ctx, dvel)
    kinetic_energy = (kinetic_energy_dual if as83
                      else (lambda vel: latlon_cell_ke(*cell_winds_cgrid(*vel), vel[1], grid)))

    def v_dot_grad_L(ctx):
        u_c, v_c = cell_winds_cgrid(*ctx["vel"])
        gx_c = 0.5 * (ctx["dL"][0][:, :-1] + ctx["dL"][0][:, 1:])
        gy_c = 0.5 * (ctx["dL"][1][:-1] + ctx["dL"][1][1:])
        return u_c * gx_c + v_c * gy_c

    horizontal_T = None
    if config.use_ppm_transport:
        def horizontal_T(ctx):
            return cgrid_fv_scalar_advection_latlon_3d(ctx["T"], *ctx["vel"], grid)

    def lane(ctx):
        """(coordinate, hybrid, vertical velocity) of the run's own lane."""
        if sigma_lane is None:
            return ctx["sigma_coord"], ctx["hybrid"], ctx["vert_vel"]
        # sigma: sigma_dot = F / p_s exactly (F = p_s sigma_dot for B = sigma)
        return sigma_lane, False, ctx["vert_vel"] / ctx["p_s"][..., None]

    def dissipation(ctx, dvel, dT):
        coord, hybrid, _ = lane(ctx)
        if return_damping:
            du, dv, dT, D_u, D_v = latlon_dissipation(
                dvel[0], dvel[1], dT, *ctx["vel"], ctx["T"], ctx["p_s"], grid,
                coord, config, dt, hybrid, return_damping=True)
            ctx["damping_vel"] = (D_u, latlon_pole_bc(D_v, config))
            return (du, dv), dT
        du, dv, dT = latlon_dissipation(
            dvel[0], dvel[1], dT, *ctx["vel"], ctx["T"], ctx["p_s"], grid,
            coord, config, dt, hybrid)
        return (du, dv), dT

    def tracer_fn(ctx):
        if not tracers:
            if config.tracer_vertical_scheme not in ("sb", "van_leer"):
                raise ValueError(
                    f"unknown tracer vertical scheme {config.tracer_vertical_scheme!r}"
                )
            return {}
        u_c, v_c = cell_winds_cgrid(*ctx["vel"])
        coord, hybrid, vv = lane(ctx)
        return latlon_tracer_tendencies(
            tracers, *ctx["vel"], u_c, v_c, *ctx["dp_face"], ctx["div_dp"], ctx["dp"],
            vv, ctx["p_s"], grid, coord, config, hybrid,
            mass_flux_horiz=ctx.get("mass_flux_horiz"))

    def ps_post(ctx, dps):
        if config.zero_mean_ps_tendency and not config.fix_mass:
            return zero_mean_tendency(dps, grid)
        return dps

    def boundary(dvel):
        return (dvel[0], latlon_pole_bc(dvel[1], config))

    return PEOperators(
        gops_ll, to_face, kinetic_energy,
        vorticity_term, v_dot_grad_L, horizontal_T, dissipation, tracer_fn,
        ps_post, boundary, config.vert_advection_scheme, config.p_floor,
        config.p_ceil, vertical_form, face_pairs)


#: Lat-lon ``vert_advection_scheme`` values.  "auto" (the default) resolves per
#: coordinate in :func:`resolve_latlon_vert_scheme`.
LATLON_VERT_SCHEMES = ("auto", "upwind", "sb")
#: Vertical forms whose hybrid temperature transport the field selects (the
#: Arakawa-Suarez forms carry their own centred transport and ignore it).
_LATLON_SB_FORMS = ("legacy", "sb81_theta")


def _check_latlon_vert_scheme(scheme: str, vertical_form: str,
                              hybrid: bool | None) -> None:
    """Static guard of the lat-lon ``vert_advection_scheme``: "auto" and
    "upwind" anywhere; "sb" only where it acts (the ``legacy`` and
    ``sb81_theta`` forms on a hybrid coordinate) -- the Arakawa-Suarez forms
    and the sigma lane would run it inert.  ``hybrid=None`` (the operator
    factory, which does not see the coordinate) checks the form only; on sigma
    the shared core's ``vertical_advection`` itself refuses "sb"."""
    if scheme not in LATLON_VERT_SCHEMES:
        raise ValueError(f"unknown lat-lon vert_advection_scheme {scheme!r}; "
                         f"expected one of {LATLON_VERT_SCHEMES}")
    if scheme == "sb" and (vertical_form not in _LATLON_SB_FORMS
                           or hybrid is False):
        raise ValueError("lat-lon vert_advection_scheme='sb' acts only in "
                         f"vertical_form in {_LATLON_SB_FORMS} on a hybrid "
                         f"coordinate; got vertical_form={vertical_form!r}, "
                         f"hybrid={hybrid}")


def resolve_latlon_vert_scheme(scheme: str, vertical_form: str,
                               hybrid: bool) -> str:
    """The concrete lat-lon vertical temperature transport ("upwind" | "sb").

    "auto" (the default; user decision 2026-11-26) is the centred
    Simmons-Burridge (1981) form, "sb", on a hybrid coordinate in the
    ``legacy`` and ``sb81_theta`` forms -- the ico lane's hybrid setting and
    CAM-EUL's -- and "upwind" elsewhere: sigma (as on the ico lane; no
    centred sigma transport is wired on lat-lon) and the Arakawa-Suarez forms,
    where the field is inert.  Explicit "upwind" reproduces the pre-decision
    first-order donor cell; explicit values are validated, never rewritten."""
    _check_latlon_vert_scheme(scheme, vertical_form, hybrid)
    if scheme != "auto":
        return scheme
    return "sb" if hybrid and vertical_form in _LATLON_SB_FORMS else "upwind"


def cgrid_latlon_pe_tendencies(state: Any, grid: Any, sigma_coord: Any,
                               config: Any = None, *, vertical_form: str | None = None,
                               geom_pads: Any = None, dt: Any = None,
                               include_host_omega: bool = False,
                               return_damping: bool = False):
    """Lat-lon C-grid PE tendencies ``(du_dt, dv_dt, dT_dt, dp_s_dt, tracer_tends)``.

    With ``include_host_omega``, append the native pressure velocity Dp/Dt in Pa/s.
    KNOWN DIFFERENCE: continuity-derived w, not resolved.

    ``"legacy"`` runs the lane's pre-core body (geometry pads and the packed
    exchange included), unchanged except for the hybrid vertical T transport,
    which ``config.vert_advection_scheme`` selects ("auto" -> centred SB on
    hybrid since the user decision of 2026-11-26).  The other forms ignore ``geom_pads`` (the pads
    are value-identical to the in-operator ones) and refuse the opt-in packed
    exchange; every form runs on the serial, lat-band SPMD / MPI and 2-D
    tiled lanes (the Arakawa-Suarez face metrics and vertex PV are
    band-aware, :func:`latlon_energy_vorticity_flux`)."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
        CGridLatLonPrimitiveEquationConfig,
        latlon_legacy_pe_tendencies,
    )
    if config is None:
        config = CGridLatLonPrimitiveEquationConfig()
    vertical_form = _resolve_form(vertical_form, config)
    if vertical_form.startswith("as83") and config.vert_advection_scheme == "upwind":
        raise ValueError(
            f"vert_advection_scheme='upwind' selects the legacy / sb81_theta "
            f"vertical T transport; vertical_form={vertical_form!r} carries its "
            "own centred transport, so it would be inert (leave the scheme at "
            "'auto', or vertical_form='auto' keeps 'legacy' for it)")
    if vertical_form.startswith("as83") and not isinstance(
            sigma_coord, HybridSigmaPressureCoordinate):
        # Sigma IS the hybrid coordinate with A = 0, B = sigma (a field-for-
        # field view, sigma_as_hybrid): the Arakawa-Suarez form runs on it
        # unchanged, keeping the layer masses sigma * p_s the physics, tracers
        # and fixers use.  Its lid p_top = sigma_top p_s moves (AS83 take a
        # constant p_T), so the discrete energy identity closes with the lid
        # work of the overlying air as an explicit boundary term,
        # dE/dt = sum area * grids.vertical.as83_lid_energy_flux, to round-off
        # (vote 2026-11-29 on fixed-lid vs moving-lid-with-accounting: codex
        # C, author C -- a fixed lid would split the top-layer mass between
        # dynamics and physics).
        from legoesm.grids.vertical import sigma_as_hybrid
        sigma_lane, sigma_coord = sigma_coord, sigma_as_hybrid(sigma_coord)
    else:
        sigma_lane = None
    _scheme = resolve_latlon_vert_scheme(
        config.vert_advection_scheme, vertical_form,
        isinstance(sigma_coord, HybridSigmaPressureCoordinate))
    if _scheme != config.vert_advection_scheme:
        config = config._replace(vert_advection_scheme=_scheme)
    if vertical_form == "legacy":
        return latlon_legacy_pe_tendencies(state, grid, sigma_coord, config,
                                           geom_pads=geom_pads, dt=dt,
                                           include_host_omega=include_host_omega,
                                           return_damping=return_damping)
    from legoesm.parallel.latlon_spmd import packed_exchange_mesh
    if packed_exchange_mesh() is not None:
        raise ValueError(f"vertical_form={vertical_form!r} does not run the packed "
                         "lat-lon exchange (LEGOESM_LATLON_PACKED_EXCHANGE=1, a "
                         "legacy-body optimisation): set vertical_form='legacy' "
                         "(DycoreConfig / --vertical-form) or unset the variable")
    ops = latlon_pe_operators(grid, config, state.tracers, dt, vertical_form=vertical_form,
                              sigma_lane=sigma_lane, return_damping=return_damping)
    (du, dv), dT, dps, tt, ctx = primitive_equation_tendencies(
        state.T, (state.u, state.v), state.p_s, state.phis, sigma_coord, ops,
        tracers=state.tracers, condensate=config.condensate_species,
        minimal_ctx=not include_host_omega)
    result = du, dv, dT, dps, tt
    if include_host_omega:
        # Dp/Dt at the full-level pressure A p0 + B p_s, one form for every vertical_form:
        # the continuity part, then v . grad p = B v . grad p_s
        if ctx["hybrid"]:
            omega = compute_omega_hybrid(ctx["vert_vel"], state.p_s, ctx["dps_raw"], sigma_coord)
        else:
            omega = compute_pressure_velocity(ctx["vert_vel"], state.p_s, ctx["dps_raw"], sigma_coord)
        b = sigma_coord.B_full if ctx["hybrid"] else sigma_coord.sigma_full
        result = (*result, omega + b * ctx["v_grad_ps"])
    if return_damping:
        return (*result, ctx["damping_vel"])
    return result


# ============================================================================
# MPAS / TRiSK plug-ins
# ============================================================================

def mpas_pe_operators(mesh: Any, config: Any, tracers: Any = None, dt: float = 0.0, *,
                      vertical_form: str | None = None,
                      fence_pv_flux: bool = False, adv_coefs: Any = None) -> PEOperators:
    """MPAS / TRiSK plug-ins (fields ``(nCells|nEdges, nlev)``).  ``fence_pv_flux``
    puts the value-neutral optimization barrier of the sharded step on the
    energy-conserving PV flux, as the legacy body does.  ``adv_coefs``: the mesh's
    third-order edge stencil for ``tracer_horizontal_scheme = "flux_fct3"`` and
    ``theta_horizontal_scheme = "mpas3"``."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        edge_damping_scales,
        mpas_damping_with_heat,
        mpas_tracer_tendencies,
        validate_vert4_flux_form_tracers,
        vertical_del4_T_tendency,
    )
    from legoesm.core.operators_voronoi import (
        apvm_correction_3d,
        cell_to_edge_avg_3d,
        kinetic_energy_cell_3d,
        mpas_advection_coefficients,
        mpas_edge_reconstruction,
        potential_vorticity_vertex_3d,
        pv_flux_energy_conserving_3d,
        pv_flux_enstrophy_conserving_3d,
    )

    validate_vert4_flux_form_tracers(config.vert4_flux_form_tracers,
                                     config.vert4_log_form_tracers)
    scheme = config.vert_advection_scheme
    if scheme not in VERTICAL_ADVECTION_SCHEMES:
        raise ValueError(f"unknown vert_advection_scheme {scheme!r}; "
                         f"expected one of {VERTICAL_ADVECTION_SCHEMES}")
    vertical_form = _resolve_form(vertical_form, config)
    vertical_theta = None
    if scheme == "ppm":
        if vertical_form == "sb81_theta":
            raise ValueError("vert_advection_scheme='ppm' is wired into the as83, "
                             "as83_logmean and legacy vertical forms only; "
                             "'sb81_theta' would run it silently inert")

        def vertical_theta(theta, flux, p_s, coord):
            """CAM-FV parabolas (kord 4, iv 1) for theta; edge values (step 0), as
            this runs inside the time integrator's stages.  KNOWN DIFFERENCES to
            CAM-FV: theta over mass instead of T_v over ln p; the moist part
            theta_v - theta keeps the centred face.  The face theta is no longer
            the one of the hydrostatic relation: column theta mass stays exact,
            column energy changes at the rate c_p F (theta_ppm - theta_as83)
            (pi_below - pi_above) / g summed over the interfaces (theta_ppm the
            donor parabola's edge value), which ``energy_fixer`` (required by the
            model under the as83 forms) returns."""
            return vertical_advection_hybrid_ppm(
                theta, flux, p_s, coord, 0.0, kord=4, iv=1,
                sharpness=config.vert_ppm_limiter_sharpness,
                flux_smoothing_width=config.tracer_van_leer_flux_width)
    vertical_wind = None
    if config.wind_vertical_scheme == "ppm":
        def vertical_wind(u, flux, p_s, coord):
            """CAM-FV's parabolas for winds (te_map.F90 maps u and v with map1_ppm,
            kord 4, iv -1).  KNOWN DIFFERENCES to CAM-FV: the edge-normal wind
            instead of the D-grid u and v; a flux form in every dynamics step
            instead of a remap of the Lagrangian layers once per vertical
            sub-cycle (same damping over a day: tests/grids/test_vertical_ppm.py).
            Column momentum is that of the centred form; the kinetic energy the
            parabolas take out is returned as uniform heating by ``energy_fixer``,
            as CAM's global energy fixer does."""
            return vertical_advection_hybrid_ppm(
                u, flux, p_s, coord, 0.0, kord=4, iv=-1,
                sharpness=config.vert_ppm_limiter_sharpness,
                flux_smoothing_width=config.tracer_van_leer_flux_width)
    elif config.wind_vertical_scheme != "form":
        raise ValueError(f"unknown wind_vertical_scheme {config.wind_vertical_scheme!r}; "
                         "expected 'form' or 'ppm'")
    transport_theta = None
    if config.theta_horizontal_scheme == "mpas3":
        if not vertical_form.startswith("as83"):
            raise ValueError("theta_horizontal_scheme='mpas3' is wired into the as83 forms; "
                             f"got vertical_form={vertical_form!r}")
        coefs = mpas_advection_coefficients(mesh, partial=True) if adv_coefs is None else adv_coefs

        def transport_theta(theta, vel):
            """MPAS-A's third-order edge theta (Skamarock & Gassmann 2011) with CAM's
            coefficient (``tracer_coef_3rd_order``), no limiter, as mpas_theta_adv_order =
            3.  The mass of theta per layer stays exact.  KNOWN DIFFERENCE to the as83
            pair: the pressure force keeps the centred theta, so column energy changes at
            c_p F (theta_3 - theta_centred) (pi_2 - pi_1) / g per edge (zero where layers
            are pressure surfaces), which ``energy_fixer`` (required) returns.  The sign of
            the wind is smooth on ``fct_upwind_width_ms`` (0 = hard)."""
            q4, q3 = mpas_edge_reconstruction(theta, coefs)
            w = config.fct_upwind_width_ms
            sgn = jnp.sign(vel[0]) if w == 0 else jnp.tanh(vel[0] / w)
            return (q4 + config.tracer_coef_3rd_order * sgn * q3,)
    elif config.theta_horizontal_scheme != "form":
        raise ValueError(f"unknown theta_horizontal_scheme {config.theta_horizontal_scheme!r}; "
                         "expected 'form' or 'mpas3'")
    if config.pv_scheme == "energy":
        pv_flux = pv_flux_energy_conserving_3d
    elif config.pv_scheme == "enstrophy":
        pv_flux = pv_flux_enstrophy_conserving_3d
    else:
        raise ValueError(f"Unknown pv_scheme {config.pv_scheme!r}; "
                         "expected one of: 'energy', 'enstrophy'.")
    gops = mpas_neighbour_operators(mesh)

    def check_scheme(hybrid):
        if hybrid and scheme not in ("upwind", "sb", "ppm"):
            raise ValueError(f"vert_advection_scheme={scheme!r} is sigma-only; "
                             "the hybrid lane takes 'upwind', 'sb' or 'ppm'.")

    def vorticity_term(ctx, dvel):
        check_scheme(ctx["hybrid"])
        u = ctx["vel"][0]
        h = ctx["dp"] / config.g
        h_edge = ctx["dp_face"][0] / config.g if ctx["hybrid"] else None
        q = potential_vorticity_vertex_3d(u, h, mesh.fVertex, mesh)
        if config.apvm_scale > 0:
            q = apvm_correction_3d(q, u, mesh, config.apvm_scale * dt)
        flux = pv_flux(u, h, q, mesh, h_edge_3d=h_edge)
        if fence_pv_flux and config.pv_scheme == "energy":
            flux = jax.lax.optimization_barrier(flux)
        return (dvel[0] + flux,)

    def v_dot_grad_L(ctx):
        L = ctx["L"]
        return gops.divergence(ctx["vel"][0] * cell_to_edge_avg_3d(L, mesh)) - L * ctx["div_u"]

    scales = edge_damping_scales(mesh, config)
    def edge_scale(i):   # per-edge factor on an (nEdges, ...) field
        if scales is None:
            return lambda x: x
        return lambda x: scales[i].reshape((-1,) + (1,) * (x.ndim - 1)).astype(x.dtype) * x
    s2, s4 = edge_scale(0), edge_scale(1)
    if config.K_h_pressure_surfaces and not config.K_h > 0:
        raise ValueError("K_h_pressure_surfaces needs K_h > 0 (it corrects the K_h "
                         "temperature diffusion; inert otherwise)")
    if (config.tracer_horizontal_scheme in ("flux_fct", "flux_fct3")
            and isinstance(dt, (int, float)) and not dt > 0):
        raise ValueError(f"tracer_horizontal_scheme={config.tracer_horizontal_scheme!r} "
                         f"needs dt > 0 (got {dt!r})")

    def dissipation(ctx, dvel, dT):
        # Every damping keeps the column energy sum((c_pd T + K) dp + phis p_s)
        # over the sphere: what it takes from the wind heats the same cell, and
        # heat and air move between cells in flux form.
        u, T, dp = ctx["vel"][0], ctx["T"], ctx["dp"]
        du, heat = mpas_damping_with_heat(u, mesh, config, scales)
        if du is None:
            du = dvel[0]
        else:
            du, dT = dvel[0] + du, dT + heat / constants.c_pd
        grad_T = s2(gops.gradient(T)) if config.K_h > 0 else None
        if config.K_h_pressure_surfaces:
            # grad_p T = grad_eta T - (dT/dp) grad_eta p, grad_eta p = B grad(p_s)
            # (sigma: B = sigma); dT/dp centred, one-sided at top and bottom.
            pf = ctx["p_full"]
            dTdp = jnp.concatenate([
                (T[:, 1:2] - T[:, 0:1]) / (pf[:, 1:2] - pf[:, 0:1]),
                (T[:, 2:] - T[:, :-2]) / (pf[:, 2:] - pf[:, :-2]),
                (T[:, -1:] - T[:, -2:-1]) / (pf[:, -1:] - pf[:, -2:-1])], axis=-1)
            sc = ctx["sigma_coord"]
            Bk = sc.B_full if ctx["hybrid"] else sc.sigma_full
            grad_T = grad_T - (cell_to_edge_avg_3d(dTdp, mesh) * Bk[None, :]
                               * s2(gops.gradient(ctx["p_s"][:, None])))
        if grad_T is not None:
            dT = dT + config.K_h * gops.divergence(ctx["dp_face"][0] * grad_T) / dp
        dps4 = ps_del4(ctx)
        if dps4 is not None:
            # the air it moves takes its enthalpy, kinetic and potential energy along
            sc = ctx["sigma_coord"]
            dB = sc.dB if ctx["hybrid"] else sc.dsigma
            ke = ctx.get("ke")
            if ke is None:
                ke = kinetic_energy_cell_3d(u, mesh)
            h = constants.c_pd * T + ke + ctx["phis"][:, None]
            dT = dT + dB * (
                gops.divergence(ctx["ps_del4_flux"][:, None] * cell_to_edge_avg_3d(h, mesh))
                - h * dps4[:, None]) / (constants.c_pd * dp)
        if config.nu_vert4_T > 0.0 and T.shape[-1] > 2:
            w = ctx["dp"] if ctx["hybrid"] else ctx["sigma_coord"].dsigma
            dT = dT + vertical_del4_T_tendency(T, config.nu_vert4_T, w)
        return (du,), dT

    if config.nu_del4_ps > 0 and not (config.ps_del4_t_ref_K == 0.0
                                      or 100.0 <= config.ps_del4_t_ref_K < float("inf")):
        raise ValueError("ps_del4_t_ref_K must be 0 (raw p_s) or >= 100 K; "
                         f"got {config.ps_del4_t_ref_K!r}")

    def ps_del4(ctx):
        if config.nu_del4_ps <= 0:
            return None
        if "dps_del4" not in ctx:
            # Diffuse the departure from the terrain-balanced state: p_s exp(phis/(R_d T_ref))
            # is uniform for an isothermal atmosphere at T_ref at rest, so the del4 leaves
            # that state alone; raw p_s diffusion drives a spurious flow over steep terrain.
            # Divergence form keeps the global mass; T_ref = 0 selects raw p_s.
            ps = ctx["p_s"]
            if config.ps_del4_t_ref_K > 0.0:
                ps = ps * jnp.exp(ctx["phis"] / (constants.R_d * config.ps_del4_t_ref_K))
            del2 = gops.divergence(gops.gradient(ps))
            ctx["ps_del4_flux"] = -config.nu_del4_ps * s4(gops.gradient(del2))
            ctx["dps_del4"] = gops.divergence(ctx["ps_del4_flux"])
        return ctx["dps_del4"]

    def tracer_fn(ctx):
        hybrid = ctx["hybrid"]
        w = ctx["dp"] if hybrid else ctx["sigma_coord"].dsigma
        return mpas_tracer_tendencies(
            tracers, ctx["vel"][0], mesh, ctx["sigma_coord"], config, hybrid,
            ctx["vert_vel"] if hybrid else None, None if hybrid else ctx["vert_vel"],
            ctx["p_s"], ps_del4(ctx), w, dt=dt, dp=ctx["dp"], dp_edge=ctx["dp_face"][0],
            adv_coefs=adv_coefs, div_dp=ctx["div_dp"])

    def ps_post(ctx, dps):
        d4 = ps_del4(ctx)
        if d4 is None:
            return dps
        if d4.dtype != dps.dtype:       # mixed: the flux cancels in fp64 here too
            d4 = gops.divergence(ctx["ps_del4_flux"].astype(dps.dtype))
        return dps + d4

    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    return PEOperators(
        gops, lambda f: (cell_to_edge_avg_3d(f, mesh),),
        lambda vel: kinetic_energy_cell_3d(vel[0], mesh),
        vorticity_term, v_dot_grad_L, None, dissipation, tracer_fn, ps_post,
        lambda dvel: dvel, scheme, config.p_floor, config.p_ceil,
        vertical_form, lambda f: ((f[c1], f[c2]),), vertical_theta, vertical_wind,
        transport_theta)


def mpas_pe_tendencies(state: Any, mesh: Any, sigma_coord: Any, config: Any = None,
                       physics_tendency: Any = None, dt: float = 0.0, *,
                       vertical_form: str | None = None,
                       return_thermo_terms: bool = False, fence_pv_flux: bool = False,
                       adv_coefs: Any = None):
    """MPAS PE tendencies.  ``"legacy"`` runs the lane's pre-core body unchanged
    (physics tendency, thermo-term diagnostics and the PV-flux fence included);
    the other forms refuse a physics tendency and the thermo-term diagnostics."""
    from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
        MPASPrimitiveEquationConfig,
        mpas_legacy_pe_tendencies,
    )
    from legoesm.core.field import Field
    from legoesm.core.state import MPASHydrostaticTendencies

    if config is None:
        config = MPASPrimitiveEquationConfig()
    vertical_form = _resolve_form(vertical_form, config)
    if vertical_form == "legacy":
        return mpas_legacy_pe_tendencies(
            state, mesh, sigma_coord, config, physics_tendency, dt,
            return_thermo_terms=return_thermo_terms, fence_pv_flux=fence_pv_flux)
    if physics_tendency is not None:
        raise ValueError("the shared PE core does not add physics tendencies")
    if return_thermo_terms:
        raise ValueError(f"vertical_form={vertical_form!r} has no thermo-term "
                         "diagnostics (legacy only)")
    if vertical_form.startswith("as83") and not isinstance(
            sigma_coord, HybridSigmaPressureCoordinate):
        # sigma is the hybrid coordinate with A = 0 (same view, and the same
        # moving lid, as the lat-lon lane above)
        from legoesm.grids.vertical import sigma_as_hybrid
        sigma_coord = sigma_as_hybrid(sigma_coord)
    ops = mpas_pe_operators(mesh, config, state.tracers, dt, vertical_form=vertical_form,
                            fence_pv_flux=fence_pv_flux, adv_coefs=adv_coefs)
    (du,), dT, dps, tt, _ = primitive_equation_tendencies(
        state.T.data, (state.u.data,), state.p_s.data, state.phis.data, sigma_coord, ops,
        tracers=state.tracers, condensate=config.condensate_species,
        minimal_ctx=not config.K_h_pressure_surfaces)
    return MPASHydrostaticTendencies(
        du_dt=Field(data=du, name="du_dt", dims=("nEdges", "nlev"), units="m/s²"),
        dT_dt=Field(data=dT, name="dT_dt", dims=("nCells", "nlev"), units="K/s"),
        dp_s_dt=Field(data=dps, name="dp_s_dt", dims=("nCells",), units="Pa/s"),
        dphis_dt=Field(data=jnp.zeros_like(state.phis.data), name="dphis_dt",
                       dims=("nCells",), units="m²/s³"),
        tracer_tendencies=tt,
    )
