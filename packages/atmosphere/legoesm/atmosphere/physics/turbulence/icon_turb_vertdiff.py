"""ICON COSMO turbulence ``vertdiff`` (inwp_turb=icosmo): port of ICON
release-2026.10-public 7de853356c ``turb_vertdiff.f90`` (with ``vert_grad_diff`` of
``turb_utilities.f90``) under the ForTress strategy (CLAUDE.md RULE 6).  Oracle, votes
and rules: ``.physics-validator/icon_oracle/turbdiff`` (``RULES.md``); bitwise with the
compiled oracle on the five banked vertdiff calls.

Ported path (vote V22: only the branches ICON's default selectors take; anything else is
not ported): mo_nwp_turbdiff_interface's call with itndcon = 0, lentire = T, lsfluse =
lsflcnd = T (the surface sensible-heat and moisture flux densities ``shfl_s``/``qvfl_s``
are the lower boundary condition of T and qv and are not changed), lqvcrst = lrunscm =
l3dflxout = F, no passive tracers (ndtr = 0), no qv_conv, umfl_s, vmfl_s, no canopy
(r_air absent, kcm = ke1), ldoexpcor = lexpcor = F and ldocirflx = lcirflx = F (fixed by
``icon_turb_transfer.FIXED_SELECTORS`` and ``icon_turb_diffusion.PORTED_PATH``), with
ldynimp = lprecnd = lfreeslip = F and ilow_def_cond = 2 (ICON defaults).  So u and v get
a no-slip lower condition, T and qv a flux condition, qc a zero surface concentration
with a flux condition, and qc is diffused from ``kstart_cloud`` with the scalar matrix
factorised for the whole column (ICON reuses it: linisetup = lnewvtype = F for qc).

No branch on this path depends on traced state (every selector above is static), so
there is no RULE 5 switch: the port is differentiable as it stands and reads no RULE 5
width field, so the widths do not change it.  Bitwise equality with ICON is measured at
the banked configuration (the IconTurbConfig defaults, impl_s/impl_t included).

Arrays are ``(ncol, level)`` with level 0 = Fortran k = 1 (model top); ``zvari`` is
``(ncol, ke1, 6)`` (ICON's 0:ndim): component m = 1..5 (u, v, T, qv, qc) ends as
calc_impl_vert_diff's eff_flux for that variable (qc only from kstart_cloud down), and
component 0 is not touched.  ``prs`` is an argument of ICON's vertdiff the ported path
never reads, so it is not one here.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from legoesm import constants
from legoesm.atmosphere.physics.turbulence import icon_turb_utilities as tu
from legoesm.timestepping.tridiagonal import thomas_solve

__physics_contract__ = {
    "summary": (
        "ICON COSMO vertdiff: semi-implicit vertical turbulent diffusion of u, v, T, qv, "
        "qc with turbdiff's coefficients; no-slip for wind, prescribed surface flux "
        "densities for T and qv, zero surface concentration for qc.  No traced switch."
    ),
    "inputs": {"u/v": "m/s", "t": "K", "qv/qc": "kg/kg", "ps": "Pa", "hhl": "m",
               "rhoh/rhon": "kg/m^3", "tkvm/tkvh": "m^2/s", "tvm/tvh": "m/s",
               "shfl_s": "W/m^2", "qvfl_s": "kg/m^2/s", "dt_var": "s"},
    "outputs": {"u_tens/v_tens": "m/s^2", "t_tens": "K/s", "qv_tens/qc_tens": "1/s",
                "rhon": "kg/m^3 (surface level set)", "zvari": "eff_flux per variable"},
    "sign_convention": "Levels top-down (k = 1 top); shfl_s, qvfl_s positive downward (ICON).",
    "conserves": ["none"],
    "differentiable": True,
    "reference": "ICON release-2026.10-public 7de853356c turb_vertdiff.f90",
    "idealized_test": (
        "tests/atmosphere/physics/turbulence/test_icon_turb_vertdiff.py -- bitwise vs the "
        "compiled oracle on the five banked vertdiff calls, glibc hooks, XLA ISA capped "
        "at SSE4_2, algsimp off."
    ),
}


class VertdiffState(NamedTuple):
    """INOUT arguments vertdiff changes on the ported path (the rest pass through)."""
    u_tens: jax.Array
    v_tens: jax.Array
    t_tens: jax.Array
    qv_tens: jax.Array
    qc_tens: jax.Array
    rhon: jax.Array
    zvari: jax.Array


def vertdiff(cfg, *, dt_var, k1500m, kstart_cloud, hhl, t_g, qv_s, ps, u, v, t, qv, qc,
             rhoh, rhon, epr, tvm, tvh, tkvm, tkvh, u_tens, v_tens, t_tens, qv_tens,
             qc_tens, shfl_s, qvfl_s, zvari):
    """turb_vertdiff.f90 vertdiff on the ported path (module docstring).  Static:
    ``dt_var``, ``k1500m`` (implicit weights), ``kstart_cloud`` (Fortran index of the
    first level qc is diffused on)."""
    ke1 = hhl.shape[1]
    ke = ke1 - 1
    if not 1 <= kstart_cloud <= ke:   # ICON's array bounds
        raise ValueError(f"kstart_cloud must lie in 1..ke = {ke}; got {kstart_cloud}")
    fr_var = 1.0 / dt_var
    w = tu.implicit_weights(cfg, ke, k1500m)

    virt = 1.0 + tu._RVD_M_O * qv_s
    rhon = rhon.at[:, ke].set(ps / (tu._RD * virt * t_g))
    eprs = tu.zexner(ps)

    # vert_grad_diff, linisetup (first variable, u): k_tp = 0
    dz = hhl[:, :ke] - hhl[:, 1:]
    disc = jnp.concatenate([rhoh * dz * fr_var, jnp.zeros_like(dz[:, :1])], axis=1)
    dep = 0.5 * (dz[:, :-1] + dz[:, 1:])          # diff_dep, p = 1..ke-1

    def setup(tkv, tsv, lsflucond):               # lnewvtype: momentum, then scalars
        expl = jnp.concatenate([dz[:, :1], tkv[:, 1:ke] * rhon[:, 1:ke] / dep,
                                (rhon[:, ke] * tsv)[:, None]], axis=1)
        dep_sf = tkv[:, ke] / tsv
        return tu.prep_impl_vert_diff(disc, expl, w, k_tp=0, lsflucond=lsflucond), dep_sf

    def diffuse(mat, cur, k_tp, lsflucond):
        upd, eff = tu.calc_impl_vert_diff(disc, *mat, cur, k_tp=k_tp, lsflucond=lsflucond)
        return (upd[:, k_tp:ke] - cur[:, k_tp:ke]) * fr_var, eff

    def surface_gradient(flux, cur, dep_sf):      # lsfgrduse: effective surface value
        return cur.at[:, ke].set(cur[:, ke - 1] - dep_sf * flux)

    zero = jnp.zeros_like(ps)[:, None]
    mom, _ = setup(tkvm, tvm, False)
    du, zu = diffuse(mom, jnp.concatenate([u, zero], axis=1), 0, False)
    dv, zv = diffuse(mom, jnp.concatenate([v, zero], axis=1), 0, False)

    sca, dep_sf = setup(tkvh, tvh, True)
    wert = rhon[:, ke] * tkvh[:, ke]
    gt = shfl_s / (wert * tu._CPD * eprs)
    cur = jnp.concatenate([t / epr, (shfl_s / eprs)[:, None]], axis=1)
    dt_, zt = diffuse(sca, surface_gradient(gt, cur, dep_sf), 0, True)
    gq = qvfl_s / wert
    cur = jnp.concatenate([qv, qvfl_s[:, None]], axis=1)
    dq, zq = diffuse(sca, surface_gradient(gq, cur, dep_sf), 0, True)
    kc = kstart_cloud - 1
    dc, zc = diffuse(sca, jnp.concatenate([qc, zero], axis=1), kc, True)
    zc = jnp.concatenate([zvari[:, :kc, 5], zc[:, kc:]], axis=1)

    zvari = jnp.stack([zvari[:, :, 0], zu, zv, zt, zq, zc], axis=2)
    return VertdiffState(u_tens=u_tens + du, v_tens=v_tens + dv, t_tens=t_tens + epr * dt_,
                         qv_tens=qv_tens + dq, qc_tens=qc_tens.at[:, kc:].add(dc),
                         rhon=rhon, zvari=zvari)


class HostVertdiffTendencies(NamedTuple):
    du_dt: jax.Array
    dv_dt: jax.Array
    dT_dt: jax.Array
    dq_v_dt: jax.Array
    dq_c_dt: jax.Array


def _host_diffuse(value, mass, conductance, weights, dt, bottom_flux):
    """Solve directly for tendencies to avoid subtracting updated profiles.

    Interior fluxes are positive upward. Both matrices have closed boundary
    faces. The bottom flux enters the right-hand side with a positive sign.
    """
    zero = jnp.zeros_like(value[:, :1])
    old_jump = jnp.diff(value, axis=-1)
    interior_flux = conductance * old_jump
    flux = jnp.concatenate((zero, interior_flux, bottom_flux[:, None]), axis=-1)
    rhs = jnp.diff(flux, axis=-1)
    if value.shape[-1] == 1:
        return rhs / mass, interior_flux
    implicit = dt * weights * conductance
    upper_flux = jnp.concatenate((zero, implicit), axis=-1)
    lower_flux = jnp.concatenate((implicit, zero), axis=-1)
    tendency = thomas_solve(-upper_flux, mass + upper_flux + lower_flux, -lower_flux, rhs)
    return tendency, interior_flux + implicit * jnp.diff(tendency, axis=-1)


def host_vertdiff(cfg, column, diff, dt, k1500m, kstart_cloud, *,
                  shflx, evap, tau_x, tau_y):
    """W1–W3/W19: ICON implicit weights with host masses and boundary fluxes.

    Column integrals of vapour, liquid and momentum change by evaporation,
    zero and the atmospheric surface stress, respectively. The resolved
    sensible-plus-kinetic energy integral changes by the imposed heat flux.
    Interior stress work heats the adjacent layers in proportion to their
    masses (V2). Surface stress work at the time-centred lowest-level wind
    heats the lowest layer (X1). Energy closes for the integrated column.
    Individual layers exchange energy through their interfaces.
    This budget covers mean-flow diffusion. ICON's separate TKE closure
    has its own production, buoyancy and dissipation terms.
    """
    nlev = column.u.shape[-1]
    if isinstance(kstart_cloud, int) and not 1 <= kstart_cloud <= nlev:
        raise ValueError(f"kstart_cloud must lie in 1..{nlev}; got {kstart_cloud}")
    weights = tu.implicit_weights(cfg, nlev, k1500m)[1:-1].astype(column.layer_mass.dtype)
    mass = column.layer_mass
    distance = -jnp.diff(column.z_full, axis=-1)
    rho_over_distance = diff.rhon[:, 1:-1] / distance
    mom = rho_over_distance * diff.tkvm[:, 1:-1]
    scalar = rho_over_distance * diff.tkvh[:, 1:-1]
    du, u_flux = _host_diffuse(column.u, mass, mom, weights, dt, tau_x)
    dv, v_flux = _host_diffuse(column.v, mass, mom, weights, dt, tau_y)
    dq_v, _ = _host_diffuse(column.q_v, mass, scalar, weights, dt, evap)
    kc = kstart_cloud - 1
    # A separate QC factorization closes the upper face of the restricted
    # domain. Keep the trivial zero-tendency rows above it in the matrix
    # so its shape remains static for a reference coordinate passed to JIT.
    qc_conductance = jnp.where(jnp.arange(1, nlev) > kc, scalar, 0.)
    dq_c, _ = _host_diffuse(column.q_c, mass, qc_conductance, weights, dt, jnp.zeros_like(evap))

    # The flux times the jump in midpoint wind is exactly the resolved KE
    # removed at the face. Give adjacent layers equal heating per unit mass.
    midpoint_u = column.u + 0.5 * dt * du
    midpoint_v = column.v + 0.5 * dt * dv
    face_work = u_flux * jnp.diff(midpoint_u, axis=-1) + v_flux * jnp.diff(midpoint_v, axis=-1)
    face_heating_per_mass = face_work / (mass[:, :-1] + mass[:, 1:])
    heating_per_mass = (jnp.pad(face_heating_per_mass, ((0, 0), (1, 0)))
                        + jnp.pad(face_heating_per_mass, ((0, 0), (0, 1))))
    surface_work = tau_x * midpoint_u[:, -1] + tau_y * midpoint_v[:, -1]
    heating_per_mass = heating_per_mass.at[:, -1].add(-surface_work / mass[:, -1])
    exner = tu.zexner(column.p_full)
    exner_face = tu.zexner(column.p_half[:, 1:-1])
    # Weight the face theta flux by Exner so sensible heat telescopes in
    # the host mass metric, including the bottom SH / (cp * Exner_s) input.
    dtheta, _ = _host_diffuse(column.temperature / exner, mass * exner,
                              scalar * exner_face, weights, dt, shflx / constants.c_pd)
    dT = exner * dtheta + heating_per_mass / constants.c_pd
    return HostVertdiffTendencies(du, dv, dT, dq_v, dq_c)
