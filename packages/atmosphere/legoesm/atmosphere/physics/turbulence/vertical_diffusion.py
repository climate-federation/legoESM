"""Implicit vertical diffusion using the Thomas algorithm.

Solves the 1D diffusion equation in flux form:

    dφ/dt = (1/ρ) d/dz [ρ K dφ/dz]

using backward Euler time stepping, producing a tridiagonal system
solved via the SHARED batched Thomas solver
:func:`legoesm.timestepping.tridiagonal.thomas_solve_batched` (the same
solver used by CLUBB and the convective mass-flux scheme — no hand-rolled
forward/back sweeps here).

The flux F = ρ K dφ/dz is evaluated on half-levels (interfaces) using
arithmetic-mean interface density ρ_half = 0.5 (ρ[k] + ρ[k+1]).  Without
the interface density the scheme reduces to a kinematic diffusivity
``K/(ρ dz dz_half)`` discretization that is inconsistent with the
surface-flux boundary condition ``F_sfc = ρ K dφ/dz`` and silently mixes
mass-weighted and kinematic fluxes (audit 2026-05-12 finding HIGH #1).

The bottom boundary condition applies a prescribed surface flux.
The top boundary condition is zero flux (no diffusion through the top).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from legoesm import constants
from legoesm.atmosphere.physics._shared import exner_function
from legoesm.timestepping.tridiagonal import thomas_solve_batched

__physics_contract__ = {
    "summary": (
        "Implicit (backward-Euler) flux-form vertical diffusion of a column "
        "scalar via the Thomas tridiagonal algorithm; no-flux top boundary "
        "and a prescribed surface-flux bottom boundary. A theta variant "
        "diffuses potential temperature or dry static energy so a dry adiabat stays neutral."
    ),
    "inputs": {
        "phi": "same as diffused field (m/s, K, or kg/kg)",
        "K_half": "m^2/s", "rho": "kg/m^3", "dz": "m", "dz_half": "m",
        "dt": "s",
        "surface_flux": "phi_unit*kg/m^2/s (= rho K dphi/dz, positive upward)",
    },
    "outputs": {"phi_new": "same as phi (diffused field)"},
    "sign_convention": (
        "Down-gradient: flux F = rho K dphi/dz on interfaces, tendency "
        "dphi/dt = (1/rho) dF/dz. The top interface is no-flux; the bottom "
        "receives the PRESCRIBED surface_flux (positive upward = a source "
        "when nonzero). z increases upward; level index 0 is the top, -1 the "
        "surface. With surface_flux=0 the mass-weighted column integral "
        "Sum(rho dz phi) is conserved to machine precision (flux form); the "
        "theta variant conserves the mass-weighted column theta but NOT "
        "column enthalpy (Exner varies with height)."
    ),
    "conserves": ["none"],
    "differentiable": True,
    "reference": (
        "Thomas (1949) tridiagonal algorithm; backward-Euler flux-form "
        "vertical diffusion (Richtmyer & Morton 1967)"
    ),
    "idealized_test": (
        "surface_flux=0 -> Sum(rho dz phi) conserved to machine precision "
        "(no-flux top+bottom, flux form); constant-K diffusion relaxes an "
        "arbitrary profile toward the mass-weighted column mean."
    ),
}

def implicit_vertical_diffusion(
    phi: jax.Array,
    K_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dz_half: jax.Array,
    dt: float,
    surface_flux: jax.Array,
) -> jax.Array:
    """Apply implicit vertical diffusion to a column field.

    Parameters
    ----------
    phi : jax.Array
        Field to diffuse, shape (ncol, nlev). Level index 0 is top,
        index nlev-1 is bottom (nearest surface).
    K_half : jax.Array
        Eddy diffusivity at half-levels (interfaces between full levels),
        shape (ncol, nlev-1). K_half[k] is between full levels k and k+1.
    rho : jax.Array
        Air density at full levels, shape (ncol, nlev).
    dz : jax.Array
        Layer thickness at full levels, shape (ncol, nlev).
    dz_half : jax.Array
        Distance between full-level centers (half-level spacing),
        shape (ncol, nlev-1). dz_half[k] = distance from center of
        level k to center of level k+1.
    dt : float
        Time step [s].
    surface_flux : jax.Array
        Bottom boundary flux, shape (ncol,). Positive upward.
        Units: [phi_units * kg/m^2/s] (i.e., ρ * K * dφ/dz).

    Returns
    -------
    jax.Array
        Diffused field, shape (ncol, nlev).
    """
    ncol, nlev = phi.shape
    dtype = phi.dtype
    dt = jnp.asarray(dt, dtype=dtype)
    # Coerce every coefficient input to the diffused field's working ``dtype``. They may
    # arrive WIDER than ``phi`` — e.g. a per-column ``C_K`` diagnosed in float64 by the
    # LES-informed correction loop (→ a float64 ``K_half``), or float64 grid metrics —
    # feeding a float32 finite-volume run. Without this the tridiagonal-coefficient
    # scatters implicitly downcast float64→float32, a JAX FutureWarning that will become
    # an error. Behavior-preserving: the coefficients were already built in ``dtype``, so
    # the implicit downcast happened anyway — this only makes it explicit + consistent.
    K_half = jnp.asarray(K_half, dtype=dtype)
    rho = jnp.asarray(rho, dtype=dtype)
    dz = jnp.asarray(dz, dtype=dtype)
    dz_half = jnp.asarray(dz_half, dtype=dtype)
    surface_flux = jnp.asarray(surface_flux, dtype=dtype)

    # Interface density for the flux ρ_half K_half dφ/dz on half-levels.
    rho_half = 0.5 * (rho[:, :-1] + rho[:, 1:])

    # Build tridiagonal coefficients (all positive).
    # The system is: -a[k]*phi[k-1] + b[k]*phi[k] - c[k]*phi[k+1] = rhs[k]
    # with F_{k-1/2} = rho_half[k-1/2] * K_half[k-1/2] * (phi[k]-phi[k-1]) / dz_half[k-1/2]
    # and -dphi/dt[k] = (F_{k+1/2} - F_{k-1/2}) / (rho[k] dz[k]).

    # a[k] = dt * rho_half[k-1] * K_half[k-1] / (rho[k] * dz[k] * dz_half[k-1])
    a = jnp.zeros((ncol, nlev), dtype=dtype)
    a = a.at[:, 1:].set(
        dt * rho_half * K_half / (rho[:, 1:] * dz[:, 1:] * dz_half)
    )

    # c[k] = dt * rho_half[k] * K_half[k] / (rho[k] * dz[k] * dz_half[k])
    c = jnp.zeros((ncol, nlev), dtype=dtype)
    c = c.at[:, :-1].set(
        dt * rho_half * K_half / (rho[:, :-1] * dz[:, :-1] * dz_half)
    )

    # Diagonal: b[k] = 1 + a[k] + c[k]
    b = 1.0 + a + c

    # Right-hand side
    rhs = phi.copy()
    # Surface flux at bottom level (index nlev-1)
    rhs = rhs.at[:, -1].add(dt * surface_flux / (rho[:, -1] * dz[:, -1]))

    # --- Solve the tridiagonal system via the SHARED batched Thomas solver ---
    # Our system is  -a[k]·x[k-1] + b[k]·x[k] - c[k]·x[k+1] = rhs[k]; the
    # shared solver expects  sub[k]·x[k-1] + diag[k]·x[k] + sup[k]·x[k+1] =
    # d[k]  with the system on the LAST axis (columns batched over leading
    # axes) — so pass sub = -a, diag = b, sup = -c.  ``a[:, 0]`` and
    # ``c[:, -1]`` are already zero (no-flux top, surface-flux bottom BC).
    # Same solver as CLUBB (thomas_solve) and convective mass_flux
    # (thomas_solve_batched); deletes the previously duplicated ~60 LOC of
    # forward-elimination / back-substitution lax.scan sweeps.
    return thomas_solve_batched(-a, b, -c, rhs)


def implicit_vertical_diffusion_theta(
    T: jax.Array,
    K_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dz_half: jax.Array,
    p_full: jax.Array,
    dt: float,
    surface_flux_T: jax.Array,
) -> jax.Array:
    """Implicit vertical diffusion of temperature via potential temperature.

    Diffusing absolute T is unphysical: even a dry adiabat (dθ/dz = 0)
    has dT/dz ≈ -g/c_p ≈ -9.8 K/km, so applying ``K dT/dz`` mixes a
    neutrally stratified column into an unphysical isothermal state.
    The correct conserved variable for dry mixing is potential temperature
    θ = T (p_ref/p)^κ — its gradient vanishes on a dry adiabat.

    Conservation caveat (not an energy-conserving scheme).  Diffusing θ in
    flux form conserves the mass-weighted column θ, ``Σ ρ dz θ``, but NOT
    the column enthalpy ``Σ ρ dz c_p T``, because the Exner function
    π = (p/p_ref)^κ relating T = π θ varies with height, so redistributing θ
    redistributes enthalpy unequally between layers.  This is an accepted
    approximation here: its callers close the energy themselves, or should.
    :func:`dry_static_energy_diffusion_increment` mixes dry static energy instead
    and conserves ``Σ ρ dz c_p T``.

    This helper:

    1. Converts T → θ using the column pressure.
    2. Converts the surface T flux to a θ flux at the lowest interface,
       ``F_θ_sfc = F_T_sfc / exner_sfc`` where ``exner_sfc =
       (p_low/p_ref)^κ`` is the Exner function at the lowest full level
       (a column-bottom proxy when ``p_sfc`` is not threaded through).
    3. Diffuses θ via :func:`implicit_vertical_diffusion`.
    4. Converts the diffused θ back to T using the same Exner factor.

    Parameters
    ----------
    T : jax.Array, shape (ncol, nlev)
        Temperature [K].
    K_half : jax.Array, shape (ncol, nlev-1)
        Eddy heat diffusivity on interfaces [m²/s].
    rho : jax.Array, shape (ncol, nlev)
        Full-level air density [kg/m³].
    dz : jax.Array, shape (ncol, nlev)
        Full-level layer thickness [m].
    dz_half : jax.Array, shape (ncol, nlev-1)
        Distance between adjacent full-level centers [m].
    p_full : jax.Array, shape (ncol, nlev)
        Full-level pressure [Pa].
    dt : float
        Time step [s].
    surface_flux_T : jax.Array, shape (ncol,)
        Surface sensible-heat flux divided by ``c_pd`` [K kg/m²/s],
        positive upward.  ``shflx [W/m²] / c_pd`` is what the surface
        layer already returns.

    Returns
    -------
    jax.Array, shape (ncol, nlev)
        Diffused temperature [K].
    """
    # Exner Pi = (p/p_ref)^kappa via the canonical helper (same 1 Pa floor).
    exner = exner_function(p_full)
    exner_safe = jnp.clip(exner, 1.0e-6, None)
    theta = T / exner_safe
    # Surface-Exner proxy: use the lowest FULL-level Exner (exner[:, -1]) as
    # a stand-in for the surface Exner.  Because p_low < p_surface, this proxy
    # is biased low, so F_θ_sfc = F_T_sfc / exner_sfc is biased slightly HIGH
    # (the injected surface θ-flux is a touch too large).  Threading a true
    # p_surface through and using (p_sfc/p_ref)^κ would remove this bias.
    exner_sfc = exner_safe[:, -1]
    # F_T_sfc has units [K · kg/m²/s] = ρ K dT/dz.  Diffusing θ requires
    # the surface θ flux F_θ_sfc = F_T_sfc / exner_sfc.
    surface_flux_theta = surface_flux_T / exner_sfc
    theta_new = implicit_vertical_diffusion(
        theta, K_half, rho, dz, dz_half, dt, surface_flux_theta,
    )
    return theta_new * exner


def dry_static_energy_diffusion_increment(
    T: jax.Array,
    K_half: jax.Array,
    rho: jax.Array,
    dz: jax.Array,
    dz_half: jax.Array,
    z_full: jax.Array,
    dt: float,
    surface_flux_T: jax.Array,
) -> jax.Array:
    """Temperature change [K] of one step of implicit diffusion of dry static energy.

    Mixes ``s/c_p = T + g z/c_p``, which like potential temperature is uniform
    on a dry adiabat.  The heights are fixed during the step, so the change of
    ``s/c_p`` is the change of ``T`` and the flux form gives
    ``Σ ρ dz c_p dT = dt * c_p * surface_flux_T`` to round-off: mixing makes no
    energy (potential temperature does, the work against buoyancy that no store
    pays for).  :func:`cam_compute_vdiff` below mixes the same variable.

    The system is solved for the change itself, ``A dT = dt * (convergence of the
    flux of s now) + surface flux``: in 32 bit, ``s_new - s`` would lose it in the
    rounding of ``s``.  Arguments as :func:`implicit_vertical_diffusion_theta`,
    with the full-level heights ``z_full`` [m] in place of the pressure.
    """
    ds = (T[:, :-1] - T[:, 1:]) + constants.g / constants.c_pd * (z_full[:, :-1] - z_full[:, 1:])
    down = 0.5 * (rho[:, :-1] + rho[:, 1:]) * K_half * ds / dz_half      # flux of s/c_p, positive downward
    into = jnp.pad(down, ((0, 0), (1, 0))) - jnp.pad(down, ((0, 0), (0, 1)))
    into = into.at[:, -1].add(surface_flux_T)
    explicit = (dt * into / (rho * dz)).astype(T.dtype)
    return implicit_vertical_diffusion(
        explicit, K_half, rho, dz, dz_half, dt, jnp.zeros_like(surface_flux_T))


def diagnostic_heat_flux_full(
    theta: jax.Array,
    dz_half: jax.Array,
    Kh_half: jax.Array,
    gamma_theta_half: jax.Array | None = None,
) -> jax.Array:
    """Diagnostic kinematic heat flux ``⟨w'θ'⟩ = −Kh·(∂θ/∂z − γ)`` on FULL levels.

    The ONE shared reduction for the LES-suite Q1 diagnostic score
    (``TurbulenceOutput.wtheta_flux``) — every K-closure exposes its flux through
    this helper so local and nonlocal schemes are scored apples-to-apples.

    Sign convention (matches the atm column: index 0 = model top, index −1 =
    surface; ``dz_half > 0``): ``∂θ/∂z`` is positive when θ increases upward, so a
    stable layer (``∂θ/∂z > 0``) with ``γ = 0`` gives a downward (negative) flux —
    correct down-gradient sign. A local closure passes ``gamma_theta_half=None``
    (γ ≡ 0); a nonlocal closure passes its counter-gradient ``γ`` [K/m] so a CBL
    mixed layer carries an UPWARD flux against a weakly stable gradient.

    The interface flux (``nlev−1`` values) is averaged to full levels exactly the
    way ``Kh_full`` is derived from ``Kh_half`` in every scheme (interior mean,
    edge interfaces copied) so it co-locates with the full-level θ the diagnostic
    score compares against. PURE diagnostic — the tendencies come from the implicit
    flux-divergence solve, never from this value, so it can change no run.
    """
    dtheta_dz_half = (theta[:, :-1] - theta[:, 1:]) / dz_half
    if gamma_theta_half is not None:
        dtheta_dz_half = dtheta_dz_half - gamma_theta_half
    flux_half = -Kh_half * dtheta_dz_half  # (ncol, nlev-1) interface flux [K m/s]
    flux_interior = 0.5 * (flux_half[:, :-1] + flux_half[:, 1:])
    return jnp.concatenate(
        [flux_half[:, :1], flux_interior, flux_half[:, -1:]], axis=1,
    )


def cam_compute_vdiff(
    u: jax.Array,
    v: jax.Array,
    s: jax.Array,
    q: jax.Array,
    T: jax.Array,
    p_half: jax.Array,
    kvm_half: jax.Array,
    kvh_half: jax.Array,
    cgh_half: jax.Array,
    cgs_half: jax.Array,
    taux: jax.Array,
    tauy: jax.Array,
    shflx: jax.Array,
    qflx: jax.Array,
    dt: float,
    qmincg: float,
):
    """CAM ``diffusion_solver.F90::compute_vdiff`` for a K-closure without ISS.

    Port of the CAM ``cam_cesm2_1_rel_60`` solver path that
    ``vertical_diffusion.F90::vertical_diffusion_tend`` runs for
    ``eddy_scheme='HB'`` (``do_iss=.false.``, no turbulent mountain stress,
    no Beljaars drag, no molecular diffusion, one constituent, ``kvq = kvh``):

    * pressure metrics from ``Coords1D(pint)``: ``mid = (ifc_k + ifc_k+1)/2``,
      ``del``, ``dst = mid_k - mid_k-1``; interface density
      ``rhoi = pint / (R_d * tint)`` with ``tint`` the mean of the two
      adjacent full-level ``T`` (``vertical_diffusion.F90`` l.867-912);
    * ``u, v``: explicit surface stress ``u_bot += dt g/dp_bot * taux``, then
      the implicit solve with ``kvm (g rhoi)^2``;
    * frictional KE dissipation heating ``dtk`` from the pre/post-diffusion
      winds and the surface stress, added to ``s`` (the non-Beljaars branch);
    * ``s``: explicit countergradient flux divergence of ``rhoi kvh cgh``,
      ``s_bot += dt g/dp_bot * shflx``, implicit solve with ``kvh``;
    * ``q``: explicit constituent countergradient ``(qflx rrho) rhoi kvh cgs``
      with CAM's whole-column rollback when any level falls below ``qmincg``,
      then ``q_bot += dt g/dp_bot * qflx`` and the implicit solve.

    Arrays are top-first (index 0 = model top, -1 = lowest layer), shape
    ``(ncol, nlev)``; the interface arrays ``*_half`` hold the ``nlev-1``
    INTERIOR interfaces (``[j]`` between full levels ``j`` and ``j+1``) -- the
    model-top and surface interface diffusivities are zero in CAM's K-closure
    path, so their boundary terms vanish identically.  ``taux, tauy`` [N/m2]
    and ``shflx`` [W/m2] / ``qflx`` [kg/m2/s] are positive into the
    atmosphere (upward fluxes, stress on the air).  ``s`` is the dry static
    energy ``c_p T + g z`` [J/kg].  Returns ``(u, v, s, q)`` after the step.

    The tridiagonal system is CAM's ``fin_vol_lu_decomp`` operator
    (``diffusion_operator`` + ``deriv_diag``, ``lmult_as_diag(-dt)``,
    ``add_to_diag(1)``); it is solved with the shared batched Thomas solver
    instead of CAM's bottom-up LU sweep (identical in exact arithmetic).
    """
    g = constants.g
    R = constants.R_d
    # The solve runs in the winds' precision: a caller may hand float64
    # pressures/fluxes next to float32 prognostics (fp32 run under x64, #2110).
    (v, s, q, T, p_half, kvm_half, kvh_half, cgh_half, cgs_half, taux, tauy,
     shflx, qflx, dt) = (jnp.asarray(x, dtype=u.dtype) for x in (
        v, s, q, T, p_half, kvm_half, kvh_half, cgh_half, cgs_half, taux, tauy,
        shflx, qflx, dt))

    # --- Coords1D(pint) (coords_1d.F90) ---
    mid = 0.5 * (p_half[:, :-1] + p_half[:, 1:])
    rdel = 1.0 / (p_half[:, 1:] - p_half[:, :-1])
    rdst = 1.0 / (mid[:, 1:] - mid[:, :-1])           # (ncol, nlev-1)

    # --- interior-interface density and (g rhoi)^2 ---
    tint = 0.5 * (T[:, 1:] + T[:, :-1])
    rhoi = p_half[:, 1:-1] / (R * tint)                # (ncol, nlev-1)
    dpidz_sq = (g * rhoi) ** 2
    rrho = R * T[:, -1] / mid[:, -1]
    tmpi2 = dt * dpidz_sq * rdst
    tmp1 = dt * g * rdel[:, -1]

    def _zeros_col(x):
        return jnp.zeros((x.shape[0], 1), x.dtype)

    def solve(phi, K):
        """CAM fin_vol_lu_decomp(coef_q_diff=K*dpidz_sq) %left_div(phi)."""
        d = K * dpidz_sq
        spr = d * rdst * rdel[:, :-1]      # row j, coupling to j+1
        sub = d * rdst * rdel[:, 1:]       # row j+1, coupling to j
        spr_r = jnp.concatenate([spr, _zeros_col(spr)], axis=1)
        sub_r = jnp.concatenate([_zeros_col(sub), sub], axis=1)
        diag = (-spr_r - sub_r) * (-dt) + 1.0
        return thomas_solve_batched(sub_r * (-dt), diag, spr_r * (-dt), phi)

    def flux_div(F, scale=1.0):
        """dt * rdel * g * scale * (F_{k+1} - F_k), zero boundary-interface flux."""
        Fi = jnp.concatenate([_zeros_col(F), F, _zeros_col(F)], axis=1)
        return dt * rdel * g * scale * (Fi[:, 1:] - Fi[:, :-1])

    # --- momentum (do_iss = .false.) ---
    dinp_u = u[:, 1:] - u[:, :-1]
    dinp_v = v[:, 1:] - v[:, :-1]
    u_new = solve(u.at[:, -1].add(tmp1 * taux), kvm_half)
    v_new = solve(v.at[:, -1].add(tmp1 * tauy), kvm_half)

    # --- frictional KE dissipation (non-Beljaars branch) ---
    tmpi1_bot = 0.5 * dt * g * ((-u_new[:, -1] - u[:, -1]) * taux
                                + (-v_new[:, -1] - v[:, -1]) * tauy)
    dout_u = u_new[:, 1:] - u_new[:, :-1]
    dout_v = v_new[:, 1:] - v_new[:, :-1]
    tmpi1_int = 0.25 * tmpi2 * kvm_half * (
        dout_u ** 2 + dout_v ** 2 + dout_u * dinp_u + dout_v * dinp_v)
    tmpi1 = jnp.concatenate([_zeros_col(u), tmpi1_int, tmpi1_bot[:, None]], axis=1)
    dtk = (tmpi1[:, 1:] + tmpi1[:, :-1]) * rdel

    # --- dry static energy ---
    s1 = s + dtk
    s1 = s1 + flux_div(rhoi * kvh_half * cgh_half)
    s1 = s1.at[:, -1].add(tmp1 * shflx)
    s_new = solve(s1, kvh_half)

    # --- constituent countergradient with whole-column rollback ---
    q1 = q + flux_div(rhoi * kvh_half * cgs_half, (qflx * rrho)[:, None])
    ok = jnp.all(q1 >= qmincg, axis=1, keepdims=True)
    q1 = jnp.where(ok, q1, q)
    q1 = q1.at[:, -1].add(tmp1 * qflx)
    q_new = solve(q1, kvh_half)
    return u_new, v_new, s_new, q_new
