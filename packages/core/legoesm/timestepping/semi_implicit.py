"""Semi-implicit time integration for the spectral primitive equations.

Implements the Hoskins & Simmons (1975) scheme that treats the fast
gravity-wave terms implicitly in the divergence equation while keeping
all other terms explicit. This removes the gravity-wave CFL constraint,
enabling much larger time steps and higher spectral resolutions (T42+).

The key idea: linearize the gravity-wave terms around a reference
temperature T_ref. The divergence equation becomes:

    D' = D_explicit - alpha^2 * dt^2 * lap * Gamma * D'

where Gamma is the vertical coupling matrix encoding how divergence at
one level affects the pressure gradient at other levels through the
hydrostatic relation. For each spectral mode (n, m), we solve:

    (I + alpha^2 * dt^2 * n(n+1)/a^2 * Gamma) * D' = D_explicit

Since n(n+1)/a^2 are eigenvalues of -nabla^2 on the sphere, each mode
requires solving an L x L system (L = number of levels). We precompute
LU factorizations for each unique n value.

After correcting the divergence, the temperature and lnps corrections
maintain consistency:

    T_corrected  = T_explicit  - alpha * dt * T_ref * (D_corr - D_expl)
    lnps_corrected = lnps_explicit - alpha * dt * sum_k((D_corr - D_expl)_k * dsigma_k) / sigma_range

Combined with SSP-RK3, each RK stage applies the explicit tendencies
first, then applies the implicit correction.

References
----------
- Hoskins, B. J. & Simmons, A. J. (1975). A multi-layer spectral model
  and the semi-implicit method. Q. J. R. Met. Soc., 101, 637-655.
- Simmons, A. J. et al. (1978). Stability of the semi-implicit method
  of time integration. Mon. Wea. Rev., 106, 405-412.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from legoesm.grids.gaussian import GaussianGrid
from legoesm.grids.vertical import SigmaCoordinate, HybridSigmaPressureCoordinate
from legoesm import constants


class SemiImplicitData(NamedTuple):
    """Precomputed matrices for the semi-implicit scheme.

    Attributes
    ----------
    Gamma : jax.Array, shape (nlev, nlev)
        Vertical coupling matrix (Hoskins & Simmons 1975).
        Gamma[k, k'] is the contribution of D at level k' to the
        geopotential + R_d*T_ref*lnps tendency at level k.
    tau : jax.Array, shape (nlev, nlev)
        Reference thermodynamic coupling matrix: dT'/dt = -tau @ D
        (linearized adiabatic heating, see compute_tau_matrix).  Used for
        the temperature correction; consistent with Gamma = R_d*(S @ tau +
        T_ref*1*b^T).
    eigenvalues : jax.Array, shape (n_max+1,)
        n(n+1)/a^2 for each total wavenumber n.
    si_matrices : jax.Array, shape (n_max+1, nlev, nlev)
        (I + alpha^2 * dt^2 * eigenvalue[n] * Gamma) for each n.
        Precomputed for direct solve.
    T_ref : float
        Reference temperature for linearization [K].
    alpha : float
        Implicitness parameter (0.5 = Crank-Nicolson).
    dt : float
        Time step used for precomputation.
    dsigma : jax.Array, shape (nlev,)
        Layer thicknesses in sigma (for lnps correction).
    sigma_range : float
        1 - sigma_top (for lnps correction).
    """
    Gamma: jax.Array
    tau: jax.Array
    eigenvalues: jax.Array
    si_matrices: jax.Array
    T_ref: float
    alpha: float
    dt: float
    dsigma: jax.Array
    sigma_range: jax.Array
    si_matrices_inv: jax.Array | None = None


def _real_matmul_right(x: jax.Array, mat_T: jax.Array) -> jax.Array:
    """Compute ``x @ mat_T`` keeping real ``mat_T`` real for complex ``x``."""
    if jnp.iscomplexobj(x):
        return jax.lax.complex(
            jnp.matmul(x.real, mat_T, precision="highest"),
            jnp.matmul(x.imag, mat_T, precision="highest"),
        )
    return jnp.matmul(x, mat_T, precision="highest")


def _solve_si_grouped(
    si_inv: jax.Array,
    rhs: jax.Array,
    ls: jax.Array,
    ms: jax.Array,
) -> jax.Array:
    """Apply precomputed per-degree ``si_inv[n]`` via a grouped batched GEMM.

    Avoids gathering ``si_inv`` to ``(n_sh, nlev, nlev)`` and avoids per-step
    LU factorisation: scatters ``rhs`` into ``(n_max+1, n_max+1, ..., nlev)``,
    contracts over levels once per total wavenumber ``n``, and gathers back.
    """
    n_deg = si_inv.shape[0]
    nlev = rhs.shape[-1]
    if jnp.iscomplexobj(rhs):
        rdt = jnp.result_type(rhs.real.dtype, si_inv.dtype)
        inv = si_inv.astype(rdt)
        buf = jnp.zeros((n_deg, n_deg, 2, nlev), dtype=rdt)
        buf = buf.at[ls, ms, 0, :].set(rhs.real.astype(rdt))
        buf = buf.at[ls, ms, 1, :].set(rhs.imag.astype(rdt))
        out = jnp.einsum("nij,nmrj->nmri", inv, buf, precision="highest")
        return jax.lax.complex(out[ls, ms, 0, :], out[ls, ms, 1, :])
    rdt = jnp.result_type(rhs.dtype, si_inv.dtype)
    inv = si_inv.astype(rdt)
    buf = jnp.zeros((n_deg, n_deg, nlev), dtype=rdt)
    buf = buf.at[ls, ms, :].set(rhs.astype(rdt))
    out = jnp.einsum("nij,nmj->nmi", inv, buf, precision="highest")
    return out[ls, ms, :]


def _si_dtype(ref=None):
    """Return float64 when x64 and native float64 hardware (or 64-bit *ref*) are active, else float32."""
    from legoesm.core.conservation import conservation_accumulator
    return conservation_accumulator(ref)


def compute_tau_matrix(
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    T_ref: float,
) -> jax.Array:
    """Reference thermodynamic coupling matrix ``tau``: ``dT'/dt = -tau @ D``.

    ``tau`` is the linearization of the dycore's adiabatic heating term
    ``kappa*T*omega/p`` about the isothermal (``T = T_ref``) resting
    reference state.  For an isothermal reference the vertical advection of
    ``T`` vanishes (``dT_ref/dsigma = 0``), so the ENTIRE temperature-from-
    divergence coupling is the adiabatic term:

        dT'_k/dt = kappa * T_ref * (omega/p)_k,

    with ``omega/p`` the Simmons-Burridge (1981) conversion the model
    integrates with (:func:`~legoesm.grids.vertical.sb81_omega_over_p_dyn` and
    its sigma form), diagnosed from the divergence ``D``.

    Note the surface pressure ``p_s`` cancels in ``omega/p``, so ``tau`` is
    independent of the reference pressure.  Because this ``tau`` is the exact
    linearization of the model's own thermodynamics, the gravity-wave
    structure matrix ``Gamma = R_d*(S @ tau + T_ref*1*b^T)`` is symmetrizable
    with REAL, POSITIVE eigenvalues — the vertical normal-mode "equivalent
    depths" ``H = lambda/g`` (external/Lamb mode ~10 km down to tiny internal
    modes).

    This replaces the earlier diagonal approximation ``tau = T_ref*I``, which
    dropped both the factor ``kappa`` and the vertical non-locality of
    ``omega/p`` and therefore made ``Gamma`` non-normal, with complex
    eigenvalues at ``nlev >= 4`` (issue #960 — the 2nd contributor to the
    T85 NaN).

    Parameters
    ----------
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
        Vertical coordinate.  Hybrid coordinates are linearized at
        ``p_s = p_ref``.
    T_ref : float
        Reference temperature [K].

    Returns
    -------
    tau : jax.Array, shape (nlev, nlev)
    """
    # Reuse the model's shared vertical operators (CLAUDE.md: reuse shared
    # numerics).  Function-scope import avoids a core->grids top-level cycle.
    from legoesm.grids.vertical import (
        sb81_omega_over_p_dyn,
        sb81_omega_over_p_dyn_sigma,
    )

    kappa = constants.kappa
    nlev = sigma_coord.n_levels
    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)
    _dt = _si_dtype(sigma_coord.dsigma_eff if _hybrid else sigma_coord.dsigma)
    sigma_coord = jax.tree.map(
        lambda x: x.astype(_dt) if hasattr(x, "dtype") else x, sigma_coord)
    p_ref = jnp.asarray(getattr(sigma_coord, "p_ref", 1.0), dtype=_dt)

    def adiabatic_of_D(D: jax.Array) -> jax.Array:
        # Continuity: d(ln p_s)/dt = -D_total / sigma_range.
        if _hybrid:
            cumsum = jnp.cumsum(D * sigma_coord.dsigma_eff) * p_ref
            omega_over_p = sb81_omega_over_p_dyn(
                cumsum, sigma_coord, p_ref, -cumsum[-1] / sigma_coord.B_range)
        else:
            cumsum = jnp.cumsum(D * sigma_coord.dsigma)
            omega_over_p = sb81_omega_over_p_dyn_sigma(
                cumsum, sigma_coord,
                -cumsum[-1] / (1.0 - sigma_coord.sigma_half[0]))
        return kappa * T_ref * omega_over_p  # = adiabatic dT'/dt

    # ``adiabatic_of_D`` is EXACTLY linear in D, so its Jacobian is the
    # operator matrix; dT'/dt = -tau @ D  =>  tau = -d(adiabatic)/dD.
    dadiab_dD = jax.jacfwd(adiabatic_of_D)(jnp.zeros(nlev, dtype=_dt))
    return -dadiab_dD


def compute_Gamma_matrix(
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    T_ref: float,
    tau: jax.Array | None = None,
) -> jax.Array:
    """Compute the Hoskins-Simmons vertical coupling matrix Gamma.

    Gamma encodes the vertical coupling of divergence to pressure
    gradient through the hydrostatic relation and the equation of state,
    substituting the linearized thermodynamic and continuity equations:

        d^2 D/dt^2 = nabla^2 * Gamma * D,
        Gamma = R_d * (S @ tau + T_ref * 1 * b^T).

    The coupling has two pathways:

    1. **Geopotential (hydrostatic integral)**: divergence heats/cools each
       level adiabatically via ``tau`` (``dT'/dt = -tau @ D``, see
       :func:`compute_tau_matrix`); the temperature change propagates into
       the geopotential ``Phi`` at level k through the Simmons-Burridge
       hydrostatic integral:

           Phi_k = phis + sum_{k''>k} R_d*T_{k''}*ln_ratio[k'']
                   + R_d*T_k*alpha_SB[k]

       So ``dPhi_k/dT_{k'} = R_d * S[k, k']`` with
           S[k, k'] = ln_ratio[k']  for k'>k (below level k),
                    = alpha_SB[k]    for k'=k (Simmons-Burridge self-coupling),
                    = 0              for k'<k (above level k).

    2. **Surface pressure**: D at all levels changes lnps via the
       continuity equation: d(lnps)/dt = -sum_k D_k*dsigma_k/sigma_range.
       This enters the PGF as R_d*T_ref*lnps, giving the rank-1 term
       ``T_ref * 1 * b^T`` with ``b[k'] = dsigma[k']/sigma_range``.

    Using the CONSISTENT ``tau`` (the linearization of the model's own
    adiabatic term) — rather than the diagonal ``tau = T_ref*I`` — is what
    makes Gamma symmetrizable with real, positive eigenvalues at all nlev
    (issue #960).

    For hybrid coordinates, the reference ln_ratio and alpha are
    precomputed at p_s = p_ref (standard linearization). The effective
    dsigma = dA + dB and B_range replace dsigma and sigma_range.

    Parameters
    ----------
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
        Vertical coordinate.
    T_ref : float
        Reference temperature [K].
    tau : jax.Array, optional
        Precomputed thermodynamic coupling matrix (shape (nlev, nlev)).
        If None, computed via :func:`compute_tau_matrix`.

    Returns
    -------
    Gamma : jax.Array, shape (nlev, nlev)
    """
    R_d = constants.R_d
    nlev = sigma_coord.n_levels

    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)

    _dt = _si_dtype(sigma_coord.dsigma_eff if _hybrid else sigma_coord.dsigma)
    if _hybrid:
        dsigma = jnp.asarray(sigma_coord.dsigma_eff, dtype=_dt)
        ln_ratio = jnp.asarray(sigma_coord.ln_ratio_ref, dtype=_dt)
        alpha_sb = jnp.asarray(sigma_coord.alpha_ref, dtype=_dt)
        sigma_range = jnp.asarray(sigma_coord.B_range, dtype=_dt)
    else:
        dsigma = jnp.asarray(sigma_coord.dsigma, dtype=_dt)
        ln_ratio = jnp.asarray(sigma_coord.ln_ratio, dtype=_dt)
        alpha_sb = jnp.asarray(sigma_coord.alpha, dtype=_dt)
        sigma_top = jnp.asarray(sigma_coord.sigma_half[0], dtype=_dt)
        sigma_range = 1.0 - sigma_top

    if tau is None:
        tau = compute_tau_matrix(sigma_coord, T_ref)

    # --- Geopotential coupling matrix S[k, k'] ---
    # S[k, k'] = ln_ratio[k']  if k' > k  (k' is below level k in the
    #                                        hydrostatic integral)
    #          = alpha_sb[k]    if k' == k  (Simmons-Burridge self-coupling)
    #          = 0              if k' < k   (k' is above level k)
    k_idx = jnp.arange(nlev)
    kk = k_idx[:, None]    # row indices (nlev, 1)
    kkp = k_idx[None, :]   # col indices (1, nlev)

    S = jnp.where(
        kkp > kk,
        ln_ratio[None, :],              # below: ln_ratio[k']
        jnp.where(
            kkp == kk,
            alpha_sb[:, None],           # diagonal: alpha_sb[k]
            0.0,                         # above: zero
        ),
    )

    # --- Surface pressure coupling (rank-1: 1 * b^T) ---
    # Each k' contributes dsigma[k']/sigma_range to all rows k
    lnps_coupling = dsigma[None, :] / sigma_range  # (1, nlev) -> broadcast

    # --- Combined Gamma = R_d * (S @ tau + T_ref * 1 * b^T) ---
    # Geopotential response to the adiabatic heating (S @ tau) plus the
    # surface-pressure PGF (rank-1).  Consistent ``tau`` => real, positive
    # eigenvalues (equivalent depths).  NOTE: No E-variable diagonal
    # (lnps_ref * I) — the correct PGF form does not include the
    # R_d*lnps_0*∇²(T') same-level coupling.
    Gamma = R_d * (S @ tau + T_ref * lnps_coupling)

    return Gamma


def precompute_si_matrices(
    grid: GaussianGrid,
    sigma_coord: SigmaCoordinate | HybridSigmaPressureCoordinate,
    T_ref: float = 300.0,
    alpha: float = 0.5,
    dt: float = 1200.0,
) -> SemiImplicitData:
    """Precompute semi-implicit matrices for all wavenumbers.

    Parameters
    ----------
    grid : GaussianGrid
        Gaussian grid (for radius and max wavenumber).
    sigma_coord : SigmaCoordinate or HybridSigmaPressureCoordinate
        Vertical coordinate.
    T_ref : float
        Reference temperature for linearization [K].
    alpha : float
        Implicitness parameter (0.5 = Crank-Nicolson, 1.0 = fully implicit).
    dt : float
        Time step [seconds]. Must match the dt used in integration.

    Returns
    -------
    SemiImplicitData
        Precomputed matrices for use in si_correction.
    """
    # alpha is the theta-method implicitness weight. It MUST lie in (0, 1]:
    # the forward ``si_correction`` RHS carries a ``((1-alpha)/alpha)`` factor
    # (division by alpha), and alpha<=0 is not semi-implicit at all (fully
    # explicit -> no gravity-wave stabilization). Reject it loudly rather than
    # silently producing a no-op / NaN correction.
    if not (0.0 < alpha <= 1.0):
        raise ValueError(
            f"semi-implicit alpha must be in (0, 1] (0.5=Crank-Nicolson, "
            f"1.0=fully implicit); got {alpha!r}"
        )

    _hybrid = isinstance(sigma_coord, HybridSigmaPressureCoordinate)

    a = grid.radius
    n_max = grid.n_max
    nlev = sigma_coord.n_levels

    # Compute vertical coupling matrices.  ``tau`` is the linearized adiabatic
    # heating (dT'/dt = -tau @ D); ``Gamma`` reuses it so the reference matrix
    # and the temperature correction stay consistent (issue #960).
    tau = compute_tau_matrix(sigma_coord, T_ref)
    Gamma = compute_Gamma_matrix(sigma_coord, T_ref, tau=tau)

    # Eigenvalues of -nabla^2: n(n+1)/a^2
    _dt = _si_dtype(getattr(grid, "Pnm", None))
    ns = jnp.arange(n_max + 1, dtype=_dt)
    eigenvalues = ns * (ns + 1) / a**2

    # Build (I + alpha^2 * dt^2 * eigenvalue[n] * Gamma) for each n
    I = jnp.eye(nlev, dtype=_dt)
    coeff = alpha**2 * dt**2

    # Vectorized construction and one-time inversion per total wavenumber n
    si_matrices = I[None, :, :] + coeff * eigenvalues[:, None, None] * Gamma[None, :, :]
    si_matrices_inv = jnp.linalg.inv(si_matrices).astype(_dt)

    # Store dsigma and sigma_range for lnps correction
    if _hybrid:
        dsigma = jnp.asarray(sigma_coord.dsigma_eff, dtype=_dt)
        sigma_range = jnp.asarray(sigma_coord.B_range, dtype=_dt)
    else:
        dsigma = jnp.asarray(sigma_coord.dsigma, dtype=_dt)
        sigma_top = jnp.asarray(sigma_coord.sigma_half[0], dtype=_dt)
        sigma_range = 1.0 - sigma_top

    return SemiImplicitData(
        Gamma=Gamma,
        tau=tau,
        eigenvalues=eigenvalues,
        si_matrices=si_matrices,
        T_ref=T_ref,
        alpha=alpha,
        dt=dt,
        dsigma=dsigma,
        sigma_range=sigma_range,
        si_matrices_inv=si_matrices_inv,
    )


def si_correction(
    state_explicit,
    state_old,
    si_data: SemiImplicitData,
    grid: GaussianGrid,
    dt: float,
    predictor: str = "forward",
):
    """Apply semi-implicit correction to divergence, temperature, and lnps.

    Given the explicitly advanced state, correct the divergence field
    by solving the implicit system, then correct temperature and surface
    pressure to maintain consistency.

    The exact implicit centering depends on how the *explicit predictor*
    was built, so it MUST match the outer integrator (``predictor``):

    - ``"forward"`` (Euler / SSP-RK3 stage): the predictor is a forward step
      ``X* = X_old + dt*F(X_old)``, so ``state_old`` is the level the step
      advances FROM.  The trapezoidal (theta-method) Helmholtz solve is

          (I + M) * D_new = D_explicit - ((1-alpha)/alpha) * M * D_old
          delta_D         = D_new - D_old

      with ``M = alpha^2*dt^2*eigenvalue[n]*Gamma``.  alpha=0.5 is
      Crank-Nicolson (neutral, |lambda|=1); alpha>0.5 damps.  (The earlier
      ``+ M*D_old`` RHS with ``delta_D = D_new - D_explicit`` was a
      forward-Euler-amplifying increment, unconditionally unstable for the
      gravity wave -- issue #920.)

    - ``"leapfrog"``: the predictor is the centered ``2*dt`` leapfrog
      ``X* = X^{n-1} + 2*dt*F(X^n)`` and ``state_old = X^n`` is the CENTER
      time level, NOT the level the step advances from.  The forward
      trapezoidal derivation does NOT apply (its ``D_explicit = D_old +
      dt*F(D_old)`` identity is false here); using it drops leapfrog from
      2nd- to ~1st-order and makes it weakly amplifying (|lambda|>1).  The
      correct centered leapfrog-SI keeps the increment form

          (I + M) * D_new = D_explicit + M * D^n
          delta_D         = D_new - D_explicit

      which is 2nd-order and neutral to O((omega*dt)^4) (verified against the
      textbook centered SI-leapfrog).  This is the pre-#920 behaviour, now
      scoped to the leapfrog predictor only.

    Parameters
    ----------
    state_explicit : SpectralHydrostaticState
        State after the explicit predictor.
    state_old : SpectralHydrostaticState
        For ``"forward"``: the stage-start state (level advanced FROM).
        For ``"leapfrog"``: the CENTER time level X^n.
    si_data : SemiImplicitData
        Precomputed matrices.
    grid : GaussianGrid
        Gaussian grid.
    dt : float
        Time step (the leapfrog caller passes the full 2*dt step).
    predictor : str
        ``"forward"`` (Euler/RK, default) or ``"leapfrog"``.  Selects the
        implicit centering.  Raises on any other value.

    Returns
    -------
    state_corrected : SpectralHydrostaticState
        State with implicit correction applied.
    """
    if predictor not in ("forward", "leapfrog"):
        raise ValueError(
            f"si_correction predictor must be 'forward' or 'leapfrog', "
            f"got {predictor!r}"
        )

    alpha = si_data.alpha
    tau = si_data.tau  # (nlev, nlev) reference thermodynamic coupling

    # Explicit divergence (predictor output) and the reference-level divergence
    # (forward: stage-start X_old; leapfrog: center X^n).
    div_hat_explicit = state_explicit.div_hat.data  # (n_sh, nlev)
    div_hat_old = state_old.div_hat.data            # (n_sh, nlev)

    # Map each SH coefficient to its total wavenumber n and zonal wavenumber m
    ns = grid.ls  # (n_sh,) -- total wavenumber for each coefficient
    ms = grid.ms  # (n_sh,) -- zonal wavenumber for each coefficient

    # M * D_old = (matrices - I) * D_old  (M = alpha^2*dt^2*eigenvalue*Gamma)
    if si_data.si_matrices_inv is not None:
        scale_M = (alpha * alpha * si_data.dt * si_data.dt) * si_data.eigenvalues[ns]
        M_times_D_old = scale_M[:, None] * _real_matmul_right(
            div_hat_old, si_data.Gamma.T,
        )
        si_inv = si_data.si_matrices_inv
    else:
        matrices = si_data.si_matrices[ns]  # (n_sh, nlev, nlev)
        I_nlev = jnp.eye(matrices.shape[-1], dtype=matrices.dtype)
        M_times_D_old = jnp.einsum(
            '...ij,...j->...i', matrices - I_nlev, div_hat_old,
            precision="highest",
        )
        si_inv = jnp.linalg.inv(si_data.si_matrices)

    # Build RHS with the centering that matches the predictor (see docstring).
    # ``predictor`` is a static Python str (feature gate) -> a plain ``if`` is
    # correct here; this is not a traced/data-dependent branch.
    if predictor == "forward":
        rhs = div_hat_explicit - ((1.0 - alpha) / alpha) * M_times_D_old
    else:  # "leapfrog": centered 2*dt increment off the explicit predictor
        rhs = div_hat_explicit + M_times_D_old

    # Solve: matrices @ div_corrected = rhs via precomputed per-degree inverse
    div_hat_corrected = _solve_si_grouped(si_inv, rhs, ns, ms)

    # Divergence correction. Forward: full implicit increment off the OLD stage
    # state (D_new - D_old); measuring off D_explicit would double-count the
    # explicit gravity-wave increment already in D_explicit (issue #920).
    # Leapfrog: increment off the explicit predictor (D_new - D_explicit), the
    # centered-leapfrog form that stays 2nd-order and neutral.
    if predictor == "forward":
        delta_div = div_hat_corrected - div_hat_old        # (n_sh, nlev)
    else:  # "leapfrog"
        delta_div = div_hat_corrected - div_hat_explicit   # (n_sh, nlev)

    # Temperature correction (consistent with Gamma's linearized adiabatic
    # coupling): dT'/dt = -tau @ D  =>
    #   T_corrected = T_explicit - alpha*dt * (tau @ delta_div)
    # delta_div is (n_sh, nlev); (tau @ delta_div)[n,k] = sum_j tau[k,j]*delta_div[n,j]
    # = (delta_div @ tau^T)[n,k].  Reduces to the old -alpha*dt*T_ref*delta_div
    # only when tau = T_ref*I (the previous diagonal approximation, #960).
    tau_delta_div = _real_matmul_right(delta_div, tau.T)  # (n_sh, nlev)
    T_hat_corrected = state_explicit.T_hat.data - alpha * dt * tau_delta_div

    # Surface pressure (lnps) correction:
    # lnps_corrected = lnps_explicit - alpha*dt * sum_k(delta_D_k * dsigma_k) / sigma_range
    dsigma = si_data.dsigma  # (nlev,)
    sigma_range = si_data.sigma_range
    delta_div_weighted = delta_div * dsigma[None, :]  # (n_sh, nlev)
    lnps_correction = -alpha * dt * jnp.sum(delta_div_weighted, axis=-1) / sigma_range
    lnps_hat_corrected = state_explicit.lnps_hat.data + lnps_correction

    return state_explicit._replace(
        div_hat=state_explicit.div_hat.replace(data=div_hat_corrected),
        T_hat=state_explicit.T_hat.replace(data=T_hat_corrected),
        lnps_hat=state_explicit.lnps_hat.replace(data=lnps_hat_corrected),
    )


def ssp_rk3_step_si(
    state,
    tendency_fn,
    dt: float,
    si_data: SemiImplicitData,
    grid: GaussianGrid,
    mass=None,
    mass_rate=None,
):
    """SSP-RK3 step with semi-implicit gravity wave correction.

    Each RK stage:
    1. Compute explicit tendencies
    2. Apply explicit update (standard SSP-RK3)
    3. Apply implicit correction to divergence, temperature, and lnps

    Parameters
    ----------
    state : SpectralHydrostaticState
        Current state.
    tendency_fn : callable
        Explicit tendency function.
    dt : float
        Time step.
    si_data : SemiImplicitData
        Precomputed matrices.
    grid : GaussianGrid
        Gaussian grid.
    mass, mass_rate : optional
        A conserved integral (or a pytree of them) and its rate
        ``mass_rate(state, tendency)``, integrated with the state's own stage
        weights; the return value is then ``(state, mass)``.

    Returns
    -------
    SpectralHydrostaticState
        State after one time step.
    """
    if mass_rate is None:
        def mass_rate(y, tend):
            return 0.0
    start = (state, jnp.zeros(()) if mass is None else mass)

    # Stage s: y <- state + b_s * (SI(y + dt * F(y)) - state), b = 1, 1/4, 2/3
    # (increment form of a * state + b * SI with a = 1 - b: the weights sum to
    # one exactly, so conserved integrals do not drift).  One scan body instead
    # of three inlined copies of tendency_fn (all physics), so the compiled
    # program holds it once.  Stage 1 passes k1 through untouched (0 * inf would be NaN).
    def _stage(ym, b):
        y, m = ym
        tend = tendency_fn(y)
        y_step = (si_correction(_pytree_axpy(y, tend, dt), y, si_data, grid, dt),
                  jax.tree.map(lambda a, r: a + dt * r, m, mass_rate(y, tend)))
        return jax.tree.map(
            lambda xi, yi: jnp.where(
                b == 1.0, yi,
                xi + b.astype(jnp.real(yi).dtype) * (yi - xi)),
            start, y_step), None

    _dt = _si_dtype(si_data.Gamma)
    weights = jnp.asarray([1.0, 0.25, 2.0 / 3.0], dtype=_dt)
    # scan needs a type-stable carry; a lane whose SI matrices promote the
    # state (complex64 state, float64 matrices) keeps the unrolled stages.
    out = jax.eval_shape(lambda y: _stage(y, weights[1])[0], start)
    if jax.tree.structure(out) == jax.tree.structure(start) and all(
            o.dtype == jnp.result_type(x) for o, x in
            zip(jax.tree.leaves(out), jax.tree.leaves(start))):
        y, _ = jax.lax.scan(_stage, start, weights)
    else:
        y = start
        for i in range(3):
            y, _ = _stage(y, weights[i])
    return y[0] if mass is None else y


def euler_si_step(
    state,
    tendency_fn,
    dt: float,
    si_data: SemiImplicitData,
    grid: GaussianGrid,
):
    """Forward Euler step with semi-implicit correction.

    Used for the first time step of leapfrog integration (startup).
    SI data should be precomputed with the same dt.

    Parameters
    ----------
    state : SpectralHydrostaticState
        Current state.
    tendency_fn : callable
        Explicit tendency function.
    dt : float
        Time step.
    si_data : SemiImplicitData
        Precomputed matrices (for dt).
    grid : GaussianGrid
        Gaussian grid.

    Returns
    -------
    SpectralHydrostaticState
        State after one forward Euler + SI step.
    """
    tend = tendency_fn(state)
    state_explicit = _pytree_axpy(state, tend, dt)
    return si_correction(state_explicit, state, si_data, grid, dt)


def leapfrog_si_step(
    state_n,
    state_nm1,
    tendency_fn,
    dt: float,
    si_data: SemiImplicitData,
    grid: GaussianGrid,
):
    """Leapfrog step with semi-implicit gravity wave correction.

    Computes X^{n+1} from X^n and X^{n-1} using:
    1. Explicit leapfrog: X* = X^{n-1} + 2*dt * F(X^n)
    2. SI correction: solves the implicit gravity-wave system

    The SI data should be precomputed with dt_eff = 2*dt (the full
    leapfrog step size), using the same alpha.

    Leapfrog is neutral for oscillatory modes (|amplification factor| = 1),
    so unlike SSP-RK3, the SI correction only needs to handle the implicit
    gravity-wave coupling without fighting Euler amplification.

    Parameters
    ----------
    state_n : SpectralHydrostaticState
        State at time level n.
    state_nm1 : SpectralHydrostaticState
        State at time level n-1.
    tendency_fn : callable
        Explicit tendency function.
    dt : float
        Base time step. The leapfrog step is 2*dt.
    si_data : SemiImplicitData
        Precomputed matrices (for dt_eff = 2*dt).
    grid : GaussianGrid
        Gaussian grid.

    Returns
    -------
    SpectralHydrostaticState
        State at time level n+1.

    References
    ----------
    - Hoskins, B. J. & Simmons, A. J. (1975). A multi-layer spectral model
      and the semi-implicit method. Q. J. R. Met. Soc., 101, 637-655.
    """
    tend = tendency_fn(state_n)
    dt2 = 2.0 * dt
    state_explicit = _pytree_axpy(state_nm1, tend, dt2)
    # Leapfrog centering: state_n is the CENTER level X^n, not the level the
    # 2*dt step advances from -- use the leapfrog-scoped SI correction (the
    # forward/#920 trapezoidal centering would drop leapfrog to ~1st order and
    # make it weakly unstable).
    return si_correction(
        state_explicit, state_n, si_data, grid, dt2, predictor="leapfrog",
    )


# Pytree arithmetic shared with every other integrator (ssp_rk*, split_explicit):
# import the canonical helpers instead of re-defining them locally (redundancy
# audit).  Aliased to the existing private names so call sites are unchanged.
from legoesm.timestepping.pytree_ops import (
    pytree_axpy as _pytree_axpy,
    pytree_linear_combination as _pytree_linear_combination,
)


ROSENBROCK3_GAMMA = 1.0 - 2.0**-0.5


def rosenbrock3_step(state, tendency_fn, dt, linear_fn, solve_fn):
    """Three evaluations, second order, with a fixed approximate Jacobian.

    ``linear_fn(v) = L v`` and ``solve_fn(v) = (I-gamma*dt*L)^-1 v``
    must be consistent. L need not equal the full Jacobian for order two.
    For L=0 this is SSP-RK3; for F(x)=Lx its stability function is
    (1+(1-2*gamma)z)/(1-gamma*z)^2, which is L-stable. Nonlinear stability
    and accuracy with a partial gravity-wave L still require measurement.
    The fixed reference is not subtracted from the physical tendency.
    Consequently every zero of tendency_fn remains an equilibrium.
    """
    gamma = ROSENBROCK3_GAMMA
    k1 = solve_fn(tendency_fn(state))
    k2 = solve_fn(_pytree_axpy(
        tendency_fn(_pytree_axpy(state, k1, dt)), linear_fn(k1),
        -2.0 * gamma * dt))
    midpoint = _pytree_axpy(state, _pytree_linear_combination(k1, k2, .25, .25), dt)
    correction = _pytree_linear_combination(k1, k2, .25 - gamma, -.25)
    k3 = solve_fn(_pytree_axpy(tendency_fn(midpoint), linear_fn(correction), dt))
    increment = _pytree_linear_combination(
        _pytree_linear_combination(k1, k2, 1./6., 1./6.), k3, 1., 2./3.)
    return _pytree_axpy(state, increment, dt)
