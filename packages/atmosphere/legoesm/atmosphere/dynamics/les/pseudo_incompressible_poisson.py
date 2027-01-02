"""Variable-coefficient matrix-free pressure Poisson for the pseudo-incompressible
plane LES — the GPU/TPU-scalable alternative to the spectral core's all-to-all FFT.

The pseudo-incompressible constraint (Durran 1989; LEX, GMD 2026, ``solver_opt=1``)
enforces ``∇·(ρ0θ0 u) = 0`` each RK stage by solving an elliptic equation for the
Exner-function perturbation ``π'``::

    Cp · ∇·( C ∇π' ) = R                                              (LHS = L(π'))

with the variable coefficient ``C = rtt = ρ0θ0·θ·(1+reps·q_v)/(1+q_v)`` (the moist
density potential-temperature weighting). Horizontal is periodic; the vertical has
rigid-lid / ground walls (``w=0``).

Why matrix-free + BiCGSTAB (vs the spectral ``project()``)
---------------------------------------------------------
The operator :func:`laplace_pi` is a **nearest-neighbour 7-point stencil** — its only
communication is a one-cell halo exchange per matvec, so it weak-scales on a GPU/TPU
device mesh. The spectral projection inverts the Laplacian with an FFT, i.e. a global
all-to-all every step, which is the mesh-scaling bottleneck this core removes. We solve
the (symmetric, negative-definite) system with ``jax.scipy.sparse.linalg.bicgstab`` and a
**Jacobi (diagonal) preconditioner** :func:`poisson_diag` — matrix-free, AD-safe, and a
large iteration-count cut on the variable-``C`` (moist) operator that plain BiCGSTAB
(LEX's choice) leaves slow on large/stretched grids.

Fidelity note (deliberate, disclosed)
-------------------------------------
LEX's ``laplace_of_pressure`` writes the *prescribed* wall buoyancy-flux into the
operator's wall faces, which makes the operator **affine** (``L(π')+const``) — unsound
for a Krylov method, which assumes linearity. Here the operator is a **proper linear**
variable-coefficient Laplacian with **homogeneous-Neumann** walls (zero π'-flux at the
ground/lid); the prescribed buoyancy/forcing Neumann data belongs on the RHS ``R`` (the
caller assembles it). This is faithful to the *scheme* (the elliptic projection that makes
the ρ-weighted velocity divergence-free) and correct for the solver. With periodic-x/y +
Neumann-z the operator has a one-dimensional constant null space, so the gauge is pinned
(``π'`` mean removed) and the RHS is made compatible (its mean removed) before the solve.

Layout: physical ``(ny, nx, nz)`` (y axis 0, x axis 1, z axis 2), matching
``spectral_les_plane`` / ``compressible_euler_plane``. Uniform ``Δx, Δy, Δz``. ``π'`` and
``C`` are cell-centred ``(ny, nx, nz)`` arrays carrying NO ghost layers (periodic
neighbours are taken with ``jnp.roll``; wall neighbours never enter, by the zero-flux BC).

Pure-pytree, JIT- and ``jax.grad``-safe (no Python control flow on traced values, no host
callbacks). MPI: replace the ``jnp.roll`` halos with ``parallel.halo_exchange`` strips
when distributing — the stencil and diagonal are unchanged (follow-up; see runbook
``docs/physics-notes/pseudo_incompressible_les.md``).
"""
from __future__ import annotations

import jax
import jax.numpy as jnp

from legoesm import constants

# Axis convention for the physical (ny, nx, nz) plane layout.
_AY, _AX, _AZ = 0, 1, 2


def _face_coeff_x(c):
    """C at the i+½ x-faces, ``0.5·(C_i + C_{i+1})`` (periodic in x)."""
    return 0.5 * (c + jnp.roll(c, -1, axis=_AX))


def _face_coeff_y(c):
    """C at the j+½ y-faces, ``0.5·(C_j + C_{j+1})`` (periodic in y)."""
    return 0.5 * (c + jnp.roll(c, -1, axis=_AY))


def _face_coeff_z(c):
    """C at the INTERIOR k+½ z-faces (length nz-1 along z); walls excluded."""
    return 0.5 * (c[..., :-1] + c[..., 1:])


def _scaled_face_coeffs(c, dx, dy, dz, cp=constants.c_pd, *, dtype=None):
    """Precompute ``cp * C_face / d^2`` along x, y, and interior z faces."""
    dt = (jnp.result_type(c, dx, dy, dz, cp) if dtype is None
          else jnp.result_type(dtype, c, dx, dy, dz, cp))
    c_t = jnp.asarray(c, dtype=dt)
    cp_t = jnp.asarray(cp, dtype=dt)
    dx_t = jnp.asarray(dx, dtype=dt)
    dy_t = jnp.asarray(dy, dtype=dt)
    dz_t = jnp.asarray(dz, dtype=dt)
    cx_dx2 = (cp_t / (dx_t ** 2)) * _face_coeff_x(c_t)
    cy_dy2 = (cp_t / (dy_t ** 2)) * _face_coeff_y(c_t)
    cz_dz2 = (cp_t / (dz_t ** 2)) * _face_coeff_z(c_t)
    return cx_dx2, cy_dy2, cz_dz2


def _laplace_pi_from_coeffs(pi, cx_dx2, cy_dy2, cz_dz2):
    """Apply ``Cp · ∇·(C ∇π')`` using precomputed scaled face coefficients."""
    # x, y: periodic fluxes; z: zero-flux walls (interior faces padded with 0)
    fx = cx_dx2 * (jnp.roll(pi, -1, axis=_AX) - pi)
    fy = cy_dy2 * (jnp.roll(pi, -1, axis=_AY) - pi)
    fz = jnp.pad(
        cz_dz2 * (pi[..., 1:] - pi[..., :-1]), [(0, 0), (0, 0), (1, 1)],
    )
    return (
        (fx - jnp.roll(fx, 1, axis=_AX))
        + (fy - jnp.roll(fy, 1, axis=_AY))
        + (fz[..., 1:] - fz[..., :-1])
    )


def _poisson_diag_from_coeffs(cx_dx2, cy_dy2, cz_dz2):
    """Compute diagonal of :func:`_laplace_pi_from_coeffs` from precomputed faces."""
    cz_full = jnp.pad(cz_dz2, [(0, 0), (0, 0), (1, 1)])      # 0 at the two walls
    return -(
        (cx_dx2 + jnp.roll(cx_dx2, 1, axis=_AX))
        + (cy_dy2 + jnp.roll(cy_dy2, 1, axis=_AY))
        + (cz_full[..., 1:] + cz_full[..., :-1])
    )


def laplace_pi(pi, c, dx, dy, dz, cp=constants.c_pd):
    """Matrix-free LHS ``Cp · ∇·( C ∇π' )`` (negative-definite), 7-point C-grid stencil.

    Periodic in x, y (``jnp.roll`` neighbours); homogeneous-Neumann (zero-flux) walls in
    z. ``pi`` and ``c`` are ``(ny, nx, nz)`` with no ghosts. Returns ``(ny, nx, nz)``.
    """
    return _laplace_pi_from_coeffs(
        pi, *_scaled_face_coeffs(c, dx, dy, dz, cp=cp, dtype=pi.dtype),
    )


def poisson_diag(c, dx, dy, dz, cp=constants.c_pd):
    """Diagonal ``∂L(π')_m/∂π'_m`` of :func:`laplace_pi` for Jacobi preconditioning.

    For the centred face stencil the self-coupling at cell ``m`` is
    ``−Cp·[ (C_{i+½}+C_{i−½})/Δx² + (C_{j+½}+C_{j−½})/Δy² + (C_{k+½}+C_{k−½})/Δz² ]``
    with the wall faces (zero-flux) dropped from the z sum at k=0, nz-1.

    Run in float64 (``JAX_ENABLE_X64=1``; the LES default). On high-aspect-ratio LES
    grids (Δz ≪ Δx) the z term dominates this sum by orders of magnitude, so the
    ``1/diag`` Jacobi factor loses accuracy under float32 cancellation and weakens the
    preconditioner.
    """
    return _poisson_diag_from_coeffs(*_scaled_face_coeffs(c, dx, dy, dz, cp=cp))


def _zero_mean(f):
    """Remove the global mean (gauge fix / RHS compatibility for the singular system)."""
    return f - jnp.mean(f)


def solve_pressure(rhs, c, dx, dy, dz, x0=None, cp=constants.c_pd,
                   tol=1e-6, atol=1e-10, maxiter=200, precondition=True):
    """Solve ``Cp·∇·(C ∇π') = rhs`` for ``π'`` (zero-mean gauge) with Jacobi-BiCGSTAB.

    Returns ``(pi, info)`` like ``jax.scipy.sparse.linalg.bicgstab`` (``info==0`` ⇒
    converged). The RHS mean is removed for solvability; pass ``x0`` (the previous
    step's ``π'``) to warm-start. Set ``precondition=False`` for the unconditioned
    baseline (used by the test that proves the Jacobi speedup).
    """
    rhs_c = _zero_mean(rhs)
    # Precompute loop-invariant face-averaged coefficients once before the
    # Krylov solve instead of recomputing them on every BiCGSTAB matvec.
    solve_dt = rhs_c.dtype if x0 is None else jnp.result_type(rhs_c, x0)
    cx_dx2, cy_dy2, cz_dz2 = _scaled_face_coeffs(
        c, dx, dy, dz, cp=cp, dtype=solve_dt,
    )

    def A(p):
        return _laplace_pi_from_coeffs(p, cx_dx2, cy_dy2, cz_dz2)

    M = None
    if precondition:
        inv_diag = 1.0 / _poisson_diag_from_coeffs(cx_dx2, cy_dy2, cz_dz2)

        def M(r):                                           # Jacobi: M⁻¹ r = r/diag
            return inv_diag * r

    pi, info = jax.scipy.sparse.linalg.bicgstab(
        A, rhs_c, x0=x0, tol=tol, atol=atol, maxiter=maxiter, M=M)
    return _zero_mean(pi), info
