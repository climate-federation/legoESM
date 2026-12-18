"""Apply Jayne-StLaurent tidal mixing to ocean tracers per timestep.

Operates as a SEPARATE diffusion step layered on top of the dycore's
own vertical-mixing path, so existing schemes (KPP, Richardson,
constant κ) keep their own κ_v + diffusion solver while the tidal
contribution lives in this helper.  Implicit-Euler tridiagonal
solve along each column:

    h_k · (T_k^{n+1} − T_k^n) / Δt
        = F_{k+1/2} − F_{k-1/2}

with edge fluxes ``F_{k+1/2} = K_{k+1/2} · (T_{k+1} − T_k) / Δz_{k+1/2}``,
``K_{k+1/2} = 0.5·(K_k + K_{k+1})``,
``Δz_{k+1/2} = 0.5·(h_k + h_{k+1})``.  No-flux at the surface (k=−1/2)
and at the bottom (k=nlev−1/2).

Pure-JAX device-resident implementation using the custom-VJP
:func:`legoesm.timestepping.tridiagonal.thomas_solve` solver on stacked
``(2, ..., nlev)`` ``(T, S)`` arrays (preserves input sharding, storage
dtype, and ``Field`` metadata; supports ``jax.jit`` / ``jax.grad`` with
zero host transfers).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.timestepping.tridiagonal import thomas_solve


def _thomas_solve_columns(a, b, c, d):
    """Vectorised Thomas algorithm over the trailing axis ``k = 0 … n−1``.

    Delegates to :func:`legoesm.timestepping.tridiagonal.thomas_solve`
    (custom-VJP linear solve, JIT/grad-safe, device-resident).
    """
    return thomas_solve(
        jnp.asarray(a), jnp.asarray(b), jnp.asarray(c), jnp.asarray(d)
    )


def _build_tridiag(
    h: np.ndarray | jnp.ndarray,
    K_cell: np.ndarray | jnp.ndarray,
    dt: float,
):
    """Build (a, b, c) for the implicit Euler tridiagonal mixing system.

    ``h`` and ``K_cell`` are cell-centred arrays with shape
    ``(..., nlev)``.  Returns signed JAX tridiagonal coefficients
    ``(-a, b, -c)`` matching ``a' x_{k-1} + b' x_k + c' x_{k+1} = d``.
    """
    h_j = jnp.asarray(h)
    K_j = jnp.asarray(K_cell)
    work_dtype = jnp.result_type(h_j, K_j, jnp.float32)
    h_j = h_j.astype(work_dtype)
    K_j = K_j.astype(work_dtype)
    nlev = h_j.shape[-1]

    # K at layer interfaces: K_{k+1/2} = 0.5 (K_k + K_{k+1}) for wet interior
    # interfaces; zero at top (k=-1/2), bottom (k=nlev-1/2), and any interface
    # bordering a zero-thickness dry level (no seafloor leakage).
    wet_lev = h_j > 1e-12
    wet_int = wet_lev[..., :-1] & wet_lev[..., 1:]
    K_int = jnp.zeros(h_j.shape[:-1] + (nlev + 1,), dtype=work_dtype)
    K_int = K_int.at[..., 1:-1].set(
        jnp.where(wet_int, 0.5 * (K_j[..., :-1] + K_j[..., 1:]), 0.0)
    )

    dz_int = jnp.zeros_like(K_int)
    dz_int = dz_int.at[..., 1:-1].set(0.5 * (h_j[..., :-1] + h_j[..., 1:]))
    dz_int = jnp.where(dz_int > 1e-12, dz_int, 1.0)

    h_safe = jnp.where(h_j > 1e-12, h_j, 1.0)
    a = dt * K_int[..., :-1] / (h_safe * dz_int[..., :-1])
    c = dt * K_int[..., 1:] / (h_safe * dz_int[..., 1:])
    a = a.at[..., 0].set(0.0)
    c = c.at[..., -1].set(0.0)
    b = 1.0 + a + c
    return (-a, b, -c)


@jax.jit
def _tidal_mixing_kernel(T_arr, S_arr, K_arr, h_arr, land_mask, dt):
    """Device-resident (T, S) tidal vertical-mixing solve (NaN-safe on dry cells)."""
    T_dtype = T_arr.dtype
    S_dtype = S_arr.dtype
    work_dtype = jnp.result_type(T_dtype, S_dtype, K_arr.dtype, h_arr.dtype)
    wet_col = (land_mask[..., None] != 0.0)
    wet_cell = wet_col & (h_arr > 1e-12)
    h_clean = jnp.where(wet_col, h_arr.astype(work_dtype), 0.0)
    K_clean = jnp.where(wet_col, K_arr.astype(work_dtype), 0.0)
    a, b, c = _build_tridiag(h_clean, K_clean, dt)
    T_w = T_arr.astype(work_dtype)
    S_w = S_arr.astype(work_dtype)
    # Sanitize dry cells before solve so dry NaNs cannot contaminate forward or AD.
    T_safe = jnp.where(wet_cell, T_w, 0.0)
    S_safe = jnp.where(wet_cell, S_w, 0.0)
    TS_new = thomas_solve(a[None], b[None], c[None], jnp.stack([T_safe, S_safe], axis=0))
    T_out = jnp.where(wet_cell, TS_new[0], T_w).astype(T_dtype)
    S_out = jnp.where(wet_cell, TS_new[1], S_w).astype(S_dtype)
    return T_out, S_out


def apply_tidal_mixing_step(
    state,
    *,
    K_tidal: np.ndarray | jnp.ndarray,
    h_partial: np.ndarray | jnp.ndarray,
    dt: float,
) -> object:
    """Apply one timestep of tidal vertical mixing to T + S (pure JAX).

    GRID-AGNOSTIC. Works on lat-lon C-grid states ``(n_lat, n_lon, nlev)``
    and MPAS states ``(nCells, nlev)``. Preserves input storage dtypes,
    Field metadata (via ``Field.replace``), device sharding, and ``jax.grad``.
    """
    K = jnp.asarray(K_tidal)
    h = jnp.asarray(h_partial)
    if K.shape != h.shape:
        raise ValueError(
            f"apply_tidal_mixing_step: K_tidal shape {K.shape} must "
            f"equal h_partial shape {h.shape}"
        )

    T_out, S_out = _tidal_mixing_kernel(
        jnp.asarray(state.T.data),
        jnp.asarray(state.S.data),
        K,
        h,
        jnp.asarray(state.land_mask.data),
        dt,
    )
    return state._replace(
        T=state.T.replace(data=T_out),
        S=state.S.replace(data=S_out),
    )
