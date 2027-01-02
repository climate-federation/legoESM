"""Gaussian grid and spherical harmonic transforms for spectral methods.

Implements a regular Gaussian grid (equispaced longitude, Gaussian quadrature
latitude) with forward/inverse spherical harmonic (SH) transforms. The SH
transforms use real FFT in longitude and matrix-multiply with precomputed
associated Legendre polynomials in latitude.

Triangular truncation: 0 <= m <= n <= n_max, with n_sh = (n_max+1)*(n_max+2)/2
spectral coefficients (only m >= 0 stored; conjugate symmetry for real fields).

References
----------
- Durran, D. R. (2010). Numerical Methods for Fluid Dynamics.
- Hack & Jakob (1992). Description of a Global Shallow Water Model Based on
  the Spectral Transform Method. NCAR Technical Note.
- Swarztrauber, P. N. (1996). Spectral Transform Methods for Solving the
  Shallow-Water Equations on the Sphere. Monthly Weather Review.
"""

from __future__ import annotations

import hashlib
import math
import os
from typing import NamedTuple

import numpy as np
import jax
import jax.numpy as jnp

from legoesm import constants


def _sh_chunk_size() -> int:
    """Return the trailing-axis chunk size for the 3D SH transforms.

    The 3D SH analysis/synthesis kernels in this module materialise a
    ``(n_lat, n_sh, n_batch)`` intermediate on the way to the FFT.  At
    T127 with ~30 levels and complex128 this is ~1.5 GB; at T255 with
    60 levels it is ~12 GB — enough to OOM on 16-40 GB GPUs.

    When ``LEGOESM_SH_CHUNK_SIZE`` is set to a positive integer N, the
    3D paths split the trailing batch axis into chunks of size N and
    process them with a static Python loop, capping the peak working
    set at ``(n_lat, n_sh, N) * dtype_bytes``.  N=0 (the default)
    keeps the original single-pass behaviour.

    The branch is purely Python-static at trace time, so the chunked
    path remains AD-compatible.
    """
    raw = os.environ.get("LEGOESM_SH_CHUNK_SIZE", "0")
    try:
        return max(0, int(raw))
    except ValueError:
        return 0


def _maybe_chunk_trailing(
    fn, arr: jax.Array, chunk: int, axis: int = -1,
) -> jax.Array:
    """Apply ``fn`` to ``arr`` in chunks along ``axis``.

    ``fn`` must accept and return arrays with the same trailing axis
    layout.  When ``chunk == 0`` or ``arr.shape[axis] <= chunk``,
    forwards the whole array in a single call (no Python loop).
    Otherwise splits along ``axis`` and concatenates outputs.
    """
    n = arr.shape[axis]
    if chunk <= 0 or n <= chunk:
        return fn(arr)
    parts = []
    start = 0
    while start < n:
        end = min(start + chunk, n)
        sub = jax.lax.dynamic_slice_in_dim(arr, start, end - start, axis=axis)
        parts.append(fn(sub))
        start = end
    return jnp.concatenate(parts, axis=axis)


# =============================================================================
# Batched-GEMM Legendre step (scaling review 2026-06-13 lever #2)
# =============================================================================
# The older 3-D analysis/synthesis Legendre step is a broadcast-multiply +
# ``jnp.sum`` / ``segment_sum`` over the gathered ``(n_lat, n_sh, nlev)``
# intermediate — memory-bound, never a tensor-core GEMM.  Reformulated here as
# a batched ``dot_general`` over the zonal wavenumber ``m`` (contract latitude,
# free (n, nlev)).  Mathematically identical (same products + reduction, only
# the summation grouping changes) → parity to fp round-off; AD-safe.  Default
# on every backend but MPS, see ``_sh_gemm_enabled`` (design:
# docs/performance/scaling/sh_gemm_design_2026-06-13.md).


def _sh_gemm_enabled() -> bool:
    """True when the batched-GEMM Legendre path is active.

    Unset ``LEGOESM_SH_GEMM``: ``True`` on GPU/TPU (batched ``dot_general``
    with north–south hemisphere symmetry halves FLOPs and hits tensor cores /
    MXUs) and on CPU (one threaded matrix product instead of a memory-bound
    sum over an ``(n_lat, n_sh, nlev)`` array), ``False`` on MPS.
    Setting ``LEGOESM_SH_GEMM`` explicitly (``1``/``0``/``true``/``false``)
    always overrides the backend default.

    Read at trace time (static Python bool) so the branch never doubles the
    trace and stays AD-compatible — same discipline as
    :func:`_sh_chunk_size`.  Case-insensitive so ``False``/``FALSE``/``No``
    do NOT accidentally enable the path (codex 2026-06-13)."""
    val = os.environ.get("LEGOESM_SH_GEMM")
    if val is not None:
        return val.strip().lower() not in ("0", "", "false", "no", "off")
    from legoesm.core.backend import get_backend
    return get_backend() in ("gpu", "cuda", "rocm", "tpu", "cpu")


def _sh_gemm_bf16_enabled() -> bool:
    """True when the SH-GEMM Legendre contraction should run in bfloat16.

    Sub-mode of ``LEGOESM_SH_GEMM`` (no effect unless the GEMM path is also
    enabled): casts the Legendre matmul operands to bf16 with fp32 accumulate
    — the MXU/tensor-core reduced-precision throughput path on Ampere+/TPU.
    Read at trace time (static Python bool), same discipline as
    :func:`_sh_gemm_enabled`.

    FORWARD / INFERENCE-ONLY: bf16 yields ~3-decimal-digit gradients, so this
    must NOT be enabled on the differentiable-training path. The FFT stays
    complex128 and the semi-implicit solve is untouched — only the Legendre
    contraction is reduced-precision."""
    return os.environ.get("LEGOESM_SH_GEMM_BF16", "0").strip().lower() not in (
        "0", "", "false", "no", "off")


def _legendre_contract(
    spec: str, mat_real: jax.Array, field: jax.Array, compute_bf16: bool,
) -> jax.Array:
    """``jnp.einsum(spec, mat_real, field)`` with an optional bf16 compute path.

    ``mat_real`` is a REAL Legendre matrix; ``field`` may be real or complex.
    A complex ``field`` is contracted as two real matmuls (W·(a+ib) = W·a +
    i·W·b): einsum on the pair would first make the matrix complex, which
    doubles the operations and the matrix in memory. With ``compute_bf16``,
    operands are cast to bfloat16 and accumulated in float32 (the
    ``preferred_element_type``), and the result is upcast back to the field's
    dtype."""
    def product(x):
        if not compute_bf16:
            # "highest": GPUs from Ampere on compute plain fp32 products in TF32
            # (10-bit mantissa), 1e-3 of every coefficient
            return jnp.einsum(spec, mat_real, x, precision="highest")
        return jnp.einsum(spec, mat_real.astype(jnp.bfloat16), x.astype(jnp.bfloat16),
                          preferred_element_type=jnp.float32)

    if jnp.iscomplexobj(field):
        n_v = field.shape[-1]
        out_ri = product(jnp.concatenate([field.real, field.imag], axis=-1))
        out = jax.lax.complex(out_ri[..., :n_v], out_ri[..., n_v:])
    else:
        out = product(field)
    return out.astype(field.dtype) if compute_bf16 else out


def _in_parts(move, x: jax.Array) -> jax.Array:
    """``move(x)`` for a scatter or gather ``move``; complex128 as two real arrays.

    XLA's GPU backend cannot scatter 128-bit elements in one kernel and runs a
    loop with one launch per index: on an A100 a T239 synthesis took 335 ms
    (28,920 coefficients at 11.6 us) against 2 ms in complex64.  Gathers go
    through here for their reverse mode, which is a scatter."""
    if x.dtype != jnp.complex128:
        return move(x)
    return jax.lax.complex(move(x.real), move(x.imag))


def _one_level_as_3d() -> bool:
    """True where the 2-D transforms run as one level of the 3-D ones: with the
    GEMM path (the default on GPU and TPU).  Their own grouped sum adds many
    values into one element, in an order that differs from run to run on a GPU.
    The bf16 inference option keeps it, so the 2-D fields stay at full precision."""
    return _sh_gemm_enabled() and not _sh_gemm_bf16_enabled()


def _flat_to_bym(
    mat: jax.Array, ms: jax.Array, ls: jax.Array, n_max: int,
) -> jax.Array:
    """Scatter a flat ``(n_lat, n_sh)`` SH matrix to the dense ``(m, n, lat)``
    block layout ``(n_max+1, n_max+1, n_lat)`` (zero where ``n < m``).

    ``out[ms[k], ls[k], :] = mat[:, k]`` so for triangular truncation
    ``out[m, n, lat] == mat[lat, _sh_idx(n, m)]``.  Built on demand from the
    grid's existing Legendre matrices (no new pytree fields)."""
    n_lat = mat.shape[0]
    out = jnp.zeros((n_max + 1, n_max + 1, n_lat), dtype=mat.dtype)
    return out.at[ms, ls, :].set(mat.T)


def _flat_to_sym(
    mat: jax.Array,
    ms: jax.Array,
    ls: jax.Array,
    n_max: int,
    *,
    parity_flip: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pack the northern hemisphere of ``mat`` ``(n_lat, n_sh)`` by parity.

    Uses the exact north–south symmetry of associated Legendre functions on
    Gaussian latitudes (:math:`\\mu_{N-1-j} = -\\mu_j`):
    :math:`P_n^m(-\\mu) = (-1)^{n-m} P_n^m(\\mu)` (``parity_flip=False`` for
    value matrices ``Pnm``, ``wPnm``, ``wPnm_oc2``) and
    :math:`\\partial_\\mu P_n^m(-\\mu) = (-1)^{n-m+1} \\partial_\\mu P_n^m(\\mu)`
    (``parity_flip=True`` for derivative matrices ``Hnm``, ``wDnm``).

    Returns ``(mat_sym, parity, n_slot)`` where ``mat_sym`` has shape
    ``(2, n_max + 1, n_max // 2 + 1, n_lat // 2)`` (index 0 = even modes,
    index 1 = odd modes).  Because both the degree axis ``n`` and the latitude
    axis ``lat`` are halved, the resulting batched GEMM performs **2x fewer
    FLOPs** and moves **2x less memory** than the full-latitude GEMM while
    remaining mathematically exact and reverse-mode differentiable.
    """
    n_half = mat.shape[0] // 2
    n_slots = n_max // 2 + 1
    diff = ls - ms
    parity = ((diff + 1) & 1) if parity_flip else (diff & 1)
    n_slot = diff // 2
    out = jnp.zeros((2, n_max + 1, n_slots, n_half), dtype=mat.dtype)
    out = out.at[parity, ms, n_slot, :].set(mat[:n_half, :].T)
    return out, parity, n_slot


def _analysis_legendre_gemm(
    W: jax.Array,
    f_m: jax.Array,
    ms: jax.Array,
    ls: jax.Array,
    n_max: int,
    *,
    parity_flip: bool = False,
) -> jax.Array:
    """Batched-GEMM Legendre analysis contraction with N–S hemisphere symmetry.

    ``W`` is a weighted Legendre matrix ``(n_lat, n_sh)`` (wPnm / wPnm_oc2 /
    wDnm); ``f_m`` is the per-latitude Fourier field ``(n_lat, n_max+1, nlev)``
    (m-indexed, NO gather).  Returns ``coeffs`` ``(n_sh, nlev)`` =
    ``Σ_lat W[lat,k]·f_m[lat, m(k)]``.  Caller applies the ``2π`` prefactor
    (matching the legacy kernels).

    When ``n_lat`` is even (all standard Gaussian grids), splits ``f_m`` into
    symmetric (``f_N + f_S``) and antisymmetric (``f_N - f_S``) hemisphere
    combinations and executes a single parity-batched GEMM of half the
    latitude and half the degree extent (~2x fewer FLOPs).
    """
    n_lat = W.shape[0]
    if n_lat % 2 == 0:
        n_half = n_lat // 2
        W_sym, parity, n_slot = _flat_to_sym(
            W, ms, ls, n_max, parity_flip=parity_flip,
        )
        f_N = f_m[:n_half, :, :]
        f_S = f_m[n_half:, :, :][::-1, :, :]
        f_pm = jnp.stack([f_N + f_S, f_N - f_S], axis=0)  # (2, n_half, m, nlev)
        coeffs_sym = _legendre_contract(
            "pmnl,plmv->pmnv", W_sym, f_pm, _sh_gemm_bf16_enabled(),
        )
        return _in_parts(lambda c: c[parity, ms, n_slot, :], coeffs_sym)  # (n_sh, nlev)

    W_bym = _flat_to_bym(W, ms, ls, n_max)                 # (m, n, lat)
    coeffs_bym = _legendre_contract(
        "mnl,lmv->mnv", W_bym, f_m, _sh_gemm_bf16_enabled())  # (m, n, nlev)
    return _in_parts(lambda c: c[ms, ls, :], coeffs_bym)   # (n_sh, nlev)


def _synthesis_legendre_gemm(
    P: jax.Array,
    coeffs: jax.Array,
    ms: jax.Array,
    ls: jax.Array,
    n_max: int,
    *,
    parity_flip: bool = False,
) -> jax.Array:
    """Batched-GEMM Legendre synthesis contraction with N–S hemisphere symmetry.

    ``P`` is a Legendre matrix ``(n_lat, n_sh)`` (Pnm / Hnm); ``coeffs`` is
    ``(n_sh, nlev)``.  Returns ``f_m`` ``(n_lat, n_max+1, nlev)`` =
    ``Σ_{n>=m} P[lat, k(n,m)]·coeffs[k(n,m)]`` grouped by m.
    """
    n_lat = P.shape[0]
    nlev = coeffs.shape[-1]
    if n_lat % 2 == 0:
        n_slots = n_max // 2 + 1
        P_sym, parity, n_slot = _flat_to_sym(
            P, ms, ls, n_max, parity_flip=parity_flip,
        )
        coeffs_sym = _in_parts(lambda c: jnp.zeros(
            (2, n_max + 1, n_slots, nlev), dtype=c.dtype,
        ).at[parity, ms, n_slot, :].set(c), coeffs)
        f_eo = _legendre_contract(
            "pmnl,pmnv->plmv", P_sym, coeffs_sym, _sh_gemm_bf16_enabled(),
        )  # (2, n_half, m, nlev)
        f_even, f_odd = f_eo[0], f_eo[1]
        f_N = f_even + f_odd
        f_S = (f_even - f_odd)[::-1, :, :]
        return jnp.concatenate([f_N, f_S], axis=0)         # (n_lat, n_max+1, nlev)

    P_bym = _flat_to_bym(P, ms, ls, n_max)                 # (m, n, lat)
    coeffs_bym = _in_parts(lambda c: jnp.zeros(
        (n_max + 1, n_max + 1, nlev), dtype=c.dtype,
    ).at[ms, ls, :].set(c), coeffs)                        # (m, n, nlev)
    return _legendre_contract(
        "mnl,mnv->lmv", P_bym, coeffs_bym, _sh_gemm_bf16_enabled())  # (n_lat,n_max+1,nlev)


# =============================================================================
# Grid definition
# =============================================================================

class GaussianGrid(NamedTuple):
    """Gaussian grid with precomputed spectral transform matrices.

    All arrays are JAX arrays (float64 or complex128).

    Memory Scaling
    ~~~~~~~~~~~~~~
    The grid stores full Legendre polynomial matrices in memory. For a spectral
    truncation with n_sh spectral coefficients and n_lat latitude points:

    - Each Legendre matrix (Pnm, Hnm, Pnm_oc2, Dnm) takes ~8 * n_lat * n_sh bytes
      (float64). Plus their weighted versions (wPnm, wPnm_oc2, wDnm), which
      are also ~8 * n_lat * n_sh bytes each.

    - Total: ~8 * n_lat * n_sh * 8 = ~64 * n_lat * n_sh bytes per grid.

    For standard truncations:

    - **T170** (n_max=170): n_sh ≈ 14,706, typical n_lat ≈ 512 (quadratic dealiasing)
      → ~480 MB per grid instance.

    - **T340** (n_max=340): n_sh ≈ 58,366, typical n_lat ≈ 1024
      → ~4.8 GB per grid instance.

    On multi-process runs (e.g., 8-GPU system with MPI), each process loads its own
    grid copy, so total memory usage scales roughly as (# processes) × (# grids) ×
    memory-per-grid. Use grid caching / singleton patterns in large distributed runs.
    """
    n_lat: int              # Number of latitude points
    n_lon: int              # Number of longitude points
    n_max: int              # Spectral truncation (triangular)
    radius: float           # Sphere radius [m]
    lat: jax.Array          # Gaussian latitudes [rad], shape (n_lat,), S->N
    lon: jax.Array          # Equispaced longitudes [rad], shape (n_lon,)
    lat2d: jax.Array        # 2D latitude, shape (n_lat, n_lon)
    lon2d: jax.Array        # 2D longitude, shape (n_lat, n_lon)
    cos_lat: jax.Array      # cos(lat), shape (n_lat,)
    sin_lat: jax.Array      # sin(lat), shape (n_lat,)
    f: jax.Array            # Coriolis = 2*Omega*sin(lat), shape (n_lat, n_lon)
    weights: jax.Array      # Gaussian quadrature weights, shape (n_lat,)
    Pnm: jax.Array          # Assoc. Legendre P_n^m, (n_lat, n_sh)
    Hnm: jax.Array          # -(1-mu^2)*dP/dmu = cos(lat)*dP/dtheta, (n_lat, n_sh)
    Pnm_oc2: jax.Array      # P_n^m / cos^2(lat), (n_lat, n_sh)
    Dnm: jax.Array           # dP_n^m/dmu = -Hnm/cos^2(lat), (n_lat, n_sh)
    wPnm: jax.Array         # weights * Pnm (precomputed for SH analysis), (n_lat, n_sh)
    wPnm_oc2: jax.Array     # weights * Pnm_oc2 (precomputed), (n_lat, n_sh)
    wDnm: jax.Array         # weights * Dnm (precomputed), (n_lat, n_sh)
    n_sh: int               # Number of spectral coefficients
    ls: jax.Array           # Total wavenumber n for each SH index, (n_sh,)
    ms: jax.Array           # Zonal wavenumber m for each SH index, (n_sh,)
    lap: jax.Array          # Spectral Laplacian = -n(n+1)/a^2, (n_sh,)
    ilap: jax.Array         # Inverse Laplacian (0 for n=0), (n_sh,)
    subgrid_topo_stddev: object = None  # jax.Array (n_lat, n_lon) [m] | None — oro-GWD launch h_topo
    land_frac: jax.Array | None = None  # (n_lat * n_lon,) [0-1], optional physics mask
    omega: float = constants.Omega  # rotation rate [1/s] behind ``f`` (the column mesh's Coriolis)

    # ------------------------------------------------------------------
    # GridProtocol properties
    # ------------------------------------------------------------------

    @property
    def grid_lat(self) -> jax.Array:
        return self.lat2d

    @property
    def grid_lon(self) -> jax.Array:
        return self.lon2d

    @property
    def grid_area(self):
        dlon = 2.0 * jnp.pi / self.n_lon
        return self.radius ** 2 * dlon * jnp.broadcast_to(
            self.weights[:, None], (self.n_lat, self.n_lon)
        )

    @property
    def lat_v(self) -> jax.Array:
        """Latitude cell EDGES [rad], shape ``(n_lat+1,)``, pole-clamped to
        ``[-pi/2, +pi/2]``, S->N — the v-faces a conservative lat-lon overlap
        remap needs (``coupler.grid_remap.make_latlon_remapper``, which keys the
        regular-lat-lon branch off ``hasattr(grid, 'lat_v')``).

        Derived from the Gaussian quadrature weights so the cell areas are
        EXACTLY the grid's own ``grid_area`` (a Gauss weight integrates
        ``mu = sin(lat)`` over its cell, and ``sum(weights) == 2`` spans
        ``mu in [-1, 1]``): the edges in ``mu`` are the cumulative weights from
        the south pole, ``mu_edge = -1 + cumsum(weights)``, so
        ``sin(lat_v[j+1]) - sin(lat_v[j]) == weights[j]``.  This makes the
        atm<->ocean flux remap conservative AND self-consistent with the
        spectral quadrature (verified: max cell-area error vs ``grid_area`` is
        ~1e-14).  The interior edges come from ``arcsin`` of the cumulative
        weights; the two POLE edges are pinned to exactly ``-+pi/2`` (a global
        grid spans the full sphere by definition — and ``arcsin`` is
        ill-conditioned near ``mu=+-1``, where the ~1e-15 round-off in
        ``cumsum(weights)`` would otherwise smear the pole latitude by ~1e-8).
        """
        half_pi = jnp.asarray(jnp.pi / 2.0, dtype=self.weights.dtype)
        mu_interior = -1.0 + jnp.cumsum(self.weights)[:-1]   # (n_lat-1,) edges
        lat_interior = jnp.arcsin(jnp.clip(mu_interior, -1.0, 1.0))
        return jnp.concatenate([-half_pi[None], lat_interior, half_pi[None]])

    @property
    def grid_total_area(self):
        # Retained-f64 reduction: sphere-wide area sum in float64 so an fp32
        # grid does not lose precision in the mass-integral normaliser.
        return jnp.sum(self.grid_area.astype(jnp.float64))

    @property
    def grid_coriolis(self) -> jax.Array:
        return self.f

    @property
    def grid_radius(self) -> float:
        return self.radius

    @property
    def grid_n_columns(self) -> int:
        return self.n_lat * self.n_lon

    @property
    def grid_shape_2d(self) -> tuple[int, ...]:
        return (self.n_lat, self.n_lon)

    def to_columns(self, field):
        extra = field.shape[2:]
        return field.reshape(self.n_lat * self.n_lon, *extra)

    def from_columns(self, cols):
        extra = cols.shape[1:]
        return cols.reshape(self.n_lat, self.n_lon, *extra)


def create_gaussian_grid(
    n_max: int,
    radius: float = constants.R_earth,
    *,
    omega: float = constants.Omega,
    dealiasing: str = "quadratic",
    allow_unsupported_backend: bool = False,
    legoesm_config=None,
    run_dtype=jnp.float64,
    coriolis_alpha: float = 0.0,
    n_lat: int | None = None,
) -> GaussianGrid:
    """Create a Gaussian grid with precomputed SH transform matrices.

    Parameters
    ----------
    n_max : int
        Spectral truncation.
    radius : float
        Sphere radius [m].
    omega : float
        Planetary rotation rate [rad/s] used to populate ``f =
        2·omega·sin(lat)``.  Default ``constants.Omega`` (Earth).  Set
        to ``0.0`` for the canonical DCMIP 2008 §3-1 non-rotating
        gravity-wave test, or to ``constants.Omega · X`` for the
        Wedi-Smolarkiewicz 2009 small-planet framework.
    coriolis_alpha : float
        Tilt [rad] of the planet's rotation axis for the DCMIP 2008 /
        Williamson-1992 rotated tests: ``f = 2 omega S`` with
        ``S = -cos(lon) cos(lat) sin(alpha) + sin(lat) cos(alpha)``.
        Default ``0.0`` keeps ``f = 2 omega sin(lat)`` bit-identically.
    dealiasing : str
        Dealiasing rule for the transform grid size:
        - ``"quadratic"`` (default): n_lat = 3*(n_max+1)//2.
          Exact for products of 2 spectral fields (shallow water).
        - ``"cubic"``: n_lat = 2*(n_max+1).
          Exact for products of 3 spectral fields (primitive equations).
        - ``"linear"``: n_lat = n_max + 1. No dealiasing.
    n_lat : int, optional
        Explicit (even) number of Gaussian latitudes, overriding the
        ``dealiasing`` rule (``n_lon = 2 * n_lat`` as always).  Must be at
        least the quadratic-rule count (alias-free quadratic products).
        Used by the SPEEDY dycore (T30 on its 96 x 48 grid).  Default
        ``None`` keeps the rule above (bit-identical).
    allow_unsupported_backend : bool
        If True, bypass the backend compatibility check (expert only).
        Default False.
    legoesm_config : Config, optional
        legoESM global configuration. If provided, the
        ``atmosphere.spectral.allow_unsupported`` value is used
        (overrides *allow_unsupported_backend*).

    Warnings
    --------
    Memory usage scales quadratically with truncation level. At high truncations
    (n_max ≥ 340), expect ~4+ GB of memory per grid instance (see GaussianGrid
    "Memory Scaling" section for details). In distributed MPI runs with many
    processes, consider caching grid instances or implementing lazy loading
    strategies if memory becomes a bottleneck.
    """
    # IFS-inspired f32 runtime: tables are built in numpy float64 (the Legendre
    # recurrence is precision-sensitive) and cast to run_dtype for storage +
    # runtime transforms (complex64 at run_dtype=float32 — the 2x win).  BOTH
    # runtimes require JAX x64: float64 for its arithmetic, and float32 because
    # the mass/energy/enstrophy REDUCTIONS are kept in float64 (the retained
    # set) which needs x64.  A pure no-x64 f32 mode is deferred (needs the
    # structural h00 mean-mode fix).  See spectral-f32-feasibility.
    import warnings
    _run_dtype = jnp.dtype(run_dtype)
    _f32_run = (_run_dtype == jnp.float32)
    if _run_dtype not in (jnp.float32, jnp.float64):
        raise ValueError(
            f"create_gaussian_grid: run_dtype must be float32 or float64, "
            f"got {_run_dtype}.")

    # Hard guard: spectral grids require JAX_ENABLE_X64 (both runtimes).
    if not jax.config.jax_enable_x64:
        raise RuntimeError(
            "Spectral/Gaussian grids require JAX_ENABLE_X64=True. "
            "Set the environment variable JAX_ENABLE_X64=1 or call "
            "jax.config.update('jax_enable_x64', True) before importing. "
            "run_dtype=jnp.float32 still needs x64 for the float64 reductions."
        )

    # Extract allow_unsupported from global config if provided
    if legoesm_config is not None:
        allow_unsupported_backend = bool(
            legoesm_config.get("atmosphere.spectral.allow_unsupported", False)
        )

    from legoesm.core.backend import check_spectral_backend, get_backend
    backend = get_backend()

    # On the Apple GPU (mps) backend we can still run spectral dynamics by
    # hosting grid/transforms on CPU and routing the spectral model there.
    # Keep strict x64 requirement.
    if backend == "mps":
        if not jax.config.jax_enable_x64:
            raise ValueError(
                "Gaussian spectral grid on Apple GPU (mps) requires "
                "JAX_ENABLE_X64=True for CPU spectral fallback."
            )
        if not allow_unsupported_backend:
            warnings.warn(
                "Apple GPU (mps) backend detected. Creating Gaussian spectral "
                "grid on CPU for spectral fallback.",
                RuntimeWarning,
                stacklevel=2,
            )
        allow_unsupported_backend = True

    # Guard: spectral code requires float64/complex128 backend support (both
    # runtimes — the float32 runtime keeps its reductions in float64).
    check_spectral_backend(allow_unsupported=allow_unsupported_backend)

    _n_lat_override = n_lat
    # Grid dimensions based on dealiasing rule
    if dealiasing == "cubic":
        n_lat = 2 * (n_max + 1)
    elif dealiasing == "quadratic":
        n_lat = 3 * (n_max + 1) // 2
    elif dealiasing == "linear":
        n_lat = n_max + 1
    else:
        raise ValueError(
            f"Unknown dealiasing={dealiasing!r}. "
            "Use 'quadratic', 'cubic', or 'linear'."
        )
    # Make n_lat even for FFT efficiency
    if n_lat % 2 != 0:
        n_lat += 1
    if _n_lat_override is not None:
        if (int(_n_lat_override) != _n_lat_override or _n_lat_override % 2
                or _n_lat_override < 3 * (n_max + 1) // 2):
            raise ValueError(
                f"create_gaussian_grid: n_lat={_n_lat_override!r} must be an "
                f"even integer >= the quadratic-rule count "
                f"{3 * (n_max + 1) // 2} for T{n_max}")
        n_lat = int(_n_lat_override)
    n_lon = 2 * n_lat

    # Gaussian quadrature points and weights on [-1, 1]
    # x = cos(theta) = sin(lat), so lat = arcsin(x)
    x_gauss, w_gauss = np.polynomial.legendre.leggauss(n_lat)
    # Sort south to north (x from -1 to +1 => lat from -pi/2 to +pi/2)
    idx = np.argsort(x_gauss)
    x_gauss = x_gauss[idx]
    w_gauss = w_gauss[idx]

    lat_np = np.arcsin(x_gauss)  # Gaussian latitudes [rad]
    lon_np = np.linspace(0, 2 * np.pi, n_lon, endpoint=False)  # [0, 2pi)

    cos_lat_np = np.cos(lat_np)
    sin_lat_np = np.sin(lat_np)  # = x_gauss

    # Spectral index arrays
    n_sh = (n_max + 1) * (n_max + 2) // 2
    ls_np = np.zeros(n_sh, dtype=np.int32)
    ms_np = np.zeros(n_sh, dtype=np.int32)
    k = 0
    for n in range(n_max + 1):
        for m in range(n + 1):
            ls_np[k] = n
            ms_np[k] = m
            k += 1

    # Laplacian eigenvalues: -n(n+1)/a^2
    nn = ls_np.astype(np.float64)
    lap_np = -nn * (nn + 1.0) / (radius * radius)
    ilap_np = np.zeros_like(lap_np)
    np.divide(1.0, lap_np, where=nn > 0, out=ilap_np)

    # Compute associated Legendre polynomials and their derivatives
    Pnm_np, Hnm_np = _compute_legendre(n_max, x_gauss, cos_lat_np)

    # Precompute matrices for spectral div/curl operators:
    # Pnm_oc2 = Pnm / cos²(lat) — used in sh_analysis for zonal derivative terms
    # Dnm = dPnm/dmu = -Hnm / cos²(lat) — used in meridional derivative terms
    cos2_lat_np = cos_lat_np * cos_lat_np  # cos²(lat), always > 0 at Gauss pts
    Pnm_oc2_np = Pnm_np / cos2_lat_np[:, None]
    Dnm_np = -Hnm_np / cos2_lat_np[:, None]

    # Build 2D grids
    lon2d_np, lat2d_np = np.meshgrid(lon_np, lat_np)
    f_np = 2.0 * float(omega) * sin_lat_np[:, None] * np.ones((1, n_lon))
    if coriolis_alpha != 0.0:
        from legoesm.core.williamson_sw_analytic import rotated_coriolis
        f_np = rotated_coriolis(lon2d_np, lat2d_np, omega=float(omega),
                                alpha=float(coriolis_alpha))

    target_device = jax.devices("cpu")[0] if backend == "mps" else None

    def _to_jax(array, dtype):
        np_arr = np.asarray(array, dtype=dtype)
        if target_device is None:
            return jnp.array(np_arr, dtype=dtype)
        return jax.device_put(np_arr, target_device)

    # Precompute weighted Legendre matrices (avoid recomputing every SH analysis)
    w_col = w_gauss[:, None]  # (n_lat, 1)
    wPnm_np = Pnm_np * w_col
    wPnm_oc2_np = Pnm_oc2_np * w_col
    wDnm_np = Dnm_np * w_col

    # Tables were BUILT in float64 (precision-sensitive Legendre recurrence);
    # store them at the runtime dtype.  The exact-IC pseudo-inverse
    # (_vordiv_pinv_operators) rebuilds its own operators in float64 from these,
    # so a float32 runtime gives an fp32-precision IC wind recovery — fine for
    # an fp32 run, flagged for the PE slice where the pinv is exercised.
    _rt_np = np.float32 if _f32_run else np.float64
    return GaussianGrid(
        n_lat=n_lat,
        n_lon=n_lon,
        n_max=n_max,
        radius=float(radius),
        lat=_to_jax(lat_np, _rt_np),
        lon=_to_jax(lon_np, _rt_np),
        lat2d=_to_jax(lat2d_np, _rt_np),
        lon2d=_to_jax(lon2d_np, _rt_np),
        cos_lat=_to_jax(cos_lat_np, _rt_np),
        sin_lat=_to_jax(sin_lat_np, _rt_np),
        f=_to_jax(f_np, _rt_np),
        weights=_to_jax(w_gauss, _rt_np),
        Pnm=_to_jax(Pnm_np, _rt_np),
        Hnm=_to_jax(Hnm_np, _rt_np),
        Pnm_oc2=_to_jax(Pnm_oc2_np, _rt_np),
        Dnm=_to_jax(Dnm_np, _rt_np),
        wPnm=_to_jax(wPnm_np, _rt_np),
        wPnm_oc2=_to_jax(wPnm_oc2_np, _rt_np),
        wDnm=_to_jax(wDnm_np, _rt_np),
        n_sh=n_sh,
        ls=_to_jax(ls_np, np.int32),
        ms=_to_jax(ms_np, np.int32),
        lap=_to_jax(lap_np, _rt_np),
        ilap=_to_jax(ilap_np, _rt_np),
        omega=float(omega),
    )


# =============================================================================
# Associated Legendre polynomials (computed with numpy at init time)
# =============================================================================

def _compute_legendre(
    n_max: int,
    x: np.ndarray,
    cos_lat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fully normalized associated Legendre polynomials and derivatives.

    Uses the standard three-term recursion with full (4pi) normalization:
        integral over sphere of |Y_n^m|^2 dA = 1

    Parameters
    ----------
    n_max : int
        Maximum total wavenumber.
    x : ndarray, shape (n_lat,)
        sin(lat) = cos(colatitude) at Gaussian latitudes.
    cos_lat : ndarray, shape (n_lat,)
        cos(lat) = sin(colatitude).

    Returns
    -------
    Pnm : ndarray, shape (n_lat, n_sh)
        P_n^m(x) for each latitude and spectral index.
    Hnm : ndarray, shape (n_lat, n_sh)
        dP_n^m/d(theta) for each latitude, where theta = colatitude.
    """
    n_lat = len(x)
    n_sh = (n_max + 1) * (n_max + 2) // 2
    Pnm = np.zeros((n_lat, n_sh), dtype=np.float64)
    Hnm = np.zeros((n_lat, n_sh), dtype=np.float64)

    sin_theta = cos_lat  # sin(colatitude) = cos(latitude)

    def _idx(n, m):
        return n * (n + 1) // 2 + m

    # Sectoral seed: P_m^m
    # P_0^0 = 1/sqrt(4*pi)
    Pnm[:, _idx(0, 0)] = 1.0 / np.sqrt(4.0 * np.pi)

    # Build P_m^m for m = 1, ..., n_max via:
    # P_m^m = -sqrt((2m+1)/(2m)) * sin_theta * P_{m-1}^{m-1}
    for m in range(1, n_max + 1):
        factor = np.sqrt((2.0 * m + 1.0) / (2.0 * m))
        Pnm[:, _idx(m, m)] = -factor * sin_theta * Pnm[:, _idx(m - 1, m - 1)]

    # Tesseral recursion: P_{m+1}^m from P_m^m
    for m in range(n_max):
        n = m + 1
        a_coeff = np.sqrt(
            (2.0 * n - 1.0) * (2.0 * n + 1.0) / ((n - m) * (n + m))
        )
        Pnm[:, _idx(n, m)] = a_coeff * x * Pnm[:, _idx(m, m)]

    # General recursion: P_n^m from P_{n-1}^m and P_{n-2}^m
    for m in range(n_max + 1):
        for n in range(m + 2, n_max + 1):
            a_coeff = np.sqrt(
                (4.0 * n * n - 1.0) / (n * n - m * m)
            )
            b_coeff = np.sqrt(
                ((n - 1.0) ** 2 - m * m) / (4.0 * (n - 1.0) ** 2 - 1.0)
            )
            Pnm[:, _idx(n, m)] = (
                a_coeff * (x * Pnm[:, _idx(n - 1, m)]
                           - b_coeff * Pnm[:, _idx(n - 2, m)])
            )

    # Compute derivatives: dP_n^m/d(theta)
    # Using the recurrence:
    #   dP_n^m/dtheta = n*x/sin^2(theta) * P_n^m
    #                 - sqrt((2n+1)/(2n-1) * (n^2-m^2)) / sin(theta) * P_{n-1}^m
    # But this is unstable near poles. Instead use:
    #   dP_n^m/dtheta = (1/sin_theta) * [n*x*P_n^m - sqrt((2n+1)/(2n-1)*(n^2-m^2))*P_{n-1}^m]
    # For n=m (sectoral), use:
    #   dP_m^m/dtheta = m * (x / sin_theta) * P_m^m
    # which is m * cot(theta) * P_m^m at non-polar points.

    # H_n^m = -(1-mu^2) dP_n^m/dmu (= cos(lat) dP/d(colatitude)), via the
    # lower-neighbour identity (CAM-EUL phcs.F90), exact at n = n_max too:
    #   H_n^m = n*mu*P_n^m - (2n+1)*eps_{n,m}*P_{n-1}^m,
    #   eps_{n,m} = sqrt((n^2 - m^2) / (4n^2 - 1)).
    # The upper-neighbour form needs P_{n_max+1}, outside this table.
    for m in range(n_max + 1):
        for n in range(m, n_max + 1):
            k = _idx(n, m)
            Hnm[:, k] = n * x * Pnm[:, k]
            if n > m:
                eps_nm = np.sqrt((n * n - m * m) / (4.0 * n * n - 1.0))
                Hnm[:, k] -= (2.0 * n + 1.0) * eps_nm * Pnm[:, _idx(n - 1, m)]

    return Pnm, Hnm


# =============================================================================
# Spectral index helpers
# =============================================================================

def _sh_idx(n: int, m: int) -> int:
    """Flat spectral index for (n, m) in triangular truncation."""
    return n * (n + 1) // 2 + m


# =============================================================================
# Spherical harmonic transforms
# =============================================================================

def sh_analysis(grid: GaussianGrid, field_grid: jax.Array) -> jax.Array:
    """Forward spherical harmonic transform: grid -> spectral.

    Parameters
    ----------
    grid : GaussianGrid
    field_grid : array, shape (n_lat, n_lon)
        Real-valued field on the Gaussian grid.

    Returns
    -------
    coeffs : complex array, shape (n_sh,)
        Spectral coefficients for m >= 0.
    """
    if _one_level_as_3d():
        return sh_analysis_3d(grid, field_grid[..., None])[:, 0]
    n_lon = grid.n_lon
    n_max = grid.n_max

    # 1. FFT in longitude -> Fourier coefficients for each latitude
    # rfft gives m = 0, 1, ..., n_lon/2   (shape: n_lat x (n_lon//2 + 1))
    f_hat_lon = jnp.fft.rfft(field_grid, axis=1)  # (n_lat, n_lon//2+1)

    # Normalize: FFT gives sum, we need mean * 2pi for the SH convention
    # Actually the standard: f_m(lat) = (1/n_lon) * sum_j f(lat, lon_j) * e^{-im*lon_j}
    # rfft already gives the un-normalized sum, so divide by n_lon
    f_hat_lon = f_hat_lon / n_lon  # (n_lat, n_lon//2+1)

    # 2. Legendre transform: for each m, contract over latitude
    # coeffs[k] = 2*pi * sum_j w_j * P_n^m(x_j) * f_hat_lon(j, m)
    # where k = _sh_idx(n, m)

    # Extract the needed Fourier modes (m = 0, 1, ..., n_max)
    # f_hat_lon has modes 0..n_lon//2, we need 0..n_max
    f_m = f_hat_lon[:, :n_max + 1]  # (n_lat, n_max+1)

    # Build coefficients: for each (n,m), sum over latitudes
    # coeffs[k] = 2*pi * sum_lat [ w[lat] * Pnm[lat, k] * f_m[lat, m_of_k] ]
    # We can do this as a matrix multiply if we construct the weighted Legendre matrix

    # Gather the right Fourier mode for each spectral index
    ms = grid.ms  # (n_sh,) int
    f_m_gathered = _in_parts(lambda c: c[:, ms], f_m)  # (n_lat, n_sh)

    # Contract over latitude using precomputed weighted Legendre matrix
    coeffs = 2.0 * jnp.pi * jnp.sum(grid.wPnm * f_m_gathered, axis=0)  # (n_sh,)

    return coeffs


def sh_synthesis(grid: GaussianGrid, coeffs: jax.Array) -> jax.Array:
    """Inverse spherical harmonic transform: spectral -> grid.

    Parameters
    ----------
    grid : GaussianGrid
    coeffs : complex array, shape (n_sh,)
        Spectral coefficients (m >= 0).

    Returns
    -------
    field_grid : real array, shape (n_lat, n_lon)
        Field on the Gaussian grid.

    Notes
    -----
    Uses ``jax.ops.segment_sum`` to group spectral contributions by
    zonal wavenumber *m* without materializing the full ``(n_lat, n_sh)``
    intermediate.  Peak memory is ``O(n_lat × n_sh)`` for the
    element-wise product but the segment_sum reduces it immediately,
    and XLA's buffer reuse typically avoids the peak allocation.
    """
    if _one_level_as_3d():
        return sh_synthesis_3d(grid, coeffs[:, None])[..., 0]
    n_lat = grid.n_lat
    n_lon = grid.n_lon
    n_max = grid.n_max
    ms = grid.ms  # (n_sh,)

    # Element-wise Legendre * coefficients, then group-sum by m.
    # contributions shape: (n_lat, n_sh) — XLA may fuse with segment_sum.
    contributions = grid.Pnm * coeffs[None, :]  # (n_lat, n_sh)

    # segment_sum groups along the spectral axis by wavenumber m.
    # Result shape: (n_lat, n_max + 1).
    f_m = _in_parts(lambda c: jax.ops.segment_sum(
        c,
        ms,
        num_segments=n_max + 1,
    ), contributions.T).T  # (n_lat, n_max + 1)

    # Inverse FFT in longitude.
    f_hat_full = jnp.zeros((n_lat, n_lon // 2 + 1), dtype=f_m.dtype)
    f_hat_full = f_hat_full.at[:, :n_max + 1].set(f_m)

    field_grid = jnp.fft.irfft(f_hat_full * n_lon, n=n_lon, axis=1)

    return field_grid.real


def sh_analysis_oc2(grid: GaussianGrid, field_grid: jax.Array) -> jax.Array:
    """Forward SH transform with 1/cos²(lat) weighting (Pnm_oc2 matrix).

    Computes: 2π * ∫ f_m(μ) * [Pnm(μ)/cos²φ] dμ
    Used for the zonal (∂/∂λ) terms in spectral div/curl operators.
    Avoids dividing f by cos²φ in physical space (pole-safe).
    """
    n_max = grid.n_max

    f_hat_lon = jnp.fft.rfft(field_grid, axis=1) / grid.n_lon
    f_m = f_hat_lon[:, :n_max + 1]

    f_m_gathered = f_m[:, grid.ms]

    coeffs = 2.0 * jnp.pi * jnp.sum(grid.wPnm_oc2 * f_m_gathered, axis=0)
    return coeffs


def sh_analysis_dmu(grid: GaussianGrid, field_grid: jax.Array) -> jax.Array:
    """Forward SH transform with dPnm/dμ weighting (Dnm matrix).

    Computes: 2π * ∫ f_m(μ) * [dPnm/dμ] dμ
    Used for the meridional (∂/∂μ) terms in spectral div/curl operators.
    The spectral divergence ∂V/∂μ term = -sh_analysis_dmu(V).
    """
    n_max = grid.n_max

    f_hat_lon = jnp.fft.rfft(field_grid, axis=1) / grid.n_lon
    f_m = f_hat_lon[:, :n_max + 1]

    f_m_gathered = f_m[:, grid.ms]

    coeffs = 2.0 * jnp.pi * jnp.sum(grid.wDnm * f_m_gathered, axis=0)
    return coeffs


# =============================================================================
# Velocity from vorticity and divergence
# =============================================================================

def uv_from_vordiv(
    grid: GaussianGrid,
    vor_hat: jax.Array,
    div_hat: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute (u*cos_lat, v*cos_lat) on the grid from spectral vor & div.

    Uses streamfunction psi and velocity potential chi:
        psi_hat = -inv_lap * vor_hat
        chi_hat = -inv_lap * div_hat
        u*cos_lat = -d(psi)/d(lat) + (1/cos_lat) * d(chi)/d(lon)
                  = d(psi)/d(theta) + (1/cos_lat) * d(chi)/d(lon)
        v*cos_lat = (1/cos_lat) * d(psi)/d(lon) + d(chi)/d(lat)
                  = (1/cos_lat) * d(psi)/d(lon) - d(chi)/d(theta)

    where theta is colatitude (d/d(lat) = -d/d(theta)).

    In spectral space:
        d/d(theta) -> multiply by Hnm (derivative Legendre)
        d/d(lon) -> multiply by im (applied during synthesis)

    Parameters
    ----------
    grid : GaussianGrid
    vor_hat : complex array, shape (n_sh,)
    div_hat : complex array, shape (n_sh,)

    Returns
    -------
    u_cos : real array, shape (n_lat, n_lon)
        u * cos(lat) on the grid.
    v_cos : real array, shape (n_lat, n_lon)
        v * cos(lat) on the grid.
    """
    a = grid.radius

    # Streamfunction and velocity potential in spectral space
    psi_hat = -grid.ilap * vor_hat / (a * a) * (a * a)  # = -ilap * vor_hat
    # Actually: ilap = -a^2 / (n(n+1)), so psi_hat = ilap * vor_hat already
    # gives psi in units that need scaling. Let's be careful:
    #
    # Laplacian eigenvalue: lap = -n(n+1)/a^2
    # inv_lap = -a^2/(n(n+1))  (for n>0)
    # psi_hat = inv_lap * vor_hat  (on the sphere, nabla^2 psi = vor)
    # chi_hat = inv_lap * div_hat  (nabla^2 chi = div)
    psi_hat = grid.ilap * vor_hat  # ilap = 1/lap = -a^2/(n(n+1))
    chi_hat = grid.ilap * div_hat

    # d(psi)/d(theta) on grid: synthesize using Hnm
    # This gives sum_nm psi_hat[nm] * Hnm[lat, nm] * exp(im*lon) / a
    # The /a comes from the sphere: gradient on sphere has 1/a factor

    # d/d(theta) and d/d(lon) components — batch (psi, chi) along a
    # trailing axis so the SH synthesis runs once on (n_sh, 2) for
    # each of the two synthesis variants.  Uses the 3D-native
    # synthesis (``sh_synthesis_3d`` / ``sh_synthesis_H_3d``), which
    # treats any trailing axis (level *or* tracer/component) as a
    # passive batch — for the SW 2D path the ``2`` plays the role of
    # ``nlev=2``.  4 SH syntheses → 2.
    pc_hat = jnp.stack([psi_hat, chi_hat], axis=-1)  # (n_sh, 2)
    pc_dtheta = sh_synthesis_H_3d(grid, pc_hat) / a
    dpsi_dtheta = pc_dtheta[..., 0]
    dchi_dtheta = pc_dtheta[..., 1]

    # 1j is a weak complex128; cast the zonal-derivative operator to the
    # coefficient dtype so a complex64 runtime is not promoted to complex128.
    _im_ms = (1j * grid.ms).astype(pc_hat.dtype)[:, None]
    pc_dlon = sh_synthesis_3d(grid, _im_ms * pc_hat) / a
    dpsi_dlon = pc_dlon[..., 0]
    dchi_dlon = pc_dlon[..., 1]

    # u*cos_lat = d(psi)/d(theta) + d(chi)/d(lon)
    u_cos = dpsi_dtheta + dchi_dlon

    # v*cos_lat = d(psi)/d(lon) - d(chi)/d(theta)
    v_cos = dpsi_dlon - dchi_dtheta

    return u_cos, v_cos


def sh_synthesis_H(grid: GaussianGrid, coeffs: jax.Array) -> jax.Array:
    """Inverse SH transform using derivative Legendre Hnm (instead of Pnm).

    Produces the theta-derivative of the field on the grid.

    Mirrors :func:`sh_synthesis`; this path is hit every spectral PE step
    via ``uv_from_vordiv``.
    """
    if _one_level_as_3d():
        return sh_synthesis_H_3d(grid, coeffs[:, None])[..., 0]
    n_lat = grid.n_lat
    n_lon = grid.n_lon
    n_max = grid.n_max
    ms = grid.ms

    contributions = grid.Hnm * coeffs[None, :]
    f_m = _in_parts(lambda c: jax.ops.segment_sum(
        c,
        ms,
        num_segments=n_max + 1,
    ), contributions.T).T  # (n_lat, n_max + 1)

    f_hat_full = jnp.zeros((n_lat, n_lon // 2 + 1), dtype=f_m.dtype)
    f_hat_full = f_hat_full.at[:, :n_max + 1].set(f_m)

    field_grid = jnp.fft.irfft(f_hat_full * n_lon, n=n_lon, axis=1)
    return field_grid.real


# =============================================================================
# Spectral operators
# =============================================================================

def spectral_laplacian(grid: GaussianGrid, coeffs: jax.Array) -> jax.Array:
    """Apply spectral Laplacian: multiply by -n(n+1)/a^2."""
    return grid.lap * coeffs


def sh_laplacian_eigenvalue(grid: GaussianGrid) -> jax.Array:
    """``n(n+1)/a^2`` per spherical-harmonic coefficient (the NEGATED scalar
    Laplacian eigenvalue), built in float64 (float32 when x64 is off): the ONE definition behind the
    explicit :func:`spectral_hyperdiffusion` / ``_3d``.  The spectral-PE
    implicit factors (``spectral_pe._ensure_hyperdiff_filter`` /
    ``_ensure_tracer_filter``) keep their inline integer form on purpose: it
    is WEAK-typed, so the tracer filter takes the float32 spectral-filter
    dtype and an fp32 runtime is not promoted; routing them here would
    change those dtypes (not bit-identical)."""
    a2 = grid.radius * grid.radius
    nn = grid.ls.astype(jnp.float64)
    return nn * (nn + 1.0) / a2


def sh_wind_laplacian_eigenvalue(grid: GaussianGrid) -> jax.Array:
    """``(n(n+1) - 2)/a^2``: the negated Laplacian eigenvalue of the WIND, for
    its vorticity and divergence coefficients.  Zero at ``n = 1``: a
    solid-body rotation has no shear, and its angular momentum must not be
    diffused away.  (``n = 0`` of vor/div is zero.)"""
    return jnp.maximum(
        sh_laplacian_eigenvalue(grid) - 2.0 / (grid.radius * grid.radius), 0.0
    ) * (grid.ls > 1)


def _hyperdiff_damping(grid: GaussianGrid, nu, order, wind=False) -> jax.Array:
    """``-nu eigenvalue^order`` (non-finite -> 0), shared by the 2-D and 3-D
    explicit hyperdiffusion."""
    eig = sh_wind_laplacian_eigenvalue if wind else sh_laplacian_eigenvalue
    damping = -nu * eig(grid) ** order
    return jnp.where(jnp.isfinite(damping), damping, 0.0)


def spectral_hyperdiffusion(
    grid: GaussianGrid,
    coeffs: jax.Array,
    nu: float,
    order: int = 2,
) -> jax.Array:
    """Apply spectral hyperdiffusion: ``-nu * [n(n+1)/a^2]^p * coeffs``.

    This damps small scales.  The sign is always negative (dissipative)
    for any positive order.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if nu < 0.0:
        raise ValueError(f"nu must be >= 0, got {nu!r}")
    if not math.isfinite(float(nu)):
        raise ValueError(f"nu must be finite, got {nu!r}")
    if nu == 0.0:
        return jnp.zeros_like(coeffs)

    damping = _hyperdiff_damping(grid, nu, order)
    # Damping built in f64 (accurate at high n); apply at the coefficient's
    # real dtype so a complex64 runtime is not promoted to complex128.
    _rdt = jnp.float32 if coeffs.dtype == jnp.complex64 else jnp.float64
    return damping.astype(_rdt) * coeffs


def exponential_spectral_filter(ls, n_max, order=8, cutoff_fraction=0.65, *, xp=jnp):
    """Exponential spectral filter ``exp(-alpha (n/n_max)^order)``, with
    ``alpha = -ln(cutoff_fraction)`` so the filter equals ``cutoff_fraction``
    at ``n = n_max`` and is exactly 1 at ``n = 0`` (global means untouched) and
    at ``n = 1`` (the angular momentum of solid-body rotation untouched).

    The single implementation behind every spectral dycore's post-step filter
    (spectral PE, spectral SW, spectral NH). ``xp`` selects the array module:
    ``jnp`` (traced/device) or ``np`` (host float64, the spectral-SW
    one-time build that keeps float64 ops off TPU/MPS). The caller casts
    ``ls`` / ``n_max`` beforehand; the expression is the same for both.

    Returns a multiplicative ``(n_sh,)`` filter in ``[cutoff_fraction, 1]``.
    """
    alpha = -xp.log(cutoff_fraction)
    ratio = (ls / n_max) * (ls > 1)
    return xp.exp(-alpha * ratio**order)


def dealiasing_mask(grid: GaussianGrid, fraction: float = 0.667) -> jax.Array:
    """Orszag 2/3-rule de-aliasing mask for spectral nonlinear products.

    Returns a real ``(n_sh,)`` multiplier that is ``1.0`` for every
    spherical-harmonic coefficient with total wavenumber
    ``n <= floor(fraction * n_max)`` and ``0.0`` above it.  Multiplying a
    spectral *tendency* (or a transformed nonlinear product) by this mask
    discards the upper ``1 - fraction`` band of wavenumbers, which is
    where the quadratic/cubic products fold spurious aliased power back
    into the resolved spectrum on a triangular-truncation Gaussian grid.

    The default ``fraction = 2/3`` is the Orszag (1971) rule: a quadratic
    nonlinearity ``a*b`` of two fields truncated at ``n_max`` produces
    content up to ``2*n_max``; retaining only ``n <= (2/3)*n_max`` of each
    factor guarantees the aliased part (``n > n_max`` folded down) lands
    above the retained band and is removed.

    This is the single canonical de-aliasing mechanism shared by every
    spectral dycore (``spectral_pe``, ``spectral_nh``, ``spectral_sw``);
    do not re-derive the ``ls <= n_cut`` truncation inline.

    Parameters
    ----------
    grid : GaussianGrid
        Carries ``ls`` (total wavenumber ``n`` per SH index) and the
        triangular truncation ``n_max``.
    fraction : float
        Retained fraction of the spectrum.  ``2/3`` (default) is the
        standard Orszag rule for quadratic nonlinearities.  Values
        ``<= 0`` return an all-ones mask (de-aliasing disabled), so a
        caller can gate the feature on a single config float without a
        Python ``if`` around the multiply.

    Returns
    -------
    (n_sh,) float64 array of 1.0 / 0.0.

    References
    ----------
    - Orszag, S. A. (1971): On the elimination of aliasing in
      finite-difference schemes by filtering high-wavenumber components.
      J. Atmos. Sci., 28, 1074.
    """
    if fraction <= 0.0:
        return jnp.ones((grid.n_sh,), dtype=grid.Pnm.dtype)
    n_cut = int(fraction * grid.n_max)
    return jnp.where(grid.ls <= n_cut, 1.0, 0.0).astype(grid.Pnm.dtype)


# =============================================================================
# 3D (level-wise) transform wrappers via vmap
# =============================================================================

def sh_analysis_3d(grid: GaussianGrid, field_3d: jax.Array) -> jax.Array:
    """Forward SH transform per vertical level (3D-native).

    Same numeric algorithm as :func:`sh_analysis` but with the
    longitude FFT, the Legendre weight, and the latitude sum all
    batched along the trailing level axis — no per-level moveaxis +
    vmap.

    Memory: when ``LEGOESM_SH_CHUNK_SIZE > 0``, the trailing level
    axis is processed in chunks to cap the ``(n_lat, n_sh, n_batch)``
    intermediate at ``n_batch = chunk_size`` per inner call (iter 4).

    Parameters
    ----------
    field_3d : (n_lat, n_lon, nlev) real array.

    Returns
    -------
    (n_sh, nlev) complex array.
    """
    # Value (unweighted Pnm) analysis is exactly the ``weight = wPnm`` case
    # of the shared weighted kernel, which carries both the legacy latitude
    # sum and the ``LEGOESM_SH_GEMM`` ``dot_general`` path.  One
    # analysis core for the value / oc2 / dmu variants (no duplicated
    # Legendre numerics); trailing-axis chunking handled inside.
    return _sh_analysis_weighted_3d(grid, field_3d, grid.wPnm)


def _synthesis_modes_3d(
    grid: GaussianGrid,
    coeffs_3d: jax.Array,
    P_matrix: jax.Array,
    *,
    parity_flip: bool = False,
) -> jax.Array:
    """Legendre synthesis step only: ``(n_sh, n_ch) -> (n_lat, n_max+1, n_ch)``."""
    n_max = grid.n_max
    ms = grid.ms

    def _kernel(coeffs):
        if _sh_gemm_enabled():
            return _synthesis_legendre_gemm(
                P_matrix, coeffs, grid.ms, grid.ls, n_max,
                parity_flip=parity_flip,
            )
        contributions = P_matrix[..., None] * coeffs[None, :, :]
        return jnp.swapaxes(
            _in_parts(lambda c: jax.ops.segment_sum(
                c, ms, num_segments=n_max + 1,
            ), jnp.swapaxes(contributions, 0, 1)),
            0, 1,
        )

    return _maybe_chunk_trailing(_kernel, coeffs_3d, _sh_chunk_size(), axis=-1)


def _irfft_modes_3d(grid: GaussianGrid, f_m: jax.Array) -> jax.Array:
    """Zero-pad longitudinal Fourier modes ``(n_lat, n_max+1, n_ch)`` and irfft."""
    n_lat = grid.n_lat
    n_lon = grid.n_lon
    n_max = grid.n_max

    def _kernel(sub):
        f_hat_full = jnp.zeros(
            (n_lat, n_lon // 2 + 1, sub.shape[-1]), dtype=sub.dtype,
        )
        f_hat_full = f_hat_full.at[:, :n_max + 1, :].set(sub)
        return jnp.fft.irfft(f_hat_full * n_lon, n=n_lon, axis=1).real

    return _maybe_chunk_trailing(_kernel, f_m, _sh_chunk_size(), axis=-1)


def _synthesis_3d_with_matrix(
    grid: GaussianGrid,
    coeffs_3d: jax.Array,
    P_matrix: jax.Array,
    *,
    parity_flip: bool = False,
) -> jax.Array:
    """Shared batched inverse SH synthesis for a given Legendre matrix.

    ``P_matrix`` selects the transform: ``grid.Pnm`` → value synthesis
    (:func:`sh_synthesis_3d`); ``grid.Hnm`` → θ-derivative synthesis
    (:func:`sh_synthesis_H_3d`, ``parity_flip=True``).  Both the legacy
    ``segment_sum`` path and the ``LEGOESM_SH_GEMM`` ``dot_general`` path
    (:func:`_synthesis_legendre_gemm`) live here ONCE, so the two public
    variants share a single body — no duplicated Legendre numerics.
    Trailing-axis chunking via ``LEGOESM_SH_CHUNK_SIZE`` (iter 4).
    """
    return _irfft_modes_3d(
        grid, _synthesis_modes_3d(grid, coeffs_3d, P_matrix, parity_flip=parity_flip),
    )


def sh_synthesis_3d(grid: GaussianGrid, coeffs_3d: jax.Array) -> jax.Array:
    """Inverse SH transform per vertical level (3D-native).

    Same numeric algorithm as :func:`sh_synthesis` but with the
    ``n_sh`` -> ``m`` segment-sum done in a single batched call over
    ``(n_sh, n_lat, nlev)`` instead of vmap'ing the 2D path per level.
    Eliminates the per-level moveaxis + vmap dance and lets XLA fuse
    the FFT across the level axis.

    Memory: when ``LEGOESM_SH_CHUNK_SIZE > 0`` the trailing level axis
    is processed in chunks (see :func:`_maybe_chunk_trailing`, iter 4).

    Parameters
    ----------
    coeffs_3d : (n_sh, nlev) complex array.

    Returns
    -------
    (n_lat, n_lon, nlev) real array.
    """
    return _synthesis_3d_with_matrix(grid, coeffs_3d, grid.Pnm)


def sh_synthesis_H_3d(grid: GaussianGrid, coeffs_3d: jax.Array) -> jax.Array:
    """3D-native counterpart of :func:`sh_synthesis_H`.

    Returns the θ-derivative of the inverse SH transform at every
    vertical level in a single batched ``segment_sum`` + IRFFT, instead
    of vmap'ing the 2D path per level.

    Memory: trailing-axis chunking via ``LEGOESM_SH_CHUNK_SIZE`` —
    see :func:`_maybe_chunk_trailing` (iter 4).

    Routes through the shared :func:`_synthesis_3d_with_matrix` core with
    ``grid.Hnm`` (the θ-derivative Legendre matrix), so it inherits the
    ``LEGOESM_SH_GEMM`` ``dot_general`` path identically to
    :func:`sh_synthesis_3d`.
    """
    return _synthesis_3d_with_matrix(grid, coeffs_3d, grid.Hnm, parity_flip=True)


def _sh_analysis_weighted_3d(
    grid: GaussianGrid,
    field_3d: jax.Array,
    weight_matrix: jax.Array,
    *,
    parity_flip: bool = False,
) -> jax.Array:
    """Batched forward SH analysis weighted by ``weight_matrix`` (n_lat, n_sh).

    rfft over longitude → slice m≤n_max → ``2π·Σ_lat (weight·f_m)``,
    trailing-axis chunked.  THE shared analysis core for every scalar
    forward variant — value (``wPnm``, via :func:`sh_analysis_3d`), ``oc2``
    (``wPnm_oc2``, 1/cos²) and ``dmu`` (``wDnm``, dPnm/dμ, ``parity_flip=True``)
    — carrying BOTH the legacy latitude sum and the ``LEGOESM_SH_GEMM``
    ``dot_general`` path (:func:`_analysis_legendre_gemm`).  The only
    difference between the variants is ``weight_matrix``; the Legendre
    numerics live in one place.
    """
    n_max = grid.n_max

    def _kernel(field):
        f_hat_lon = jnp.fft.rfft(field, axis=1) / grid.n_lon
        f_m = f_hat_lon[:, :n_max + 1, :]               # (n_lat, n_max+1, n_batch)
        if _sh_gemm_enabled():
            # m-indexed hemisphere-symmetric GEMM contraction — no gather
            # (matches the legacy output to ~1e-12 in f64; see test_sh_gemm.py).
            return 2.0 * jnp.pi * _analysis_legendre_gemm(
                weight_matrix, f_m, grid.ms, grid.ls, n_max,
                parity_flip=parity_flip,
            )
        f_m_gathered = _in_parts(lambda c: c[:, grid.ms, :], f_m)
        return 2.0 * jnp.pi * jnp.sum(
            weight_matrix[:, :, None] * f_m_gathered, axis=0,
        )

    return _maybe_chunk_trailing(_kernel, field_3d, _sh_chunk_size(), axis=-1)


def sh_analysis_oc2_3d(
    grid: GaussianGrid, field_3d: jax.Array,
) -> jax.Array:
    """Forward SH transform with 1/cos² weighting, 3D-native.

    Same numeric algorithm as :func:`sh_analysis_oc2` but with the
    longitude FFT, Legendre weighting, and latitude sum batched along
    the trailing level axis.  Trailing-axis chunking via
    ``LEGOESM_SH_CHUNK_SIZE`` (iter 4).
    """
    return _sh_analysis_weighted_3d(grid, field_3d, grid.wPnm_oc2)


def sh_analysis_dmu_3d(
    grid: GaussianGrid, field_3d: jax.Array,
) -> jax.Array:
    """Forward SH transform with dPnm/dμ weighting, 3D-native.

    Same numeric algorithm as :func:`sh_analysis_dmu` but batched along
    the trailing level axis.  Trailing-axis chunking via
    ``LEGOESM_SH_CHUNK_SIZE`` (iter 4).
    """
    return _sh_analysis_weighted_3d(grid, field_3d, grid.wDnm, parity_flip=True)


def sh_analysis_oc2_dmu_3d(
    grid: GaussianGrid, field_3d: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Combined oc2 + dmu forward SH transforms, sharing the FFT + gather.

    The standalone ``sh_analysis_oc2_3d`` and ``sh_analysis_dmu_3d``
    each compute ``rfft(field) → slice → gather`` before applying their
    Legendre weight matrix (``wPnm_oc2`` vs ``wDnm``).  When both are
    called on the SAME input (3 sites in spectral_pe_tendencies), the
    FFT + gather is duplicated.

    This combined entry point runs the FFT + gather once and applies
    both Legendre weight matrices.  Returns ``(oc2_result, dmu_result)``
    matching the standalone outputs.

    Parameters
    ----------
    grid : GaussianGrid
    field_3d : jax.Array, shape (n_lat, n_lon, ...)

    Returns
    -------
    oc2 : jax.Array — same shape and value as ``sh_analysis_oc2_3d(grid, field_3d)``
    dmu : jax.Array — same shape and value as ``sh_analysis_dmu_3d(grid, field_3d)``
    """
    n_max = grid.n_max
    f_hat_lon = jnp.fft.rfft(field_3d, axis=1) / grid.n_lon
    f_m = f_hat_lon[:, :n_max + 1, :]
    twoπ = 2.0 * jnp.pi
    if _sh_gemm_enabled():
        # One shared FFT, two GEMM contractions (no gather) — matches the
        # two standalone GEMM analyses and the legacy fused output.
        oc2 = twoπ * _analysis_legendre_gemm(
            grid.wPnm_oc2, f_m, grid.ms, grid.ls, n_max, parity_flip=False)
        dmu = twoπ * _analysis_legendre_gemm(
            grid.wDnm, f_m, grid.ms, grid.ls, n_max, parity_flip=True)
    else:
        f_m_gathered = _in_parts(lambda c: c[:, grid.ms, :], f_m)
        oc2 = twoπ * jnp.sum(grid.wPnm_oc2[:, :, None] * f_m_gathered, axis=0)
        dmu = twoπ * jnp.sum(grid.wDnm[:, :, None] * f_m_gathered, axis=0)
    return oc2, dmu


def sh_analysis_multi_3d(
    grid: GaussianGrid,
    *,
    plain: jax.Array | None = None,
    oc2: jax.Array | None = None,
    oc2_dmu: jax.Array | None = None,
    dmu: jax.Array | None = None,
) -> tuple[
    jax.Array | None,
    jax.Array | None,
    tuple[jax.Array, jax.Array] | None,
    jax.Array | None,
]:
    """Combined multi-weight forward SH analysis sharing ONE rfft and parity split.

    Computes any subset of:
    - ``plain``   with ``grid.wPnm``      (equivalent to :func:`sh_analysis_3d`)
    - ``oc2``     with ``grid.wPnm_oc2``  (equivalent to :func:`sh_analysis_oc2_3d`)
    - ``oc2_dmu`` with BOTH ``grid.wPnm_oc2`` and ``grid.wDnm``
                  (equivalent to :func:`sh_analysis_oc2_dmu_3d`)
    - ``dmu``     with ``grid.wDnm``      (equivalent to :func:`sh_analysis_dmu_3d`)

    Concatenating in the order ``[plain, oc2, oc2_dmu, dmu]`` makes every
    Legendre contraction's input a contiguous zero-copy slice of one shared
    ``rfft`` (and one shared hemisphere-parity split on the GEMM path).

    Returns ``(plain_hat, oc2_hat, (both_oc2_hat, both_dmu_hat) | None, dmu_hat)``.
    """
    n_plain = 0 if plain is None else plain.shape[-1]
    n_oc2 = 0 if oc2 is None else oc2.shape[-1]
    n_both = 0 if oc2_dmu is None else oc2_dmu.shape[-1]
    n_dmu = 0 if dmu is None else dmu.shape[-1]
    parts = [x for x in (plain, oc2, oc2_dmu, dmu) if x is not None]
    if not parts:
        return None, None, None, None

    # Preserve independent transform dtypes when callers mix precisions (e.g.,
    # fp64 passive tracers alongside fp32 dynamical fields with x64 enabled),
    # and honor LEGOESM_SH_CHUNK_SIZE BEFORE the forward FFT so peak memory
    # stays bounded by the requested chunk size.
    chunk = _sh_chunk_size()
    if chunk > 0 or len({x.dtype for x in parts}) > 1:
        plain_hat = sh_analysis_3d(grid, plain) if plain is not None else None
        oc2_hat = sh_analysis_oc2_3d(grid, oc2) if oc2 is not None else None
        if oc2_dmu is None:
            both_hat = None
        elif chunk > 0:
            both_hat = (
                sh_analysis_oc2_3d(grid, oc2_dmu),
                sh_analysis_dmu_3d(grid, oc2_dmu),
            )
        else:
            both_hat = sh_analysis_oc2_dmu_3d(grid, oc2_dmu)
        dmu_hat = sh_analysis_dmu_3d(grid, dmu) if dmu is not None else None
        return plain_hat, oc2_hat, both_hat, dmu_hat

    all_fields = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)
    n_max = grid.n_max
    n_lat = grid.n_lat
    two_pi = 2.0 * jnp.pi
    use_gemm = _sh_gemm_enabled()

    # Shared longitudinal rfft over every channel at once.
    f_m = jnp.fft.rfft(all_fields, axis=1)[:, :n_max + 1, :] / grid.n_lon

    i0 = n_plain
    i1 = i0 + n_oc2
    i2 = i1 + n_both
    i3 = i2 + n_dmu

    if use_gemm:
        bf16 = _sh_gemm_bf16_enabled()
        if n_lat % 2 == 0:
            n_half = n_lat // 2
            f_N = f_m[:n_half, :, :]
            f_S = f_m[n_half:, :, :][::-1, :, :]
            f_pm = jnp.stack([f_N + f_S, f_N - f_S], axis=0)

            def _contract(W, sl, *, parity_flip=False):
                W_sym, parity, n_slot = _flat_to_sym(
                    W, grid.ms, grid.ls, n_max, parity_flip=parity_flip,
                )

                def _k(sub):
                    c = _legendre_contract("pmnl,plmv->pmnv", W_sym, sub, bf16)
                    return two_pi * _in_parts(
                        lambda x: x[parity, grid.ms, n_slot, :], c,
                    )

                return _maybe_chunk_trailing(_k, f_pm[..., sl], chunk, axis=-1)
        else:
            def _contract(W, sl, *, parity_flip=False):
                W_bym = _flat_to_bym(W, grid.ms, grid.ls, n_max)

                def _k(sub):
                    c = _legendre_contract("mnl,lmv->mnv", W_bym, sub, bf16)
                    return two_pi * _in_parts(lambda x: x[grid.ms, grid.ls, :], c)

                return _maybe_chunk_trailing(_k, f_m[..., sl], chunk, axis=-1)
    else:
        def _contract(W, sl, *, parity_flip=False):
            def _k(sub):
                g = _in_parts(lambda c: c[:, grid.ms, :], sub)
                return two_pi * jnp.sum(W[:, :, None] * g, axis=0)

            return _maybe_chunk_trailing(_k, f_m[..., sl], chunk, axis=-1)

    plain_hat = _contract(grid.wPnm, slice(0, i0)) if n_plain else None

    if n_oc2 + n_both:
        oc2_comb = _contract(grid.wPnm_oc2, slice(i0, i2))
        oc2_hat = oc2_comb[:, :n_oc2] if n_oc2 else None
        both_oc2_hat = oc2_comb[:, n_oc2:] if n_both else None
    else:
        oc2_hat = None
        both_oc2_hat = None

    if n_both + n_dmu:
        dmu_comb = _contract(grid.wDnm, slice(i1, i3), parity_flip=True)
        both_dmu_hat = dmu_comb[:, :n_both] if n_both else None
        dmu_hat = dmu_comb[:, n_both:] if n_dmu else None
    else:
        both_dmu_hat = None
        dmu_hat = None

    both_hat = (both_oc2_hat, both_dmu_hat) if n_both else None
    return plain_hat, oc2_hat, both_hat, dmu_hat


# Pole-safe floor for the 1/cos φ in the geographic spectral gradient (Gaussian
# grids carry no pole row, so this only bounds the highest |lat| Gaussian latitude).
_GRADIENT_COS_LAT_MIN = 1.0e-6


def spectral_gradient_3d(
    grid: GaussianGrid, coeffs_3d: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Geographic east/north horizontal gradient of a 3D scalar from its SH spectrum.

    Returns ``(dfdx, dfdy)`` on the Gaussian grid where ``dfdx = (1/(a cos φ)) ∂f/∂λ``
    (eastward) and ``dfdy = (1/a) ∂f/∂φ`` (northward), using the zonal derivative
    ``∂/∂λ → i·m`` (applied in :func:`sh_synthesis_3d`) and the meridional
    Legendre-derivative synthesis :func:`sh_synthesis_H_3d` (``∂/∂φ = -∂/∂θ`` for
    colatitude θ).  The shared spectral gradient operator (sibling of
    :func:`vordiv_from_uv_3d` / :func:`uv_from_vordiv_3d`); the spectral NH dycore
    and the column-forcing geostrophic diagnostic both use it (no parallel copy).

    Parameters
    ----------
    coeffs_3d : ``(n_sh, nlev)`` complex SH spectrum.

    Returns
    -------
    dfdx, dfdy : ``(n_lat, n_lon, nlev)`` real arrays.
    """
    a = grid.radius
    ims = grid.ms.astype(jnp.float64)
    cos_lat = jnp.clip(grid.cos_lat[:, None], _GRADIENT_COS_LAT_MIN, None)[..., None]
    _im = (1j * ims).astype(coeffs_3d.dtype)[:, None]
    if _sh_chunk_size() > 0:
        dfdx = sh_synthesis_3d(grid, _im * coeffs_3d) / (a * cos_lat)
        dfdy = -sh_synthesis_H_3d(grid, coeffs_3d) / (a * cos_lat)
        return dfdx, dfdy
    n = coeffs_3d.shape[-1]
    fx_m = _synthesis_modes_3d(grid, _im * coeffs_3d, grid.Pnm)
    fy_m = -_synthesis_modes_3d(grid, coeffs_3d, grid.Hnm, parity_flip=True)
    fxy = _irfft_modes_3d(grid, jnp.concatenate([fx_m, fy_m], axis=-1))
    denom = a * cos_lat
    return fxy[..., :n] / denom, fxy[..., n:] / denom


class SpectralGridOp(NamedTuple):
    """Precomputed parity-split grid-to-grid SH operator bundled with its mask.

    Carrying ``mask`` alongside ``matrix`` ensures that callers passing only
    ``op=op`` to :func:`spectral_flux_divergence_grid_3d` or
    :func:`spectral_wind_projection_grid_3d` preserve the exact same spectral
    truncation mask whether ``matrix`` is populated or ``None`` (e.g. when
    built under chunking, ``LEGOESM_SH_GEMM=0``, bf16, or a complex mask, or
    when a runtime fallback triggers for wider input dtypes).
    """

    matrix: jax.Array | None
    mask: jax.Array | None = None


def sh_grid_op_enabled(grid: GaussianGrid) -> bool:
    """True when pre-contracted parity-split grid-to-grid SH GEMMs are active."""
    return (
        _sh_gemm_enabled()
        and not _sh_gemm_bf16_enabled()
        and grid.n_lat % 2 == 0
        and _sh_chunk_size() == 0
    )


def _grid_op_precision_ok(grid: GaussianGrid, *arrays: jax.Array, op: jax.Array | None = None) -> bool:
    """True when BOTH the grid and optional precomputed op are at least as wide as all inputs.

    Prevents an fp32 precontracted composite matrix (or an fp32 grid whose op
    was promoted by a wider mask) from diverging from the reference path when
    applied to fp64 grid fields.
    """
    base_dts = (grid.Pnm.dtype,) if op is None else (grid.Pnm.dtype, op.dtype)
    for base_dt in base_dts:
        for arr in arrays:
            if jnp.result_type(base_dt, arr.dtype) != base_dt:
                return False
    return True


def spectral_gradient_grid_op(grid: GaussianGrid) -> jax.Array | None:
    """Precompute the parity-split Legendre matrix for :func:`spectral_gradient_grid_3d`.

    Contracts ``2π Pnm · wPnm`` and ``-2π Hnm · wPnm`` along spectral degree
    ``n`` into a single ``(2, n_max + 1, 2 * (n_lat // 2), n_lat // 2)`` real
    operator so grid-to-grid spectral gradients run in ONE batched GEMM with
    zero ``n_sh`` scatter/gather.  Returns ``None`` when the parity GEMM fast
    path is disabled (odd ``n_lat``, ``LEGOESM_SH_GEMM=0``, bf16, or chunked).
    """
    if not sh_grid_op_enabled(grid):
        return None
    n_max = grid.n_max
    P_sym, _, _ = _flat_to_sym(grid.Pnm, grid.ms, grid.ls, n_max, parity_flip=False)
    H_sym, _, _ = _flat_to_sym(grid.Hnm, grid.ms, grid.ls, n_max, parity_flip=True)
    W_sym, _, _ = _flat_to_sym(grid.wPnm, grid.ms, grid.ls, n_max, parity_flip=False)
    two_pi = 2.0 * jnp.pi
    K_P = two_pi * jnp.einsum("pmnk,pmnl->pmkl", P_sym, W_sym, precision="highest")
    # Hnm has flipped parity relative to wPnm: mode parity q in wPnm maps to
    # output parity 1 - q in Hnm.
    K_H_by_in = -two_pi * jnp.einsum(
        "pmnk,pmnl->pmkl", H_sym[::-1], W_sym, precision="highest",
    )
    return jnp.concatenate([K_P, K_H_by_in], axis=2)


def spectral_gradient_grid_3d(
    grid: GaussianGrid,
    field_3d: jax.Array,
    *,
    op: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Grid-to-grid geographic spectral gradient ``spectral_gradient_3d(grid, sh_analysis_3d(grid, field_3d))``.

    On the default parity-GEMM path, runs ONE longitudinal ``rfft``, ONE fused
    parity-split Legendre GEMM (eliminating all ``n_sh`` scatter/gathers and
    collapsing 3 GEMMs to 1), and ONE shared ``irfft``.  Pass a precomputed
    ``op = spectral_gradient_grid_op(grid)`` to hoist operator construction out
    of tight loops.
    """
    if not sh_grid_op_enabled(grid) or not _grid_op_precision_ok(grid, field_3d, op=op):
        return spectral_gradient_3d(grid, sh_analysis_3d(grid, field_3d))
    K_both = spectral_gradient_grid_op(grid) if op is None else op
    n_max = grid.n_max
    n_half = grid.n_lat // 2
    n_ch = field_3d.shape[-1]

    f_m = jnp.fft.rfft(field_3d, axis=1)[:, :n_max + 1, :] / grid.n_lon
    f_N = f_m[:n_half, :, :]
    f_S = f_m[n_half:, :, :][::-1, :, :]
    f_pm = jnp.stack([f_N + f_S, f_N - f_S], axis=0)  # (2, n_half, m, n_ch)

    both = _legendre_contract("pmkl,plmv->pkmv", K_both, f_pm, False)
    im_m = (1j * jnp.arange(n_max + 1, dtype=grid.Pnm.dtype)).astype(both.dtype)[
        None, None, :, None
    ]
    fx_eo = im_m * both[:, :n_half, :, :]
    fy_by_in = both[:, n_half:, :, :]

    fx_m = jnp.concatenate(
        [fx_eo[0] + fx_eo[1], (fx_eo[0] - fx_eo[1])[::-1, :, :]], axis=0,
    )
    # fy_by_in[q] carries output parity 1 - q: index 1 is even, index 0 is odd.
    fy_m = jnp.concatenate(
        [fy_by_in[1] + fy_by_in[0], (fy_by_in[1] - fy_by_in[0])[::-1, :, :]], axis=0,
    )
    fxy = _irfft_modes_3d(grid, jnp.concatenate([fx_m, fy_m], axis=-1))
    denom = grid.radius * jnp.clip(
        grid.cos_lat[:, None], _GRADIENT_COS_LAT_MIN, None,
    )[..., None]
    return fxy[..., :n_ch] / denom, fxy[..., n_ch:] / denom


def spectral_flux_divergence_grid_op(
    grid: GaussianGrid,
    mask: jax.Array | None = None,
) -> SpectralGridOp:
    """Precompute the parity-split Legendre matrix for :func:`spectral_flux_divergence_grid_3d`.

    Contracts ``(2π/a) (Pnm * mask) · wPnm_oc2`` and ``-(2π/a) (Pnm * mask) · wDnm``
    into a single ``(2, n_max + 1, n_lat // 2, 2 * (n_lat // 2))`` real operator
    bundled with ``mask`` in a :class:`SpectralGridOp`, so
    ``sh_synthesis_3d(grid, mask * div_hat(fu_cos, fv_cos))`` executes in ONE
    batched GEMM with zero ``n_sh`` scatter/gather and preserves ``mask`` across
    fallbacks (returning ``SpectralGridOp(matrix=None, mask=mask)`` when the
    parity-GEMM fast path is disabled or ``mask`` is complex).
    """
    if not sh_grid_op_enabled(grid) or (mask is not None and jnp.iscomplexobj(mask)):
        return SpectralGridOp(matrix=None, mask=mask)
    n_max = grid.n_max
    P_eff = grid.Pnm if mask is None else grid.Pnm * jnp.reshape(mask, (1, grid.n_sh))
    P_sym, _, _ = _flat_to_sym(P_eff, grid.ms, grid.ls, n_max, parity_flip=False)
    W_oc2_sym, _, _ = _flat_to_sym(
        grid.wPnm_oc2, grid.ms, grid.ls, n_max, parity_flip=False,
    )
    W_dmu_sym, _, _ = _flat_to_sym(
        grid.wDnm, grid.ms, grid.ls, n_max, parity_flip=True,
    )
    scale = (2.0 * jnp.pi) / grid.radius
    M_u = scale * jnp.einsum("pmnk,pmnl->pmkl", P_sym, W_oc2_sym, precision="highest")
    # wDnm has flipped parity relative to Pnm: Pnm parity p pairs with wDnm
    # parity 1 - p (which contracts with f_v_pm[1 - p]).
    M_v = -scale * jnp.einsum(
        "pmnk,pmnl->pmkl", P_sym, W_dmu_sym[::-1], precision="highest",
    )
    return SpectralGridOp(matrix=jnp.concatenate([M_u, M_v], axis=3), mask=mask)


def spectral_flux_divergence_grid_3d(
    grid: GaussianGrid,
    fu_cos: jax.Array,
    fv_cos: jax.Array,
    mask: jax.Array | None = None,
    *,
    op: SpectralGridOp | jax.Array | None = None,
) -> jax.Array:
    """Grid-space spectral flux divergence ``sh_synthesis_3d(grid, mask * div_hat(fu_cos, fv_cos))``.

    Computes ``sh_synthesis_3d(grid, mask * ((i·m/a)·oc2(fu_cos) - (1/a)·dmu(fv_cos)))``
    directly on the Gaussian grid using ONE shared ``rfft``, ONE fused parity-split
    Legendre GEMM, and ONE ``irfft``.  Falls back to ``sh_analysis_multi_3d`` +
    ``sh_synthesis_3d`` (preserving ``op.mask`` when ``op`` is a
    :class:`SpectralGridOp`) for mixed input dtypes, wider fields than the grid,
    complex masks, odd ``n_lat``, chunked transforms, bf16, or ``LEGOESM_SH_GEMM=0``.
    """
    op_mat = op.matrix if isinstance(op, SpectralGridOp) else op
    op_mask = op.mask if isinstance(op, SpectralGridOp) else None
    eff_mask = op_mask if mask is None else mask
    # Honor an explicit caller mask whenever it is not the exact object baked
    # into `op`, so fast path and fallback always apply identical masking.
    if mask is not None and (not isinstance(op, SpectralGridOp) or mask is not op.mask):
        op_mat = None

    if (
        not sh_grid_op_enabled(grid)
        or fu_cos.dtype != fv_cos.dtype
        or (eff_mask is not None and jnp.iscomplexobj(eff_mask))
        or not _grid_op_precision_ok(grid, fu_cos, fv_cos, op=op_mat)
    ):
        im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / grid.radius
        _, oc2_hat, _, dmu_hat = sh_analysis_multi_3d(grid, oc2=fu_cos, dmu=fv_cos)
        div_hat = im_over_a * oc2_hat - dmu_hat / grid.radius
        if eff_mask is not None:
            div_hat = div_hat * jnp.reshape(eff_mask, (grid.n_sh, 1))
        return sh_synthesis_3d(grid, div_hat)

    M_uv = (
        spectral_flux_divergence_grid_op(grid, eff_mask).matrix
        if op_mat is None else op_mat
    )
    n_max = grid.n_max
    n_half = grid.n_lat // 2
    n_ch = fu_cos.shape[-1]

    f_m_all = (
        jnp.fft.rfft(jnp.concatenate([fu_cos, fv_cos], axis=-1), axis=1)[
            :, :n_max + 1, :
        ]
        / grid.n_lon
    )
    f_N = f_m_all[:n_half, :, :]
    f_S = f_m_all[n_half:, :, :][::-1, :, :]
    f_pm_all = jnp.stack([f_N + f_S, f_N - f_S], axis=0)
    f_u_pm = f_pm_all[..., :n_ch]
    f_v_pm = f_pm_all[..., n_ch:]

    work_cdt = jnp.result_type(M_uv.dtype, f_u_pm.dtype)
    im_m = (1j * jnp.arange(n_max + 1, dtype=grid.Pnm.dtype)).astype(work_cdt)[
        None, None, :, None
    ]
    f_uv = jnp.concatenate(
        [im_m * f_u_pm.astype(work_cdt), f_v_pm[::-1].astype(work_cdt)], axis=1,
    )
    div_eo = _legendre_contract("pmkl,plmv->pkmv", M_uv, f_uv, False)
    div_m = jnp.concatenate(
        [div_eo[0] + div_eo[1], (div_eo[0] - div_eo[1])[::-1, :, :]], axis=0,
    )
    return _irfft_modes_3d(grid, div_m)


def spectral_wind_projection_grid_op(
    grid: GaussianGrid,
    mask: jax.Array | None = None,
) -> SpectralGridOp:
    """Precompute the parity-split Legendre matrix for :func:`spectral_wind_projection_grid_3d`.

    Contracts the Helmholtz-projection map from cos-weighted horizontal forcing
    ``(fx_cos, fy_cos)`` through ``(mask * curl, mask * div)`` and back through
    :func:`uv_from_vordiv_3d` into a single real matrix
    ``M_proj = [A_uu, A_uv]`` of shape ``(2, n_max + 1, n_lat // 2, 2 * (n_lat // 2))``
    bundled with ``mask`` in a :class:`SpectralGridOp`:

    .. math::
        A_{uu}[p] = \\frac{2\\pi}{a^2} \\bigl(H_{\\text{ilap}}[p] W_{d\\mu}[p]
                    - m^2 P_{\\text{ilap}}[p] W_{\\text{oc2}}[p]\\bigr), \\quad
        A_{uv}[p] = \\frac{2\\pi}{a^2} \\bigl(H_{\\text{ilap}}[p] W_{\\text{oc2}}[1-p]
                    - P_{\\text{ilap}}[p] W_{d\\mu}[1-p]\\bigr),

    exploiting the exact symmetry ``A_vv = +A_uu`` and ``A_vu = -A_uv``.
    Returns ``SpectralGridOp(matrix=None, mask=mask)`` when the parity-GEMM
    fast path is disabled or ``mask`` is complex so ``mask`` is preserved on
    fallback calls.
    """
    if not sh_grid_op_enabled(grid) or (mask is not None and jnp.iscomplexobj(mask)):
        return SpectralGridOp(matrix=None, mask=mask)
    n_max = grid.n_max
    w_ilap = grid.ilap if mask is None else grid.ilap * jnp.reshape(mask, (grid.n_sh,))
    P_ilap, _, _ = _flat_to_sym(
        grid.Pnm * w_ilap[None, :], grid.ms, grid.ls, n_max, parity_flip=False,
    )
    H_ilap, _, _ = _flat_to_sym(
        grid.Hnm * w_ilap[None, :], grid.ms, grid.ls, n_max, parity_flip=True,
    )
    W_oc2, _, _ = _flat_to_sym(
        grid.wPnm_oc2, grid.ms, grid.ls, n_max, parity_flip=False,
    )
    W_dmu, _, _ = _flat_to_sym(
        grid.wDnm, grid.ms, grid.ls, n_max, parity_flip=True,
    )
    scale = (2.0 * jnp.pi) / (grid.radius ** 2)
    m2 = (jnp.arange(n_max + 1, dtype=grid.Pnm.dtype) ** 2)[None, :, None, None]
    HW_dmu = jnp.einsum("pmnk,pmnl->pmkl", H_ilap, W_dmu, precision="highest")
    PW_oc2 = jnp.einsum("pmnk,pmnl->pmkl", P_ilap, W_oc2, precision="highest")
    HW_oc2 = jnp.einsum("pmnk,pmnl->pmkl", H_ilap, W_oc2[::-1], precision="highest")
    PW_dmu = jnp.einsum("pmnk,pmnl->pmkl", P_ilap, W_dmu[::-1], precision="highest")
    A_uu = scale * (HW_dmu - m2 * PW_oc2)
    A_uv = scale * (HW_oc2 - PW_dmu)
    return SpectralGridOp(matrix=jnp.concatenate([A_uu, A_uv], axis=3), mask=mask)


def spectral_wind_projection_grid_3d(
    grid: GaussianGrid,
    fx_cos: jax.Array,
    fy_cos: jax.Array,
    mask: jax.Array | None = None,
    *,
    op: SpectralGridOp | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Grid-to-grid spectral wind projection ``uv_from_vordiv_3d(grid, mask * curl(fx, fy), mask * div(fx, fy))``.

    Maps cos-weighted grid vectors ``(fx_cos, fy_cos)`` directly to the
    band-limited ``(u_cos, v_cos)`` produced by taking spectral curl/divergence,
    applying ``mask`` (or ``op.mask`` when ``op`` is a :class:`SpectralGridOp`),
    and inverting via :func:`uv_from_vordiv_3d`.  On the parity-GEMM path,
    replaces 4 Legendre GEMMs + 4 ``n_sh`` scatter/gathers with ONE single
    batched GEMM, ONE ``rfft``, and ONE ``irfft``.
    """
    op_mat = op.matrix if isinstance(op, SpectralGridOp) else op
    op_mask = op.mask if isinstance(op, SpectralGridOp) else None
    eff_mask = op_mask if mask is None else mask
    # Honor an explicit caller mask whenever it is not the exact object baked
    # into `op`, so fast path and fallback always apply identical masking.
    if mask is not None and (not isinstance(op, SpectralGridOp) or mask is not op.mask):
        op_mat = None

    if (
        not sh_grid_op_enabled(grid)
        or fx_cos.dtype != fy_cos.dtype
        or (eff_mask is not None and jnp.iscomplexobj(eff_mask))
        or not _grid_op_precision_ok(grid, fx_cos, fy_cos, op=op_mat)
    ):
        im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype)[:, None] / grid.radius
        inv_a = 1.0 / grid.radius
        if fx_cos.dtype == fy_cos.dtype:
            n_ch = fx_cos.shape[-1]
            _, _, (oc2_both, dmu_both), _ = sh_analysis_multi_3d(
                grid, oc2_dmu=jnp.concatenate([fx_cos, fy_cos], axis=-1),
            )
            fx_oc2, fy_oc2 = oc2_both[..., :n_ch], oc2_both[..., n_ch:]
            fx_dmu, fy_dmu = dmu_both[..., :n_ch], dmu_both[..., n_ch:]
        else:
            # Preserve independent FFT precision per component when dtypes differ.
            _, _, (fx_oc2, fx_dmu), _ = sh_analysis_multi_3d(grid, oc2_dmu=fx_cos)
            _, _, (fy_oc2, fy_dmu), _ = sh_analysis_multi_3d(grid, oc2_dmu=fy_cos)
        curl = im_over_a * fy_oc2 + fx_dmu * inv_a
        divf = im_over_a * fx_oc2 - fy_dmu * inv_a
        if eff_mask is not None:
            m_2d = jnp.reshape(eff_mask, (grid.n_sh, 1))
            curl = m_2d * curl
            divf = m_2d * divf
        return uv_from_vordiv_3d(grid, curl, divf)

    M_proj = (
        spectral_wind_projection_grid_op(grid, eff_mask).matrix
        if op_mat is None else op_mat
    )
    n_max = grid.n_max
    n_half = grid.n_lat // 2
    n_ch = fx_cos.shape[-1]

    f_all = (
        jnp.fft.rfft(jnp.concatenate([fx_cos, fy_cos], axis=-1), axis=1)[
            :, :n_max + 1, :
        ]
        / grid.n_lon
    )
    f_N = f_all[:n_half, :, :]
    f_S = f_all[n_half:, :, :][::-1, :, :]
    f_pm = jnp.stack([f_N + f_S, f_N - f_S], axis=0)
    fx, fy = f_pm[..., :n_ch], f_pm[..., n_ch:]

    work_cdt = jnp.result_type(M_proj.dtype, fx.dtype)
    fx_w = fx.astype(work_cdt)
    fy_w = fy.astype(work_cdt)
    im_m = (1j * jnp.arange(n_max + 1, dtype=grid.Pnm.dtype)).astype(work_cdt)[
        None, None, :, None
    ]
    u_in = jnp.concatenate([fx_w, im_m * fy_w[::-1]], axis=1)
    v_in = jnp.concatenate([fy_w, -im_m * fx_w[::-1]], axis=1)
    uv_in = jnp.concatenate([u_in, v_in], axis=-1)
    eo = _legendre_contract("pmkl,plmv->pkmv", M_proj, uv_in, False)
    fm = jnp.concatenate(
        [eo[0] + eo[1], (eo[0] - eo[1])[::-1, :, :]], axis=0,
    )
    uv_g = _irfft_modes_3d(grid, fm)
    return uv_g[..., :n_ch], uv_g[..., n_ch:]


def sh_synthesis_uv_and_scalars_3d(
    grid: GaussianGrid,
    vor_hat_3d: jax.Array,
    div_hat_3d: jax.Array,
    *,
    scalars_pnm: jax.Array | None = None,
    scalars_hnm: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array | None, jax.Array | None]:
    """Synthesize ``(u*cos_lat, v*cos_lat)`` and optional scalar Pnm/Hnm batches.

    Combines ``dpsi/dtheta + dchi/dlon`` and ``dpsi/dlon - dchi/dtheta`` in
    longitudinal Fourier space BEFORE the inverse FFT, halving the wind IRFFT
    channels (``2*nlev`` instead of ``4*nlev``) and running ONE shared IRFFT
    across winds and all optional scalar fields.
    """
    a = grid.radius
    n = vor_hat_3d.shape[-1]
    # Promote (vor, div, grid.ilap) to a common complex dtype first so
    # mismatched wind precisions never recurse, fp64 grid.ilap never loses
    # precision on complex64 inputs, and real-valued spectral inputs keep
    # the imaginary factor in ``(1j * m) * psi`` / ``(1j * m) * chi``.
    wind_cdt = jnp.result_type(
        vor_hat_3d.dtype, div_hat_3d.dtype, grid.ilap.dtype, jnp.complex64,
    )
    vor_c = vor_hat_3d.astype(wind_cdt)
    div_c = div_hat_3d.astype(wind_cdt)
    wind_rdt = jnp.real(vor_c).dtype

    def _wind_only():
        ilap_w = grid.ilap.astype(wind_rdt)[:, None]
        psi_w = ilap_w * vor_c
        chi_w = ilap_w * div_c
        im_w = (1j * grid.ms).astype(wind_cdt)[:, None]
        fp = _synthesis_modes_3d(
            grid, jnp.concatenate([im_w * psi_w, im_w * chi_w], axis=-1), grid.Pnm,
        )
        fh = _synthesis_modes_3d(
            grid, jnp.concatenate([psi_w, chi_w], axis=-1), grid.Hnm,
            parity_flip=True,
        )
        uc_m = (fh[..., :n] + fp[..., n:2 * n]) / a
        vc_m = (fp[..., :n] - fh[..., n:2 * n]) / a
        uv_g = _irfft_modes_3d(grid, jnp.concatenate([uc_m, vc_m], axis=-1))
        return uv_g[..., :n], uv_g[..., n:2 * n]

    scalar_dts = [
        jnp.result_type(x.dtype, jnp.complex64)
        for x in (scalars_pnm, scalars_hnm)
        if x is not None
    ]
    if any(dt != wind_cdt for dt in scalar_dts):
        u_c, v_c = _wind_only()
        sp = sh_synthesis_3d(grid, scalars_pnm) if scalars_pnm is not None else None
        sh = sh_synthesis_H_3d(grid, scalars_hnm) if scalars_hnm is not None else None
        return u_c, v_c, sp, sh

    if scalars_pnm is None and scalars_hnm is None:
        u_c, v_c = _wind_only()
        return u_c, v_c, None, None

    ilap = grid.ilap.astype(wind_rdt)[:, None]
    psi = ilap * vor_c
    chi = ilap * div_c
    im_ms = (1j * grid.ms).astype(wind_cdt)[:, None]

    pnm_list = [im_ms * psi, im_ms * chi]
    if scalars_pnm is not None:
        pnm_list.append(scalars_pnm.astype(wind_cdt))
    hnm_list = [psi, chi]
    if scalars_hnm is not None:
        hnm_list.append(scalars_hnm.astype(wind_cdt))

    f_p = _synthesis_modes_3d(grid, jnp.concatenate(pnm_list, axis=-1), grid.Pnm)
    f_h = _synthesis_modes_3d(
        grid, jnp.concatenate(hnm_list, axis=-1), grid.Hnm, parity_flip=True,
    )

    u_cos_m = (f_h[..., :n] + f_p[..., n:2 * n]) / a
    v_cos_m = (f_p[..., :n] - f_h[..., n:2 * n]) / a

    n_sp = 0 if scalars_pnm is None else scalars_pnm.shape[-1]
    n_sh_s = 0 if scalars_hnm is None else scalars_hnm.shape[-1]
    m_parts = [u_cos_m, v_cos_m]
    if n_sp:
        m_parts.append(f_p[..., 2 * n:])
    if n_sh_s:
        m_parts.append(f_h[..., 2 * n:])
    grid_all = _irfft_modes_3d(grid, jnp.concatenate(m_parts, axis=-1))

    u_cos = grid_all[..., :n]
    v_cos = grid_all[..., n:2 * n]
    sp_grid = grid_all[..., 2 * n:2 * n + n_sp] if n_sp else None
    sh_grid = grid_all[..., 2 * n + n_sp:] if n_sh_s else None
    return u_cos, v_cos, sp_grid, sh_grid


def uv_from_vordiv_3d(
    grid: GaussianGrid,
    vor_hat_3d: jax.Array,
    div_hat_3d: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Reconstruct (u*cos_lat, v*cos_lat) at all levels from spectral
    vor/div — 3D-native.

    Combines ``(dpsi/dtheta + dchi/dlon, dpsi/dlon - dchi/dtheta)`` in
    longitudinal Fourier space before a single shared IRFFT (halving the IRFFT
    work relative to transforming all 4 derivatives separately).

    Parameters
    ----------
    vor_hat_3d, div_hat_3d : (n_sh, nlev) complex arrays.

    Returns
    -------
    u_cos, v_cos : (n_lat, n_lon, nlev) real arrays.
    """
    u_cos, v_cos, _, _ = sh_synthesis_uv_and_scalars_3d(
        grid, vor_hat_3d, div_hat_3d,
    )
    return u_cos, v_cos


def vordiv_from_uv_3d(
    grid: GaussianGrid,
    u_grid: jax.Array,
    v_grid: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Forward transform a grid-space vector field to spectral (vor, div).

    Inverse of :func:`uv_from_vordiv_3d` (up to the n=0 mode, which is
    annihilated by both directions because vor and div have no constant
    mode on the sphere).

    Implements the Hack & Jakob (1992) / Bourke (1972) spectral
    divergence and curl operators in pole-safe form.  For a vector field
    ``F = (F_x, F_y)`` with ``A = F_x · cos φ`` and ``B = F_y · cos φ``::

        div_hat  = (im/a) · sh_oc2(A) - (1/a) · sh_dmu(B)
        vor_hat  = (im/a) · sh_oc2(B) + (1/a) · sh_dmu(A)

    where ``sh_oc2`` carries an embedded ``1/cos²φ`` weighting (pole-safe)
    and ``sh_dmu`` carries the dPnm/dμ kernel.

    Parameters
    ----------
    grid : GaussianGrid
    u_grid, v_grid : (n_lat, n_lon, nlev) real arrays
        Grid-space vector components in **physical** units (NOT pre-multiplied
        by ``cos φ``).

    Returns
    -------
    vor_hat, div_hat : (n_sh, nlev) complex arrays.
    """
    a = grid.radius
    cos_lat_3d = grid.cos_lat[:, None, None]
    A = u_grid * cos_lat_3d   # F_x · cos φ
    B = v_grid * cos_lat_3d   # F_y · cos φ

    # Stack (A, B) along a trailing axis and fold into the level dim so
    # each SH-analysis variant runs once on a thicker
    # (n_lat, n_lon, nlev*2) tensor — matches the
    # ``uv_from_vordiv_3d`` / spectral PE batching pattern.  4 SH
    # forwards collapse to 2.
    n_lat_t, n_lon_t, nlev_t = A.shape
    AB_stack = jnp.stack([A, B], axis=-1)
    AB_flat = AB_stack.reshape(n_lat_t, n_lon_t, nlev_t * 2)
    AB_oc2_flat = sh_analysis_oc2_3d(grid, AB_flat)
    AB_dmu_flat = sh_analysis_dmu_3d(grid, AB_flat)
    AB_oc2 = AB_oc2_flat.reshape(AB_oc2_flat.shape[0], nlev_t, 2)
    AB_dmu = AB_dmu_flat.reshape(AB_dmu_flat.shape[0], nlev_t, 2)
    A_oc2, B_oc2 = AB_oc2[..., 0], AB_oc2[..., 1]
    A_dmu, B_dmu = AB_dmu[..., 0], AB_dmu[..., 1]

    im_over_a = 1j * grid.ms.astype(grid.Pnm.dtype) / a
    one_over_a = 1.0 / a

    div_hat = im_over_a[:, None] * A_oc2 - one_over_a * B_dmu
    vor_hat = im_over_a[:, None] * B_oc2 + one_over_a * A_dmu
    return vor_hat, div_hat


# ---------------------------------------------------------------------------
# Exact left-inverse grid-winds -> spectral vor/div analysis (#976)
# ---------------------------------------------------------------------------
#
# ``vordiv_from_uv_3d`` above implements the Bourke (1972) / Hack-Jakob (1992)
# ``oc2``/``dmu`` divergence-curl operators.  Those are the CORRECT spectral
# divergence/vorticity operators for the dycore's own de-aliased nonlinear
# FLUX products, and are cheap.  When ``Hnm`` dropped the ``P_{n_max+1}``
# term at ``n = n_max`` (since fixed in :func:`_compute_legendre`), they were
# not a left-inverse of the wind synthesis (:func:`uv_from_vordiv_3d`) at the
# truncation boundary: modes leaked power into ``(n_max, m)``, which
# self-amplified (~x21 per pass at T85) and blew up the WB2 eval driver's
# ``carry -> state -> carry -> state`` round trip (#951).  With the exact
# ``Hnm`` the T85 top-mode gain is 1 to roundoff and ``vordiv_from_uv_3d``
# inverts the synthesis of band-limited winds to roundoff.  The pseudo-inverse
# below differs only for winds outside that subspace (least-squares fit).
#
# The exact left-inverse of the synthesis on the band-limited subspace,
# pole rows included, is obtained by solving the (per zonal wavenumber ``m``)
# least-squares system ``[U_m; V_m] = B_m · [psi; chi]`` where ``B_m`` is the
# real synthesis matrix built from the SAME ``Pnm``/``Hnm`` operators
# ``uv_from_vordiv_3d`` uses.  ``pinv(B_m)`` recovers ``(psi, chi)`` exactly
# for any winds in ``range(B_m)`` and gives the stable least-squares
# projection otherwise (no pole amplification).  ``B_m`` and its pseudo-
# inverse depend only on the grid, so they are precomputed once (host,
# numpy) and cached; the runtime path is a differentiable FFT + batched
# matmul + scatter (JIT/``jax.grad``/pytree safe, complex128).
_VORDIV_PINV_CACHE: dict = {}


def _vordiv_pinv_operators(grid: GaussianGrid):
    """Build & cache the per-``m`` pseudo-inverse of the wind synthesis.

    Returns ``(BP, lap_pad, sh_index, n_sh, n_pad)`` where ``BP`` has shape
    ``(n_max+1, 2*n_pad, 2*n_lat)`` (complex128), ``lap_pad`` is
    ``(n_max+1, n_pad)`` and ``sh_index`` is an int32 scatter map
    ``(n_max+1, n_pad)`` (``-1`` for padding slots).

    The operators depend only on ``grid`` (``Pnm``/``Hnm``/``lap``), so this
    reads *concrete* grid arrays; ``grid`` must be a static/closure object
    (the established contract for every spectral transform here), never a
    JIT-traced argument.
    """
    n_max = int(grid.n_max)
    n_lat = int(grid.n_lat)
    a = float(grid.radius)
    Pnm = np.asarray(grid.Pnm, dtype=np.float64)
    Hnm = np.asarray(grid.Hnm, dtype=np.float64)
    lap = np.asarray(grid.lap, dtype=np.float64)
    ms = np.asarray(grid.ms)
    ls = np.asarray(grid.ls)
    n_sh = int(Pnm.shape[1])
    # Max modes for any single m: (m..n_max) => at most n_max+1 (the m=0 column).
    n_pad = n_max + 1

    # Cache key: the scalar shape signature PLUS a byte-exact content hash of
    # every operator the inverse depends on, so a custom/modified/reordered
    # grid (same scalars, different Pnm/Hnm/lap/ms/ls) does NOT alias another
    # grid's inverse.
    _h = hashlib.blake2b(digest_size=16)
    for _arr in (Pnm, Hnm, lap, ms, ls):
        _c = np.ascontiguousarray(_arr)
        _h.update(str((_c.shape, _c.dtype.str)).encode())
        _h.update(_c.tobytes())
    key = (n_max, n_lat, a, _h.hexdigest())
    ops = _VORDIV_PINV_CACHE.get(key)
    if ops is not None:
        _bp, _lp, _si, _nsh, _np_ = ops
        return (jnp.asarray(_bp), jnp.asarray(_lp), jnp.asarray(_si),
                _nsh, _np_)

    # Guard against silent OOM at very high truncation: the padded operator is
    # ``64·(n_max+1)²·n_lat`` bytes (complex128).  ~117 MiB at T106, ~460 MiB
    # at T170, ~3.5 GiB at T340.  ``carry_to_spectral_state`` is an IC/eval
    # conversion (not the dycore hot loop); fail LOUDLY rather than thrash.
    bp_bytes = 16 * (n_max + 1) * (2 * n_pad) * (2 * n_lat)
    _bp_budget = int(os.environ.get("LEGOESM_VORDIV_PINV_MAX_BYTES",
                                    str(2 * 1024**3)))  # 2 GiB default
    if bp_bytes > _bp_budget:
        raise MemoryError(
            f"vordiv_from_uv_exact_3d operator for T{n_max} needs "
            f"{bp_bytes / 1024**3:.2f} GiB (> "
            f"{_bp_budget / 1024**3:.2f} GiB budget). Raise "
            "LEGOESM_VORDIV_PINV_MAX_BYTES to allow it, or keep the exact "
            "wind round trip to eval/IC at supported truncations."
        )

    BP = np.zeros((n_max + 1, 2 * n_pad, 2 * n_lat), dtype=np.complex128)
    lap_pad = np.zeros((n_max + 1, n_pad), dtype=np.float64)
    sh_index = np.full((n_max + 1, n_pad), -1, dtype=np.int32)

    for m in range(n_max + 1):
        idx = np.where((ms == m) & (ls > 0))[0]  # exclude n=0 (no vor/div mean)
        k = int(idx.size)
        if k == 0:
            continue
        P = Pnm[:, idx]
        H = Hnm[:, idx]
        imP = (1j * m) * P
        # Synthesis (see uv_from_vordiv_3d):
        #   U_m = (H · psi + im·P · chi) / a
        #   V_m = (im·P · psi - H · chi) / a
        top = np.concatenate([H, imP], axis=1)          # (n_lat, 2k)  -> U_m
        bot = np.concatenate([imP, -H], axis=1)         # (n_lat, 2k)  -> V_m
        B = np.concatenate([top, bot], axis=0) / a      # (2 n_lat, 2k)
        Bp = np.linalg.pinv(B)                           # (2k, 2 n_lat)
        BP[m, :k, :] = Bp[:k, :]                         # psi rows
        BP[m, n_pad:n_pad + k, :] = Bp[k:, :]            # chi rows
        lap_pad[m, :k] = lap[idx]
        sh_index[m, :k] = idx

    # Cache the HOST numpy arrays, and convert at every call. Caching the
    # ``jnp.asarray`` results instead means: whichever caller reaches this
    # first INSIDE a jit/grad trace poisons the cache with that trace's
    # constants (DynamicJaxprTracer on JAX 0.10), and every later trace or
    # eager call in the process dies with UnexpectedTracerError at the einsum
    # that consumes them (2026-08-16, WB sample-17 NaN hunt — it killed the
    # jax_debug_nans re-trace). The per-call ``jnp.asarray`` on a concrete
    # numpy array is a cheap constant embed (eager: device transfer once per
    # call; traced: baked into the program), and the numpy bytes are identical
    # either way so every program computes with the same operator.
    _VORDIV_PINV_CACHE[key] = (BP, lap_pad, sh_index, n_sh, n_pad)
    return (
        jnp.asarray(BP),
        jnp.asarray(lap_pad),
        jnp.asarray(sh_index),
        n_sh,
        n_pad,
    )


def vordiv_from_uv_exact_3d(
    grid: GaussianGrid,
    u_grid: jax.Array,
    v_grid: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact left-inverse of :func:`uv_from_vordiv_3d` (#976).

    Grid-space winds ``(u, v)`` (physical units, NOT pre-multiplied by
    ``cos φ``) -> spectral ``(vor_hat, div_hat)``.  Exact LEFT-INVERSE of the
    streamfunction/velocity-potential synthesis on the band-limited
    subspace (``range(B_m)``), as :func:`vordiv_from_uv_3d` now also is for
    such winds; the two differ for winds outside it.  For winds that are a synthesis of some
    band-limited ``(vor, div)`` it recovers them to machine precision, pole
    rows included, so ``carry -> state -> carry`` round trips are idempotent
    at every truncation (no polar amplification).  For winds OUTSIDE that
    subspace (raw ERA5) it returns the minimum-Euclidean-residual fit at the
    Gaussian nodes — a stable projection, but NOT the area-weighted (metric)
    adjoint; the fixed point of the round trip is still exact.

    Solves, per zonal wavenumber ``m``, the least-squares system
    ``[U_m; V_m] = B_m · [psi; chi]`` (``B_m`` built from the SAME
    ``Pnm``/``Hnm`` the synthesis uses) with the precomputed ``pinv(B_m)``,
    then ``vor = lap · psi`` / ``div = lap · chi``.  Differentiable
    (FFT + matmul + scatter), complex128; ``n=0`` vor/div are exactly zero.

    Parameters
    ----------
    u_grid, v_grid : (n_lat, n_lon, nlev) real arrays.

    Returns
    -------
    vor_hat, div_hat : (n_sh, nlev) complex arrays.
    """
    BP, lap_pad, sh_index, n_sh, n_pad = _vordiv_pinv_operators(grid)

    n_max = grid.n_max
    nlev = u_grid.shape[2]
    cos_lat_3d = grid.cos_lat[:, None, None]
    u_cos = u_grid * cos_lat_3d
    v_cos = v_grid * cos_lat_3d

    # Fourier coefficients (m = 0..n_max) — same normalization as sh_analysis.
    U = jnp.fft.rfft(u_cos, axis=1)[:, : n_max + 1, :] / grid.n_lon
    V = jnp.fft.rfft(v_cos, axis=1)[:, : n_max + 1, :] / grid.n_lon
    # (n_lat, n_max+1, nlev) -> (n_max+1, n_lat, nlev)
    U = jnp.moveaxis(U, 1, 0)
    V = jnp.moveaxis(V, 1, 0)
    rhs = jnp.concatenate([U, V], axis=1)  # (n_max+1, 2 n_lat, nlev)

    # Per-m least-squares solve:
    # (n_max+1, 2 n_pad, 2 n_lat) @ (n_max+1, 2 n_lat, nlev)
    sol = jnp.einsum("mij,mjl->mil", BP, rhs)  # (n_max+1, 2 n_pad, nlev)
    psi = sol[:, :n_pad, :]
    chi = sol[:, n_pad:, :]
    vor_pad = lap_pad[:, :, None] * psi  # (n_max+1, n_pad, nlev)
    div_pad = lap_pad[:, :, None] * chi

    # Scatter (m, local-n) -> flat SH index.  Each valid index appears once;
    # padding slots map to index 0 with a zeroed contribution.
    flat_idx = sh_index.reshape(-1)             # ((n_max+1)*n_pad,)
    valid = (flat_idx >= 0)[:, None]            # (·, 1)
    safe_idx = jnp.where(flat_idx >= 0, flat_idx, 0)
    zero_c = jnp.zeros((), dtype=jnp.complex128)
    vp = jnp.where(valid, vor_pad.reshape(-1, nlev), zero_c)
    dp = jnp.where(valid, div_pad.reshape(-1, nlev), zero_c)
    def to_flat(c):
        return jnp.zeros((n_sh, nlev), dtype=c.dtype).at[safe_idx].add(c)
    return _in_parts(to_flat, vp), _in_parts(to_flat, dp)


def hyperdiff_coeff_for_efold(grid: GaussianGrid, tau_s: float,
                              order: int = 2) -> float:
    """Hyperdiffusion coefficient whose truncation wavenumber e-folds in ``tau_s``.

    ``nu * eig_max**order == 1/tau_s`` with ``eig_max = n_max(n_max+1)/a^2``
    (the rate ``spectral_hyperdiffusion_3d`` applies at ``n = n_max``).
    Units: m^(2*order)/s.
    """
    eig_max = grid.n_max * (grid.n_max + 1) / (grid.radius * grid.radius)
    return 1.0 / (tau_s * eig_max ** order)


def spectral_hyperdiffusion_3d(
    grid: GaussianGrid,
    coeffs_3d: jax.Array,
    nu: float,
    order: int = 2,
    *,
    wind: bool = False,
) -> jax.Array:
    """Apply spectral hyperdiffusion to 3D spectral field, per level.

    Pointwise in spectral space -- no vmap needed.

    Parameters
    ----------
    coeffs_3d : (n_sh, nlev) complex.
    wind : bool
        ``coeffs_3d`` is vorticity or divergence: diffuse the wind
        (:func:`sh_wind_laplacian_eigenvalue`), which keeps the angular
        momentum of solid-body rotation.

    Returns
    -------
    (n_sh, nlev) complex.
    """
    if order < 1:
        raise ValueError(f"order must be >= 1, got {order!r}")
    if nu < 0.0:
        raise ValueError(f"nu must be >= 0, got {nu!r}")
    if not math.isfinite(float(nu)):
        raise ValueError(f"nu must be finite, got {nu!r}")
    if nu == 0.0:
        return jnp.zeros_like(coeffs_3d)

    damping = _hyperdiff_damping(grid, nu, order, wind)  # (n_sh,)
    # f64 damping, applied at the coefficient real dtype (no c64->c128 promote).
    _rdt = jnp.float32 if coeffs_3d.dtype == jnp.complex64 else jnp.float64
    return damping[:, None].astype(_rdt) * coeffs_3d
