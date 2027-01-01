"""Fourier polar filter for lat-lon grid CFL stability.

The polar CFL problem: dx = R*dlon*cos(lat) -> 0 at poles, making
explicit time-stepping unstable unless high-wavenumber modes are damped.

The filter truncates Fourier modes in longitude at each latitude,
keeping only wavenumbers that satisfy the CFL condition for the fastest
wave (external gravity wave) at the given time step.

The maximum stable wavenumber at each latitude is:
    k_max = CFL_limit * R * cos(lat) / (c_max * dt)

where c_max is the maximum wave speed (external gravity wave) and
CFL_limit is the RK3 stability limit (sqrt(3) ~ 1.73).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.grids.latlon import LatLonGrid

# ---------------------------------------------------------------------------
# Distributed longitude context (2-D lat-lon MPI, proc_lon>1)
# ---------------------------------------------------------------------------
# The polar filter is a per-latitude-row longitude rFFT, so it needs the WHOLE
# longitude circle on one rank.  Under a longitude split each rank owns only a
# lon SLICE, so the filter must first gather the full lon axis, rFFT/mask/irFFT
# on it, then scatter its block back.  The 2-D MPI step
# (``make_latlon_2d_mpi_step``) injects an AD-safe gather/scatter pair here
# (bound to its ``LatLon2DLayout`` + longitude row sub-communicator) BEFORE it
# builds the jitted step; the filter reads this process-global at trace time,
# exactly like the halo backend (``grids.halo.get_halo_backend``).  This keeps
# ``polar_filter`` free of a ``parallel.latlon_mpi`` import (no cycle) and the
# dycore call sites (``fourier_filter(field, grid, mask)``) unchanged.  ``None``
# (serial / lat-band proc_lon==1 / SPMD) → the local rFFT path below, unchanged.
_LON_GATHER_CTX = None   # (gather_full, scatter_block, self_adjoint_vjp)


def set_polar_filter_lon_gather(gather_full, scatter_block, *, self_adjoint_vjp: bool = False) -> None:
    """Install the longitude gather/scatter pair used by :func:`fourier_filter`
    under a 2-D (p_lon>1) lat-lon decomposition.  Both must be AD-safe
    (the filter runs inside the differentiated tendency).  Pass ``None, None``
    to clear (restore the serial local-rFFT path).

    ``self_adjoint_vjp=True`` (opt-in, used by 2-D SPMD) installs an exact
    custom VJP that reuses the forward real-mask filter (``F^T == F``) for the
    field cotangent and computes the exact Parseval mask gradient, avoiding an
    XLA CPU ``FftThunk`` non-monotonic layout failure under ``shard_map`` +
    ``jax.grad``.  Default ``False`` leaves the 2-D MPI path (and its forward-
    mode ``jax.jvp`` / ``jacfwd`` support) untouched.
    """
    global _LON_GATHER_CTX
    _LON_GATHER_CTX = (
        None if gather_full is None
        else (gather_full, scatter_block, bool(self_adjoint_vjp)))


def get_polar_filter_lon_gather():
    """Return the active ``(gather_full, scatter_block, self_adjoint_vjp)``
    tuple or ``None``."""
    return _LON_GATHER_CTX


def compute_polar_filter_mask(
    grid: LatLonGrid,
    dt: float = 600.0,
    max_wave_speed: float = 300.0,
    cutoff_lat_deg: float = 60.0,
    safety_factor: float = 0.85,
    *,
    is_v_face: bool = False,
    n_lon_override: int | None = None,
) -> jnp.ndarray:
    """Precompute the Fourier polar filter mask.

    Returns a 2D mask (n_lat, n_freq) for cell-centered fields or
    (n_lat+1, n_freq) for v-face fields, where n_freq = n_lon//2 + 1,
    suitable for multiplying the output of jnp.fft.rfft.

    Parameters
    ----------
    grid : LatLonGrid
        The lat-lon grid.
    dt : float
        Time step [seconds].
    max_wave_speed : float
        Maximum wave speed [m/s] (external gravity wave speed).
    cutoff_lat_deg : float
        Latitude (degrees) beyond which filtering is applied.
    safety_factor : float
        Fraction of the theoretical CFL limit to use (< 1 for margin).
    is_v_face : bool, optional
        When True, build a mask for v-face fields (lat-interface
        values, shape ``(n_lat+1, ...)``) using ``grid.cos_lat_v`` /
        the half-cell-offset lat-interface coordinates.  Codex review
        Stage 3-E round 2 caught that applying the cell-centered mask
        to v-face indices introduces a half-cell lat offset that
        admits ``k`` modes the actual v-face CFL forbids.
    n_lon_override : int, optional
        Use this longitude count for the wavenumber axis (``n_freq`` and
        the ``k`` clip) instead of ``grid.n_lon``.  Under a 2-D lat-lon
        MPI split the rank-local grid carries the LOCAL ``n_lon``, but the
        polar filter rFFTs the GATHERED full longitude circle, so the mask
        must span the GLOBAL ``n_lon``.  The latitude terms stay rank-local
        (``grid.lat`` / ``grid.cos_lat`` are the owned rows).  ``None`` →
        ``grid.n_lon`` (serial / full-lon-per-rank).

    Returns
    -------
    jax.Array : Float mask, shape (n_lat, n_freq) if ``is_v_face``
                is False, else (n_lat+1, n_freq).
    """
    n_lon = int(n_lon_override) if n_lon_override is not None else grid.n_lon
    # RK3 stability limit for centered differences: sqrt(3)
    cfl_limit = jnp.sqrt(3.0) * safety_factor

    if is_v_face:
        # v-face: read the precomputed ``grid.lat_v`` and
        # ``grid.cos_lat_v`` arrays directly.  These were placed at
        # ``LatLonGrid``-construction time using the cell-axis ``lat``
        # available at the call site — so under MPI band decomposition
        # the rank-local grid carries the rank-local v-face arrays
        # (length ``n_lat_local+1``).  A previous implementation
        # reconstructed the v-face axis with ``±π/2`` padding which
        # silently broke interior ranks; Codex review Stage 3-E
        # round 3 caught that regression.
        cos_lat_face = grid.cos_lat_v
        lat_face = grid.lat_v
    else:
        cos_lat_face = grid.cos_lat
        lat_face = grid.lat

    # CFL-based max wavenumber at each latitude
    max_k_cfl = cfl_limit * grid.radius * cos_lat_face / (max_wave_speed * dt)
    max_k_cfl = jnp.clip(max_k_cfl, 1.0, float(n_lon // 2))

    # Only apply filtering poleward of cutoff
    cutoff_rad = jnp.deg2rad(cutoff_lat_deg)
    is_poleward = jnp.abs(lat_face) > cutoff_rad
    max_k = jnp.where(is_poleward, max_k_cfl, float(n_lon // 2))

    # Build mask
    n_freq = n_lon // 2 + 1
    wavenumbers = jnp.arange(n_freq)
    mask = (wavenumbers[None, :] <= max_k[:, None]).astype(jnp.float32)

    return mask


def _ctx_filter(
    field: jnp.ndarray,
    mask: jnp.ndarray,
    gather_full,
    scatter_block,
    *,
    is_3d: bool,
    self_adjoint_vjp: bool,
) -> jnp.ndarray:
    """Shared 2-D / 3-D lon-gathered polar filter with optional exact custom VJP."""
    ax = 1 if is_3d else -1

    def _apply(x, m):
        full = gather_full(x)
        n_lon_g = full.shape[ax]
        hat = jnp.fft.rfft(full, axis=ax)
        m_b = m[:, :, None] if is_3d else m
        filt = jnp.fft.irfft(hat * m_b, n=n_lon_g, axis=ax)
        return scatter_block(filt)

    if not self_adjoint_vjp:
        return _apply(field, mask)

    if jnp.iscomplexobj(mask):
        raise ValueError("polar_filter self_adjoint_vjp requires a real mask")

    import jax

    @jax.custom_vjp
    def _filt(x, m):
        return _apply(x, m)

    def _filt_fwd(x, m):
        return _apply(x, m), (x, m)

    def _filt_bwd(res, ct):
        x, m = res
        # Field cotangent: for a real even mask, F^T == F.
        dx = _apply(ct, m)
        # Exact Parseval mask cotangent: d<ct, irfft(rfft(x)*m)>/dm_k.
        full_x = gather_full(x)
        full_ct = gather_full(ct)
        n_lon_g = full_x.shape[ax]
        n_freq = n_lon_g // 2 + 1
        hat_x = jnp.fft.rfft(full_x, axis=ax)
        hat_ct = jnp.fft.rfft(full_ct, axis=ax)
        w = jnp.full((n_freq,), 2.0 / n_lon_g, dtype=m.dtype).at[0].set(1.0 / n_lon_g)
        if n_lon_g % 2 == 0:
            w = w.at[-1].set(1.0 / n_lon_g)
        prod = jnp.real(jnp.conj(hat_x) * hat_ct)
        if is_3d:
            dm = jnp.sum(prod, axis=2) * w[None, :]
        else:
            dm = prod * w[None, :]
        return dx, dm.astype(m.dtype)

    _filt.defvjp(_filt_fwd, _filt_bwd)
    return _filt(field, mask)


def polar_filter_untouched_band(mask: jnp.ndarray) -> tuple[int, int] | None:
    """Return ``(lo, hi)`` of a contiguous interior latitude band where
    ``mask[lo:hi, :] == 1.0`` everywhere (identity transform), or ``None`` if
    ``mask`` is traced, complex, or has no interior identity band.

    Safe under ``jax.grad`` w.r.t. ``mask``: a differentiated ``mask`` is a
    ``jax.core.Tracer`` so this returns ``None`` and the full-grid FFT path
    runs unchanged.
    """
    if (
        isinstance(mask, jax.core.Tracer)
        or jnp.iscomplexobj(mask)
        or not getattr(mask, "is_fully_addressable", True)
    ):
        return None
    m_np = np.asarray(mask)
    if m_np.ndim != 2 or m_np.shape[0] == 0:
        return None
    active = ~np.all(m_np == 1.0, axis=1)
    n_lat = int(m_np.shape[0])
    if not np.any(active):
        return (0, n_lat)
    lo = int(np.argmax(~active)) if bool(active[0]) else 0
    hi = n_lat - int(np.argmax(~active[::-1])) if bool(active[-1]) else n_lat
    if lo < hi and not np.any(active[lo:hi]):
        return (lo, hi)
    return None


def _rfft_filter_pole_2d(
    field: jnp.ndarray,
    mask: jnp.ndarray,
    n_lon: int,
    band: tuple[int, int] | None,
) -> jnp.ndarray:
    """Apply 2-D longitude rFFT/irFFT polar filter, skipping untouched rows."""
    out_dtype = jnp.result_type(field.dtype, mask.dtype)
    if band is None:
        return jnp.fft.irfft(jnp.fft.rfft(field, axis=-1) * mask, n=n_lon, axis=-1)
    lo, hi = band
    n_lat = field.shape[0]
    if lo == 0 and hi == n_lat:
        return field.astype(out_dtype)
    mid = field[lo:hi].astype(out_dtype)
    if lo > 0 and hi < n_lat:
        pole = jnp.concatenate([field[:lo], field[hi:]], axis=0)
        m_pole = jnp.concatenate([mask[:lo], mask[hi:]], axis=0)
        filt = jnp.fft.irfft(jnp.fft.rfft(pole, axis=-1) * m_pole, n=n_lon, axis=-1)
        return jnp.concatenate([filt[:lo], mid, filt[lo:]], axis=0)
    if lo > 0:
        filt = jnp.fft.irfft(jnp.fft.rfft(field[:lo], axis=-1) * mask[:lo], n=n_lon, axis=-1)
        return jnp.concatenate([filt, mid], axis=0)
    filt = jnp.fft.irfft(jnp.fft.rfft(field[hi:], axis=-1) * mask[hi:], n=n_lon, axis=-1)
    return jnp.concatenate([mid, filt], axis=0)


def _rfft_filter_contiguous_3d(x: jnp.ndarray, mask: jnp.ndarray, n_lon: int) -> jnp.ndarray:
    """3-D longitude rFFT/irFFT with longitude moved to the contiguous last axis."""
    xt = jnp.moveaxis(x, 1, -1)
    ft = jnp.fft.irfft(jnp.fft.rfft(xt, axis=-1) * mask[:, None, :], n=n_lon, axis=-1)
    return jnp.moveaxis(ft, -1, 1)


def fourier_filter(
    field: jnp.ndarray,
    grid: LatLonGrid,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """Apply Fourier polar filter to a 2D field using a precomputed mask.

    Parameters
    ----------
    field : jax.Array
        2D field, shape (n_lat, n_lon).
    grid : LatLonGrid
        The lat-lon grid.
    mask : jax.Array
        Precomputed filter mask, shape (n_lat, n_freq).

    Returns
    -------
    jax.Array : Filtered field, shape (n_lat, n_lon).
    """
    ctx = _LON_GATHER_CTX
    if ctx is not None:
        gather_full, scatter_block, self_adj = ctx
        return _ctx_filter(
            field, mask, gather_full, scatter_block,
            is_3d=False, self_adjoint_vjp=self_adj,
        )
    band = polar_filter_untouched_band(mask)
    return _rfft_filter_pole_2d(field, mask, grid.n_lon, band)


def fourier_filter_3d(
    field_3d: jnp.ndarray,
    grid: LatLonGrid,
    mask: jnp.ndarray,
) -> jnp.ndarray:
    """Apply Fourier polar filter to a 3D field using a precomputed mask.

    Parameters
    ----------
    field_3d : jax.Array
        3D field, shape (n_lat, n_lon, nlev).
    grid : LatLonGrid
        The lat-lon grid.
    mask : jax.Array
        Precomputed filter mask, shape (n_lat, n_freq).

    Returns
    -------
    jax.Array : Filtered field, shape (n_lat, n_lon, nlev).
    """
    ctx = _LON_GATHER_CTX
    if ctx is not None:
        gather_full, scatter_block, self_adj = ctx
        return _ctx_filter(
            field_3d, mask, gather_full, scatter_block,
            is_3d=True, self_adjoint_vjp=self_adj,
        )
    band = polar_filter_untouched_band(mask)
    out_dtype = jnp.result_type(field_3d.dtype, mask.dtype)
    if band is None:
        return _rfft_filter_contiguous_3d(field_3d, mask, grid.n_lon)
    lo, hi = band
    n_lat = field_3d.shape[0]
    if lo == 0 and hi == n_lat:
        return field_3d.astype(out_dtype)
    mid = field_3d[lo:hi].astype(out_dtype)
    if lo > 0 and hi < n_lat:
        pole = jnp.concatenate([field_3d[:lo], field_3d[hi:]], axis=0)
        m_pole = jnp.concatenate([mask[:lo], mask[hi:]], axis=0)
        filt = _rfft_filter_contiguous_3d(pole, m_pole, grid.n_lon)
        return jnp.concatenate([filt[:lo], mid, filt[lo:]], axis=0)
    if lo > 0:
        filt = _rfft_filter_contiguous_3d(field_3d[:lo], mask[:lo], grid.n_lon)
        return jnp.concatenate([filt, mid], axis=0)
    filt = _rfft_filter_contiguous_3d(field_3d[hi:], mask[hi:], grid.n_lon)
    return jnp.concatenate([mid, filt], axis=0)
