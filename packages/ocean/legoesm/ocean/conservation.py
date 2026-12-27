"""Conservation fixers for the ocean model.

Volume (free surface), heat (T), and salt (S) conservation via
uniform additive corrections.  Works with cubed-sphere, lat-lon
C-grid, and any other grid that exposes a 2D ``area`` attribute.

Limitations
-----------
These are *uniform additive* fixers — a single scalar correction is
applied to every ocean cell.  This acts as spurious globally-uniform
diapycnal mixing and violates local conservation.  The proper fix is
flux-form tracer advection with barotropic-baroclinic flux
reconciliation (Hallberg 1997, Higdon 2005).  See issue #59.

The combined fixer (``ocean_conservation_fixer``) computes all
corrections simultaneously from the original pre-fix state, avoiding
order-dependent bias between volume, heat, and salt fixers.  Precision
is upcasted to accumulation dtype before global reductions to prevent
catastrophic cancellation.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from typing import Callable, Union

from legoesm.core.operators import is_distributed
from legoesm.core.precision import cast
from legoesm.ocean.vertical import OceanZStarCoordinate, compute_layer_thickness
from legoesm.ocean.state import (
    OceanState, OceanConfig, LatLonCGridOceanState, LatLonCGridOceanConfig,
)
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.grids.latlon import LatLonGrid
from legoesm.parallel.reductions import global_sum_mpi

# Types accepted by the conservation fixer (cubed-sphere + lat-lon C-grid)
_OceanStateT = Union[OceanState, LatLonCGridOceanState]
_OceanConfigT = Union[OceanConfig, LatLonCGridOceanConfig]
_GridT = Union[CubedSphereGrid, LatLonGrid]


def ocean_global_sum(local_value):
    """MPI- AND SPMD-aware global sum for scalar or vector reductions.

    NOTE: the MPI gate keys on ``is_distributed()`` (the mpi4jax/sharded flag),
    whereas the MPAS twin :func:`legoesm.parallel.reductions.global_sum_if_distributed`
    also reduces when ``jax.process_count() > 1`` (JAX multi-host).  Under the
    ocean's actual MPI usage the two are identical (``is_distributed`` is set,
    ``process_count`` stays 1).  They differ only for a JAX-multi-host ocean run
    without the MPI flag, where this form would under-reduce.  Unifying onto the
    canonical helper is deliberately deferred until that path can be validated
    (single-rank vs MPI vs sharded), to avoid a silent reduction-semantics change
    in the conservation fixers.

    SPMD (single-controller lat-band shard_map, route-B multi-GPU — no mpi4jax):
    under the armed SPMD halo backend ``local_value`` is a PARTIAL sum over this
    device's latitude band and MUST be reduced across the ``"lat"`` mesh axis
    with ``jax.lax.psum`` — checked FIRST because ``is_distributed()`` is FALSE
    for the SPMD ``DeviceConfig`` (it keeps ``is_distributed=False``), so the MPI
    gate below would otherwise return each band's partial sum as the "global"
    total and the conservation/eta-drift fixers (``fix_eta_drift``,
    ``fix_volume``/``fix_heat``/``fix_salt``) would apply a per-band-wrong
    correction (the same class of bug as the barotropic PCG's
    ``_global_dot_batch``).  Keyed on the ``"lat"`` axis BY NAME so a coupled
    cube-atm SPMD mesh (``("face", …)``, also backend=="spmd") falls through to
    the MPI/local logic — ocean fields are never cube-sharded.  ``psum`` is
    self-transposing ⇒ AD-safe, like ``allreduce(SUM)`` (CLAUDE.md).  The branch
    is inert for the serial, MPI, and cube paths.
    """
    from legoesm.grids.halo import get_halo_backend, get_spmd_mesh
    if get_halo_backend() == "spmd":
        mesh = get_spmd_mesh()
        if mesh is None:
            raise RuntimeError(
                "ocean_global_sum: halo backend is 'spmd' but no SPMD mesh is "
                "set; arm it via activate_latlon_spmd_halo(mesh).")
        if "lat" in tuple(mesh.axis_names):
            import jax
            return jax.lax.psum(local_value, "lat")
    if is_distributed():
        return global_sum_mpi(local_value)
    return local_value


def _ocean_area_sum(field_2d, mask, grid):
    """Area-weighted sum over ocean cells only, MPI-aware.

    Upcasts inputs to accumulation precision (fp64 in mixed mode) to
    prevent catastrophic cancellation in global reductions.
    """
    _M = "ocean_diagnostics"
    field_acc = cast(field_2d, _M, "accumulate")
    mask_acc = cast(mask, _M, "accumulate")
    area_acc = cast(grid.area, _M, "accumulate")
    local_sum = jnp.sum(field_acc * mask_acc * area_acc)
    return ocean_global_sum(local_sum)


def _ocean_volume_sum(field_3d, h_k, mask, grid):
    """Volume-weighted sum over ocean cells, MPI-aware.

    Upcasts to accumulation precision before the depth integration.
    """
    _M = "ocean_diagnostics"
    field_acc = cast(field_3d, _M, "accumulate")
    h_k_acc = cast(h_k, _M, "accumulate")
    integrand = jnp.sum(field_acc * h_k_acc, axis=-1)  # depth-integrated (6,n,n)
    return _ocean_area_sum(integrand, mask, grid)


# murmur3 fmix32 multipliers: a well-mixed integer hash for the bump keys.
_FMIX_C1 = 0x85EBCA6B
_FMIX_C2 = 0xC2B2AE35
_GOLDEN_U32 = 0x9E3779B9
# One bisection halving per key bit (uint32 keys).
_N_KEY_BISECT = 32


def _fmix32(x):
    x = x ^ (x >> 16)
    x = x * jnp.uint32(_FMIX_C1)
    x = x ^ (x >> 13)
    x = x * jnp.uint32(_FMIX_C2)
    return x ^ (x >> 16)


def _f32_bits(x):
    return jax.lax.bitcast_convert_type(jnp.asarray(x, jnp.float32), jnp.uint32)


def close_uniform_correction(x_corr, x_new_acc, deficit, vol, reduce_fn):
    """Close a uniform tracer correction exactly in low-precision storage.

    ``x_corr = x_new + c`` is rounded to the storage dtype, and every cell of
    one exponent binade rounds by the SAME whole number of ulps, so the
    applied tracer content misses ``deficit`` by a systematic bias (fp32
    storage at C12: +2.6e11 K m^3 per fixer call).  This moves a subset of
    cells by one storage ulp toward the remainder ``R = deficit - applied``
    so the applied content matches ``deficit`` to within one cell quantum
    ``vol * ulp`` (m cell quanta on an m-way key tie at the cut).

    The subset is ``{key < k}`` with ``key`` a hash of each cell's value, its
    local flat index and ``R``; ``k`` is found by integer bisection using only
    ``reduce_fn`` (global SUM), so the same code is rank-consistent on every
    topology.  Only cells with ``vol > 0`` (owned, wet) move, never from,
    to or across zero.  KNOWN LIMITATION (recorded): keys use the LOCAL
    index, so on a bitwise-symmetric multi-rank state (e.g. a horizontally
    uniform resting initial condition on equal-shaped ranks) keys repeat
    across ranks and the bound becomes m cell quanta, m = number of ranks,
    until the dynamics break the symmetry.  The bump is
    under ``stop_gradient``: derivatives are those of the uniform correction.

    Runs only when accumulation is wider than storage.  KNOWN LIMITATION
    (RULE 0, recorded): under the pure fp32 policy the deficit itself is an
    fp32 cancellation of ~1e19 K m^3 totals, so the fixer's heat target is
    noise; there the uniform correction is kept unclosed (C12 perturbed
    state, error vs the exact budget: heat 4.1e9, salt 5.6e12 K or psu m^3
    per call; closing to the noisy target gave 2.1e11 / 1.5e12).
    """
    if jnp.dtype(x_new_acc.dtype).itemsize <= jnp.dtype(x_corr.dtype).itemsize:
        return x_corr
    # The barrier materialises the storage-rounded value: without it XLA
    # (GPU) folds the f64->f32->f64 round trip and the remainder reads 0.
    xs = jax.lax.optimization_barrier(jax.lax.stop_gradient(x_corr))
    applied = reduce_fn(jnp.sum(
        (cast(xs, "ocean_diagnostics", "accumulate") - x_new_acc) * vol))
    R = jax.lax.stop_gradient(deficit - applied)
    x_bumped = jnp.nextafter(xs, jnp.where(R >= 0, jnp.inf, -jnp.inf).astype(xs.dtype))
    # No bump from, to or across zero (salt positivity).
    q = jnp.where((vol > 0) & (xs != 0) & (jnp.sign(x_bumped) == jnp.sign(xs)), jnp.abs(cast(x_bumped, "ocean_diagnostics", "accumulate")
                                   - cast(xs, "ocean_diagnostics", "accumulate")) * vol, 0.0)
    idx = jnp.arange(xs.size, dtype=jnp.uint32).reshape(xs.shape)
    key = _fmix32(_f32_bits(xs) ^ _fmix32(idx * jnp.uint32(_GOLDEN_U32) ^ _f32_bits(R)))
    target = jnp.abs(R)

    def body(_, lohi):
        lo, hi = lohi
        mid = lo + (hi - lo) // 2 + (hi - lo) % 2
        ok = reduce_fn(jnp.sum(jnp.where(key < mid, q, 0.0))) <= target
        return jnp.where(ok, mid, lo), jnp.where(ok, hi, mid - 1)

    k, _ = jax.lax.fori_loop(
        0, _N_KEY_BISECT, body,
        (jnp.uint32(0), jnp.uint32(0xFFFFFFFF)),
    )
    closed = jnp.where((key < k) & (q > 0), x_bumped, xs)
    return closed + (x_corr - jax.lax.stop_gradient(x_corr))


def conservation_fixer_core(
    state_new,
    state_old,
    z_coord: OceanZStarCoordinate,
    *,
    fix_volume: bool,
    fix_heat: bool,
    fix_salt: bool,
    min_water_column_m: float | None,
    weighted_area_acc,
    reduce_fn: Callable,
    apply_eta_floor: Callable,
    expected_dHeat: float = 0.0,
    expected_dSalt: float = 0.0,
):
    """Topology-agnostic core of the simultaneous ocean conservation fixer.

    Computes the uniform volume (eta), heat (T) and salt (S) additive
    corrections from the ORIGINAL ``state_old`` layer thicknesses (heat/salt
    use the post-volume-fix geometry) and applies them simultaneously.  This
    is the shared implementation behind :func:`ocean_conservation_fixer`
    (structured 2D ``grid.area``) and
    :func:`legoesm.ocean.conservation_mpas.mpas_ocean_conservation_fixer`
    (Voronoi/MPAS 1D ``mesh.areaCell`` + MPI ownership mask).

    The three topology differences are parameterised explicitly:

    weighted_area_acc
        Per-cell area weight ALREADY upcast to accumulation precision and
        multiplied by the (effective) land/ownership mask, broadcast to the
        horizontal field shape (``(6, n, n)`` / ``(nlat, nlon)`` structured,
        ``(n_local_cells,)`` MPAS-with-owned-mask-folded-in).
    reduce_fn
        Global-reduction callable applied to the stacked local scalar sums
        (``ocean_global_sum`` structured / ``global_sum_if_distributed`` MPAS).
    apply_eta_floor
        Callable ``(eta_corrected, H_bathy, mask, min_water_column_m) ->
        eta_floored`` encoding the topology-specific minimum-water-column
        floor (structured ``max(eta, floor) * mask`` vs MPAS
        ``where(mask > 0.5, max(eta, floor), eta)``).  Invoked only when
        ``fix_volume`` and ``min_water_column_m is not None``.

    ``expected_dHeat`` / ``expected_dSalt`` are global external-forcing
    increments [K m^3 / PSU m^3]. Zero selects a closed tracer budget.

    Corrected fields come back in the dtype of ``state_old``, the one the model
    stores: a step that ran wider hands in float64 ``state_new``, and rounding
    it after the fixer would undo the closure.  T is the exception when the
    state carries ``heat_residual``, which keeps that rounding exactly.
    """
    mask = state_old.land_mask.data
    _M = "ocean_diagnostics"  # precision module for accumulations

    # Precompute layer thicknesses from the OLD state (before any fixer).
    # Thickness in accumulation precision: a storage-precision Jacobian
    # (eta + H) / H_max rounds the heat/salt measure itself.
    # Old and corrected thickness at ONE width, the widest input: under the
    # fp32 policy eta arrives in float64, and a
    # float32 old thickness then puts a false heat and salt target of
    # O(1e-7) of the global total in the budget (#2985).
    H_acc = cast(state_new.H_bathy.data, _M, "accumulate")
    h_dtype = jnp.result_type(H_acc, *(
        cast(f.data, _M, "accumulate")
        for f in (state_new.eta, state_old.eta, state_old.H_bathy)))
    h_k_old = compute_layer_thickness(
        state_old.eta.data.astype(h_dtype),
        state_old.H_bathy.data.astype(h_dtype), z_coord,
        min_water_column_m=min_water_column_m,
    )

    # --- Volume (eta) correction ---
    eta_corrected = state_new.eta.data
    if fix_volume:
        eta_old_acc = cast(state_old.eta.data, _M, "accumulate")
        eta_new_acc = cast(state_new.eta.data, _M, "accumulate")
        # Three area-weighted scalar sums share the same horizontal axes
        # and the ``weighted_area_acc`` weight — stack the integrands and
        # reduce once locally so XLA fires one sum kernel.
        _vol_stack = jnp.stack(
            [eta_old_acc, eta_new_acc, jnp.ones_like(eta_old_acc)], axis=-1,
        ) * weighted_area_acc[..., None]
        vol_terms = jnp.sum(
            _vol_stack, axis=tuple(range(weighted_area_acc.ndim)),
        )
        vol_old, vol_new, ocean_area = reduce_fn(vol_terms)
        eta_correction = (vol_old - vol_new) / jnp.maximum(ocean_area, 1.0)
        eta_corrected = (eta_new_acc + eta_correction * mask).astype(state_old.eta.data.dtype)
        # Closed before the floor: the floor's volume source stays as it was.
        eta_corrected = close_uniform_correction(
            eta_corrected, eta_new_acc, vol_old - vol_new, weighted_area_acc,
            reduce_fn,
        )
        if min_water_column_m is not None:
            eta_corrected = apply_eta_floor(
                eta_corrected, state_new.H_bathy.data, mask, min_water_column_m,
            )

    # Recompute h_k from the CORRECTED eta so heat/salt integrals use
    # layer thicknesses consistent with the actual post-fix state.
    # Using h_k_old here would conserve against a stale geometry.
    h_k_corrected = compute_layer_thickness(
        eta_corrected.astype(h_dtype), H_acc.astype(h_dtype), z_coord,
        min_water_column_m=min_water_column_m,
    )
    h_k_old_acc = cast(h_k_old, _M, "accumulate")
    h_k_fix_acc = cast(h_k_corrected, _M, "accumulate")

    # --- Heat (T) correction ---
    # Stack the 3 inner column reductions and the 3 outer area sums per
    # tracer so each correction pays one column reduction + one area
    # reduction instead of three of each.
    T_corrected = state_new.T.data
    if fix_heat:
        T_old_acc = cast(state_old.T.data, _M, "accumulate")
        T_new_acc = cast(state_new.T.data, _M, "accumulate")
        _heat_inner = jnp.sum(
            jnp.stack(
                [T_old_acc * h_k_old_acc, T_new_acc * h_k_fix_acc, h_k_fix_acc],
                axis=-1,
            ),
            axis=-2,
        )
        heat_terms = jnp.sum(
            _heat_inner * weighted_area_acc[..., None],
            axis=tuple(range(weighted_area_acc.ndim)),
        )
        heat_old, heat_new, ocean_vol = reduce_fn(heat_terms)
        heat_expected = heat_old + jnp.asarray(expected_dHeat, dtype=heat_old.dtype)
        T_correction = (heat_expected - heat_new) / jnp.maximum(ocean_vol, 1.0)
        # One rounding to storage, of the exact sum, so no cell misses its
        # correction by more than half an ulp (the closure bound needs it).
        # With a heat_residual slot T keeps its working width: the step's flush
        # rounds it and banks the exact remainder, better than one cell quantum.
        T_dtype = (state_old if getattr(state_new, "heat_residual", None) is None
                   else state_new).T.data.dtype
        T_corrected = (T_new_acc + T_correction * mask[..., jnp.newaxis]).astype(T_dtype)
        T_corrected = close_uniform_correction(
            T_corrected, T_new_acc, heat_expected - heat_new,
            h_k_fix_acc * weighted_area_acc[..., None], reduce_fn,
        )

    # --- Salt (S) correction ---
    S_corrected = state_new.S.data
    if fix_salt:
        S_old_acc = cast(state_old.S.data, _M, "accumulate")
        S_new_acc = cast(state_new.S.data, _M, "accumulate")
        _salt_inner = jnp.sum(
            jnp.stack(
                [S_old_acc * h_k_old_acc, S_new_acc * h_k_fix_acc, h_k_fix_acc],
                axis=-1,
            ),
            axis=-2,
        )
        salt_terms = jnp.sum(
            _salt_inner * weighted_area_acc[..., None],
            axis=tuple(range(weighted_area_acc.ndim)),
        )
        salt_old, salt_new, ocean_vol = reduce_fn(salt_terms)
        salt_expected = salt_old + jnp.asarray(expected_dSalt, dtype=salt_old.dtype)
        S_correction = (salt_expected - salt_new) / jnp.maximum(ocean_vol, 1.0)
        # One rounding to storage, of the exact sum, so no cell misses its
        # correction by more than half an ulp (the closure bound needs it).
        S_corrected = (S_new_acc + S_correction * mask[..., jnp.newaxis]).astype(state_old.S.data.dtype)
        S_corrected = close_uniform_correction(
            S_corrected, S_new_acc, salt_expected - salt_new,
            h_k_fix_acc * weighted_area_acc[..., None], reduce_fn,
        )

    # Apply all corrections simultaneously
    return state_new._replace(
        eta=state_new.eta.replace(data=eta_corrected),
        T=state_new.T.replace(data=T_corrected),
        S=state_new.S.replace(data=S_corrected),
    )


def _structured_eta_floor(eta_corrected, H_bathy, mask, min_water_column_m):
    """Structured-grid minimum-water-column floor: ``max(eta, floor) * mask``."""
    eta_floor = jnp.asarray(min_water_column_m, dtype=eta_corrected.dtype) - H_bathy
    return jnp.maximum(eta_corrected, eta_floor) * mask


def ocean_conservation_fixer(
    state_new: _OceanStateT,
    state_old: _OceanStateT,
    grid: _GridT,
    z_coord: OceanZStarCoordinate,
    config: _OceanConfigT,
    expected_dHeat=0.0,
    expected_dSalt=0.0,
) -> _OceanStateT:
    """Apply all ocean conservation fixers simultaneously.

    All corrections are computed from the ORIGINAL state_old's layer
    thicknesses to avoid order-dependent bias between volume, heat,
    and salt fixers.  ``expected_dHeat`` [K m^3, global] is the heat the
    step's forcing adds on purpose; the heat fixer keeps it and removes
    only the drift. ``expected_dSalt`` [PSU m^3, global] likewise preserves
    the selected scheme's virtual freshwater, real salt and restoring exchange.
    """
    _M = "ocean_diagnostics"  # precision module for accumulations
    mask = state_old.land_mask.data
    # Upcast shared arrays to accumulation precision for global sums.
    mask_acc = cast(mask, _M, "accumulate")
    area_acc = cast(grid.area, _M, "accumulate")
    weighted_area_acc = mask_acc * area_acc

    return conservation_fixer_core(
        state_new,
        state_old,
        z_coord,
        fix_volume=config.fix_volume,
        fix_heat=config.fix_heat,
        fix_salt=config.fix_salt,
        min_water_column_m=config.min_water_column_m,
        weighted_area_acc=weighted_area_acc,
        reduce_fn=ocean_global_sum,
        apply_eta_floor=_structured_eta_floor,
        expected_dHeat=expected_dHeat,
        expected_dSalt=expected_dSalt,
    )
