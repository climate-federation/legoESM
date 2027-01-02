"""Backward-Euler implicit vertical diffusion for the ocean.

Solves the 1-D diffusion equation per column

    ∂φ/∂t = ∂/∂z [K · ∂φ/∂z]

for each grid column using a backward-Euler discretisation that is
unconditionally stable.  This is the key ingredient for issue #204:
without it, the ocean dycore must keep first-order-upwind vertical
momentum advection (whose numerical viscosity ~|w|·dz/2 silently damps
baroclinic shear); with it, the physical ``A_v`` / ``K_v`` and any
Richardson-number or KPP-based enhancement can do that job directly
and the resolved advection can be upgraded to higher-order schemes.

Discrete form (no-flux top + bottom):

    ρ · ∂φ/∂t = ∂/∂z ( K ∂φ/∂z )       →     backward-Euler
    (1 + α_k + β_k) φ^{n+1}_k
        − α_k φ^{n+1}_{k-1}
        − β_k φ^{n+1}_{k+1}
      = φ^{n}_k
with
    α_k = dt · K_{k-1/2} / ( dz_k · dz_half_{k-1/2} )
    β_k = dt · K_{k+1/2} / ( dz_k · dz_half_{k+1/2} )

``K`` lives on interfaces (``nlev-1`` values per column), ``dz`` on
layer centres (``nlev``), ``dz_half`` on interfaces (``nlev-1``).
No-flux boundaries are enforced by setting ``K_{-1/2} = K_{N-1/2} = 0``
(implicit via α_0 = 0 and β_{N-1} = 0).

References
----------
- Thomas, L.H. (1949) — the Thomas algorithm is already implemented in
  :mod:`legoesm.timestepping.tridiagonal`; this module just builds the
  per-column system.
- MOM6 Technical Manual §7 (implicit vertical viscosity).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np

from legoesm.timestepping.tridiagonal import (
    diffusion_thomas_solve,
    diffusion_thomas_solve_shared,
    thomas_solve,
    thomas_solve_batched,
    thomas_solve_shared,
)

__physics_contract__ = {
    "summary": (
        "Backward-Euler implicit vertical diffusion of a generic column field: "
        "(1 - dt*d_z K d_z) phi^{n+1} = phi^n solved with the Thomas algorithm, "
        "with zero-flux top and bottom boundaries (unconditionally stable)."
    ),
    "inputs": {
        "field": "generic phi (m/s for u,v; degC for T; psu for S)",
        "K": "m^2/s", "dz": "m", "dz_half": "m", "dt": "s",
    },
    "outputs": {"field_new": "same units as input phi"},
    "sign_convention": (
        "K >= 0; z positive up; zero-flux top and bottom BC so the dz-weighted "
        "column integral of phi is invariant (the optional f32 work-precision "
        "path adds an explicit column-mean correction to keep it exact); "
        "surface/bottom fluxes are applied externally, not here; single-level "
        "columns are a no-op."
    ),
    # Generic-phi conservative solver: the same operator conserves the column
    # integral of heat (energy) for T, salt for S, and momentum for u/v.
    "conserves": ["tracer"],
    "differentiable": True,
    "reference": (
        "Backward-Euler tridiagonal (Thomas 1949) implicit vertical diffusion; "
        "MOM6 Technical Manual sec. 7 (implicit vertical viscosity)"
    ),
    "idealized_test": (
        "tests/ocean/unit/test_implicit_solver.py — a step profile relaxes "
        "toward the column mean with the dz-weighted column integral conserved "
        "to machine precision; a single-level column returns unchanged."
    ),
}

_EPS = float(jnp.finfo(jnp.float32).eps)  # ~1.19e-7


def _vmix_f32_solve_enabled(dtype) -> bool:
    """Mixed-precision opt-in (``LEGOESM_VMIX_F32_SOLVE=1``): run the
    backward-Euler vertical-diffusion Thomas solve in f32 WORK precision while
    keeping the f64 STATE — the codex / Oceananigans / NeuralGCM "f32 work,
    f64 state/reductions" pattern.  The implicit ``(1 - dt·∂zK∂z)`` matrix is
    diagonally dominant; its 2-norm condition is ``≈1+4r`` with the diffusion
    number ``r = dt·K/dz²`` (codex emulation: rel/mass err ``~6e-7`` at hourly
    dt with stiff ``K=0.1, dz=1`` ``r≈360 cond≈1.4e3``; degrades to ``~9e-5`` at
    ``dt=86400`` ``cond≈3.4e4`` — DD does NOT by itself prove well-conditioned at
    large dt, so f32 is acceptable at sub-daily ocean dt but the column-mass
    correction below makes conservation exact regardless).  GPU-only BENEFIT
    (RTX8000 f64 = 1/32 f32 throughput); on CPU/x86 f32 is a measured SLOWDOWN
    (dtype churn, job 8500033), so OPT-IN, default OFF, f64-state-gated.  Covers
    the single + pair (shared-factor T+S) paths; the BATCHED variant
    (``LEGOESM_VMIX_BATCHED=1``) is NOT covered — f32 has no effect there."""
    return (dtype == jnp.float64
            and os.environ.get("LEGOESM_VMIX_F32_SOLVE", "0") == "1")


def _restore_column_mass(x: jax.Array, field: jax.Array,
                         dz: jax.Array) -> jax.Array:
    """f64 column-mean conservation correction after an f32 WORK solve.

    The f32 Thomas solve leaves a tiny (``~1e-6`` relative) ``dz``-weighted
    mass residual that the cast-back to f64 does NOT remove (codex finding 3).
    Add the uniform per-column shift that restores ``Σ(x·dz) == Σ(field·dz)``
    exactly in f64 (the diffusion has zero-flux BCs, so the column integral is
    invariant).  Cheap (one f64 column sum) and mass-exact; the shift is
    ``~1e-6`` of the field so it is physically negligible.  All inputs f64.

    DRY COLUMNS: ``dz`` is zero at every level of a column that is entirely
    land (and, for the u/v-face control volume, of any face the wet-face mask
    closes at every level -- a coastal or walled face).  The correction is
    then ``0/0``: the FORWARD value is masked away downstream, but the
    REVERSE-mode derivative of ``0/0`` is NaN and poisons every gradient that
    flows through the column.  Return the uncorrected solve there instead --
    a column with no water has no mass to restore."""
    w = jnp.broadcast_to(dz, x.shape)
    deficit = jnp.sum((field - x) * w, axis=-1, keepdims=True)
    denom = jnp.sum(w, axis=-1, keepdims=True)
    wet = denom > 0.0
    return x + jnp.where(wet, deficit / jnp.where(wet, denom, 1.0), 0.0)


def _gpu_cusparse_f32_ok(nlev: int, work_dtype) -> bool:
    """True when GPU cuSPARSE ``gtsv2`` (1-RHS) beats sequential Thomas scans.

    Measured on RTX GPU (90x180x20): cuSPARSE 1-RHS f32 is ~3x faster than
    four separate sequential Thomas scans (0.55 ms batched vs 1.65 ms),
    whereas on CPU and GPU f64 the levels-first Thomas sweep is faster.
    Honors ``LEGOESM_TRIDIAG=legacy`` so bit-identity tests stay exact.
    """
    if nlev < 3 or work_dtype != jnp.float32:
        return False
    if os.environ.get("LEGOESM_TRIDIAG", "").lower() == "legacy":
        return False
    try:
        return jax.default_backend() in ("gpu", "cuda")
    except AttributeError:
        return False


def _implicit_rhs_from_coeffs(field, dtf, inv_dz, extra_diag=0.0):
    """Right-hand side built from precomputed ``(dtf, inv_dz)``."""
    if field.dtype != jnp.float32:
        return field
    down = dtf * (field[..., :-1] - field[..., 1:])
    return (-jnp.diff(down, axis=-1, prepend=0.0, append=0.0) * inv_dz
            - extra_diag * field)


def _diffusion_change_rhs_from_coeffs(field, dtf, inv_dz, extra_diag=0.0):
    """Explicit diffusion change built from precomputed ``(dtf, inv_dz)``."""
    down = dtf * (field[..., :-1] - field[..., 1:])
    return (-jnp.diff(down, axis=-1, prepend=0.0, append=0.0) * inv_dz
            - extra_diag * field)


def implicit_vertical_diffusion_ocean(
    field: jax.Array,
    K: jax.Array | float,
    dz: jax.Array,
    dz_half: jax.Array,
    dt: float,
    *,
    extra_diag: jax.Array | float = 0.0,
) -> jax.Array:
    """Backward-Euler implicit vertical diffusion for a column field.

    Applies one implicit step of

        (1 - dt · ∂_z K ∂_z) φ^{n+1} = φ^{n}

    per column with *zero-flux* boundary conditions at the top and the
    bottom (the ocean's natural choice for momentum and tracers in the
    absence of a prescribed surface flux).  Non-zero surface / bottom
    fluxes can be applied *externally* before or after this call — the
    helper is deliberately boundary-condition-simple so callers don't
    have to thread flux arrays through when they don't need them.

    Parameters
    ----------
    field : jax.Array, shape ``(..., nlev)``
        Field to diffuse.  The vertical axis is the last axis; any
        number of leading horizontal axes is allowed.  Examples:
        ``(n_lat, n_lon, nlev)`` for lat-lon, ``(nCells, nlev)`` for
        MPAS, ``(n_lat, n_lon+1, nlev)`` for u on a C-grid.
    K : jax.Array or float, shape ``(..., nlev-1)``
        Vertical viscosity / diffusivity at interior interfaces.
        Must be ≥ 0.  A scalar is broadcast to every interface and
        every column.
    dz : jax.Array, shape ``(..., nlev)`` or ``(nlev,)``
        Layer thickness at full levels.  Must match ``field`` along
        the last axis (a 1-D ``dz`` broadcasts across all columns).
    dz_half : jax.Array, shape ``(..., nlev-1)`` or ``(nlev-1,)``
        Distance between adjacent full-level centres
        (``dz_half_k = 0.5 (dz_k + dz_{k+1})`` is the standard choice).
    dt : float
        Time step [s].  Must be positive.
    extra_diag : jax.Array or float, shape ``(..., nlev)``, default 0.0
        Additional POSITIVE term added to the diagonal ``b`` (e.g. an
        implicit bottom-drag rate ``dt·r/h`` at the bottom cell, zero
        elsewhere — NEMO dynzdf.F90 ``ln_drgimp``: ``zwd(iku) -=
        zDt_2*(rCdU_bot(i+1)+rCdU_bot(i))/e3u(iku)`` where ``rCdU_bot<=0``
        so the subtraction ADDS positive definiteness).  Sign convention:
        MUST be ``>= 0`` — it represents a damping (sink) term; a negative
        value would remove diagonal dominance and could destabilise the
        solve.  Default 0.0 ⇒ bit-identical to the pre-existing diagonal.

    Returns
    -------
    jax.Array
        Updated field with the same shape as ``field``.
    """
    # Only enforce the positivity check when ``dt`` is a concrete Python
    # scalar — under ``jax.jit`` it may be a traced argument, and a
    # Python-level ``if`` would raise ``TracerBoolConversionError``.
    if not isinstance(dt, jax.core.Tracer):
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")

    nlev = field.shape[-1]
    if nlev < 2:
        # One-level columns have no vertical gradient ⇒ no-op.
        return field

    if _vmix_f32_solve_enabled(field.dtype):
        a, b, c, d = _build_implicit_tridiag(field, K, dz, dz_half, dt,
                                              extra_diag=extra_diag)
        f32 = jnp.float32
        x = thomas_solve(a.astype(f32), b.astype(f32), c.astype(f32),
                         d.astype(f32)).astype(field.dtype)
        return _restore_column_mass(x, field, dz)
    # Levels-first solve with the bands built inside the sweep: compute
    # interface coefficients ONCE and share between RHS and sweep.
    flux, inv_dz = _diffusion_interface_coeffs(field, K, dz, dz_half)
    dtf = dt * flux
    extra = jnp.asarray(extra_diag)
    rhs = _implicit_rhs_from_coeffs(field, dtf, inv_dz, extra_diag)
    work = jnp.result_type(dtf, inv_dz, extra, field, rhs)
    lead = field.shape[:-1]
    dtf_l = jnp.moveaxis(jnp.broadcast_to(dtf, lead + (nlev - 1,)), -1, 0)
    inv_l = jnp.moveaxis(jnp.broadcast_to(inv_dz, field.shape), -1, 0)
    if extra.ndim:
        extra_l = jnp.moveaxis(jnp.broadcast_to(extra, field.shape), -1, 0)
    else:
        extra_l = extra
    x = diffusion_thomas_solve(dtf_l, inv_l, extra_l,
                               jnp.moveaxis(rhs, -1, 0).astype(work))
    return _implicit_result(jnp.moveaxis(x, 0, -1), field)


def implicit_vertical_diffusion_ocean_pair(
    field_1: jax.Array,
    field_2: jax.Array,
    K: jax.Array | float,
    dz: jax.Array,
    dz_half: jax.Array,
    dt: float,
) -> tuple[jax.Array, jax.Array]:
    """Backward-Euler vertical diffusion of TWO fields sharing ONE matrix.

    ``field_1`` and ``field_2`` (same shape, e.g. T and S) diffuse
    against the IDENTICAL tridiagonal system — same ``K``, ``dz``,
    ``dz_half``, ``dt`` — so the coefficient build and the Thomas
    forward-elimination factors are computed ONCE
    (:func:`legoesm.timestepping.tridiagonal.thomas_solve_shared`)
    instead of once per field.
    """
    if not isinstance(dt, jax.core.Tracer):
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")
    if field_1.shape != field_2.shape:
        raise ValueError(
            "implicit_vertical_diffusion_ocean_pair: fields must share a "
            f"shape; got {field_1.shape} vs {field_2.shape}"
        )

    nlev = field_1.shape[-1]
    if nlev < 2:
        return field_1, field_2

    a, b, c, _ = _build_implicit_tridiag(field_1, K, dz, dz_half, dt)
    if (_vmix_f32_solve_enabled(field_1.dtype)
            and field_2.dtype == jnp.float64):
        f32 = jnp.float32
        x1, x2 = thomas_solve_shared(
            a.astype(f32), b.astype(f32), c.astype(f32),
            (field_1.astype(f32), field_2.astype(f32)))
        x1 = _restore_column_mass(x1.astype(field_1.dtype), field_1, dz)
        x2 = _restore_column_mass(x2.astype(field_2.dtype), field_2, dz)
        return x1, x2
    x1, x2 = thomas_solve_shared(a, b, c, tuple(
        _implicit_rhs(q, K, dz, dz_half, dt) for q in (field_1, field_2)))
    return _implicit_result(x1, field_1), _implicit_result(x2, field_2)


def implicit_vertical_change(field, K, dz, dz_half, dt):
    """What :func:`implicit_vertical_diffusion_ocean` adds to ``field``, before the
    sum is rounded to its dtype (``tracer_remainder.add`` keeps the rest)."""
    nlev = field.shape[-1]
    if nlev < 2:
        return jnp.zeros_like(field)
    flux, inv_dz = _diffusion_interface_coeffs(field, K, dz, dz_half)
    dtf = dt * flux
    rhs = _diffusion_change_rhs_from_coeffs(field, dtf, inv_dz)
    work = jnp.result_type(dtf, inv_dz, rhs)
    if _gpu_cusparse_f32_ok(nlev, work):
        pad_axes = ((0, 0),) * (dtf.ndim - 1)
        alpha = jnp.pad(dtf, (*pad_axes, (1, 0))) * inv_dz
        beta = jnp.pad(dtf, (*pad_axes, (0, 1))) * inv_dz
        x = thomas_solve(
            jnp.broadcast_to((-alpha).astype(work), field.shape),
            jnp.broadcast_to((1.0 + alpha + beta).astype(work), field.shape),
            jnp.broadcast_to((-beta).astype(work), field.shape),
            jnp.broadcast_to(rhs.astype(work), field.shape),
            operation_order="jax_linalg",
        )
        return jax.lax.convert_element_type(x, rhs.dtype)
    lead = field.shape[:-1]
    dtf_l = jnp.moveaxis(jnp.broadcast_to(dtf, lead + (nlev - 1,)), -1, 0)
    inv_l = jnp.moveaxis(jnp.broadcast_to(inv_dz, field.shape), -1, 0)
    x = diffusion_thomas_solve(dtf_l, inv_l, 0.0,
                               jnp.moveaxis(rhs, -1, 0).astype(work))
    return jax.lax.convert_element_type(jnp.moveaxis(x, 0, -1), rhs.dtype)


def implicit_vertical_change_pair(field_1, field_2, K, dz, dz_half, dt):
    """Shared-matrix pair counterpart of :func:`implicit_vertical_change`.

    Solves for the backward-Euler changes of two same-shape fields (e.g. T and S
    with compensated remainders) against ONE shared diffusion matrix.
    """
    if not isinstance(dt, jax.core.Tracer):
        if dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {dt!r}")
    if field_1.shape != field_2.shape:
        raise ValueError(
            "implicit_vertical_change_pair: fields must share a shape; "
            f"got {field_1.shape} vs {field_2.shape}"
        )
    nlev = field_1.shape[-1]
    if nlev < 2:
        return jnp.zeros_like(field_1), jnp.zeros_like(field_2)
    if field_1.dtype != field_2.dtype:
        return (
            implicit_vertical_change(field_1, K, dz, dz_half, dt),
            implicit_vertical_change(field_2, K, dz, dz_half, dt),
        )
    flux, inv_dz = _diffusion_interface_coeffs(field_1, K, dz, dz_half)
    dtf = dt * flux
    rhs1 = _diffusion_change_rhs_from_coeffs(field_1, dtf, inv_dz)
    rhs2 = _diffusion_change_rhs_from_coeffs(field_2, dtf, inv_dz)
    work = jnp.result_type(dtf, inv_dz, rhs1, rhs2)
    if _gpu_cusparse_f32_ok(nlev, work):
        pad_axes = ((0, 0),) * (dtf.ndim - 1)
        alpha = jnp.pad(dtf, (*pad_axes, (1, 0))) * inv_dz
        beta = jnp.pad(dtf, (*pad_axes, (0, 1))) * inv_dz
        a_f = jnp.broadcast_to((-alpha).astype(work), field_1.shape).reshape(-1, nlev)
        b_f = jnp.broadcast_to((1.0 + alpha + beta).astype(work), field_1.shape).reshape(-1, nlev)
        c_f = jnp.broadcast_to((-beta).astype(work), field_1.shape).reshape(-1, nlev)
        n_c = a_f.shape[0]
        x_cat = thomas_solve(
            jnp.concatenate([a_f, a_f], axis=0),
            jnp.concatenate([b_f, b_f], axis=0),
            jnp.concatenate([c_f, c_f], axis=0),
            jnp.concatenate([rhs1.astype(work).reshape(n_c, nlev),
                             rhs2.astype(work).reshape(n_c, nlev)], axis=0),
            operation_order="jax_linalg",
        )
        return (
            jax.lax.convert_element_type(x_cat[:n_c].reshape(field_1.shape), rhs1.dtype),
            jax.lax.convert_element_type(x_cat[n_c:].reshape(field_2.shape), rhs2.dtype),
        )
    lead = field_1.shape[:-1]
    dtf_l = jnp.moveaxis(jnp.broadcast_to(dtf, lead + (nlev - 1,)), -1, 0)
    inv_l = jnp.moveaxis(jnp.broadcast_to(inv_dz, field_1.shape), -1, 0)
    x1_l, x2_l = diffusion_thomas_solve_shared(
        dtf_l, inv_l, 0.0,
        (jnp.moveaxis(rhs1, -1, 0).astype(work),
         jnp.moveaxis(rhs2, -1, 0).astype(work)),
    )
    return (
        jax.lax.convert_element_type(jnp.moveaxis(x1_l, 0, -1), rhs1.dtype),
        jax.lax.convert_element_type(jnp.moveaxis(x2_l, 0, -1), rhs2.dtype),
    )


def implicit_vertical_solve_gpu_f32_batch(
    systems: "list[tuple[jax.Array, jax.Array | float, jax.Array, jax.Array, float, jax.Array | float, bool]]",
) -> "list[jax.Array] | None":
    """Batch multiple f32 vertical-mixing solves into ONE GPU cuSPARSE ``gtsv2`` call.

    Each entry is ``(field, K, dz, dz_half, dt, extra_diag, return_change)``.
    Returns ``None`` (caller falls back to the standard path) whenever the
    backend is not CUDA GPU, ``LEGOESM_TRIDIAG=legacy`` is set, ``nlev < 3``,
    or any system requires fp64 working precision.
    """
    if not systems:
        return []
    nlev = systems[0][0].shape[-1]
    if not _gpu_cusparse_f32_ok(nlev, jnp.float32):
        return None
    if any(s[0].shape[-1] != nlev for s in systems):
        return None
    built = []
    for field, K, dz, dz_half, dt, extra_diag, return_change in systems:
        if not isinstance(dt, jax.core.Tracer):
            if dt <= 0.0:
                raise ValueError(f"dt must be > 0, got {dt!r}")
        flux, inv_dz = _diffusion_interface_coeffs(field, K, dz, dz_half)
        dtf = dt * flux
        extra = jnp.asarray(extra_diag)
        rhs = (
            _diffusion_change_rhs_from_coeffs(field, dtf, inv_dz, extra_diag)
            if return_change
            else _implicit_rhs_from_coeffs(field, dtf, inv_dz, extra_diag)
        )
        work = jnp.result_type(dtf, inv_dz, extra, field, rhs)
        if work != jnp.float32:
            return None
        pad_axes = ((0, 0),) * (dtf.ndim - 1)
        alpha = jnp.pad(dtf, (*pad_axes, (1, 0))) * inv_dz
        beta = jnp.pad(dtf, (*pad_axes, (0, 1))) * inv_dz
        shape = field.shape
        a2d = jnp.broadcast_to((-alpha).astype(work), shape).reshape(-1, nlev)
        b2d = jnp.broadcast_to((1.0 + alpha + beta + extra).astype(work), shape).reshape(-1, nlev)
        c2d = jnp.broadcast_to((-beta).astype(work), shape).reshape(-1, nlev)
        d2d = jnp.broadcast_to(rhs.astype(work), shape).reshape(-1, nlev)
        built.append((a2d, b2d, c2d, d2d, field, rhs.dtype, return_change))

    x_cat = thomas_solve(
        jnp.concatenate([item[0] for item in built], axis=0),
        jnp.concatenate([item[1] for item in built], axis=0),
        jnp.concatenate([item[2] for item in built], axis=0),
        jnp.concatenate([item[3] for item in built], axis=0),
        operation_order="jax_linalg",
    )
    outs = []
    start = 0
    for a2d, _b, _c, _d, field, rhs_dtype, return_change in built:
        n_c = a2d.shape[0]
        x = x_cat[start:start + n_c].reshape(field.shape)
        start += n_c
        if return_change:
            outs.append(jax.lax.convert_element_type(x, rhs_dtype))
        else:
            outs.append(_implicit_result(x, field))
    return outs


def _round_the_multiply(product: jax.Array) -> jax.Array:
    """Return ``product`` unchanged, but as a value the backend must round.

    NEMO writes ``zrhs - zwi/zwt*pt`` (``trazdf.F90``, compiled
    ``trazdf.f90:532``) and ``(pt - zws*pt)/zwt`` (``:546``), and gfortran
    rounds the multiply and the subtraction SEPARATELY.  XLA on CPU contracts
    the same expression into a fused multiply-add, which rounds once.

    ``jax.lax.optimization_barrier`` does NOT prevent it.  Measured on 4096
    random triples of ``c - a*b``: plain, a barrier on the product, a barrier
    on the ``(product, source)`` tuple, ``lax.reduce_precision(.., 11, 52)``
    and a bitcast round trip all reproduce the FUSED result on all 812 cells
    where fused and separate differ; inside a ``lax.scan`` an extra unused
    output and an unused carry slot are both eliminated and do not help
    either.  ``XLA_FLAGS=--xla_allow_excess_precision=false`` and
    ``--xla_cpu_enable_fast_math=false`` change nothing.

    What does work is making the subtraction's operand an ADD rather than a
    multiply, because a fused multiply-add can only absorb a multiply.
    ``x + copysign(0.0, x)`` returns ``x`` for every normal input AND for both
    signed zeros -- which matters here, since NEMO's own ``zwi`` and ``zws``
    carry negative zeros -- and the compiler cannot fold it away, the way it
    folds ``x * 1.0`` or ``x - 0.0``.

    IT IS NOT THE IDENTITY ON SUBNORMALS: an independent claim review measured
    that under ``jit`` this construction FLUSHES a subnormal to a signed zero
    (5e-324, 1e-308 and 1.5e-310 all become 0.0), where ``x + 0.0`` and
    ``x * 1.0`` preserve them because they are simplified away.  That is inert
    in this solve on these cards -- the products it forms are of order 1e-4 to
    1e4, and XLA's CPU scan already flushes a computed subnormal product with
    or without this helper -- but it is a real restriction on the docstring's
    promise, so it is written here rather than discovered by the next caller.

    Cost: one copysign and one add per element.  Measured effect on the
    tracer sweep, given NEMO's own matrix and right-hand side: 133 (T) and
    111 (S) differing wet cells to zero.
    """
    return product + jnp.copysign(jnp.zeros_like(product), product)


def _nemo_ordered_solve(
    lower: jax.Array,
    diagonal: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
    *,
    return_trace: bool = False,
) -> jax.Array | tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """NEMO's three source-ordered Thomas recurrences.

    Unlike :func:`thomas_solve`, NEMO first eliminates the complete diagonal,
    then walks the RHS, then seeds the last wet-array row and substitutes in
    reverse.  Keeping these as separate ordered scans is numerically visible
    at the matched-day-180 bar (``dynzdf.F90:322-345`` and
    ``trazdf.F90:256-286``).
    """
    if not (lower.shape == diagonal.shape == upper.shape == rhs.shape):
        raise ValueError("NEMO literal tridiagonal operands must share shape")
    if rhs.ndim < 1 or rhs.shape[-1] < 1:
        raise ValueError("NEMO literal tridiagonal solve needs at least one row")
    nlev = rhs.shape[-1]

    def pivot(d):
        # Gradient-only: a zero pivot (dry column) divides by 1; its forward
        # inf/NaN is masked by every caller, but the reverse pass would not be.
        return jnp.where(d == 0.0, jnp.ones_like(d), d)

    if nlev == 1:
        return rhs / pivot(diagonal)

    from legoesm.core.numerics_mode import current_numerics
    _bar = (
        (lambda v: v)
        if current_numerics() == "nemo_fast"
        else jax.lax.optimization_barrier
    )

    diag_inputs = tuple(jnp.moveaxis(x, -1, 0) for x in (
        lower[..., 1:], diagonal[..., 1:], upper[..., :-1]))

    def diagonal_step(previous, operands):
        current_lower, current_diagonal, previous_upper = operands
        product = _bar(current_lower * previous_upper)
        quotient = _bar(product / pivot(previous))
        current = _bar(current_diagonal - quotient)
        return current, current

    _, diag_rows = jax.lax.scan(
        diagonal_step, diagonal[..., 0], diag_inputs)
    eliminated = jnp.concatenate(
        [diagonal[..., :1], jnp.moveaxis(diag_rows, 0, -1)], axis=-1)

    rhs_inputs = tuple(jnp.moveaxis(x, -1, 0) for x in (
        rhs[..., 1:], lower[..., 1:], eliminated[..., :-1]))

    def rhs_step(previous, operands):
        source, current_lower, previous_diagonal = operands
        # NEMO writes division before multiplication in both routines.
        quotient = _bar(current_lower / pivot(previous_diagonal))
        product = _bar(_round_the_multiply(quotient * previous))
        current = _bar(source - product)
        return current, current

    _, work_rows = jax.lax.scan(rhs_step, rhs[..., 0], rhs_inputs)
    work = jnp.concatenate(
        [rhs[..., :1], jnp.moveaxis(work_rows, 0, -1)], axis=-1)

    terminal = work[..., -1] / pivot(eliminated[..., -1])
    reverse_inputs = tuple(
        jnp.moveaxis(x[..., :-1][..., ::-1], -1, 0)
        for x in (work, upper, eliminated))

    def reverse_step(next_value, operands):
        source, current_upper, current_diagonal = operands
        product = _bar(_round_the_multiply(current_upper * next_value))
        numerator = _bar(source - product)
        current = _bar(numerator / pivot(current_diagonal))
        return current, current

    _, reverse_rows = jax.lax.scan(
        reverse_step, terminal, reverse_inputs)
    solution = jnp.concatenate(
        [jnp.moveaxis(reverse_rows, 0, -1)[..., ::-1],
         terminal[..., None]], axis=-1)
    if return_trace:
        return solution, (eliminated, work)
    return solution


# The three recurrences under a name other modules may import.  It IS
# ``_nemo_ordered_solve`` -- the same function object the momentum and tracer
# solves call -- so an oracle gate driving it is driving the trajectory's own
# sweep and not a copy of it.  ``tests/ocean/unit/test_zdf_implicit_literal.py``
# pins the identity.
nemo_ordered_tridiagonal_solve = _nemo_ordered_solve


def implicit_vertical_diffusion_nemo_momentum(
    field: jax.Array,
    avm_face: jax.Array,
    dz_after: jax.Array,
    e3w_now: jax.Array,
    dt: float,
    wet: jax.Array,
    *,
    extra_diag: jax.Array | float = 0.0,
    implicit_w: jax.Array | None = None,
) -> jax.Array:
    """Literal NEMO ``dynzdf`` momentum matrix and ordered solve.

    ``avm_face`` is the already-interpolated arithmetic face average.  The
    exact multiply by two reconstructs the rounded two-T-point sum so the
    coefficient retains NEMO's written ``0.5*dt * (avm_1+avm_2)``
    association instead of the generic normalised operator's ``dt*K/dz``.
    """
    if field.shape != dz_after.shape or field.shape != wet.shape:
        raise ValueError("field, dz_after, and wet must share shape")
    if avm_face.shape != field.shape[:-1] + (field.shape[-1] - 1,):
        raise ValueError("avm_face must contain one value per interior face")
    if e3w_now.shape != avm_face.shape:
        raise ValueError("e3w_now must match avm_face")
    dtype = field.dtype
    wet_f = jnp.asarray(wet, dtype=dtype)
    if field.shape[-1] < 2:
        diagonal = (jnp.asarray(1.0, dtype=dtype)
                    + jnp.asarray(extra_diag, dtype=dtype))
        diagonal = jnp.where(wet_f > 0.0, diagonal,
                             jnp.asarray(1.0, dtype=dtype))
        return field / diagonal * wet_f

    zero = jnp.zeros_like(field[..., :1])
    zdt2 = jnp.asarray(0.5, dtype=dtype) * jnp.asarray(dt, dtype=dtype)
    avm_sum = jnp.asarray(2.0, dtype=dtype) * avm_face
    interface_wet = wet_f[..., 1:] * wet_f[..., :-1]
    avm_product = jax.lax.optimization_barrier(-zdt2 * avm_sum)
    dz_safe = jnp.where(wet_f > 0.0, dz_after,
                        jnp.asarray(1.0, dtype=dtype))
    e3w_safe = jnp.where(interface_wet > 0.0, e3w_now,
                         jnp.asarray(1.0, dtype=dtype))
    lower_denominator = jax.lax.optimization_barrier(
        dz_safe[..., 1:] * e3w_safe)
    upper_denominator = jax.lax.optimization_barrier(
        dz_safe[..., :-1] * e3w_safe)
    lower_coeff = jax.lax.optimization_barrier(
        avm_product / lower_denominator) * interface_wet
    upper_coeff = jax.lax.optimization_barrier(
        avm_product / upper_denominator) * interface_wet
    lower = jnp.concatenate([zero, lower_coeff], axis=-1)
    upper = jnp.concatenate([upper_coeff, zero], axis=-1)
    diagonal = jax.lax.optimization_barrier(
        jnp.asarray(1.0, dtype=dtype) - lower)
    diagonal = jax.lax.optimization_barrier(diagonal - upper)
    diagonal = jax.lax.optimization_barrier(
        diagonal + jnp.asarray(extra_diag, dtype=dtype))
    if implicit_w is not None:
        if implicit_w.shape != field.shape[:-1] + (field.shape[-1] + 1,):
            raise ValueError("implicit_w must contain nlev+1 interfaces")
        # NEMO dynzdf.F90:252-267, live flux-form branch. ``implicit_w``
        # already carries the e1e2t-area-weighted momentum-face velocity.
        w_top = implicit_w[..., :-1]
        w_bottom = implicit_w[..., 1:]
        inv_dz = wet_f / jnp.where(wet_f > 0.0, dz_after, 1.0)
        dt_a = jnp.asarray(dt, dtype=dtype)
        lower = lower + dt_a * jnp.minimum(w_top, 0.0) * inv_dz
        upper = upper - dt_a * jnp.maximum(w_bottom, 0.0) * inv_dz
        diagonal = diagonal + dt_a * (
            jnp.maximum(w_top, 0.0) - jnp.minimum(w_bottom, 0.0)) * inv_dz
    diagonal = jnp.where(wet_f > 0.0, diagonal,
                         jnp.asarray(1.0, dtype=dtype))
    return _nemo_ordered_solve(lower, diagonal, upper, field) * wet_f


def implicit_vertical_diffusion_nemo_tracer_pair(
    content_rhs_1: jax.Array,
    content_rhs_2: jax.Array,
    K: jax.Array,
    e3t_after: jax.Array,
    e3w_now: jax.Array,
    dt: float,
    wet: jax.Array,
    implicit_w: jax.Array | None = None,
    *,
    return_matrix_trace: bool = False,
    rounded_thickness: bool = False,
    K_2: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Literal NEMO ``trazdf`` content matrix and paired ordered solves.

    ``K_2`` (salt's avs under ln_zdfddm, trazdf.f90:175,198-213) builds the
    second tracer's own matrix; None shares the first's (avs = avt).
    """
    if K_2 is not None and K_2.shape != K.shape:
        raise ValueError("K_2 must match K")
    if content_rhs_1.shape != content_rhs_2.shape:
        raise ValueError("tracer content RHS arrays must share shape")
    if content_rhs_1.shape != e3t_after.shape or wet.shape != e3t_after.shape:
        raise ValueError("content RHS, e3t_after, and wet must share shape")
    if K.shape != content_rhs_1.shape[:-1] + (content_rhs_1.shape[-1] - 1,):
        raise ValueError("K must contain one value per interior face")
    if e3w_now.shape != K.shape:
        raise ValueError("e3w_now must match K")
    if content_rhs_1.shape[-1] < 2:
        divisor = jnp.maximum(e3t_after, _EPS)
        wet_f = jnp.asarray(wet, dtype=content_rhs_1.dtype)
        out = (content_rhs_1 / divisor * wet_f,
               content_rhs_2 / divisor * wet_f)
        if return_matrix_trace:
            zero = jnp.zeros_like(content_rhs_1)
            return (*out, (zero, divisor, zero, divisor, content_rhs_1))
        return out

    wet_f = jnp.asarray(wet, dtype=content_rhs_1.dtype)
    lower, diagonal, upper = nemo_tracer_tridiagonal(
        K, e3t_after, e3w_now, dt, wet, implicit_w=implicit_w,
        dtype=content_rhs_1.dtype, rounded_thickness=rounded_thickness)
    if return_matrix_trace:
        out_1_raw, (eliminated_1, forward_1) = _nemo_ordered_solve(
            lower, diagonal, upper, content_rhs_1, return_trace=True)
        out_1 = out_1_raw * wet_f
    else:
        out_1 = nemo_ordered_tridiagonal_solve(
            lower, diagonal, upper, content_rhs_1) * wet_f
    if K_2 is not None:
        lower, diagonal, upper = nemo_tracer_tridiagonal(
            K_2, e3t_after, e3w_now, dt, wet, implicit_w=implicit_w,
            dtype=content_rhs_1.dtype, rounded_thickness=rounded_thickness)
    out_2 = nemo_ordered_tridiagonal_solve(
        lower, diagonal, upper, content_rhs_2) * wet_f
    if return_matrix_trace:
        # WRITE-only diagnostic: these are the exact arrays consumed by the
        # two production recurrences above, not a second reconstruction.
        return out_1, out_2, (
            lower, diagonal, upper, eliminated_1, forward_1)
    return out_1, out_2


def nemo_tracer_tridiagonal(
    K: jax.Array,
    e3t_after: jax.Array,
    e3w_now: jax.Array,
    dt: float,
    wet: jax.Array,
    *,
    implicit_w: jax.Array | None = None,
    dtype=None,
    rounded_thickness: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """NEMO ``trazdf``'s three tracer diagonals, exactly as the solve uses them.

    Extracted from :func:`implicit_vertical_diffusion_nemo_tracer_pair` --
    which now calls it -- with no statement reordered, so that an oracle gate
    can score legoESM's ASSEMBLY against NEMO's dumped ``zwi``/``zwd``/``zws``
    given NEMO's own operands, separately from the ordered sweep.  Before the
    extraction the assembly had no name and could only be observed through a
    solved column, which conflates the two.

    Returns ``(lower, diagonal, upper)``, each shaped like ``e3t_after``.
    ``lower[..., 0]`` and ``upper[..., -1]`` are exact zeros, matching NEMO's
    ``zwt(:,1) = 0`` (``trazdf.F90:204``) and its unwritten bottom face.

    TWO DEVIATIONS FROM NEMO ARE DELIBERATE AND VISIBLE HERE, rather than
    buried: each face coefficient is multiplied by ``interface_wet``, and each
    dry diagonal is replaced by ``1.0``.  The first is inert given NEMO's own
    masked ``avt``; the second is NOT inert and is registered at the return,
    where the measurement that forced it is written down.  The two boundary
    slots the recurrences never read are NEGATIVE zeros, as NEMO's are.
    """
    # ``dtype`` is threaded rather than taken from ``e3t_after`` so the
    # extraction is byte-exact for the pair solve, whose working dtype is the
    # RHS's; the two agree in every production call and the parameter exists
    # only so that "agree" is not an assumption.
    dtype = e3t_after.dtype if dtype is None else dtype
    # NEMO's two boundary slots are NEGATIVE zeros, not absent.  It sets
    # zwt(:,1) = 0 (trazdf.f90:419) and then writes zwi(ji,1) =
    # -p2dt*zwt(ji,1)/e3w (:443), which is -0.0 for any positive e3w; the
    # bottom zws(ji,jpkm1) = -p2dt*zwt(ji,jpk)/e3w (:444) is -0.0 whenever the
    # matrix diffusivity vanishes at jk = jpk, which the round-35 gate reports
    # as a measured condition rather than assuming.  Neither slot is ever read
    # by the recurrences -- they use lower[1:] and upper[:-1] -- so this
    # changes no arithmetic; it stops the assembly from differing from NEMO's
    # in bits that a gate at the exact bar can see.
    zero = jnp.full(e3t_after.shape[:-1] + (1,), -0.0, dtype=dtype)
    wet_f = jnp.asarray(wet, dtype=dtype)
    interface_wet = wet_f[..., 1:] * wet_f[..., :-1]
    product = jax.lax.optimization_barrier(
        -jnp.asarray(dt, dtype=dtype) * K)
    e3w_safe = jnp.where(interface_wet > 0.0, e3w_now,
                         jnp.asarray(1.0, dtype=dtype))
    coeff = (jax.lax.optimization_barrier(product / e3w_safe)
             * interface_wet)
    lower = jnp.concatenate([zero, coeff], axis=-1)
    upper = jnp.concatenate([coeff, zero], axis=-1)
    coefficient_sum = jax.lax.optimization_barrier(lower + upper)
    # trazdf.f90:233 rounds the live thickness product before subtracting.
    # Without this barrier the backend may fuse the caller's product with
    # the subtraction, changing the last bit of the diagonal.
    thickness = (
        _round_the_multiply(e3t_after)
        if rounded_thickness else e3t_after
    )
    diagonal = jax.lax.optimization_barrier(thickness - coefficient_sum)
    if implicit_w is not None:
        if implicit_w.shape != e3t_after.shape[:-1] + (
                e3t_after.shape[-1] + 1,):
            raise ValueError("implicit_w must contain nlev+1 interfaces")
        # NEMO trazdf.F90:207-216: the adaptive upwind transport is fused
        # into the same thickness-form matrix as vertical diffusion.
        w_top = implicit_w[..., :-1]
        w_bottom = implicit_w[..., 1:]
        dt_a = jnp.asarray(dt, dtype=dtype)
        lower = lower + dt_a * jnp.minimum(w_top, 0.0)
        upper = upper - dt_a * jnp.maximum(w_bottom, 0.0)
        diagonal = diagonal + dt_a * (
            jnp.maximum(w_top, 0.0) - jnp.minimum(w_bottom, 0.0))
    # NEMO writes trazdf.f90:445 UNCONDITIONALLY, wet or dry, and relies on
    # avt being masked so that a dry row reduces to its own e3t.  This does
    # NOT, and the reason is measured rather than asserted: NEMO's e3t_3d is
    # the positive REFERENCE thickness below the seafloor as well as above it,
    # while legoESM's h_partial is EXACTLY 0.0 at every dry cell on all three
    # NEMO cards -- 3120 of GYRE's 21120, 5240 of LOCK_EXCHANGE's 7800, 43600
    # of OVERFLOW's 60600.  Dropping the substitution therefore divides by a
    # zero diagonal in production; OVERFLOW's kt=2 tracers went NON-FINITE,
    # which is how this was found, and the given-inputs discharge could not
    # see it because NEMO's own e3t_Kaa satisfies the precondition and
    # legoESM's thickness does not.
    #
    # So this substitution is a DEVIATION FROM NEMO that is registered, not a
    # transcription: it is the only difference left in the assembled tracer
    # matrix, it accounts for exactly the 3120 dry cells of GYRE's scored box
    # at up to 299.71, and it cannot reach a wet answer on a card with no dry
    # cell above a wet one.  Closing it means giving legoESM NEMO's reference
    # thickness below the seafloor, which is a geometry change and not this
    # function's to make.
    diagonal = jnp.where(wet_f > 0.0, diagonal,
                         jnp.asarray(1.0, dtype=dtype))
    return lower, diagonal, upper


def implicit_vertical_diffusion_ocean_momentum_dispatch(
    field: jax.Array,
    avm_face: jax.Array,
    dz_after: jax.Array,
    e3w_now: jax.Array,
    dt: float,
    wet: jax.Array,
    *,
    evaluation: str = "shared_thomas",
    extra_diag: jax.Array | float = 0.0,
    implicit_w: jax.Array | None = None,
) -> jax.Array:
    """Static production dispatch for the final momentum ZDF application."""
    if evaluation == "shared_thomas" and implicit_w is not None:
        raise ValueError("implicit_w requires evaluation='nemo_literal'")
    if evaluation == "shared_thomas":
        return implicit_vertical_diffusion_ocean(
            field, avm_face, dz_after, e3w_now, dt,
            extra_diag=extra_diag)
    if evaluation == "nemo_literal":
        return implicit_vertical_diffusion_nemo_momentum(
            field, avm_face, dz_after, e3w_now, dt, wet,
            extra_diag=extra_diag, implicit_w=implicit_w)
    raise ValueError(
        "unknown ZDF momentum solver evaluation "
        f"{evaluation!r}; expected 'shared_thomas' or 'nemo_literal'")


def implicit_vertical_diffusion_ocean_tracer_pair_dispatch(
    field_1: jax.Array,
    field_2: jax.Array,
    content_rhs_1: jax.Array,
    content_rhs_2: jax.Array,
    K: jax.Array,
    dz_after: jax.Array,
    e3w_now: jax.Array,
    dt: float,
    wet: jax.Array,
    *,
    evaluation: str = "shared_thomas",
    implicit_w: jax.Array | None = None,
    return_matrix_trace: bool = False,
    rounded_thickness: bool = False,
    K_2: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Static production dispatch for the paired tracer ZDF application."""
    if evaluation == "shared_thomas" and K_2 is not None:
        raise ValueError("K_2 requires evaluation='nemo_literal'")
    if evaluation == "shared_thomas" and implicit_w is not None:
        raise ValueError("implicit_w requires evaluation='nemo_literal'")
    if evaluation == "shared_thomas" and rounded_thickness:
        raise ValueError("rounded_thickness requires evaluation='nemo_literal'")
    if evaluation == "shared_thomas":
        if return_matrix_trace:
            raise ValueError(
                "return_matrix_trace requires evaluation='nemo_literal'")
        return implicit_vertical_diffusion_ocean_pair(
            field_1, field_2, K, dz_after, e3w_now, dt)
    if evaluation == "nemo_literal":
        return implicit_vertical_diffusion_nemo_tracer_pair(
            content_rhs_1, content_rhs_2, K, dz_after, e3w_now, dt, wet,
            implicit_w=implicit_w,
            return_matrix_trace=return_matrix_trace,
            rounded_thickness=rounded_thickness, K_2=K_2)
    raise ValueError(
        "unknown ZDF tracer solver evaluation "
        f"{evaluation!r}; expected 'shared_thomas' or 'nemo_literal'")


def _build_implicit_tridiag(
    field: jax.Array,
    K: jax.Array | float,
    dz: jax.Array,
    dz_half: jax.Array,
    dt: float,
    *,
    extra_diag: jax.Array | float = 0.0,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Assemble the backward-Euler tridiagonal ``(a, b, c, d)`` for one field.

    This is the *exact* coefficient construction that
    :func:`implicit_vertical_diffusion_ocean` feeds to :func:`thomas_solve`,
    factored out so the field-batched entry point
    (:func:`implicit_vertical_diffusion_ocean_batched`) can build each field's
    system with byte-identical arithmetic and then solve them all in ONE
    batched Thomas call.  ``a, b, c, d`` are returned with the system (level)
    on the LAST axis and ``field``'s leading shape preserved (no flattening).

    ``extra_diag`` (default 0.0, see :func:`implicit_vertical_diffusion_ocean`)
    is added directly to the diagonal ``b`` — a POSITIVE damping term (e.g.
    NEMO's implicit bottom drag) localized to whichever level the caller
    already zeroed elsewhere (typically via a bottom-level indicator mask).

    Caller guarantees ``field.shape[-1] = nlev >= 2`` (the ``nlev < 2`` no-op
    is handled by the public wrappers before this is invoked).
    """
    flux_coeff, inv_dz = _diffusion_interface_coeffs(field, K, dz, dz_half)

    # Pad top and bottom with zero (no-flux).  Two Pad HLO ops replace
    # alloc-zeros + two concatenate-of-two.
    pad_axes = ((0, 0),) * (flux_coeff.ndim - 1)
    flux_top = jnp.pad(flux_coeff, (*pad_axes, (1, 0)))  # (..., nlev)
    flux_bot = jnp.pad(flux_coeff, (*pad_axes, (0, 1)))  # (..., nlev)

    alpha = dt * flux_top * inv_dz                    # (..., nlev)
    beta = dt * flux_bot * inv_dz                     # (..., nlev)

    # Tridiagonal coefficients:
    #   a_k = -α_k   (sub-diagonal, a_0 = 0)
    #   b_k = 1 + α_k + β_k + extra_diag_k
    #   c_k = -β_k   (super-diagonal, c_{N-1} = 0)
    #   d_k = φ^n_k
    # extra_diag defaults to 0.0 -> b unchanged -> bit-identical.
    a = -alpha
    b = 1.0 + alpha + beta + extra_diag
    c = -beta
    d = field
    return a, b, c, d


def _implicit_rhs(field, K, dz, dz_half, dt, extra_diag=0.0):
    """Right side of the backward-Euler solve.  A single-precision ``field`` is
    solved for its CHANGE (:func:`_implicit_result` adds it): solving for the
    field rounds every uniform column alike, a drift of the global content
    (6e-7 of the ocean's salt in 20 steps), while its change is exactly zero."""
    return (field if field.dtype != jnp.float32
            else _diffusion_change_rhs(field, K, dz, dz_half, dt, extra_diag))


def _diffusion_change_rhs(field, K, dz, dz_half, dt, extra_diag=0.0):
    """``dt d/dz K d/dz field - extra_diag field``, the explicit change."""
    flux, inv_dz = _diffusion_interface_coeffs(field, K, dz, dz_half)
    down = dt * flux * (field[..., :-1] - field[..., 1:])
    return (-jnp.diff(down, axis=-1, prepend=0.0, append=0.0) * inv_dz
            - extra_diag * field)


def _implicit_result(x, field):
    """The new field from the solution of the system with :func:`_implicit_rhs`."""
    return (field + x if field.dtype == jnp.float32 else x).astype(field.dtype)


def implicit_vertical_exchange(field_new, K, dz_half, dt):
    """Content [field m] the backward-Euler solve that gave ``field_new`` moved
    into each layer: its own interface fluxes, so the column sum is zero also
    where ``field_new - field_old`` is lost in single precision."""
    gap = jnp.where(dz_half > 0.0, dz_half, 1.0)        # no water below: K = 0
    down = dt * jnp.maximum(K, 0.0) * (field_new[..., :-1] - field_new[..., 1:]) / gap
    return -jnp.diff(down, axis=-1, prepend=0.0, append=0.0)


def _diffusion_interface_coeffs(field, K, dz, dz_half):
    """``K/dz_half`` at the interior interfaces (..., nlev-1) and ``1/dz``
    (..., nlev), with K, dz, dz_half promoted to the field's leading shape.
    The shared front end of both backward-Euler solve paths."""
    nlev = field.shape[-1]

    # --- Promote K, dz, dz_half to match the field's leading shape ---
    K_arr = jnp.asarray(K)
    if K_arr.ndim == 0:
        K_arr = jnp.broadcast_to(K_arr, field.shape[:-1] + (nlev - 1,))
    elif K_arr.shape[-1] != nlev - 1:
        raise ValueError(
            f"K last dim {K_arr.shape[-1]} must equal nlev-1 = {nlev - 1}")

    dz_arr = jnp.asarray(dz)
    if dz_arr.ndim == 1:
        dz_arr = jnp.broadcast_to(dz_arr, field.shape)
    elif dz_arr.shape[-1] != nlev:
        raise ValueError(
            f"dz last dim {dz_arr.shape[-1]} must equal nlev = {nlev}")

    dzh_arr = jnp.asarray(dz_half)
    if dzh_arr.ndim == 1:
        dzh_arr = jnp.broadcast_to(dzh_arr, field.shape[:-1] + (nlev - 1,))
    elif dzh_arr.shape[-1] != nlev - 1:
        raise ValueError(
            f"dz_half last dim {dzh_arr.shape[-1]} must equal nlev-1 = "
            f"{nlev - 1}")

    # α_k uses the (k-1/2) interface, β_k the (k+1/2) interface; the missing
    # interfaces above the top and below the bottom are the no-flux BCs.
    K_safe = jnp.maximum(K_arr, 0.0)
    dzh_safe = jnp.maximum(dzh_arr, _EPS)

    # K / dz_half at interfaces (nlev-1)
    flux_coeff = K_safe / dzh_safe                   # (..., nlev-1)
    inv_dz = 1.0 / jnp.maximum(dz_arr, _EPS)          # (..., nlev)
    return flux_coeff, inv_dz


def implicit_vertical_diffusion_ocean_batched(
    systems: "list[tuple[jax.Array, jax.Array | float, jax.Array, jax.Array, float]]",
) -> "list[jax.Array]":
    """Backward-Euler vertical diffusion for SEVERAL fields in ONE solve.

    Each entry of ``systems`` is ``(field, K, dz, dz_half, dt)`` with the SAME
    per-field semantics as :func:`implicit_vertical_diffusion_ocean` — every
    field may have a different leading (column) shape and its OWN ``K`` /
    ``dz`` / ``dz_half`` / ``dt``.  The only shared requirement is that all
    fields have the SAME number of vertical levels ``nlev`` on the last axis
    (the tridiagonal system size).

    Why batch
    ---------
    The ocean step solves four independent backward-Euler systems per step —
    ``T``, ``S`` (cell centres, tracer ``dt``, diffusivity ``K_v``) and
    ``u``, ``v`` (staggered faces, momentum ``dt_mom``, viscosity ``A_v``).
    Each separate :func:`thomas_solve` lowers to TWO ``fori_loop`` while-loops
    (forward + backward sweep) that XLA cannot fuse across, so the four calls
    serialise into eight while-loops.  Here we build each field's tridiagonal
    with the *identical* :func:`_build_implicit_tridiag` arithmetic, flatten
    each to ``(n_cols_field, nlev)``, CONCATENATE along the column axis into a
    single ``(Σ n_cols, nlev)`` batch, and issue ONE
    :func:`thomas_solve_batched`.  On CPU that collapses 8 while-loops → 2; on
    a CUDA backend ``thomas_solve_batched`` uses the while-loop-free PCR
    (or cuSPARSE) path, so the per-device dispatch cost drops further.

    Bit-faithfulness
    ----------------
    The per-field coefficients are byte-identical to the four separate
    :func:`implicit_vertical_diffusion_ocean` calls (same
    ``_build_implicit_tridiag``).  ``thomas_solve_batched``'s default CPU
    backend is ``vmap(thomas_solve)`` over the concatenated columns, so the
    batched result equals the four-separate result to the last bit on the
    DEFAULT/LEGACY CPU backend.  (On CUDA — or with a forced
    ``LEGOESM_TRIDIAG=pcr``/``cusparse`` on any backend — PCR/cuSPARSE are
    different but equally exact direct solvers, agreeing to machine epsilon,
    NOT bit-for-bit; the bit-faithfulness tests force ``LEGOESM_TRIDIAG=legacy``
    so the exact-equality gate is meaningful regardless of where they run.)  The dtype contract of
    :func:`thomas_solve` (solve in ``result_type(a,b,c,d)``, return in
    ``d.dtype``) is reproduced exactly PER FIELD: each system uses its OWN
    work dtype, and fields are GROUPED by work dtype so a f32-only system is
    never silently promoted to f64 just because it shares the batch with a
    f64 system (that would change its f32 result bits) — each group is one
    dtype-uniform :func:`thomas_solve_batched`, and each field's output is
    cast back to its own ``d.dtype``.  Production passes four dtype-uniform
    fields ⇒ a single group ⇒ one batched solve; mixed dtypes ⇒ one solve
    per dtype, each still bit-faithful to the scalar path.

    Returns
    -------
    list[jax.Array]
        One updated field per input entry, in the same order, each with the
        same shape and dtype as its input ``field``.
    """
    if not systems:
        return []

    nlev = systems[0][0].shape[-1]
    for idx, (field, _K, _dz, _dzh, dt) in enumerate(systems):
        if field.shape[-1] != nlev:
            raise ValueError(
                f"implicit_vertical_diffusion_ocean_batched requires every "
                f"field to share nlev on the last axis; system 0 has "
                f"nlev={nlev} but system {idx} has nlev={field.shape[-1]}")
        # Mirror the public wrapper's concrete-scalar positivity guard.
        if not isinstance(dt, jax.core.Tracer):
            if dt <= 0.0:
                raise ValueError(
                    f"dt must be > 0, got {dt!r} (system {idx})")

    if nlev < 2:
        # One-level columns have no vertical gradient ⇒ no-op (same as the
        # scalar wrapper); return the inputs unchanged.
        return [field for (field, _K, _dz, _dzh, _dt) in systems]

    # Build each field's tridiagonal with the IDENTICAL per-field arithmetic
    # the scalar solve uses, flatten the leading (column) axes, and record its
    # OWN work dtype + output dtype.  thomas_solve solves field i in
    # ``result_type(a_i, b_i, c_i, d_i)`` and returns in ``d_i.dtype``; to stay
    # bit-faithful per field we reproduce BOTH exactly — fields are GROUPED BY
    # work dtype so a f32-only system is NEVER promoted to f64 just because it
    # shares the batch with a f64 system (that would change its f32 result
    # bits).  Within a group all systems share the work dtype, so they
    # concatenate into one dtype-uniform thomas_solve_batched call (which
    # requires a/b/c/d to share dtype).  Production passes four dtype-uniform
    # fields ⇒ a single group ⇒ one solve; mixed dtypes ⇒ one solve per dtype.
    built = []  # per system: (a2d, b2d, c2d, d2d, work_dtype)
    for (field, K, dz, dz_half, dt) in systems:
        a, b, c, _ = _build_implicit_tridiag(field, K, dz, dz_half, dt)
        d = _implicit_rhs(field, K, dz, dz_half, dt)
        a2d = a.reshape(-1, nlev)
        b2d = b.reshape(-1, nlev)
        c2d = c.reshape(-1, nlev)
        d2d = d.reshape(-1, nlev)
        work_dtype = jnp.result_type(a2d, b2d, c2d, d2d)
        built.append((a2d, b2d, c2d, d2d, work_dtype))

    # Group system indices by their work dtype, preserving first-seen order so
    # the (rare) multi-group path is deterministic.
    groups: dict = {}
    for i, item in enumerate(built):
        groups.setdefault(item[4], []).append(i)

    outs: list = [None] * len(systems)
    for work_dtype, idxs in groups.items():
        a_cat = jnp.concatenate(
            [built[i][0].astype(work_dtype) for i in idxs], axis=0)
        b_cat = jnp.concatenate(
            [built[i][1].astype(work_dtype) for i in idxs], axis=0)
        c_cat = jnp.concatenate(
            [built[i][2].astype(work_dtype) for i in idxs], axis=0)
        d_cat = jnp.concatenate(
            [built[i][3].astype(work_dtype) for i in idxs], axis=0)
        x_cat = thomas_solve_batched(a_cat, b_cat, c_cat, d_cat)
        start = 0
        for i in idxs:
            n_i = built[i][0].shape[0]
            field = systems[i][0]
            outs[i] = _implicit_result(
                x_cat[start:start + n_i].reshape(field.shape), field)
            start += n_i
    return outs


# ---------------------------------------------------------------------------
# Convenience: build dz_half from dz with the standard midpoint rule.
# ---------------------------------------------------------------------------


def build_dz_half(dz: jax.Array) -> jax.Array:
    """Midpoint distance between adjacent full-level centres.

    ``dz_half_k = 0.5 · (dz_k + dz_{k+1})`` with shape ``(..., nlev-1)``.
    Provided as a helper because most callers don't carry ``dz_half``
    separately from ``dz_ref`` but do need it to build the tridiagonal
    system.
    """
    return 0.5 * (dz[..., :-1] + dz[..., 1:])


def nemo_e3w_kmm(z_coord, e3t_now, stretch, *, to_point=None):
    """NEMO's implicit-solve gradient divisor ``e3w(:,:,jk,Kmm)``.

    NEMO's ``tra_zdf``/``dyn_zdf`` divide the vertical gradient by ``e3w`` at
    the NOW time level, and by nothing else::

        TRA/trazdf.F90:219-221      zwi = -p2dt*zwt(jk  ) / e3w(ji,jj,jk  ,Kmm)
                                    zws = -p2dt*zwt(jk+1) / e3w(ji,jj,jk+1,Kmm)
        DYN/dynzdf.F90:200-203      zzwi = -zDt_2*(avm(ji+1,jj,jk)+avm(ji,jj,jk))
                                         / (e3u(...,Kaa) * e3uw(ji,jj,jk,Kmm)) * wumask

    with, under ``key_qco key_vco_3d`` (DINO's ``cpp_DINO.fcm``),

        DOM/domzgr_substitute.h90:131   e3w(i,j,k,t)  = E3w_0(i,j,k) *(1+r3t(i,j,t))
        DOM/domzgr_substitute.h90:108   E3w_0(i,j,k)  = e3w_3d(i,j,k)
        DOM/domzgr_substitute.h90:49    Time(r3,i,j,t) = *(1._wp + r3(i,j,t))

    and ``e3w_0(k) = gdept_0(k) - gdept_0(k-1)`` — the T-POINT DEPTH
    DIFFERENCE, which on a stretched ladder is NOT the interface midpoint
    ``0.5*(e3t_k + e3t_{k-1})``.  The momentum divisor is the same object:
    ``zgr_lib.F90:111-112`` sets ``pe3uw(:,:,:) = pe3w(:,:,:)`` on the ``zco``
    branch DINO runs, so this one function serves both solves.

    Returned at the point ``to_point`` maps to: ``None`` = T points (the
    tracer solve), otherwise the U- or V-face interpolator (the momentum
    solve, NEMO's ``e3uw``/``e3vw``).

    ``e3w_0`` is resolved in exactly ONE place, with this precedence:

    1. the card's RAW NEMO mesh ``e3w_0`` when it carries one
       (``z_coord.nemo_e3w_0`` under ``nemo_e3w_mesh_reference``).  The
       constructor already proves that field equals ``diff(gdept_0)`` on the
       interior (``vertical.py`` ``create_z_star_from_thicknesses``), so this
       is NEMO's own array, not a reconstruction of it.
    2. otherwise ``diff(gdept_0)`` for a coordinate whose T points ARE the
       cell midpoints, which is the midpoint of the LIVE thickness
       ``e3t_now`` — including a partial bottom cell, where NEMO's ``zps``
       re-centres the T point on the thinned cell and its ``e3w_0`` becomes
       that same midpoint.

    Arm 2 FAILS CLOSED: a coordinate whose own ``t_depth_ref`` is not the
    midpoint ladder has a stretched T-point ladder that arm 2 cannot
    reproduce, and it must supply the NEMO mesh field instead of silently
    getting the wrong ``e3w_0``.

    Parameters
    ----------
    z_coord : the vertical coordinate (reference ladders + optional NEMO mesh).
    e3t_now : array ``(..., nlev)`` — LIVE NOW-level cell thickness at the
        point being asked for (T points, or already interpolated to the face).
    stretch : array ``(...)`` — NEMO's ``(1 + r3t)`` at the NOW level, from
        :func:`legoesm.ocean.eos.nemo_r3t_stretch`.
    to_point : callable or None — maps a T-point field to the requested point.

    Returns
    -------
    array ``(..., nlev-1)`` — ``e3w(Kmm)`` on the interior interfaces, aligned
    so that entry ``i`` is the interface between cells ``i`` and ``i+1``
    (NEMO's ``jk = i+1`` in 1-based indexing).
    """
    raw = nemo_e3w0_reference(z_coord)
    if raw is None:
        h = e3t_now if to_point is None else to_point(e3t_now)
        return build_dz_half(h)
    e3w = jnp.asarray(raw)[..., 1:] * jnp.asarray(stretch)[..., jnp.newaxis]
    return e3w if to_point is None else to_point(e3w)


def nemo_e3w0_reference(z_coord):
    """The card's raw NEMO ``e3w_0`` mesh field, or ``None`` if it has none.

    ``None`` selects :func:`nemo_e3w_kmm`'s midpoint arm, and this function
    raises if that arm would be wrong — i.e. if the coordinate declares a
    T-point depth ladder (``t_depth_ref``) that is NOT the interface-midpoint
    ladder ``|z_full_ref|``.  There is no third behaviour and no silent
    fallback.
    """
    raw = getattr(z_coord, "nemo_e3w_0", None)
    if raw is not None and getattr(z_coord, "nemo_e3w_mesh_reference", False):
        if jnp.shape(raw)[-1] != z_coord.n_levels:
            raise ValueError(
                f"z_coord.nemo_e3w_0 trailing size {jnp.shape(raw)[-1]} != "
                f"n_levels={z_coord.n_levels}")
        return raw
    t_depth = getattr(z_coord, "t_depth_ref", None)
    if t_depth is not None:
        # Static reference ladders: a concrete constructor-captured array, so
        # this is a Python-level check, never a traced one.
        gap = float(np.max(np.abs(
            np.asarray(t_depth) - np.abs(np.asarray(z_coord.z_full_ref)))))
        if gap > 0.0:
            raise ValueError(
                "NEMO e3w(Kmm) divisor: this coordinate's t_depth_ref is not "
                f"the interface-midpoint ladder (max|t_depth_ref - "
                f"|z_full_ref||={gap:.6e} m), so e3w_0 = gdept_0(k) - "
                "gdept_0(k-1) (trazdf.F90:219-221 with "
                "domzgr_substitute.h90:108) cannot be built from the midpoint "
                "of the live thickness. Supply the NEMO mesh e3w_0 "
                "(nemo_e3w_0_m=..., nemo_e3w_source='mesh_reference') on this "
                "coordinate.")
    return None
