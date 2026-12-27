"""Harmonic (Laplacian) lateral mixing.

Velocity: ``laplacian_viscosity_3d``, zero on land (no slip).  Tracers:
``content_diffusion_3d``, closed at coasts.
"""

from __future__ import annotations

import jax.numpy as jnp

from legoesm.core.operators_3d import content_diffusion_3d
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.ocean.dynamics.barotropic import fill_land_cells
from legoesm.ocean.physics.mixing import laplacian_viscosity_3d
from legoesm.ocean.physics.lateral_mixing.config import HarmonicConfig
from legoesm.ocean.physics.lateral_mixing.output import LateralMixingOutput

__physics_contract__ = {
    "summary": (
        "Harmonic (Laplacian) lateral mixing: A_h*grad^2(u,v) with no-slip "
        "coastal masking and K_h*grad^2(T,S) with a Neumann (no-flux) coastal "
        "fill."
    ),
    "inputs": {
        "u": "m/s", "v": "m/s", "T": "degC", "S": "psu",
        "mask": "1 (1=ocean, 0=land)", "cfg.A_h": "m^2/s", "cfg.K_h": "m^2/s",
    },
    "outputs": {
        "du_dt": "m/s^2", "dv_dt": "m/s^2", "dT_dt": "degC/s", "dS_dt": "psu/s",
    },
    "sign_convention": (
        "A_h, K_h >= 0; down-gradient Laplacian in divergence form (variance-"
        "dissipative); tracers move as fluxes between layers, none into land, so "
        "the volume integrals of heat and salt are conserved; momentum diffusion is "
        "divergence-form with no-slip coastal masking (a boundary stress sink, "
        "like drag); horizontal operator only, no vertical flux."
    ),
    # Flux/divergence-form lateral diffusion conserves the area integral of the
    # diffused heat (energy) and salt (no-flux Neumann tracer BC). Momentum is
    # NOT conserved: no-slip coastal masking is a boundary stress sink.
    "conserves": ["energy", "salt"],
    "differentiable": True,
    "reference": (
        "Laplacian lateral friction/diffusion; Griffies (2004) Fundamentals of "
        "Ocean Climate Models"
    ),
    "idealized_test": (
        "a single-mode tracer/velocity anomaly decays (rate ~ A*k^2) toward the "
        "domain mean while the area integral of T, S is conserved (no-flux "
        "coastal fill); a uniform field gives zero tendency."
    ),
}


def harmonic_lateral_mixing(
    u: jnp.ndarray,
    v: jnp.ndarray,
    T: jnp.ndarray,
    S: jnp.ndarray,
    mask: jnp.ndarray,
    grid: CubedSphereGrid,
    cfg: HarmonicConfig,
    h: jnp.ndarray | None = None,
) -> LateralMixingOutput:
    """Apply Laplacian lateral mixing.

    Parameters
    ----------
    u, v : array (6, n, n, nlev)
    T, S : array (6, n, n, nlev)
    mask : array (6, n, n) — land mask (1=ocean)
    grid : CubedSphereGrid
    cfg : HarmonicConfig
    h : array (6, n, n, nlev), optional
        Layer thickness [m], zero below the sea floor; default: equal layers.

    Returns
    -------
    LateralMixingOutput
    """
    mask_3d = mask[..., jnp.newaxis]

    # Optional CFL cap on the explicit Laplacian: A·dt/dx² ≤ ¼·cfl_safety.
    # Uses ``grid.resolution_km·1000`` as the nominal dx; works on a
    # cubed sphere because all cells are within a factor of √2 of this
    # value.  Cap is opt-in via ``cfg.enforce_cfl``.
    if cfg.enforce_cfl:
        dx = grid.resolution_km * 1000.0  # scalar [m]
        coeff_cap = (
            cfg.cfl_safety * dx ** 2
            / jnp.maximum(cfg.cfl_dt_estimate, 1.0)
        )
        A_h_eff = jnp.minimum(cfg.A_h, coeff_cap)
        K_h_eff = jnp.minimum(cfg.K_h, coeff_cap)
    else:
        A_h_eff = cfg.A_h
        K_h_eff = cfg.K_h

    # Stack the (u, v) and (T, S) pairs along a trailing axis and fold
    # that into the level dim so ``laplacian_viscosity_3d`` (which uses
    # ``pad_halo_4d`` + ``divergence_3d``) runs ONCE on the thicker
    # ``(6, n, n, nlev*2)`` field.  The previous ``vmap``-over-the-pair
    # entered the operator twice and emitted two separate halo MPI
    # exchanges per call under multi-GPU sharding.

    # Velocity: zeroed on land before the Laplacian (no-slip BC).  Computed
    # UNCONDITIONALLY — ``A_h`` is a registered trainable parameter (tier-2,
    # SPEC_MODULES), so a Python ``if cfg.A_h > 0`` raises
    # TracerBoolConversionError once a traced override is spliced into the
    # config inside the loss during training.  When ``A_h == 0`` the scaled
    # Laplacian is 0, so the result is identical to the old guarded path; the
    # guard only saved a few FLOPs.  ``jnp.where`` (not ``u * mask_3d``) zeroes
    # land cells so a land-cell NaN/sentinel cannot survive as ``NaN * 0`` —
    # identical to the multiply for finite ocean values, differentiable, and
    # makes the ``A_h == 0`` result exactly zero even with NaN land sentinels.
    vel_stack = jnp.stack(
        [jnp.where(mask_3d > 0.5, u, 0.0), jnp.where(mask_3d > 0.5, v, 0.0)],
        axis=-1,
    )  # (6, n, n, nlev, 2)
    n_face, n_i, n_j, nlev_t, n_pair = vel_stack.shape
    vel_flat = vel_stack.reshape(n_face, n_i, n_j, nlev_t * n_pair)
    vel_lap_flat = laplacian_viscosity_3d(vel_flat, grid, A_h_eff)
    vel_lap = vel_lap_flat.reshape(n_face, n_i, n_j, nlev_t, n_pair)
    du_dt = vel_lap[..., 0]
    dv_dt = vel_lap[..., 1]

    # Tracers: the faces to land are closed, so no heat or salt crosses the
    # coast (a fill plus an output mask, the older form, only made the flux
    # small: 0.1-0.7 W/m2 global mean on C8).  The fill is for the centred
    # gradient of a coastal cell, which reads its land neighbour: one pass.
    # Computed unconditionally for the same AD reason as the velocity branch
    # above (``K_h`` is also a registered trainable; ``K_h == 0`` gives an
    # identical zero result).  Land cells are zeroed via ``jnp.where`` before
    # ``fill_land_cells`` so a land-cell NaN/sentinel cannot poison the
    # neighbour-average sum as ``NaN * 0``; for finite ocean values the result
    # is unchanged (land values only ever enter the fill weighted by mask = 0,
    # and ocean output cells are returned untouched).
    T_filled = fill_land_cells(jnp.where(mask_3d > 0.5, T, 0.0), mask, grid, n_passes=1)
    S_filled = fill_land_cells(jnp.where(mask_3d > 0.5, S, 0.0), mask, grid, n_passes=1)
    tr_stack = jnp.stack([T_filled, S_filled], axis=-1)  # (6, n, n, nlev, 2)
    n_face, n_i, n_j, nlev_t, n_pair = tr_stack.shape
    tr_flat = tr_stack.reshape(n_face, n_i, n_j, nlev_t * n_pair)
    h_wet = jnp.where(mask_3d > 0.5, jnp.ones_like(T) if h is None else h, 0.0)
    tr_lap = content_diffusion_3d(
        tr_flat, K_h_eff, jnp.repeat(h_wet, n_pair, axis=-1), grid,
    ).reshape(n_face, n_i, n_j, nlev_t, n_pair)
    dT_dt, dS_dt = tr_lap[..., 0], tr_lap[..., 1]

    return LateralMixingOutput(du_dt=du_dt, dv_dt=dv_dt, dT_dt=dT_dt, dS_dt=dS_dt)
