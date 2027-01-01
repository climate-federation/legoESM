"""Biharmonic lateral mixing.

Velocity: ``hyperdiffusion_3d``, zero on land (no slip).  Tracers:
``content_diffusion_3d`` twice, closed at coasts.
"""

from __future__ import annotations

import jax.numpy as jnp

from legoesm.core.operators_3d import (
    content_diffusion_3d,
    hyperdiffusion_3d,
)
from legoesm.grids.cubed_sphere import CubedSphereGrid
from legoesm.ocean.physics.lateral_mixing.config import BiharmonicConfig
from legoesm.ocean.physics.lateral_mixing.output import LateralMixingOutput

# --- compact-outer biharmonic stability (forward-Euler) ---
# The compact ∇⁴ = ∇²_compact(∇²_compact) has max eigenvalue ~1024/dx⁴ at the
# 2Δx checkerboard, so its explicit CFL bound is B·dt/dx⁴ ≤ 1/512 — 32× tighter
# than the legacy wide-outer form's ≤ 1/16 (the wide form's 2Δx null pushes its
# spectral peak to ~4Δx).  The enforce_cfl cap is divided by this factor when
# ``compact_outer`` is selected so the same ``cfl_safety`` stays sub-stable.
_COMPACT_OUTER_CFL_TIGHTENING = 32.0

__physics_contract__ = {
    "summary": (
        "Biharmonic (grad^4) scale-selective lateral mixing: -B_h*grad^4(u,v) "
        "with no-slip coastal masking and -B_h*grad^4(T,S) closed at coasts "
        "and rock, damping grid-scale variance far more strongly than the "
        "large scales."
    ),
    "inputs": {
        "u": "m/s", "v": "m/s", "T": "degC", "S": "psu",
        "mask": "1 (1=ocean, 0=land)",
        "cfg.B_h_momentum": "m^4/s", "cfg.B_h_tracer": "m^4/s",
    },
    "outputs": {
        "du_dt": "m/s^2", "dv_dt": "m/s^2", "dT_dt": "degC/s", "dS_dt": "psu/s",
    },
    "sign_convention": (
        "B_h >= 0; scale-selective hyperdiffusion (tendency ~ -B*k^4, a "
        "grid-scale sink); grad^4 = grad^2(grad^2) is a double divergence so the "
        "area integral of the diffused field is conserved (tracers via a "
        "no-flux Neumann coastal fill, momentum divergence-form with no-slip "
        "masking); horizontal only, no vertical flux."
    ),
    # Double-divergence hyperdiffusion conserves the area integral of the
    # diffused heat (energy) and salt (no-flux Neumann tracer BC). Momentum is
    # NOT conserved: no-slip coastal masking is a boundary stress sink.
    "conserves": ["energy", "salt"],
    "differentiable": True,
    "reference": (
        "Biharmonic (scale-selective) lateral mixing; Griffies et al. (2000), "
        "Griffies (2004) Fundamentals of Ocean Climate Models"
    ),
    "idealized_test": (
        "tests/ocean/unit/test_biharmonic_compact_outer.py: with compact_outer "
        "the 2Δx checkerboard is damped MAXIMALLY (~1024·B/dx⁴) while large "
        "scales are barely touched; the legacy wide outer has an exact 2Δx null. "
        "A uniform/linear field gives ~zero tendency; the cube area integral of "
        "T, S is conserved to the halo-interp limit (compact_outer no worse than "
        "the wide form)."
    ),
}


def biharmonic_lateral_mixing(
    u: jnp.ndarray,
    v: jnp.ndarray,
    T: jnp.ndarray,
    S: jnp.ndarray,
    mask: jnp.ndarray,
    grid: CubedSphereGrid,
    cfg: BiharmonicConfig,
    dt: float | None = None,
    h: jnp.ndarray | None = None,
) -> LateralMixingOutput:
    """Apply biharmonic lateral mixing.

    Parameters
    ----------
    u, v : array (6, n, n, nlev)
    T, S : array (6, n, n, nlev)
    mask : array (6, n, n)
    grid : CubedSphereGrid
    cfg : BiharmonicConfig
    dt : float, optional
        The run's timestep [s]; required when ``cfg.enforce_cfl``.
    h : array (6, n, n, nlev), optional
        Layer thickness [m], zero below the sea floor; default: equal layers.

    Returns
    -------
    LateralMixingOutput
    """
    mask_3d = mask[..., jnp.newaxis]
    z = jnp.zeros_like(u)

    # Optional CFL cap on the explicit biharmonic: B·dt/dx⁴ ≤
    # cfl_safety·(1/16) for the wide outer stencil, or ·(1/512) for the
    # compact outer stencil (32× tighter — see the module constant).
    # Uses ``grid.resolution_km·1000`` as the nominal dx; works on a
    # cubed sphere because all cells are within a factor of √2 of this
    # value.  ``dt`` is the run's actual timestep.
    if cfg.enforce_cfl:
        if dt is None:
            raise ValueError(
                "BiharmonicConfig.enforce_cfl=True needs the run's timestep: "
                "pass dt to biharmonic_lateral_mixing / the ocean physics_fn "
                "(or set enforce_cfl=False explicitly).")
        dx = grid.resolution_km * 1000.0
        cfl_denom = (
            _COMPACT_OUTER_CFL_TIGHTENING if cfg.compact_outer else 1.0
        )
        coeff_cap = (
            cfg.cfl_safety * dx ** 4
            / (cfl_denom * jnp.maximum(dt, 1.0))
        )
        B_mom_eff = jnp.minimum(cfg.B_h_momentum, coeff_cap)
        B_tr_eff = jnp.minimum(cfg.B_h_tracer, coeff_cap)
    else:
        B_mom_eff = cfg.B_h_momentum
        B_tr_eff = cfg.B_h_tracer

    # Stack the (u, v) and (T, S) pairs along a trailing axis and fold
    # that into the level dim so ``hyperdiffusion_3d`` (∇⁴ = ∇²∇², two
    # ``pad_halo_4d`` halos per call) runs ONCE on the thicker
    # ``(6, n, n, nlev*2)`` field instead of being called twice in a
    # row.  Halves the halo MPI cost of biharmonic mixing under
    # multi-GPU sharding.
    du_dt = z
    dv_dt = z
    if cfg.B_h_momentum > 0:
        vel_stack = jnp.stack(
            [u * mask_3d, v * mask_3d], axis=-1,
        )  # (6, n, n, nlev, 2)
        n_face, n_i, n_j, nlev_t, n_pair = vel_stack.shape
        vel_flat = vel_stack.reshape(n_face, n_i, n_j, nlev_t * n_pair)
        vel_hyper = hyperdiffusion_3d(
            vel_flat, grid, B_mom_eff, compact_outer=cfg.compact_outer,
        )
        vel_hyper = vel_hyper.reshape(n_face, n_i, n_j, nlev_t, n_pair)
        du_dt = vel_hyper[..., 0]
        dv_dt = vel_hyper[..., 1]

    # Tracers: both steps move content between layers, none into land or rock,
    # so heat and salt are conserved and what is stored there is never read.
    dT_dt = z
    dS_dt = z
    if cfg.B_h_tracer > 0:
        h_wet = jnp.where(mask_3d > 0.5, jnp.ones_like(T) if h is None else h, 0.0)
        tr_stack = jnp.stack([jnp.where(h_wet > 0.0, q, 0.0) for q in (T, S)], axis=-1)
        n_face, n_i, n_j, nlev_t, n_pair = tr_stack.shape
        tr_flat = tr_stack.reshape(n_face, n_i, n_j, nlev_t * n_pair)
        h_pair = jnp.repeat(h_wet, n_pair, axis=-1)
        tr_hyper = content_diffusion_3d(
            content_diffusion_3d(tr_flat, 1.0, h_pair, grid, compact=True),
            -B_tr_eff, h_pair, grid, compact=cfg.compact_outer,
        ).reshape(n_face, n_i, n_j, nlev_t, n_pair)
        dT_dt, dS_dt = tr_hyper[..., 0], tr_hyper[..., 1]

    return LateralMixingOutput(du_dt=du_dt, dv_dt=dv_dt, dT_dt=dT_dt, dS_dt=dS_dt)
