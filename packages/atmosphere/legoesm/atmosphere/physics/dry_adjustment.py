"""CAM6 dry adiabatic adjustment of the top model layers (``dadadj``).

ORACLE.  CAM ``cam_cesm2_1_rel_60`` ``src/physics/cam/dadadj.F90``
(``dadadj_calc``, called first in ``tphysbc`` through ``dadadj_cam.F90`` with
the namelist defaults ``nlvdry = 3``, ``niter = 15``); the fixture is written
by the JAX translation ``cesm_jax/cam/physics/dadadj.py`` (CESM 2.2.2, the
same routine) with this model's ``kappa``.

For each of the top ``n_layers`` layer pairs ``(k, k+1)`` (top first) CAM
tests ``T[k+1] - T[k] >= c1*(T[k] + T[k+1]) + eps*(pmid[k+1] - pmid[k])``
(lapse rate steeper than dry adiabatic) and, where it holds, replaces the pair
by the neutral profile with the same ``pdel``-weighted temperature and sets
both vapours to their mass-weighted mean.  Up to ``niter`` sweeps at
``eps = 2e-5 K/Pa``, then again at ``4e-5`` and ``8e-5`` if not converged.

Conserves, pair by pair and to round-off: ``sum(T*dp)`` (dry enthalpy
``c_pd*T*dp/g``) and ``sum(q*dp)`` (vapour mass).

RULE 5.  The test acts on traced temperature, so the pair is BLENDED towards
its adjusted values with a C1 one-sided weight of the excess
``x = lhs - rhs`` [K]: 0 for ``x <= 0`` (a stable column is returned bitwise
unchanged), a cubic ramp over ``0 < x < gate_width_K``, 1 above.  The blend is
linear, so both budgets close for any width.  ``gate_width_K = 0`` is CAM's
``>=`` test.  All ``3*niter`` sweeps always run: a converged column is a no-op
at the same or a larger ``eps``, so the hard limit equals CAM's early exit.

KNOWN DIFFERENCES from CAM.
* Smooth default: a pair whose excess stays inside the ramp is only partly
  adjusted (the residual excess is below ``gate_width_K``); per-case sizes are
  pinned in ``tests/atmosphere/test_dry_adjustment.py``.
* CAM aborts the run when a column has not converged after ``3*niter``
  sweeps and leaves the columns after it unadjusted; here every column gets
  the full sweeps; the kernel returns a per-column not-converged mask and
  the physics module sets those columns' vapour to NaN, so the model's
  non-finite check stops the run (CAM's abort; vote C/C/C).  The mask flags a pair still
  unstable by ``gate_width_K`` or more at the last criterion AFTER the last
  sweep.  CAM's flag asks for one full sweep without any adjustment, so it
  also flags a column whose last adjustment fell in sweep ``3*niter``.
* CAM's ``dodad`` pre-test uses ``>`` on a slightly looser inequality than
  the sweep's ``>=``; it only pre-selects columns, the sweep's test decides.
* Constant ``kappa`` (CAM's ``cappav`` is constant outside WACCM-X).
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax

from legoesm import constants
from legoesm.core.smooth import smoothstep_cubic, validate_smoothing_width

__physics_contract__ = {
    "summary": (
        "CAM6 dadadj: dry adiabatic adjustment of the top model layers "
        "(temperature to neutral, vapour mixed) where the lapse rate is "
        "super-adiabatic."
    ),
    "inputs": {"T": "K", "q_v": "kg/kg", "p_full": "Pa", "p_half": "Pa"},
    "outputs": {"T": "K (adjusted)", "q_v": "kg/kg (adjusted)"},
    "sign_convention": (
        "top-first levels; an adjusted pair is warmed above and cooled below "
        "(k = upper layer gains, k+1 loses); no surface or top fluxes."
    ),
    "conserves": ["energy", "moisture"],
    "differentiable": True,
    "reference": "CAM cam_cesm2_1_rel_60 src/physics/cam/dadadj.F90 (GFDL-style adjustment).",
    "idealized_test": (
        "tests/atmosphere/test_dry_adjustment.py: matches the reference at the "
        "hard limit; budgets close to round-off at the smooth default."
    ),
}

__param_spec__ = {
    "DryAdjustmentConfig": {
        "scheme_key": "atm.dry_adjustment.DryAdjustmentConfig",
        "excluded": {
            "gate_width_K": "numerics: RULE 5 width of the instability test, 0 = CAM's hard test",
        },
        "params": {},
    },
}

# --- dadadj.F90 / dadadj_cam.F90 namelist defaults ---
_NITER = 15                          # sweeps per convergence criterion (dadadj_niter)
_ZEPS_K_PA = (2.0e-5, 4.0e-5, 8.0e-5)  # zeps, doubled while <= 1e-4 (dadadj.F90)


class DryAdjustmentConfig(NamedTuple):
    # --- lane (make_dry_adjustment_physics) ---
    enabled: bool = False
    # --- CAM namelist (dadadj_nlvdry) ---
    n_layers: int = 3
    # --- numerics (RULE 5) ---
    gate_width_K: float = 0.1


def dry_adiabatic_adjustment(T, q_v, p_full, p_half, cfg: DryAdjustmentConfig = DryAdjustmentConfig()):
    """CAM ``dadadj_calc`` on ``(ncol, nlev)`` top-first columns; returns the
    adjusted ``(T, q_v)`` and the ``(ncol,)`` bool not-converged mask (still
    unstable after the last sweep).  ``sum(T*dp)`` and ``sum(q_v*dp)`` are
    unchanged."""
    validate_smoothing_width("gate_width_K", cfg.gate_width_K)
    n = cfg.n_layers
    if not (isinstance(n, int) and 1 <= n < T.shape[1]):
        raise ValueError(f"dry adjustment: n_layers must be an int in [1, nlev), got {n!r}")
    up, lo = slice(0, n), slice(1, n + 1)            # layer k and k+1 of each pair
    dp = (p_half[:, 1:] - p_half[:, :-1])[:, : n + 1]
    dpmid = p_full[:, lo] - p_full[:, up]
    c1 = constants.kappa * 0.5 * dpmid / p_half[:, lo]
    c2 = (1.0 - c1) / (1.0 + c1)
    rden = 1.0 / (dp[:, up] * c2 + dp[:, lo])
    c3, c4 = rden * dp[:, up], rden * dp[:, lo]
    qw = dp[:, lo] / (dp[:, lo] + dp[:, up])         # weight of layer k+1 in the vapour mean

    def excess_of(t, k, eps):
        return (t[k + 1] - t[k]) - (c1[:, k] * (t[k] + t[k + 1]) + eps * dpmid[:, k])

    def sweep(carry, eps):
        t, q = carry                                  # (n+1, ncol)
        for k in range(n):
            excess = excess_of(t, k, eps)
            if cfg.gate_width_K == 0.0:
                w = (excess >= 0.0).astype(t.dtype)
            else:
                w = smoothstep_cubic(excess / cfg.gate_width_K)
            t_lo = t[k] * c3[:, k] + t[k + 1] * c4[:, k]
            q_mean = qw[:, k] * q[k + 1] + (1.0 - qw[:, k]) * q[k]
            t = t.at[k + 1].add(w * (t_lo - t[k + 1])).at[k].add(w * (c2[:, k] * t_lo - t[k]))
            q = q.at[k + 1].add(w * (q_mean - q[k + 1])).at[k].add(w * (q_mean - q[k]))
        return (t, q), None

    eps_all = jnp.repeat(jnp.asarray(_ZEPS_K_PA, T.dtype), _NITER)
    (t, q), _ = lax.scan(sweep, (T[:, : n + 1].T, q_v[:, : n + 1].T), eps_all)
    left = jnp.stack([excess_of(t, k, eps_all[-1]) for k in range(n)])
    not_converged = jnp.any(left >= cfg.gate_width_K, axis=0)
    return T.at[:, : n + 1].set(t.T), q_v.at[:, : n + 1].set(q.T), not_converged


def make_dry_adjustment_physics(cfg: DryAdjustmentConfig, dt: float):
    """MPAS-lane physics module: the adjustment as temperature and vapour
    tendencies over ``dt`` (CAM ``ptend%s = (T_new - T)/dt*cpair``,
    ``ptend%q``), applied first in the physics sequence (CAM ``tphysbc``)."""
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticTendencies

    def physics_fn(state, mesh, sigma_coord):
        T = state.T.data
        q_v = state.tracers["q_v"].data
        p_s = state.p_s.data
        p_full = sigma_coord.pressure_at_full(p_s).reshape(T.shape)
        p_half = sigma_coord.pressure_at_half(p_s).reshape(T.shape[0], T.shape[1] + 1)
        T_new, q_new, bad = dry_adiabatic_adjustment(T, q_v, p_full, p_half, cfg)
        # CAM endruns here (dadadj_cam.F90).  A jitted step cannot raise, so the
        # failing columns' vapour goes NaN and the model's per-step non-finite
        # check stops the run with the pre-step state dumped (vote C/C/C).
        q_new = jnp.where(bad[:, None], jnp.nan, q_new)
        lax.cond(jnp.any(bad), lambda: jax.debug.print(
            "cam_dry_adjustment: {n} column(s) not converged after all sweeps "
            "(CAM aborts here); their q_v is set to NaN", n=jnp.sum(bad)), lambda: None)
        zero = jnp.zeros_like
        return HydrostaticTendencies(
            du_dt=state.u.replace(data=zero(state.u.data), name="du_dt_dadadj"),
            dv_dt=(None if state.v is None
                   else state.v.replace(data=zero(state.v.data), name="dv_dt_dadadj")),
            dT_dt=state.T.replace(data=(T_new - T) / dt, name="dT_dt_dadadj"),
            dp_s_dt=state.p_s.replace(data=zero(p_s), name="dp_s_dt_dadadj"),
            dphis_dt=state.phis.replace(data=zero(state.phis.data), name="dphis_dt_dadadj"),
            tracer_tendencies={"q_v": Field(data=(q_new - q_v) / dt, name="dq_v_dt_dadadj",
                                            dims=state.T.dims, units="kg/kg/s")},
        )

    physics_fn.reset_state = lambda: None
    return physics_fn
