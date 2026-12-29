"""Split-explicit time integrator for non-hydrostatic dynamics.

Uses SSP-RK3 for slow modes (advection, Coriolis, diffusion) with
forward-backward acoustic substeps for fast modes (sound and gravity waves).

Within each RK3 stage:
1. Compute slow tendencies once (advection, Coriolis, diffusion)
2. Run N_s acoustic substeps via jax.lax.fori_loop:
   a. Forward: update momentum using the pressure gradient + buoyancy
   b. Backward: update rho', theta' using divergence

Which terms are fast is each core's choice.  The MPAS core steps the
horizontal pressure force and mass divergence inside the acoustic loop.
Keeping them on the RK stage while the vertical terms are substepped is NOT
neutral: it amplifies noise in a resting atmosphere (measured in the MPAS
core before the change; the spectral core steps them inside too unless
``substep_horizontal_acoustic=False``).

References
----------
- Klemp, Skamarock & Dudhia (2007): An Upper Gravity-Wave Absorbing Layer
  for NWP Applications. Mon. Wea. Rev.
- Skamarock & Klemp (2008): A Time-Split Nonhydrostatic Atmospheric Model
  for Weather Research and Forecasting Applications.
"""

from __future__ import annotations

from typing import Callable, NamedTuple, TypeVar

import jax

from legoesm.timestepping.pytree_ops import pytree_axpy as _pytree_axpy
from legoesm.timestepping.pytree_ops import pytree_linear_combination as _pytree_linear_combination

State = TypeVar("State")


class TracerMassHooks(NamedTuple):
    """Conservative tracer transport for :func:`split_explicit_step` (#2641).

    Tracers are moved once per RK stage, after the acoustic substeps, with
    the stage's own mass flux (MPAS-A / WRF), and RK blends act on
    ``rho*q``. ``acoustic_update_fn`` may then return ``(state, aux)``;
    ``finish_stage(base, eval_state, state_slow, acoustic_out, slow_tend,
    dt_eff)`` returns the stage state with conservatively updated tracers.
    ``density(state)`` broadcasts against ``tracers(state)[..., 0]``.

    For projected representations, supply both ``mass(state)`` and
    ``with_mass(state, mass)`` to blend independently carried mass coefficients
    instead. Recovery must not re-encode that mass from projected public q.
    The original density/tracer callbacks are unused by blends in this mode;
    omitted optional callbacks retain the original grid-space arithmetic.

    ``acoustic_eval_state=True`` also passes ``eval_state=`` to
    ``acoustic_update_fn``, for transport done inside the acoustic loop.
    """

    density: Callable
    tracers: Callable
    with_tracers: Callable
    finish_stage: Callable
    mass: Callable | None = None
    with_mass: Callable | None = None
    acoustic_eval_state: bool = False


class SplitExplicitConfig(NamedTuple):
    """Configuration for split-explicit time integration."""
    n_substeps: int = 6
    outer_integrator: str = "ssp_rk3"  # "ssp_rk3" | "ssp_rk34"/"ssp34" | "ssp_rk54"/"ssp45" | "ws_rk3"
    # fp32-storage-safe SSP-RK3: stage combinations in increment form
    # x + b*(y - x) (tracers too, as rho*q under conservative transport), so
    # small increments are not rounded away against the stored value. Equal
    # in exact arithmetic.
    rounding_safe_combinations: bool = False
    # The acoustic loop applies the slow tendency every substep (MPAS-A
    # ``atm_advance_acoustic_step``, WRF): ``acoustic_update_fn`` receives
    # the UNFORCED stage state and must add ``dt_substep * slow_tend`` in
    # each substep.  False (default) adds ``dt_stage * slow_tend`` once
    # before the substeps.  Opt-in, for an acoustic function that supports it.
    slow_in_acoustic: bool = False


_RK3_WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0)
_RK34_WEIGHTS = (1.0 / 6.0, 1.0 / 6.0, 1.0 / 6.0, 0.5)
#: Weight of each stage's slow tendency in the full step (the RK ``b_i``).
STAGE_WEIGHTS = {"ssp_rk3": _RK3_WEIGHTS, "ssp3": _RK3_WEIGHTS, "rk3": _RK3_WEIGHTS,
                 "ssp_rk34": _RK34_WEIGHTS, "ssp34": _RK34_WEIGHTS,
                 "rk34": _RK34_WEIGHTS,
                 # Wicker-Skamarock RK3: only the last stage's tendency is kept
                 "ws_rk3": (0.0, 0.0, 1.0)}


def select_n_outer_split(
    dt_outer: float,
    dx: float,
    max_wind_safe: float = 300.0,
    cfl_safe: float = 0.4,
) -> int:
    """Trace-time FV3-style outer-subcycle count from a conservative
    max-wind estimate.

    FV3's atmospheric solver picks ``n_split`` once at startup from a
    conservative max wind (the worst-case advective velocity expected
    over the run, not the instantaneous max). The chosen integer
    is then used for the entire run as a STATIC Python int — no
    while-loop, no traced control flow, no XLA retrace, fully
    reverse-differentiable through ``eqx.filter_value_and_grad``
    because the integer is a compile-time constant from JAX's
    perspective.

    This is the scan-friendly alternative to mid-run dt-shrinkage
    (iter-228 ``--adaptive-dt`` stub): instead of monitoring
    Ca_adv post-step and halving dt on violation (which requires
    a while-loop refactor + breaks the fori_loop), we pick a
    sufficiently-large static n_split upfront that covers the
    worst-case wind we expect.

    Parameters
    ----------
    dt_outer : float
        User-requested outer time step [s] (e.g. 20.0 for iter-183).
    dx : float
        Grid spacing [m] (e.g. 2000.0 for iter-183).
    max_wind_safe : float, default 300.0
        Conservative upper bound on max|w| or max|u| over the run
        [m/s]. iter-223 F11 cascade hit max|w|=225 m/s before NaN;
        300 m/s adds a 33% safety margin.
    cfl_safe : float, default 0.4
        Target advective CFL (dimensionless). 0.4 is the standard
        SK08 / FV3 conservative target (advective CFL=1 is the
        formal stability limit; 0.4 gives 2.5× margin for
        accuracy).

    Returns
    -------
    n_split : int
        Number of inner sub-steps to run per outer step. Always
        ``>= 1``. The inner step size is ``dt_outer / n_split``.

    Examples
    --------
    iter-183 production (dt=20, dx=2000):
        select_n_outer_split(20.0, 2000.0) = ceil(20·300/(0.4·2000))
        = ceil(7.5) = 8

    Steady plateau iter-183 (max|w| < 0.05 m/s):
        select_n_outer_split(20.0, 2000.0, max_wind_safe=1.0) = 1
        (the user knows the wind ceiling, opts down)

    LES dx=500 m, dt=0.5 s, F11-cascade ceiling:
        select_n_outer_split(0.5, 500.0) = ceil(0.5·300/(0.4·500))
        = ceil(0.75) = 1

    Notes
    -----
    The output is a Python ``int``, NOT a ``jnp.array``: callers
    must use it as a static argument (e.g. ``range(n_split)`` in
    Python or ``static_argnums`` in JIT). Passing it as a traced
    int forces a retrace per call.

    Reference: SHiELD / FV3 atmos_top.F90 ``n_split`` calc;
    Skamarock & Klemp 2008 split-explicit CFL discussion.
    """
    if dt_outer <= 0.0:
        raise ValueError(
            f"select_n_outer_split: dt_outer={dt_outer} must be > 0."
        )
    if dx <= 0.0:
        raise ValueError(
            f"select_n_outer_split: dx={dx} must be > 0."
        )
    if max_wind_safe <= 0.0:
        raise ValueError(
            f"select_n_outer_split: max_wind_safe={max_wind_safe} "
            f"must be > 0."
        )
    if not (0.0 < cfl_safe <= 1.0):
        raise ValueError(
            f"select_n_outer_split: cfl_safe={cfl_safe} must be in "
            f"(0, 1]."
        )
    import math
    raw = dt_outer * max_wind_safe / (cfl_safe * dx)
    return max(1, int(math.ceil(raw)))


def select_dt(
    dx: float,
    max_wind_safe: float = 30.0,
    cfl_safe: float = 0.8,
    dt_cap: float = 1.0e30,
) -> float:
    """Trace-time STATIC CFL time step ``dt = cfl_safe·dx / max_wind_safe`` for a
    single-rate integrator (e.g. the incompressible spectral LES core, which has no
    acoustic substep so the only constraint is the advective CFL).

    This is the differentiable / scan-friendly counterpart of
    :func:`select_n_outer_split`: like FV3's ``n_split`` it is chosen ONCE at
    startup from a CONSERVATIVE max wind (a Python float, a compile-time constant
    from JAX's perspective), NOT a per-step ``float(dt)`` re-pin. Mid-run adaptive
    dt-shrinkage is deliberately avoided here because it requires host
    synchronisation every step and breaks ``lax.scan`` / reverse-mode AD through a
    segment (see the ``--adaptive-dt`` discussion in :func:`select_n_outer_split`).
    SSP-RK3's linear-advection stability limit is ≈1.7; ``cfl_safe≈0.8`` keeps a
    ~2× margin.

    Parameters
    ----------
    dx : float
        Grid spacing [m].
    max_wind_safe : float, default 30.0
        Conservative upper bound on the max resolved speed over the run [m/s].
    cfl_safe : float, default 0.8
        Target advective CFL (0 < cfl ≤ 1.7 for RK3; use ≤1.0 with margin).
    dt_cap : float, default 1e30
        Hard upper bound on the returned dt [s] (e.g. an output-cadence limit).

    Returns
    -------
    dt : float
        Static time step [s]; a Python float (use as a compile-time constant).
    """
    if dx <= 0.0:
        raise ValueError(f"select_dt: dx={dx} must be > 0.")
    if max_wind_safe <= 0.0:
        raise ValueError(f"select_dt: max_wind_safe={max_wind_safe} must be > 0.")
    if not (0.0 < cfl_safe <= 1.7):
        raise ValueError(f"select_dt: cfl_safe={cfl_safe} must be in (0, 1.7].")
    return min(cfl_safe * dx / max_wind_safe, dt_cap)


def split_explicit_step(
    state: State,
    slow_tendency_fn: Callable[[State], State],
    acoustic_update_fn: Callable,
    dt: float,
    config: SplitExplicitConfig,
    tracer_mass: TracerMassHooks | None = None,
) -> State:
    """One full time step: RK3 outer + forward-backward acoustic inner.

    Parameters
    ----------
    state : pytree
        Current NonHydrostaticState.
    slow_tendency_fn : callable
        Computes slow tendencies: state -> tendencies (same pytree).
        Called once per RK stage. Updates u, v, tracers, and slow
        contributions to w, theta', rho'.
    acoustic_update_fn : callable
        Performs acoustic substeps on the fast variables (w, theta', rho').
        Signature: (state, slow_tend, dt_substep, n_substeps, config) -> state.
    dt : float
        Full time step [seconds].
    config : SplitExplicitConfig
        Substep configuration.
    tracer_mass : TracerMassHooks, optional
        Conservative tracer transport; ``None`` keeps the tracers on the
        slow tendency like every other field.

    Returns
    -------
    state : pytree
        State after one time step.
    """
    integrator = config.outer_integrator.lower()
    if config.rounding_safe_combinations and integrator not in ("ssp_rk3", "ssp3", "rk3"):
        raise ValueError(
            "rounding_safe_combinations is implemented for ssp_rk3 only; "
            f"got outer_integrator={config.outer_integrator!r}.")
    if integrator in ("ssp_rk3", "ssp3", "rk3"):
        return _split_explicit_ssp_rk3(
            state, slow_tendency_fn, acoustic_update_fn, dt, config,
            tracer_mass,
        )
    if integrator == "ws_rk3":
        return _split_explicit_ws_rk3(
            state, slow_tendency_fn, acoustic_update_fn, dt, config,
            tracer_mass,
        )
    if integrator in ("ssp_rk34", "ssp34", "rk34"):
        return _split_explicit_ssp_rk34(
            state, slow_tendency_fn, acoustic_update_fn, dt, config,
            tracer_mass,
        )
    if integrator in ("ssp_rk54", "ssp54", "ssp45", "rk54"):
        if tracer_mass is not None:
            # Stage 5 applies two evaluation states' tendencies under one
            # acoustic run, so no single stage mass flux carries the tracers.
            raise ValueError(
                "Conservative tracer transport supports ssp_rk3 and ssp_rk34; "
                f"outer_integrator={config.outer_integrator!r} mixes two "
                "evaluation states in one acoustic stage."
            )
        return _split_explicit_ssp_rk54(
            state, slow_tendency_fn, acoustic_update_fn, dt, config,
        )
    raise ValueError(f"Unsupported outer_integrator={config.outer_integrator!r}")


def _split_explicit_ssp_rk3(
    state: State,
    slow_tendency_fn: Callable[[State], State],
    acoustic_update_fn: Callable,
    dt: float,
    config: SplitExplicitConfig,
    tracer_mass: TracerMassHooks | None = None,
) -> State:
    """SSP-RK3 outer integrator with acoustic substeps at each stage."""
    # Stage 1: k1 = state + dt * F(state) + acoustic_update
    tend_0 = slow_tendency_fn(state)
    k1 = _rk_stage_with_acoustics(
        state, tend_0, dt, 1.0, acoustic_update_fn, config,
        state, tracer_mass,
    )

    # Stage 2: k2 = 3/4 * state + 1/4 * (k1 + dt * F(k1) + acoustic)
    tend_1 = slow_tendency_fn(k1)
    k1_stepped = _rk_stage_with_acoustics(
        k1, tend_1, dt, 1.0, acoustic_update_fn, config, k1, tracer_mass,
    )
    k2 = _blend(state, k1_stepped, 0.75, 0.25, tracer_mass,
               config.rounding_safe_combinations)

    # Stage 3: k3 = 1/3 * state + 2/3 * (k2 + dt * F(k2) + acoustic)
    tend_2 = slow_tendency_fn(k2)
    k2_stepped = _rk_stage_with_acoustics(
        k2, tend_2, dt, 1.0, acoustic_update_fn, config, k2, tracer_mass,
    )
    return _blend(state, k2_stepped, 1.0 / 3.0, 2.0 / 3.0, tracer_mass,
                  config.rounding_safe_combinations)


def _split_explicit_ws_rk3(
    state: State,
    slow_tendency_fn: Callable[[State], State],
    acoustic_update_fn: Callable,
    dt: float,
    config: SplitExplicitConfig,
    tracer_mass: TracerMassHooks | None = None,
) -> State:
    """Wicker-Skamarock (2002) time-split RK3, the MPAS-A ``atm_srk3`` and
    WRF scheme: every stage starts from ``state`` (time n) and integrates
    the fast terms over dt/3, dt/2, dt with the slow tendency of the
    previous stage; no stage blends.

    With the acoustic substeps in each stage the SSP-RK3 Shu-Osher blends
    are third order only if each stage is a forward-Euler step; a stage
    that integrates fast terms is not, and the blend leaves a first-order
    (in dt, independent of the substep count) error that dissipates the
    fast-mode energy.  These stages have no blend; with the slow tendency
    applied in every substep (``slow_in_acoustic``) that first-order term
    is gone.  What is left is the scheme's own slow-fast splitting error
    (higher order in dt) and the substep error; on the dry TC1 gate deck
    the energy error then falls with the substep length.

    The substep is ``dt / n_substeps`` in every stage (stage k takes
    ``n_substeps * beta_k`` substeps), so ``n_substeps`` must be a multiple
    of 6.  KNOWN DIFFERENCE to MPAS-A: MPAS-A takes ONE dt/3 substep in
    stage 1, which needs its implicit vertical acoustics; these acoustic
    loops are explicit, so stage 1 keeps the dt / n_substeps substep.
    """
    n = config.n_substeps
    if type(n) is not int or n <= 0 or n % 6:
        raise ValueError(
            f"ws_rk3 needs a positive n_substeps divisible by 6 (one substep length in "
            f"the dt/3, dt/2, dt stages), got {n}")
    stage_in = state
    for beta, k in ((1.0 / 3.0, n // 3), (0.5, n // 2), (1.0, n)):
        tend = slow_tendency_fn(stage_in)
        stage_in = _rk_stage_with_acoustics(
            state, tend, dt, beta, acoustic_update_fn,
            config._replace(n_substeps=k), stage_in, tracer_mass,
        )
    return stage_in


def _increment_combination(x, y, b):
    """``x + b*(y - x)``: equals ``(1-b)*x + b*y``, rounding only the increment."""
    return jax.tree.map(lambda xi, yi: xi + b * (yi - xi), x, y)


def _split_explicit_ssp_rk54(
    state: State,
    slow_tendency_fn: Callable[[State], State],
    acoustic_update_fn: Callable,
    dt: float,
    config: SplitExplicitConfig,
) -> State:
    """SSP-RK(5,4) outer integrator with acoustic substeps at each stage."""
    # Coefficients from Spiteri & Ruuth (2002), same as ssp_rk54_step.
    a20, a21 = 0.444370493651235, 0.555629506348765
    a30, a32 = 0.620101851488403, 0.379898148511597
    a40, a43 = 0.178079954393132, 0.821920045606868
    a52, a53, a54 = 0.517231671970585, 0.096059710526147, 0.386708617503269
    b10 = 0.391752226571890
    b21 = 0.368410593050371
    b32 = 0.251891774271694
    b43 = 0.544974750228521
    b53 = 0.063692468666290
    b54 = 0.226007483236906

    # Stage 1
    f0 = slow_tendency_fn(state)
    u1 = _rk_stage_with_acoustics(
        state, f0, dt, b10, acoustic_update_fn, config,
    )

    # Stage 2
    f1 = slow_tendency_fn(u1)
    u2_base = _pytree_linear_combination(state, u1, a20, a21)
    u2 = _rk_stage_with_acoustics(
        u2_base, f1, dt, b21, acoustic_update_fn, config,
    )

    # Stage 3
    f2 = slow_tendency_fn(u2)
    u3_base = _pytree_linear_combination(state, u2, a30, a32)
    u3 = _rk_stage_with_acoustics(
        u3_base, f2, dt, b32, acoustic_update_fn, config,
    )

    # Stage 4
    f3 = slow_tendency_fn(u3)
    u4_base = _pytree_linear_combination(state, u3, a40, a43)
    u4 = _rk_stage_with_acoustics(
        u4_base, f3, dt, b43, acoustic_update_fn, config,
    )

    # Stage 5
    f4 = slow_tendency_fn(u4)
    u5_base = jax.tree.map(
        lambda s2, s3, s4: a52 * s2 + a53 * s3 + a54 * s4,
        u2, u3, u4,
    )
    f54 = jax.tree.map(lambda ff3, ff4: b53 * ff3 + b54 * ff4, f3, f4)
    return _rk_stage_with_acoustics(
        u5_base, f54, dt, 1.0, acoustic_update_fn, config,
    )


def _split_explicit_ssp_rk34(
    state: State,
    slow_tendency_fn: Callable[[State], State],
    acoustic_update_fn: Callable,
    dt: float,
    config: SplitExplicitConfig,
    tracer_mass: TracerMassHooks | None = None,
) -> State:
    """SSP-RK(4,3) outer integrator with acoustic substeps at each stage."""
    # Stage 1: u1 = u0 + 1/2 dt F(u0)
    f0 = slow_tendency_fn(state)
    u1 = _rk_stage_with_acoustics(
        state, f0, dt, 0.5, acoustic_update_fn, config, state, tracer_mass,
    )

    # Stage 2: u2 = u1 + 1/2 dt F(u1)
    f1 = slow_tendency_fn(u1)
    u2 = _rk_stage_with_acoustics(
        u1, f1, dt, 0.5, acoustic_update_fn, config, u1, tracer_mass,
    )

    # Stage 3: u3 = 2/3 u0 + 1/3 u2 + 1/6 dt F(u2)
    f2 = slow_tendency_fn(u2)
    u3_base = _blend(state, u2, 2.0 / 3.0, 1.0 / 3.0, tracer_mass)
    u3 = _rk_stage_with_acoustics(
        u3_base, f2, dt, 1.0 / 6.0, acoustic_update_fn, config,
        u2, tracer_mass,
    )

    # Stage 4: u4 = u3 + 1/2 dt F(u3)
    f3 = slow_tendency_fn(u3)
    return _rk_stage_with_acoustics(
        u3, f3, dt, 0.5, acoustic_update_fn, config, u3, tracer_mass,
    )


def _blend(x, y, a, b, tracer_mass, increment=False):
    """``a*x + b*y``; with ``tracer_mass`` the tracers blend as ``rho*q``.

    ``increment`` (``rounding_safe_combinations``, needs ``a + b == 1``):
    ``x + b*(y - x)``, which rounds only the increment in low-precision
    storage; equal to ``a*x + b*y`` in exact arithmetic.
    """
    if increment:
        if abs(a + b - 1.0) > 1e-12:
            raise ValueError(f"increment-form blend needs a + b == 1, got {a} + {b}")
        out = _increment_combination(x, y, b)
    else:
        out = _pytree_linear_combination(x, y, a, b)
    if tracer_mass is None:
        return out
    tm = tracer_mass
    if tm.mass is not None:
        mx, my = tm.mass(x), tm.mass(y)
        mq = mx + b * (my - mx) if increment else a * mx + b * my
        return tm.with_mass(out, mq)
    if increment:
        mx = tm.density(x)[..., None] * tm.tracers(x)
        my = tm.density(y)[..., None] * tm.tracers(y)
        mq = mx + b * (my - mx)
    else:
        mq = (a * tm.density(x)[..., None] * tm.tracers(x)
              + b * tm.density(y)[..., None] * tm.tracers(y))
    return tm.with_tracers(out, mq / tm.density(out)[..., None])


def _rk_stage_with_acoustics(
    state, slow_tend, dt, weight, acoustic_update_fn, config,
    eval_state=None, tracer_mass=None,
):
    """Apply slow tendency to u/v/tracers, then run acoustic substeps.

    With ``tracer_mass`` the tracers are then re-transported from ``state``
    by ``finish_stage`` with the stage mass flux; ``eval_state`` is the
    state the slow tendency was evaluated at.
    """
    # First, apply the slow tendency update to the full state
    state_slow = _pytree_axpy(state, slow_tend, dt * weight)

    # Then run acoustic substeps to update w, theta', rho'; with
    # ``slow_in_acoustic`` they add the slow tendency themselves, and
    # ``state_slow`` (the same total increment) is only the tracer
    # bookkeeping's pre-acoustic state.
    dt_substep = dt * weight / config.n_substeps
    extra = ({"eval_state": eval_state}
             if tracer_mass is not None and tracer_mass.acoustic_eval_state else {})
    state_out = acoustic_update_fn(
        state if config.slow_in_acoustic else state_slow, slow_tend,
        dt_substep, config.n_substeps, config, **extra,
    )
    if tracer_mass is None:
        return state_out
    return tracer_mass.finish_stage(
        state, eval_state, state_slow, state_out, slow_tend, dt * weight,
    )


