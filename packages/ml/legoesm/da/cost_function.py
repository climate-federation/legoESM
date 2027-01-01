"""4D-Var cost functions J(x) = J_b + J_o.

Two cost builders share one rollout core:
- :func:`build_cost_fn` — STATE inversion: the control vector is the initial
  state; recover the initial condition.
- :func:`build_flux_cost_fn` — BOUNDARY / SURFACE-FLUX inversion: the control
  vector is a time-varying surface forcing; the initial state is fixed and the
  forcing that best fits the observations is recovered.
- :func:`build_weak_constraint_cost_fn` — WEAK-CONSTRAINT state inversion: the
  initial state plus one model-error increment per later sub-window.

All are pure functions of the control vector, differentiable by jax.grad, and
share :func:`_obs_cost_rollout` so the adjoint-memory schedules and all
dtype/observation-order/lax.cond guarantees are identical.

Uncertain model PARAMETERS are estimated with the state by the same builders:
see :func:`legoesm.da.control_vector.augment_state`; :func:`assert_params_active` tells
an estimate from the first guess of a parameter that nothing reads.

Increments do not conserve heat, salt or volume.  :func:`analysis_injection`
(the jump from background to analysis) and :func:`model_error_injections` (the
model-error increments) report what they add, an explicit source term of the budget.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
from legoesm.da.control_vector import (
    apply_forcing_slice,
    control_to_forcing_series,
    control_to_state,
    state_to_control,
)
from legoesm.training.checkpoint_schedule import (
    VALID_STORAGE,
    checkpointed_loop,
    offload_policy,
)
from legoesm.training.inert_params import assert_no_inert


def _resolve_and_validate_dispatch(
    checkpoint, checkpoint_schedule, storage, observations, n_steps
):
    """Resolve the effective schedule and validate schedule/storage/obs eagerly.

    Shared by both cost builders so a typo or out-of-window observation fails at
    build time (before tracing), regardless of which inversion is used.
    """
    if checkpoint_schedule is None:
        checkpoint_schedule = "uniform" if checkpoint else "none"
    if checkpoint_schedule not in ("none", "uniform", "binomial"):
        raise ValueError(
            f"unknown checkpoint_schedule {checkpoint_schedule!r}; "
            "expected 'none', 'uniform', or 'binomial'"
        )
    if storage not in VALID_STORAGE:
        raise ValueError(
            f"unknown storage {storage!r}; expected one of {VALID_STORAGE}"
        )
    # Host offload modifies an active checkpoint; "none" has nothing to offload.
    if checkpoint_schedule == "none" and storage != "recompute":
        raise ValueError(
            f"storage {storage!r} requires checkpoint_schedule 'uniform' or "
            "'binomial'; 'none' stores every step and has no checkpoint to offload."
        )
    # Reject out-of-window static observation times up front: the trajectory path
    # would silently clamp an out-of-range gather and the binomial path would
    # silently drop it.  numbers.Integral covers Python int AND numpy integer
    # scalars (np.int64 from data pipelines); a traced/array time_index is dynamic
    # and skipped here (the trajectory path cannot statically validate it either).
    if n_steps == 0:
        # 3D-Var: no model, every observation is valid at the analysis time.  Only
        # a static integer 0 is accepted; a traced/array time cannot be checked.
        for _obs in observations:
            _ti = _obs.time_index
            if (not isinstance(_ti, numbers.Integral) or isinstance(_ti, bool)
                    or int(_ti) != 0):
                raise ValueError(
                    f"n_steps=0 (3D-Var) requires every observation time_index to be "
                    f"the static integer 0 (the analysis time); got {_ti!r}"
                )
        return checkpoint_schedule
    for _obs in observations:
        _ti = _obs.time_index
        if isinstance(_ti, numbers.Integral) and not (-n_steps <= int(_ti) < n_steps):
            raise ValueError(
                f"observation time_index {int(_ti)} out of range for n_steps={n_steps}; "
                "expected within [-n_steps, n_steps)"
            )
    return checkpoint_schedule


def _obs_misfit(obs, state, dtype):
    """1/2 (y - H(x))^T R^-1 (y - H(x)) for one observation batch, cast to dtype."""
    d = obs.values - obs.operator(state)
    return (0.5 * jnp.sum(d * (d / (obs.errors ** 2)))).astype(dtype)


def _obs_cost_rollout(
    state_0,
    indexed_step,
    observations,
    n_steps,
    *,
    J_b,
    checkpoint_schedule,
    checkpoints,
    storage,
):
    """Run the forward model accumulating the observation cost J_o.

    ``indexed_step(i, state) -> state`` advances one step given the 0-based traced
    step index ``i`` (so a time-varying forcing can be applied per step).  Shared
    by state inversion and flux inversion: the binomial/none/uniform behaviour and
    every dtype / observation-order / lax.cond guarantee is identical for both.
    """
    jo_dtype = J_b.dtype

    if n_steps == 0:
        # 3D-Var: observations at the analysis (initial) state; the model is
        # never called, so ``indexed_step`` is not traced (model may be None).
        J_o = jnp.zeros((), dtype=jo_dtype)
        for obs in observations:
            J_o = J_o + _obs_misfit(obs, state_0, jo_dtype)
        return J_o

    if checkpoint_schedule == "binomial":
        # In-loop observation accumulation: the O(n_steps) trajectory is never
        # materialised, so square-root checkpointing applies.
        def body(carry):
            i, state, slots = carry
            state = indexed_step(i, state)  # state after (i + 1) steps
            new_slots = []
            for obs, slot in zip(observations, slots):
                # Match trajectory[obs.time_index] numpy semantics, incl. the
                # negative-index final-state convention (e.g. -1 -> n_steps-1).
                t = jnp.asarray(obs.time_index)
                t = jnp.where(t < 0, t + n_steps, t)

                def _misfit(s, obs=obs):
                    return _obs_misfit(obs, s, jo_dtype)

                def _zero(s):
                    return jnp.zeros((), dtype=jo_dtype)

                # lax.cond evaluates the operator ONLY at its own timestep — exactly
                # like trajectory[obs.time_index] — so an operator that is non-finite
                # on off-time intermediate states cannot poison the gradient (a
                # jnp.where would still differentiate the dead branch and propagate
                # NaNs).  Each observation accumulates into its OWN slot so the final
                # reduction preserves the caller's observation order (associativity-
                # stable vs the trajectory path for unsorted/disparate-magnitude
                # misfits).
                new_slots.append(slot + jax.lax.cond(i == t, _misfit, _zero, state))
            return (i + 1, state, tuple(new_slots))

        init_slots = tuple(jnp.zeros((), dtype=jo_dtype) for _ in observations)
        _, _, slots = checkpointed_loop(
            body, (jnp.asarray(0), state_0, init_slots), n_steps,
            schedule="binomial", checkpoints=checkpoints, storage=storage,
        )
        # Sum per-observation misfits in the caller's observation order.
        J_o = jnp.zeros((), dtype=jo_dtype)
        for slot in slots:
            J_o = J_o + slot
        return J_o

    # "none" / "uniform": stack the trajectory then index by observation time.
    def scan_step(carry, idx):
        s_new = indexed_step(idx, carry)
        return s_new, s_new

    if checkpoint_schedule == "uniform":
        policy = offload_policy(storage)  # None for recompute, offload for host
        scan_step = (
            jax.checkpoint(scan_step, policy=policy, prevent_cse=False)
            if policy is not None
            else jax.checkpoint(scan_step, prevent_cse=False)
        )

    _, trajectory = jax.lax.scan(scan_step, state_0, jnp.arange(n_steps))

    # Pin each misfit to the control/background dtype so the objective stays in the
    # control's precision and is identical across all schedules.
    J_o = jnp.zeros((), dtype=jo_dtype)
    for obs in observations:
        state_t = jax.tree.map(lambda arr: arr[obs.time_index], trajectory)
        J_o = J_o + _obs_misfit(obs, state_t, jo_dtype)
    return J_o


def _window_cost(x, J_b, model, observations, control_spec, template_state, dt,
                 n_steps, checkpoint_schedule, checkpoints, storage):
    """J_b + J_o for the window started from control x (state inversion)."""
    state_0 = control_to_state(x, control_spec, template_state)

    def indexed_step(i, s):  # state inversion: forcing is fixed in the model
        return model.step(s, dt)

    J_o = _obs_cost_rollout(
        state_0, indexed_step, observations, n_steps,
        J_b=J_b, checkpoint_schedule=checkpoint_schedule,
        checkpoints=checkpoints, storage=storage,
    )
    return J_b + J_o


def build_cost_fn(
    model,
    background: jax.Array,
    observations: tuple,
    B,
    control_spec,
    template_state,
    dt: float,
    n_steps: int,
    checkpoint: bool = True,
    *,
    checkpoint_schedule: str | None = None,
    checkpoints: int | None = None,
    storage: str = "recompute",
) -> Callable[[jax.Array], jax.Array]:
    """Build a JIT-compilable 4D-Var STATE-inversion cost function.

    Returns J: control_vector -> scalar

    J(x) = 1/2 (x - x_b)^T B^{-1} (x - x_b)
          + 1/2 sum_i (y_i - H_i(M_i(x)))^T R_i^{-1} (y_i - H_i(M_i(x)))

    ``n_steps=0`` is 3D-Var: J_o is evaluated on the analysis state itself, the
    model is never called (``model`` may be None) and every observation must
    have ``time_index == 0``.  Note the label differs from ``n_steps > 0``, where
    ``time_index`` t is the state AFTER t + 1 steps (0 is never the initial state).

    Parameters
    ----------
    model : object or None
        Model with .step(state, dt) method (unused when ``n_steps == 0``).
    background : jax.Array
        Background state in control space.
    observations : tuple of Observation
        Observation batches with time_index, values, errors, operator.
    B : background error covariance
        Must have .inv_multiply(x) method.
    control_spec : ControlVectorSpec
    template_state : NamedTuple
        Template state for static fields.
    dt : float
        Model time step [s].
    n_steps : int
        Number of time steps in assimilation window (0 = 3D-Var).
    checkpoint : bool
        Back-compat toggle mapping to ``checkpoint_schedule`` when the latter is
        not given: ``True`` -> ``"uniform"``, ``False`` -> ``"none"``.
    checkpoint_schedule : {"none", "uniform", "binomial"}, optional
        Adjoint-memory schedule.  ``"binomial"`` uses Griewank-Walther square-root
        checkpointing (O(sqrt(n_steps)) stored states) — the right choice for long
        windows.  Overrides ``checkpoint`` when set.
    checkpoints : int, optional
        Binomial checkpoint budget K (defaults to ceil(sqrt(n_steps))).
    storage : {"recompute", "host"}
        ``"host"`` offloads matmul residuals to pinned host DRAM (GPU/TPU);
        requires the ``"uniform"`` or ``"binomial"`` schedule.
    """
    checkpoint_schedule = _resolve_and_validate_dispatch(
        checkpoint, checkpoint_schedule, storage, observations, n_steps
    )
    if n_steps:
        check_ocean_control(control_spec, template_state, model)

    def cost_fn(x: jax.Array) -> jax.Array:
        dx = x - background
        J_b = 0.5 * jnp.sum(dx * B.inv_multiply(dx))
        return _window_cost(x, J_b, model, observations, control_spec, template_state,
                            dt, n_steps, checkpoint_schedule, checkpoints, storage)

    return cost_fn


def build_vspace_cost_fn(
    model,
    background: jax.Array,
    observations: tuple,
    B,
    control_spec,
    template_state,
    dt: float,
    n_steps: int,
    checkpoint: bool = True,
    *,
    checkpoint_schedule: str | None = None,
    checkpoints: int | None = None,
    storage: str = "recompute",
) -> Callable[[jax.Array], jax.Array]:
    """4D-Var cost in the control variable v, with x = x_b + B^{1/2} v.

    J(v) = 1/2 v^T v + J_o(x_b + B^{1/2} v)

    For B = U U^T with U invertible this equals the x-space cost of
    :func:`build_cost_fn` at x = x_b + U v; it needs only ``B.sqrt_multiply``,
    so it is also defined where B^{-1} is not (GEN_BE on MPAS meshes, #1819).
    Arguments as in :func:`build_cost_fn`, including ``n_steps=0`` (3D-Var).
    """
    checkpoint_schedule = _resolve_and_validate_dispatch(
        checkpoint, checkpoint_schedule, storage, observations, n_steps
    )
    if n_steps:
        check_ocean_control(control_spec, template_state, model)

    def cost_fn(v: jax.Array) -> jax.Array:
        J_b = 0.5 * jnp.sum(v * v)
        x = background + B.sqrt_multiply(v)
        return _window_cost(x, J_b, model, observations, control_spec, template_state,
                            dt, n_steps, checkpoint_schedule, checkpoints, storage)

    return cost_fn


def build_cost_and_grad_fn(
    model,
    background: jax.Array,
    observations: tuple,
    B,
    control_spec,
    template_state,
    dt: float,
    n_steps: int,
    checkpoint: bool = True,
    *,
    checkpoint_schedule: str | None = None,
    checkpoints: int | None = None,
    storage: str = "recompute",
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Build JIT-compiled (J, nabla J) for state inversion (jax.value_and_grad)."""
    cost_fn = build_cost_fn(
        model, background, observations, B, control_spec,
        template_state, dt, n_steps, checkpoint,
        checkpoint_schedule=checkpoint_schedule,
        checkpoints=checkpoints,
        storage=storage,
    )
    return jax.jit(jax.value_and_grad(cost_fn))


# Ocean state fields holding a second copy of a prognostic field that a step may start from.
_CARRIED_COPIES = {
    "u": ("u_before", "uu_b", "psi", "bt_hist"),
    "v": ("v_before", "vv_b", "psi", "bt_hist"),
    "T": ("T_before", "T_som"),
    "S": ("S_before", "S_som"),
    "eta": ("eta_before", "bt_hist", "eta_rk3_after"),
}


def _refuse_carried_copies(state, control_spec):
    carried = [c for e in control_spec.entries for c in _CARRIED_COPIES.get(e.field_name, ())
               if getattr(state, c, None) is not None]
    if carried:
        raise NotImplementedError(
            f"increments are not supported on a state that also carries {', '.join(carried)}: the "
            "next step starts from that copy, so part of the increment would vanish")


def apply_model_error(state, q_k: jax.Array, control_spec):
    """Add one weak-constraint model-error increment ``q_k`` (control space) to ``state``.

    The ONE place the increment is applied: the weak-constraint cost and the
    budget diagnostic :func:`model_error_injections` both call it, so what is
    optimised and what is reported as injected cannot drift apart.

    A state that carries a second copy of a controlled field (leapfrog before level, separately
    stepped barotropic mode, second-order moments) is refused: the next step would start from that
    copy, so part of the increment would vanish unreported."""
    _refuse_carried_copies(state, control_spec)
    return control_to_state(state_to_control(state, control_spec) + q_k, control_spec, state)


def _anywhere(mask, condition, traced=False) -> bool:
    """Does ``condition`` hold anywhere on this mask?  False when there is none, ``traced`` for a traced one.

    NumPy, so that a concrete mask can also be checked while the cost is built inside ``jit``."""
    mask = getattr(mask, "data", mask)
    if mask is None or isinstance(mask, jax.core.Tracer):
        return mask is not None and traced
    return bool(np.any(condition(np.asarray(mask))))


def check_ocean_control(control_spec, template_state, model=None):
    """Raise unless a model run started from an increment of this ocean state sees all of it, once.

    Refused: a carried second copy of a controlled field (:func:`apply_model_error`), and land or
    closed faces without a mask for every controlled field, because an increment on a closed face
    reaches open faces through the viscosity, vorticity and kinetic-energy stencils; likewise cells below
    the sea floor (``model.z_coord.is_active``) without a mask that depends on the level.  Also refused:
    cells or faces stored twice, where the step overwrites one copy or both evolve: cyclic overlap columns,
    the stored pivot row of a tripolar fold, ``v`` with open faces in the first or last row (the
    periodic column of ``u`` is copied by :func:`control_to_state`).  Model parameters (``params.*``)
    need none of this.  Other states, and traced masks (checked by the caller on the concrete state), pass.
    """
    wet = control_spec.wet or (None,) * len(control_spec.entries)
    state_entries = [(e, m) for e, m in zip(control_spec.entries, wet) if not e.field_name.startswith("params.")]
    if not hasattr(template_state, "H_bathy") or not state_entries:
        return
    _refuse_carried_copies(template_state, control_spec)
    model = getattr(model, "model", model)     # inside a ParamModel
    fold = getattr(getattr(model, "grid", None), "fold", None)
    if (getattr(getattr(model, "config", None), "ew_cyclic_overlap", False)
            or getattr(fold, "pivot_row_stored", False)
            or "v" in {e.field_name for e, _ in state_entries}
            and _anywhere(getattr(template_state, "v_mask", None), lambda m: m[[0, -1]] > 0.5)):
        raise NotImplementedError("this grid stores some of the controlled cells or faces twice: an increment "
                                  "in one copy would vanish or count twice")
    unmasked = {e.field_name for e, m in state_entries if m is None}
    masks = ["land_mask"] * bool(unmasked) + [f"{f}_mask" for f in ("u", "v") if f in unmasked]
    if any(_anywhere(getattr(template_state, name, None), lambda m: m < 0.5) for name in masks):
        raise ValueError("this ocean state has land or closed faces: pass wet_masks for every "
                         "controlled field to build_control_spec")
    active = getattr(getattr(model, "z_coord", None), "is_active", None)
    if _anywhere(active, lambda a: a.any(-1, keepdims=True) & ~a):
        level_blind = [e.field_name for e, m in state_entries
                       if len(e.shape) == active.ndim and not _anywhere(m, lambda m: m != m[..., :1], traced=True)]
        if level_blind:
            raise ValueError(f"this model has cells below the sea floor: pass wet_masks of the full field "
                             f"shape, with the levels, for {level_blind}")


def assert_params_active(model, x: jax.Array, observations: tuple, control_spec, template_state,
                         dt: float, n_steps: int) -> None:
    """Raise if the observations do not depend on an estimated parameter (``params.*``) at the control ``x``.

    A parameter that the configuration ignores (e.g. K_v under a mixing scheme with its own background) has
    no gradient, and the minimiser returns its first guess as if it were an estimate.  Checked at the
    analysis, with the observations displaced by random errors, so that a good fit does not hide a
    sensitivity.  Costs one adjoint run; needed only for a parameter that the analysis left unchanged."""
    key = jax.random.PRNGKey(0)
    displaced = tuple(
        o._replace(values=o.values + o.errors * jax.random.normal(jax.random.fold_in(key, i), jnp.shape(o.values)))
        for i, o in enumerate(observations))
    no_prior = SimpleNamespace(inv_multiply=jnp.zeros_like)
    g = jax.jit(jax.grad(build_cost_fn(model, x, displaced, no_prior, control_spec, template_state, dt, n_steps)))(x)
    assert_no_inert({e.field_name: g[e.offset:e.offset + e.size]
                     for e in control_spec.entries if e.field_name.startswith("params.")})


def _subwindow_length(n_steps, n_subwindows) -> int:
    if not (isinstance(n_subwindows, numbers.Integral) and n_subwindows >= 1):
        raise ValueError(f"n_subwindows must be an integer >= 1, got {n_subwindows!r}")
    if not (isinstance(n_steps, numbers.Integral) and n_steps >= 1):
        raise ValueError(f"weak-constraint 4D-Var needs n_steps >= 1, got {n_steps!r}")
    if n_steps % n_subwindows:
        raise ValueError(
            f"n_steps ({n_steps}) must be a multiple of n_subwindows ({n_subwindows})")
    return n_steps // n_subwindows


def analysis_injection(x_b: jax.Array, x_a: jax.Array, control_spec, template_state, inventory_fn):
    """Integrated amounts that replacing the background ``x_b`` by the analysis ``x_a`` adds.

    An analysis is not conservative: at the analysis time the state jumps, and a budget that
    starts from the background closes only with this explicit source term,

        in - out - d(storage) + injected = 0,  injected = inventory(x_a) - inventory(x_b),

    provided the next step sees the whole increment (:func:`check_ocean_control`).

    Both controls are in the state control space of ``control_spec`` (3D-Var, or the initial state
    of 4D-Var).  ``inventory_fn(state)`` returns a tuple of global inventories, e.g. ocean energy [J],
    salt [kg] and volume [m^3] from :func:`legoesm.ocean.budgets.ocean_inventory`; the result is a
    float64 array of the same length.  Heat or kinetic energy alone has no such closure, nor momentum:
    the ocean step itself exchanges them (friction, mixing, Coriolis force, walls).  Host-side, not differentiable,
    one process.
    """
    after, before = (
        np.asarray(inventory_fn(control_to_state(x, control_spec, template_state)), dtype=np.float64)
        for x in (x_a, x_b))
    return after - before


def model_error_injections(model, x: jax.Array, control_spec, template_state, dt: float,
                           n_steps: int, n_subwindows: int, inventory_fn):
    """Integrated amounts injected by each weak-constraint model-error increment.

    Budget convention: the increments are an EXPLICIT source term, so for the
    weak-constraint trajectory of control ``x`` (layout as in
    :func:`build_weak_constraint_cost_fn`)

        in - out - d(storage) + sum_k injected_k = 0

    where ``injected_k = inventory_fn(state after q_k) - inventory_fn(state
    before q_k)`` at the start of sub-window k.  ``inventory_fn(state)`` returns
    a tuple of global inventories (e.g. ocean energy [J], salt [kg], volume [m^3]
    from :func:`legoesm.ocean.budgets.ocean_inventory`).

    Returns ``(per_subwindow, final_state)``: ``per_subwindow`` is a float64
    array of shape ``(n_subwindows - 1, n_quantities)``, row k - 1 for q_k; the
    per-cycle (window) total is ``per_subwindow.sum(axis=0)``.  Forward only,
    not differentiable (host-side inventories), and for one process holding the whole domain:
    the inventories have no halo mask and no cross-rank sum.
    """
    sub_len = _subwindow_length(n_steps, n_subwindows)
    check_ocean_control(control_spec, template_state, model)
    n_state = control_spec.total_size
    if x.ndim != 1 or x.shape[0] != n_subwindows * n_state:
        raise ValueError(
            f"weak-constraint control has shape {tuple(x.shape)}; expected "
            f"({n_subwindows * n_state},)")
    q = x[n_state:].reshape(n_subwindows - 1, n_state)

    def body(s, _):
        return model.step(s, dt), None

    state = control_to_state(x[:n_state], control_spec, template_state)
    rows = []
    for k in range(n_subwindows):
        if k:
            before = np.asarray(inventory_fn(state), dtype=np.float64)
            state = apply_model_error(state, q[k - 1], control_spec)
            rows.append(np.asarray(inventory_fn(state), dtype=np.float64) - before)
        state, _ = jax.lax.scan(body, state, None, length=sub_len)
    n_q = len(inventory_fn(state)) if not rows else rows[0].size
    per_subwindow = np.stack(rows) if rows else np.zeros((0, n_q))
    return per_subwindow, state


def build_weak_constraint_cost_fn(
    model,
    background: jax.Array,
    observations: tuple,
    B,
    Q,
    control_spec,
    template_state,
    dt: float,
    n_steps: int,
    n_subwindows: int,
    checkpoint: bool = True,
    *,
    checkpoint_schedule: str | None = None,
    checkpoints: int | None = None,
    storage: str = "recompute",
) -> Callable[[jax.Array], jax.Array]:
    """Weak-constraint 4D-Var cost: the model is not assumed perfect.

    The window of ``n_steps`` is split into ``n_subwindows`` = K equal sub-windows
    of L = n_steps / K steps.  The control is ``concat(x0, q_1, ..., q_{K-1})``,
    each piece in the state control space of ``control_spec``: ``x0`` is the
    initial state and ``q_k`` a model-error increment added to the state (in
    control space) at the start of sub-window k, i.e. just before step k * L:

    J = 1/2 (x0 - x_b)^T B^{-1} (x0 - x_b) + 1/2 sum_k q_k^T Q^{-1} q_k
        + 1/2 sum_i (y_i - H_i(x_i))^T R_i^{-1} (...)

    With every ``q_k = 0`` it equals :func:`build_cost_fn` (strong constraint).
    Budgets: each ``q_k`` deliberately adds or removes the T/S/eta/momentum it
    contains; that is the model-error estimate, and it is reported by the
    control, not hidden.  Model parameters in ``control_spec`` get increments too,
    a random walk whose size their entry of ``Q`` sets.  ``Q`` needs ``.inv_multiply``
    (e.g. DiagonalB over one state-sized vector).  ``observations`` and the remaining arguments are as in
    :func:`build_cost_fn`; ``n_steps`` must be a positive multiple of K.
    """
    sub_len = _subwindow_length(n_steps, n_subwindows)
    check_ocean_control(control_spec, template_state, model)
    n_state = control_spec.total_size
    background = jnp.asarray(background)
    if background.ndim != 1 or background.shape[0] != n_state:
        raise ValueError(
            f"background has shape {tuple(background.shape)}; expected a 1-D array of "
            f"size {n_state} (the initial-state part of the control)")
    checkpoint_schedule = _resolve_and_validate_dispatch(
        checkpoint, checkpoint_schedule, storage, observations, n_steps
    )

    def cost_fn(x: jax.Array) -> jax.Array:
        if x.ndim != 1 or x.shape[0] != n_subwindows * n_state:
            raise ValueError(
                f"weak-constraint control has shape {tuple(x.shape)}; expected "
                f"({n_subwindows * n_state},) = n_subwindows * state control size")
        x0 = x[:n_state]
        # Row 0 is a zero increment at step 0, so row k is q_k for k >= 1.
        q = jnp.concatenate([jnp.zeros((1, n_state), x.dtype),
                             x[n_state:].reshape(n_subwindows - 1, n_state)])
        dx = x0 - background
        J_b = 0.5 * jnp.sum(dx * B.inv_multiply(dx))
        J_q = 0.5 * jnp.sum(q * jax.vmap(Q.inv_multiply)(q))

        def _add_increment(args):
            i, s = args
            return apply_model_error(s, q[i // sub_len], control_spec)

        def indexed_step(i, s):
            # Only sub-window starts touch the state, so between them (and with
            # every q_k = 0 at i = 0) the rollout is exactly the strong-constraint one.
            if n_subwindows > 1:
                s = jax.lax.cond((i % sub_len == 0) & (i > 0), _add_increment,
                                 lambda args: args[1], (i, s))
            return model.step(s, dt)

        state_0 = control_to_state(x0, control_spec, template_state)
        J_o = _obs_cost_rollout(
            state_0, indexed_step, observations, n_steps,
            J_b=J_b, checkpoint_schedule=checkpoint_schedule,
            checkpoints=checkpoints, storage=storage,
        )
        return J_b + J_q + J_o

    return cost_fn


def build_flux_cost_fn(
    step_with_forcing,
    initial_state,
    background: jax.Array,
    observations: tuple,
    B,
    forcing_spec,
    template_forcing,
    dt: float,
    n_steps: int,
    checkpoint: bool = True,
    *,
    checkpoint_schedule: str | None = None,
    checkpoints: int | None = None,
    storage: str = "recompute",
) -> Callable[[jax.Array], jax.Array]:
    """Build a JIT-compilable 4D-Var BOUNDARY / SURFACE-FLUX inversion cost.

    The control vector is a TIME-VARYING surface forcing (one slice per step, see
    :func:`legoesm.da.control_vector.build_forcing_control_spec`); the initial
    state is FIXED.  Recovers the forcing (wind stress, heat flux, SST, ...) that
    best fits the observations:

    J(f) = 1/2 (f - f_b)^T B^{-1} (f - f_b)
          + 1/2 sum_i (y_i - H_i(M_i(state0, f)))^T R_i^{-1} (...)

    Parameters
    ----------
    step_with_forcing : callable
        ``step_with_forcing(state, forcing_i, dt) -> state`` — one model step that
        consumes the per-step forcing slice differentiably.  For components whose
        step takes forcing as a separate argument (land, sea ice) this is the step
        directly; for components where forcing lives in the state (ocean) the
        adapter injects ``forcing_i`` into the state before stepping.
    initial_state : pytree
        Fixed background initial condition (NOT optimised).
    background : jax.Array
        Background forcing control vector f_b (first guess).
    observations : tuple of Observation
    B : forcing-error covariance with .inv_multiply (e.g. DiagonalB).
    forcing_spec : ForcingControlSpec
        From ``build_forcing_control_spec``; ``n_window`` must equal ``n_steps``.
    template_forcing : NamedTuple
        Forcing instance providing the uncontrolled leaves + Field metadata.
    dt, n_steps, checkpoint, checkpoint_schedule, checkpoints, storage
        As in :func:`build_cost_fn`.
    """
    if forcing_spec.n_window != n_steps:
        raise ValueError(
            f"forcing_spec.n_window ({forcing_spec.n_window}) must equal "
            f"n_steps ({n_steps}) — one forcing slice per model step."
        )
    background = jnp.asarray(background)
    if background.ndim != 1 or background.shape[0] != forcing_spec.total_size:
        raise ValueError(
            f"background forcing control has shape {tuple(background.shape)}; "
            f"expected a 1-D array of size {forcing_spec.total_size}"
        )
    checkpoint_schedule = _resolve_and_validate_dispatch(
        checkpoint, checkpoint_schedule, storage, observations, n_steps
    )

    def cost_fn(x: jax.Array) -> jax.Array:
        # Validate the candidate control shape BEFORE it enters the prior term so a
        # malformed (e.g. broadcastable 2-D) control cannot corrupt J_b/its gradient.
        series = control_to_forcing_series(x, forcing_spec)
        dx = x - background
        J_b = 0.5 * jnp.sum(dx * B.inv_multiply(dx))

        def indexed_step(i, s):
            forcing_i = apply_forcing_slice(template_forcing, series, i)
            return step_with_forcing(s, forcing_i, dt)

        J_o = _obs_cost_rollout(
            initial_state, indexed_step, observations, n_steps,
            J_b=J_b, checkpoint_schedule=checkpoint_schedule,
            checkpoints=checkpoints, storage=storage,
        )
        return J_b + J_o

    return cost_fn


def build_flux_cost_and_grad_fn(
    step_with_forcing,
    initial_state,
    background: jax.Array,
    observations: tuple,
    B,
    forcing_spec,
    template_forcing,
    dt: float,
    n_steps: int,
    checkpoint: bool = True,
    *,
    checkpoint_schedule: str | None = None,
    checkpoints: int | None = None,
    storage: str = "recompute",
) -> Callable[[jax.Array], tuple[jax.Array, jax.Array]]:
    """Build JIT-compiled (J, nabla J) for flux inversion (jax.value_and_grad)."""
    cost_fn = build_flux_cost_fn(
        step_with_forcing, initial_state, background, observations, B,
        forcing_spec, template_forcing, dt, n_steps, checkpoint,
        checkpoint_schedule=checkpoint_schedule,
        checkpoints=checkpoints,
        storage=storage,
    )
    return jax.jit(jax.value_and_grad(cost_fn))
