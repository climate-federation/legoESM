"""Training loop for SFNO.

Provides a complete training pipeline with:
- AdamW / Adam / MUON optimizer dispatch with warmup + cosine decay schedule
- Gradient clipping
- JIT-compiled training step using equinox
- Checkpoint save/load via equinox serialization

References
----------
- Watt-Meyer et al. (2023). ACE. arXiv:2310.02074.
- Jordan et al. (2024). MUON: Momentum Orthogonalized via Newton-Schulz.
"""

from __future__ import annotations

import functools
import os
from typing import NamedTuple
from pathlib import Path

import jax
import jax.numpy as jnp
import equinox as eqx
import optax

from legoesm.grids.gaussian import GaussianGrid
from legoesm.ml.loss import area_weighted_mse


def configure_jax_compilation_cache(cache_dir, min_compile_secs: float = 30.0):
    """Enable JAX's PERSISTENT on-disk compilation cache so an EXPENSIVE XLA
    compile is written to disk ONCE and REUSED across process launches -- EXCEPT
    on the CPU backend, where the cache is DISABLED for safety (see below).

    This is the single shared implementation used by every legoESM driver that
    pays a large cold-compile cost -- the correction campaign (rrtmgp radiation
    graph, >16 min) and the Stage-B carbon calibration (the per-archetype-group
    coupled-land-model graph, ~20 min cold across a diverse real archetype set).
    With the cache each distinct graph is compiled once and every later launch
    with the same code/backend reuses the on-disk binary, so a re-run drops from
    minutes to seconds.  Keep it in ONE place so the caching policy (and its
    safety key) never drifts between callers.

    Parameters
    ----------
    cache_dir : str or os.PathLike
        Directory for JAX's persistent compilation cache.  MUST live on a
        SHARED filesystem when compute nodes write it (never node-local
        ``/local``).  An empty / falsy value is a NO-OP: the function returns
        ``None`` WITHOUT mutating any ``jax.config`` state (and without even
        probing the backend), so the default (cache-disabled) JAX behavior is
        preserved exactly.
    min_compile_secs : float, default 30.0
        Only compiles SLOWER than this [s] are written to the cache, so trivial
        sub-second kernels never churn it; 30 s targets the genuinely expensive
        physics / coupled graphs.

    Returns
    -------
    str or None
        ``str(cache_dir)`` when the persistent cache is ENABLED, otherwise
        ``None`` -- either because ``cache_dir`` was empty/falsy OR because the
        active backend is CPU (the CPU safety gate below).

    Notes
    -----
    MUST be called BEFORE the first JAX compilation -- callers invoke it at the
    very top of their entry point, before any driver build / precompute.  The
    persistent-cache KEY includes the serialized HLO, the jaxlib version, and
    the backend/platform, so a code change, a jaxlib upgrade, or a different
    accelerator MISSES (recompiles) rather than serving a stale binary.

    CPU SAFETY GATE.  That key does NOT include the specific CPU FEATURE set
    (avx512, ...).  On a HETEROGENEOUS CPU partition (e.g. Ginsburg ``short``)
    an AOT binary compiled on an avx512 node can be loaded on a node without it,
    which JAX warns "could lead to execution errors such as SIGILL" (observed
    live on a real global-IC build).  GPU/TPU keys DO include the device arch
    and stay safe, so their behavior is UNCHANGED.  We therefore DISABLE the
    persistent COMPILE cache when the active backend is CPU
    (``jax.default_backend() == "cpu"``, probed here AFTER the caller configured
    x64; a failed probe fails SAFE == treated as CPU == disabled).  Disabling
    only forgoes recompilation -- the deterministic RESULT caches (the trainer's
    precompute cache and the build's equilibrium cache) already amortize CPU
    re-run cost.  A user whose CPU pool is PROVEN homogeneous (identical
    microarch on every node sharing ``cache_dir``) can opt back in by setting
    ``LEGOESM_ALLOW_CPU_COMPILE_CACHE=1``.
    """
    if not cache_dir:
        return None

    # CPU SAFETY GATE: the persistent-cache key is NOT microarch-specific, so a
    # binary AOT-compiled on one CPU can be loaded on a different CPU that lacks
    # its target features -> SIGILL / silently-wrong results on a heterogeneous
    # partition.  Disable on CPU (unless the homogeneous-pool opt-in is set);
    # GPU/TPU keep the arch in the key and stay enabled.  Probe is fail-safe.
    if _active_backend_is_cpu() and not _cpu_compile_cache_opt_in():
        print(
            "[compile-cache] disabled on the CPU backend: JAX's persistent "
            "compile cache is not keyed on the CPU microarchitecture, so a "
            "cross-node AOT load risks SIGILL / silently-wrong results; the "
            "deterministic result caches cover CPU re-run cost. "
            f"Set {_CPU_COMPILE_CACHE_OPT_IN_ENV}=1 to override on a "
            "homogeneous CPU pool.",
            flush=True,
        )
        return None

    jax.config.update("jax_compilation_cache_dir", str(cache_dir))
    jax.config.update(
        "jax_persistent_cache_min_compile_time_secs", float(min_compile_secs))
    return str(cache_dir)


# The CPU opt-in (env name + reader) is the runtime backend's: ONE policy for
# every caller of the persistent compile cache.
from legoesm.core.backend import (  # noqa: E402
    CPU_COMPILE_CACHE_OPT_IN_ENV as _CPU_COMPILE_CACHE_OPT_IN_ENV,
    cpu_compile_cache_opt_in as _cpu_compile_cache_opt_in,
)


def _active_backend_is_cpu() -> bool:
    """Return whether the active JAX backend is CPU (fail-SAFE).

    Probes ``jax.default_backend()`` -- the same call as the canonical
    :func:`legoesm.core.backend.get_backend` -- AFTER the caller has already
    configured x64.  Any probe failure returns ``True`` ("treat as CPU"): the
    microarch-mismatch SIGILL hazard is CPU-specific, so when we cannot
    POSITIVELY confirm a non-CPU accelerator we fail SAFE and let the caller
    disable the persistent compile cache.  This never degrades a WORKING
    GPU/TPU launch, which reports ``"gpu"``/``"tpu"`` here; a throw means JAX is
    unusable in this process (the run fails regardless of the cache).
    """
    try:
        return jax.default_backend().lower() == "cpu"
    except Exception:
        return True


class TrainingConfig(NamedTuple):
    """Configuration for SFNO training.

    Attributes
    ----------
    lr : float
        Peak learning rate.
    warmup_steps : int
        Number of linear warmup steps.
    total_steps : int
        Total training steps (for cosine decay).
    weight_decay : float
        AdamW weight decay (ignored when optimizer='adam' or 'muon').
    grad_clip_norm : float
        Maximum gradient norm for clipping.
    optimizer : str
        Optimizer kind: 'adamw' (default, preserves SFNO behavior),
        'adam' (no weight decay), or 'muon' (Momentum Orthogonalized
        via Newton-Schulz; uses ``optax.contrib.muon``).  Muon
        orthogonalizes matrix-shaped parameters and is a no-op on
        scalar leaves, so it composes cleanly with mixed
        scheme-scalar + neural-weight parameter pytrees.
    """
    lr: float = 5e-4
    warmup_steps: int = 1000
    total_steps: int = 100_000
    weight_decay: float = 1e-5
    grad_clip_norm: float = 1.0
    optimizer: str = "adamw"
    # --- muon_partitioned: PER-GROUP learning rate / weight decay ----------
    # U-Cast (arXiv:2604.09041) does not run one LR for both branches: Muon
    # takes peak 3e-3 with weight decay 0.1, while the AdamW group that owns
    # the 1-D parameters takes 3e-4 / 0.03 — a 10x LR ratio.  Expressed as
    # MULTIPLIERS on ``lr`` / ``weight_decay`` so the existing single-knob
    # suites keep their exact behaviour at the defaults (1.0 = no split), and
    # so an LR sweep still moves both groups coherently from one field.
    # Ignored unless optimizer == 'muon_partitioned'.
    muon_lr_scale: float = 1.0
    adamw_lr_scale: float = 1.0
    # DEFAULT 0.0, NOT 1.0, and that asymmetry is load-bearing: the pre-split
    # build called ``muon(learning_rate=schedule)`` with no weight_decay, so
    # optax's own default of 0 applied and the MUON branch trained WITHOUT
    # decay. Defaulting this scale to 1.0 would silently start decaying every
    # 2-D weight matrix in every existing suite — a behaviour change disguised
    # as a no-op (codex review 2026-08-03). U-Cast DOES decay the Muon branch
    # (wd 0.1), so an arm that wants the paper's recipe sets this explicitly.
    muon_weight_decay_scale: float = 0.0
    adamw_weight_decay_scale: float = 1.0
    # Clip each top-level part of the model (its physics, its near-surface head)
    # to ``grad_clip_norm`` by itself instead of the whole gradient at once.
    grad_clip_per_part: bool = False


def make_lr_schedule(config: TrainingConfig):
    """The learning-rate schedule :func:`create_optimizer` uses (lr at an
    optimizer step count), so a caller can read the rate a step will use.

    Clamp the schedule lengths so a tiny-steps smoke run cannot crash.
    optax.warmup_cosine_decay_schedule builds its cosine leg with
    ``decay_steps - warmup_steps`` and optax.cosine_decay_schedule raises
    ``requires positive decay_steps`` when that is <= 0.  Guarantee
    ``decay_steps - warmup_steps >= 1``: ``total_steps >= 1`` and
    ``warmup_steps <= total_steps - 1``.  ``warmup_steps == 0`` is fine:
    linear_schedule disables the warmup leg for ``transition_steps <= 0``.
    """
    total_steps = max(1, int(config.total_steps))
    warmup_steps = min(int(config.warmup_steps), max(0, total_steps - 1))
    return optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=config.lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
        end_value=0.0,
    )


def _parts(tree) -> dict:
    """``{path of a top-level field: its leaves}``, in flatten order."""
    out = {}
    for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
        out.setdefault(jax.tree_util.keystr(path[:1]), []).append(leaf)
    return out


@jax.jit
def part_norms(grad) -> dict:
    """``{path of a top-level field: global norm}`` of a gradient."""
    return {k: optax.global_norm(v) for k, v in _parts(grad).items()}


def clip_by_part_norm(max_norm: float) -> optax.GradientTransformation:
    """``optax.clip_by_global_norm`` on each top-level field by itself, so that a
    large gradient in one part does not shrink the step of another."""
    clip = optax.clip_by_global_norm(max_norm)

    def update(grad, params=None):
        parts = _parts(grad)
        cut = [g for v in parts.values() for g in clip.update(v, clip.init(v))[0]]
        return jax.tree.unflatten(jax.tree.structure(grad), cut)

    return optax.stateless(update)


def create_optimizer(config: TrainingConfig) -> optax.GradientTransformation:
    """Create optimizer with warmup, cosine decay, and gradient clipping.

    Schedule: linear warmup -> cosine decay to 0.

    Optimizer selected by ``config.optimizer``:

    - ``adamw`` (default): legacy SFNO behavior, uses ``config.weight_decay``.
    - ``adam``: plain Adam (weight_decay ignored).
    - ``muon``: Momentum Orthogonalized via Newton-Schulz
      (``optax.contrib.muon``).  Applies the orthogonalized update to
      *every* parameter leaf, which is the historical default but
      destabilizes SFNO training during early steps because the
      Newton-Schulz iteration is poorly conditioned on the
      randomly-initialized decoder weights -- this is the
      ``epoch-1 silent exit`` regression the AIMIP suite hit on 34M-
      parameter SFNO under the 20-day windowed setup.
    - ``muon_partitioned``: MUON applied only to 2-D weight matrices
      whose smaller dimension is at least ``muon_min_dim`` (default
      32); AdamW handles 1-D biases, scalars, and small matrices.
      This is the recommended SFNO-safe deployment pattern from the
      original MUON paper (Jordan et al. 2024 sec. 5) and the one
      legoESM should use when ``aimip_optimizer: muon`` is requested.
      Use this in place of ``muon`` once you trust the SFNO branch
      again.

    Parameters
    ----------
    config : TrainingConfig
        Training configuration.

    Returns
    -------
    optax.GradientTransformation
        Composed optimizer.

    Raises
    ------
    ValueError
        If ``config.optimizer`` is not one of the supported names.
    """
    schedule = make_lr_schedule(config)

    if config.optimizer == "adamw":
        core = optax.adamw(
            learning_rate=schedule, weight_decay=config.weight_decay,
        )
    elif config.optimizer == "adam":
        core = optax.adam(learning_rate=schedule)
    elif config.optimizer == "muon":
        try:
            from optax.contrib import muon
        except ImportError as exc:
            raise ImportError(
                "config.optimizer='muon' requires a version of optax that "
                "ships optax.contrib.muon (>= 0.2.4). Upgrade optax or "
                "select optimizer='adamw'/'adam'."
            ) from exc
        core = muon(learning_rate=schedule)
    elif config.optimizer == "muon_partitioned":
        core = _muon_partitioned_optimizer(
            schedule=schedule,
            weight_decay=config.weight_decay,
            muon_lr_scale=config.muon_lr_scale,
            adamw_lr_scale=config.adamw_lr_scale,
            muon_wd_scale=config.muon_weight_decay_scale,
            adamw_wd_scale=config.adamw_weight_decay_scale,
        )
    else:
        raise ValueError(
            f"Unknown optimizer {config.optimizer!r}; "
            f"expected one of 'adamw', 'adam', 'muon', 'muon_partitioned'."
        )

    clip = clip_by_part_norm if config.grad_clip_per_part else optax.clip_by_global_norm
    return optax.chain(clip(config.grad_clip_norm), core)


# Minimum smaller-axis dimension for a parameter leaf to receive the
# MUON update under ``muon_partitioned``.  Smaller matrices, 1-D bias
# vectors, and scalar physics knobs route to AdamW instead, where the
# Newton-Schulz orthogonalization is either degenerate (1-D leaves) or
# numerically unstable on randomly-initialized very small matrices.
_MUON_MIN_DIM_DEFAULT = 32


def _muon_partitioned_optimizer(
    schedule, weight_decay: float, min_dim: int = _MUON_MIN_DIM_DEFAULT,
    muon_lr_scale: float = 1.0, adamw_lr_scale: float = 1.0,
    muon_wd_scale: float = 1.0, adamw_wd_scale: float = 1.0,
) -> optax.GradientTransformation:
    """Build a multi-transform optimizer routing MUON / AdamW per leaf.

    The MUON branch only fires on 2-D weight matrices with both
    dimensions at least ``min_dim``; everything else (biases, scalars,
    embedding tables narrower than ``min_dim``) flows through AdamW.

    This pairing is the SFNO-safe MUON deployment from the original
    Jordan et al. (2024) recipe -- applying Newton-Schulz to small or
    1-D leaves is what broke the AIMIP suite (silent epoch-1 NaN
    under MUON-on-all-leaves).

    The ``*_scale`` factors multiply the shared schedule / weight decay per
    BRANCH.  U-Cast runs Muon at peak 3e-3 / wd 0.1 against AdamW at 3e-4 /
    wd 0.03 for the 1-D group -- a 10x LR ratio that a single shared value
    cannot express.  All default to 1.0, so an existing suite is byte-
    identical; scaling the SCHEDULE (rather than taking absolute LRs) keeps
    the warmup/cosine shape shared, so one ``lr`` field still moves both
    groups coherently.
    """
    from optax.contrib import muon
    import jax

    def _scaled(sched, factor):
        f = float(factor)
        if f == 1.0:
            return sched
        return lambda count: sched(count) * f

    # ``optax.contrib.muon`` takes weight_decay natively (verified against the
    # installed signature, which also carries ns_coeffs/ns_steps/beta/...), so
    # the decay goes through the transform rather than a bolted-on
    # add_decayed_weights leg that would apply at a different point.
    muon_tx = muon(
        learning_rate=_scaled(schedule, muon_lr_scale),
        weight_decay=weight_decay * float(muon_wd_scale),
    )
    adam_tx = optax.adamw(
        learning_rate=_scaled(schedule, adamw_lr_scale),
        weight_decay=weight_decay * float(adamw_wd_scale),
    )

    def _label(params):
        def _classify(leaf):
            if not hasattr(leaf, "ndim"):
                return "adam"
            if leaf.ndim == 2 and min(leaf.shape) >= min_dim:
                return "muon"
            return "adam"
        return jax.tree_util.tree_map(_classify, params)

    return optax.multi_transform(
        {"muon": muon_tx, "adam": adam_tx},
        _label,
    )


def make_train_step(optimizer: optax.GradientTransformation, grid: GaussianGrid, loss_fn=None):
    """Build the JIT-compiled SFNO training step ONCE.

    ``grid`` is bound here and handed to the jitted function as its FIRST
    argument, the one ``donate="warn-except-first"`` leaves alone:

    * As a donatable argument its buffers would be deleted, and it is REUSED
      every iteration (deleted-buffer reuse on a donating backend).
    * As a closure its Legendre tables would be constants of the compiled
      program.  A GPU loads those outside the memory JAX reserves; for T383
      they did not fit (``Failed to load in-memory CUBIN``).

    ``optimizer`` (functions only) is a closure.  The per-step ``model`` /
    ``opt_state`` (returned) and the consumed ``batch_*`` arrays are donatable.

    ``loss_fn(model, grid, batch_input, batch_target, batch_mask)`` replaces the
    area-weighted MSE of ``model(x, grid)``.

    Returns
    -------
    callable
        ``(model, opt_state, batch_input, batch_target, batch_mask=None) ->
        (model, opt_state, loss)``.  ``batch_mask`` is :func:`area_weighted_mse`'s
        ``mask`` (spatial, or of the prediction's shape: per-entry loss weights
        in [0, 1]).
    """

    @eqx.filter_jit(donate="warn-except-first")
    def train_step(
        grid: GaussianGrid,
        model: eqx.Module,
        opt_state: optax.OptState,
        batch_input: jnp.ndarray,
        batch_target: jnp.ndarray,
        batch_mask: jnp.ndarray | None = None,
    ) -> tuple[eqx.Module, optax.OptState, jnp.ndarray]:
        """Single JIT-compiled training step.

        Donates the input ``model`` and ``opt_state`` buffers so XLA can reuse
        the underlying device memory for the updated values instead of holding
        both copies live until reassignment.  For SFNO with typical
        (embed_dim=256, n_blocks=8) this halves the peak weight +
        optimiser-state memory at every step on Levante.
        """
        def loss_of(model):
            if loss_fn is not None:
                return loss_fn(model, grid, batch_input, batch_target, batch_mask)
            # vmap over batch dimension
            pred = jax.vmap(lambda x: model(x, grid))(batch_input)
            return area_weighted_mse(
                pred, batch_target,
                grid.weights,
                batch_mask,
            )

        loss, grads = eqx.filter_value_and_grad(loss_of)(model)
        updates, opt_state = optimizer.update(grads, opt_state, model)
        model = eqx.apply_updates(model, updates)

        return model, opt_state, loss

    return functools.partial(train_step, grid)


def checkpoint_view(model):
    """``model`` with each module's on-disk view (AIMIP frozen knobs: see
    AIMIPClassicalParams.for_checkpoint), so a checkpoint loads into an
    all-array template as well as into a frozen one."""
    return jax.tree_util.tree_map(
        lambda x: x.for_checkpoint() if hasattr(x, "for_checkpoint") else x,
        model, is_leaf=lambda x: hasattr(x, "for_checkpoint"))


def save_checkpoint(
    model,
    path: str | Path,
    *,
    dycore_options: dict | None = None,
) -> None:
    """Save a model / pytree checkpoint **atomically**.

    Serialises ``model`` (any pytree whose array leaves ``eqx`` can
    write — an :class:`eqx.Module`, or e.g. a ``(model, opt_state, ...)``
    tuple) to a temp file in the destination directory and then
    :func:`os.replace`-renames it onto ``path``.  The rename is atomic
    on POSIX, so a walltime kill mid-write can never leave a truncated
    or half-serialised checkpoint at ``path``: readers always see either
    the previous complete checkpoint or the new complete one, never a
    corrupt in-between (the non-atomic-write corruption source called
    out in #942).

    Parameters
    ----------
    model : eqx.Module or pytree
        Model / state to save.
    path : str or Path
        Destination file path for the checkpoint.
    dycore_options : dict or None
        The run's dycore options (``checkpoint_io.DYCORE_OPTION_KEYS`` ->
        bool), written beside the checkpoint (``*.dycore.json``) for the
        loaders' ``check_dycore_record``, under the two-phase protocol of
        ``write_dycore_record``.  Needs ``path`` with its ``.eqx`` suffix
        (the loaders resolve a suffix-less path to ``.eqx``).  None writes
        no record (a stale one is replaced by the save's uncommitted fence,
        then removed; reads as all off).
    """
    from legoesm.ml.checkpoint_io import (
        checkpoint_path, fence_dycore_record, knob_record_path,
        validate_dycore_options, write_dycore_record, write_knob_record,
    )

    path = Path(path)
    if dycore_options is not None:   # before anything is touched
        dycore_options = validate_dycore_options(dycore_options)
        if checkpoint_path(path) != path or path.is_symlink():
            raise ValueError(
                f"save_checkpoint(dycore_options=...) needs the .eqx path the "
                f"loaders resolve (not a symlink), got {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    # No stale record may pair with the new file: drop it once the new payload
    # is serialised, just before it replaces the old one, and write it after
    # (a serialisation failure keeps the old payload AND its record; a crash
    # between unlink and replace leaves no record, so an AIMIP checkpoint
    # then refuses to load; codex + GLM 2026-10-29).
    live = model
    model = checkpoint_view(model)
    try:
        eqx.tree_serialise_leaves(str(tmp), model)
        # phase 1: an uncommitted record stamped from tmp fences the rename
        # (for a None save over a stale record: an all-off marker, removed
        # in phase 2)
        # (sidecar of the literal entry: a suffix-less path's never touches
        # the separate ``.eqx`` file's)
        # (a None save is fenced by a bare uncommitted marker, removed once
        # the save is complete: it ends with no record = all off)
        if dycore_options is not None:
            stamp = write_dycore_record(path, dycore_options, payload=tmp,
                                        committed=False)
        else:
            fence = fence_dycore_record(path)
        knob_record_path(path).unlink(missing_ok=True)
        os.replace(tmp, path)
        write_knob_record(live, path)
        if dycore_options is not None:   # phase 2: commit
            write_dycore_record(path, dycore_options, stamp=stamp)
        else:
            fence.unlink(missing_ok=True)
    finally:
        # ``os.replace`` consumes ``tmp`` on success; this only fires if
        # serialisation raised, cleaning up the partial temp file.
        if tmp.exists():
            tmp.unlink()


def load_checkpoint(
    model_template: eqx.Module,
    path: str | Path,
) -> eqx.Module:
    """Load model checkpoint.

    Parameters
    ----------
    model_template : eqx.Module
        A model with the same structure (used for tree shape).
    path : str or Path
        File path of the checkpoint.

    Returns
    -------
    eqx.Module
        Model with loaded weights.
    """
    from legoesm.ml.checkpoint_io import load_checkpoint_or_fail
    return load_checkpoint_or_fail(str(path), model_template)
