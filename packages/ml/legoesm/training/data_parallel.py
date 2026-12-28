"""Data-parallel training: replicate the model across ranks, shard the ERA5
batch, average gradients each step.

Wraps the single-device per-sample training step (``training_driver``) in a
data-parallel layer so N ranks (1 GPU each) train the SAME replicated model on
DISTINCT ERA5 shards, averaging gradients every step. Because every rank applies
the identical averaged gradient, the replicas stay in sync without broadcasting
weights.

Multi-process is via ``jax.distributed`` (armed in the entry BEFORE any
``jax.numpy`` import). The cross-device gradient average uses the same collective
idiom the repo already uses spatially: ``jax.lax.pmean(x, axis_name)`` inside a
``jax.pmap(..., axis_name="data")`` — process-transparent under ``jax.distributed``.

The gradient-average helper is validated by a 2-CPU-device equivalence test
(``tests/ml/test_data_parallel.py``) BEFORE any GPU-hours: the data-parallel mean
gradient must match a serial batch-mean gradient bit-closely.
"""
from __future__ import annotations

import functools
import os

__all__ = [
    "mpi_rank_size",
    "shard_samples",
    "all_reduce_grad_mean",
    "build_dp_value_and_grad",
    "mpi_data_parallel_train_step",
    "mpi_data_parallel_training_loop",
    "data_parallel_value_and_grad",
    "data_parallel_training_loop",
    "build_spmd_train_step",
    "spmd_data_parallel_training_loop",
    "create_hybrid_mesh",
    "build_hybrid_spmd_train_step",
    "mpi_abort_on_uncaught",
]


def _abort_multirank_job(comm, *, code=1):
    """``MPI_Abort`` the whole job iff ``comm`` has more than one rank.

    ``comm=None`` resolves ``MPI.COMM_WORLD`` when ``mpi4py`` is importable, else
    no-ops (single process / laptop). Any failure to abort is swallowed so the
    caller's original exception is the one that propagates. Kept separate from the
    decorator so a fake comm (``.Get_size()``/``.Abort()``) can unit-test the
    rank-gate without a real MPI runtime.
    """
    if comm is None:
        try:
            from mpi4py import MPI

            comm = MPI.COMM_WORLD
        except Exception:
            return
    try:
        if comm.Get_size() > 1:
            import sys

            sys.stderr.flush()  # don't lose the traceback when Abort SIGKILLs us
            comm.Abort(code)
    except Exception:
        pass


def mpi_abort_on_uncaught(fn=None, *, comm=None, code=1):
    """Decorator: if the wrapped call raises under a MULTI-rank MPI job,
    ``MPI_Abort`` the whole job BEFORE propagating.

    Prevents a dead rank (OOM, NaN, a failed chunk load) from leaving its peers
    hung forever in the next gradient allreduce — the failure mode reported on the
    first 4xA100 T106 data-parallel run (#985), where an OOM on 3 of 4 ranks left
    rank 0 blocked in the allreduce until walltime (~11 h). Aborting on any rank
    converts that hang into an immediate, clean job death.

    A CLEAN ``SystemExit`` is exempt: ``--help`` and ``sys.exit(0)`` are not a
    dead rank, and aborting on them would turn printing the usage text into an
    MPI_Abort. The test matches the interpreter's own exit status rather than
    truthiness -- clean only for ``None`` and an integer zero, so
    ``sys.exit("usage error")`` (which exits 1) still aborts.

    Single-rank / no ``mpi4py`` -> transparent passthrough (the exception just
    propagates), so serial training and unit tests are unaffected. Usable bare
    (``@mpi_abort_on_uncaught``) or parameterised (``@mpi_abort_on_uncaught(comm=c)``).
    """
    import functools
    import sys
    import traceback

    def _deco(f):
        @functools.wraps(f)
        def _wrapped(*args, **kwargs):
            try:
                return f(*args, **kwargs)
            except SystemExit as exc:
                # A CLEAN exit is not a dead rank. ``--help`` and any
                # ``sys.exit(0)`` raise SystemExit(0) through this wrapper, and
                # aborting on it would turn "print the usage text" into
                # MPI_Abort. Anything else IS a failure and still aborts --
                # matching the interpreter, which exits 0 only for None and an
                # integer 0, and exits 1 for a string or any other object
                # (``sys.exit("")`` is a FAILING exit despite being falsy).
                if not (exc.code is None
                        or (isinstance(exc.code, int) and exc.code == 0)):
                    # MPI_Abort kills the process before the interpreter
                    # prints anything, so say why first.
                    print(f"[rank abort] SystemExit: {exc.code!r}",
                          file=sys.stderr, flush=True)
                    _abort_multirank_job(comm, code=code)
                raise
            except BaseException:
                traceback.print_exc()
                sys.stderr.flush()
                _abort_multirank_job(comm, code=code)
                raise

        return _wrapped

    return _deco if fn is None else _deco(fn)


def mpi_rank_size():
    """``(rank, num_processes)`` from MPI.

    RAISES if a multi-rank launcher IS present (SLURM/PMI/OMPI/MPICH env) but
    ``mpi4py`` init fails — otherwise every rank would silently train
    independently with NO cross-rank gradient average (16 diverging replicas,
    not one data-parallel model). Returns ``(0, 1)`` only when no multi-rank
    launcher is detected (single process / laptop), so ``num_processes <= 1``
    callers take their identity/serial path unchanged.
    """
    import os

    launcher = 1
    for v in ("SLURM_NTASKS", "PMI_SIZE", "OMPI_COMM_WORLD_SIZE", "MPI_LOCALNRANKS"):
        val = os.environ.get(v, "")
        if val.isdigit():
            launcher = max(launcher, int(val))
    try:
        from mpi4py import MPI

        comm = MPI.COMM_WORLD
        return comm.Get_rank(), comm.Get_size()
    except Exception as exc:
        if launcher > 1:
            raise RuntimeError(
                f"multi-rank launcher detected (size={launcher}) but mpi4py init "
                f"failed ({exc}); gradients would NOT be averaged across ranks -- "
                f"aborting"
            ) from exc
        return 0, 1


def reduce_validation_loss(total, count, sums, num_processes, *, comm=None):
    """Global held-out mean ``(loss, {term: mean})`` over the windows that
    exist, or ``(None, {})`` when no rank scored any.

    A COLLECTIVE: every rank must call it, including an idle one (``count``
    0, ``sums`` {}) -- returning early on such a rank left the others blocked
    in the allreduce for the rest of the walltime (GLM). Sum and count are
    reduced together, so the mean is over real windows, not over ranks.
    """
    if num_processes <= 1:
        if not count:
            return None, {}
        return total / count, {k: v / count for k, v in sums.items()}
    if comm is None:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    from mpi4py import MPI as _MPI
    g_total = float(comm.allreduce(float(total), op=_MPI.SUM))
    g_count = int(comm.allreduce(int(count), op=_MPI.SUM))
    # An idle rank has no term names of its own: take the union.
    names = sorted(set().union(*comm.allgather(sorted(sums))))
    g_sums = {k: float(comm.allreduce(float(sums.get(k, 0.0)), op=_MPI.SUM))
              for k in names}
    if g_count == 0:
        return None, {}
    return g_total / g_count, {k: v / g_count for k, v in g_sums.items()}


def shard_samples(items, process_id, num_processes, *, drop_remainder=True):
    """Contiguous, disjoint, equal split of a sample list across ranks.

    With ``drop_remainder`` (default) every rank gets ``len(items)//num_processes``
    items so collectives stay balanced (an unequal split would deadlock a pmean).
    Single process -> identity.
    """
    n = len(items)
    if num_processes <= 1:
        return list(items)
    if drop_remainder:
        per = n // num_processes
    else:
        per = -(-n // num_processes)  # ceil
    start = process_id * per
    return list(items[start:start + per])


# Non-finite-guard abort threshold: a per-scene skip is expected (that is the
# guard's purpose); an epoch skipping more than this FRACTION of its steps is
# systemic and raises instead of silently no-op "training" (GLM 2026-08-16
# guard review). Not a config knob: a run that needs to raise it is a run
# that needs diagnosing.
_SKIP_ABORT_FRACTION = 0.25


# ======================================================================
# PRIMARY multi-node path: 1 GPU per rank, cross-RANK gradient average via MPI.
# (The pmap helper below is the multi-GPU-PER-PROCESS sub-case.)
# ======================================================================

def all_reduce_grad_mean(grad, num_processes, *, comm=None, bucket=True,
                         grad_reduce="mpi"):
    """Cross-RANK (process) gradient MEAN via mpi4jax ``allreduce(SUM) / N``.

    ``grad_reduce``: ``"mpi"`` (default) sums each packed buffer with
    mpi4jax, staged through host memory.  ``"xla"`` sums it ON THE DEVICES
    with an XLA collective over every ``jax.distributed`` process (NCCL on
    GPU, gloo on CPU), same dtype; it needs ``jax.distributed`` initialised
    with ``jax.process_count() == num_processes`` and one local device per
    process, and raises otherwise (no fallback).  4 A100s, sfno_full, 2.2 GB
    float64 gradient: the mpi path took 2.44 s of a 3.8 s step.  ``"xla"``
    requires ``bucket=True``.  ``LEGOESM_DP_REDUCE_CROSSCHECK=1`` additionally
    runs the mpi sum on the same buffer and logs the difference (see
    :func:`_log_reduce_crosscheck`); it adds collectives, so every rank must
    see the same value (a rank without it would hang the others).

    The primary multi-node data-parallel reduction: each rank (1 GPU) computes a
    local gradient on its ERA5 shard; this averages the gradient pytree across
    all ranks so every rank applies the identical update (replicas stay in sync).
    Reuses ``legoesm.parallel.reductions.global_sum_mpi`` (AD-safe: full VJP via
    ``allreduce(SUM)``). ``num_processes <= 1`` -> identity (single-rank / laptop).

    ``bucket`` (default True): pack all inexact leaves of a given dtype into
    ONE flat buffer and issue a SINGLE ``allreduce`` per dtype, instead of one
    collective PER LEAF. A big model (SFNO, neural-GCM) has hundreds of
    parameter leaves; the per-leaf reduction pays hundreds of full network
    latencies per step, and the multi-GPU leg is latency-bound (the halo-count
    analysis and the Derecho f64≈f32 curves), so bucketing collapses that to
    one (or a few, if dtypes are mixed) message per step. The reduction stays
    in each leaf's NATIVE dtype (grouping BY dtype — no lossy promotion), so
    the averaged gradient is NUMERICALLY equivalent to the per-leaf path: it
    reduces the identical values in the identical dtype. It is not bit-for-bit
    guaranteed across all rank counts — floating ``SUM`` is non-associative and
    packing changes each message's size, which can lead MPI to pick a
    different reduction tree, so at ≥3 ranks the two paths may differ in the
    last ULP (exactly as two ``allreduce`` calls on different buffer sizes
    already can). Set ``bucket=False`` to force the legacy per-leaf reduction.

    Only INEXACT (float/complex) leaves are reduced; non-inexact leaves (int
    counters) and non-array leaves pass through untouched — the same leaves a
    real ``jax.grad`` pytree never carries as gradients. Python float scalars
    ARE reduced (normalized to arrays, matching the legacy ``tree_map`` which
    also arrays them).
    """
    if grad_reduce not in ("mpi", "xla"):
        raise ValueError(f"grad_reduce must be 'mpi' or 'xla', got {grad_reduce!r}")
    if grad_reduce == "xla":
        if not bucket:
            raise ValueError("grad_reduce='xla' requires bucket=True")
        check_xla_grad_reduce(num_processes)
    if num_processes <= 1:
        return grad
    import jax
    import jax.numpy as jnp
    from legoesm.parallel.reductions import global_sum_mpi

    inv = 1.0 / float(num_processes)
    if not bucket:
        return jax.tree_util.tree_map(
            lambda g: global_sum_mpi(g, comm=comm) * inv, grad)

    def _as_inexact_array(leaf):
        """Return ``leaf`` as an array iff it is inexact (float/complex) —
        including a Python float scalar, which the legacy per-leaf path also
        reduced (and arrayed). Returns ``None`` for anything not reducible
        (ints, None, exotic leaves), which then passes through untouched."""
        try:
            arr = jnp.asarray(leaf)
        except (TypeError, ValueError):
            return None
        return arr if jnp.issubdtype(arr.dtype, jnp.inexact) else None

    leaves, treedef = jax.tree_util.tree_flatten(grad)
    normalized = [_as_inexact_array(leaf) for leaf in leaves]
    # Bucket the reducible leaves by dtype, preserving first-seen order for
    # determinism across ranks (every rank has the identical pytree, so the
    # bucket order agrees).
    buckets: dict[object, list[int]] = {}
    for i, arr in enumerate(normalized):
        if arr is not None:
            buckets.setdefault(arr.dtype, []).append(i)

    out = list(leaves)
    clock = _phase_clock()
    for dtype, idxs in buckets.items():
        arrs = [normalized[i] for i in idxs]
        shapes = [a.shape for a in arrs]
        sizes = [int(a.size) for a in arrs]
        packed = jnp.concatenate([a.reshape(-1) for a in arrs], axis=0)
        clock(f"pack[{dtype},{packed.size}]", packed)
        if clock.on:
            import logging
            paths = [jax.tree_util.keystr(k) for k, _ in
                     jax.tree_util.tree_flatten_with_path(grad)[0]]
            big = sorted(((sizes[j], paths[i], shapes[j])
                          for j, i in enumerate(idxs)), reverse=True)[:8]
            logging.getLogger(__name__).info("dp largest gradient leaves: %s", big)
        if grad_reduce == "xla":
            # Completed before returning, so no mpi4jax collective issued
            # afterwards can interleave with this one (an XLA collective
            # and an mpi4jax one in flight together deadlocked an MPAS run).
            summed = jax.block_until_ready(_xla_process_sum(packed))
            if os.environ.get("LEGOESM_DP_REDUCE_CROSSCHECK", "") == "1":
                _log_reduce_crosscheck(packed, summed, num_processes, comm)
            reduced = summed * inv
        else:
            reduced = global_sum_mpi(packed, comm=comm) * inv   # ONE allreduce
        clock("allreduce", reduced)
        offset = 0
        for i, shape, size in zip(idxs, shapes, sizes):
            out[i] = reduced[offset:offset + size].reshape(shape)
            offset += size
        clock(f"unpack[{len(idxs)} leaves]", [out[i] for i in idxs])
    clock.report()
    return jax.tree_util.tree_unflatten(treedef, out)


def check_xla_grad_reduce(num_processes):
    """Raise unless the XLA path can sum over exactly ``num_processes``
    processes, one device each."""
    import jax
    if jax.process_count() != num_processes:
        raise RuntimeError(
            f"grad_reduce='xla' needs jax.distributed over the {num_processes} "
            f"data-parallel ranks, but jax.process_count() = "
            f"{jax.process_count()} (jax.distributed not initialised: the WB "
            f"trainer joins the processes only under srun, one task per GPU)")
    if jax.local_device_count() != 1:
        raise RuntimeError(
            f"grad_reduce='xla' needs one device per process, this process "
            f"has {jax.local_device_count()}")


@functools.lru_cache(maxsize=None)
def _xla_process_sum_fn():
    """``(sharding, jitted sum)`` over a 1-D mesh of every process's device;
    built once per process so the sum compiles once per buffer shape."""
    import jax
    import numpy as np
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P
    from legoesm.parallel.shard_map_compat import shard_map

    mesh = Mesh(np.array(jax.devices()), ("proc",))
    fn = jax.jit(shard_map(lambda b: jax.lax.psum(b, "proc"), mesh=mesh,
                           in_specs=P("proc"), out_specs=P()))
    return NamedSharding(mesh, P("proc")), fn


def _xla_process_sum(x):
    """Sum the 1-D per-process array ``x`` over every process with one XLA
    all-reduce; returns this process's copy of the sum, on its device."""
    import jax

    sharding, fn = _xla_process_sum_fn()
    n = jax.process_count()
    row = jax.device_put(x[None], jax.local_devices()[0])
    glob = jax.make_array_from_single_device_arrays(
        (n,) + tuple(x.shape), sharding, [row])
    return fn(glob).addressable_data(0)[0]


def _log_reduce_crosscheck(packed, summed, num_processes, comm):
    """Log how far the XLA sum ``summed`` is from the mpi4jax sum of the same
    ``packed`` buffer, against the elementwise bound (VOTED 3-0, 2026-11-11)
    ``|S_xla - S_mpi| <= 2 (n - 1) eps sum_r |g_r|``: each path's recursive
    summation error is at most ``(n - 1) eps sum_r |g_r|``.  Numbers only."""
    import logging

    import jax.numpy as jnp
    from legoesm.parallel.reductions import global_sum_mpi

    s_mpi = global_sum_mpi(packed, comm=comm)
    mag = global_sum_mpi(jnp.abs(packed), comm=comm)
    d = jnp.abs(summed - s_mpi)
    bound = 2.0 * (num_processes - 1) * jnp.finfo(packed.dtype).eps * mag
    nz = jnp.abs(s_mpi) > 0
    logging.getLogger(__name__).info(
        "dp reduce crosscheck %s n=%d el=%d: max|xla-mpi|=%.3e "
        "max rel (|S|>0)=%.3e max|S|=%.3e max diff/bound=%.3e "
        "n over bound=%d", packed.dtype, num_processes, packed.size,
        float(d.max()),
        float(jnp.max(jnp.where(nz, d / jnp.where(nz, jnp.abs(s_mpi), 1), 0))),
        float(jnp.abs(s_mpi).max()),
        float(jnp.max(jnp.where(bound > 0, d / jnp.where(bound > 0, bound, 1),
                                jnp.where(d > 0, jnp.inf, 0)))),
        int(jnp.sum(d > bound)))


def build_dp_value_and_grad(loss_fn):
    """Build the ONE jitted ``(params, sample) -> (loss, grad)`` for a DP run.

    MUST be called ONCE, OUTSIDE the epoch/sample loops (that is the whole
    point — see #1364). ``loss_fn(params, sample) -> scalar``.

    Why this exists (#1364, host-RAM leak ~0.27 GB/step/rank at T106):
    the loop previously called a bare ``jax.value_and_grad(loss_fn)`` per
    sample with NO jit anywhere in the path. The WB rollout is a
    ``lax.scan`` of a ``jax.checkpoint``-ed step (``spectral_rollout``), and
    an EAGER ``lax.scan`` re-compiles on every call: each ``bind`` builds a
    fresh jaxpr, misses the primitive-callable cache, and XLA compiles a new
    executable that is then retained. Measured on CPU (JAX 0.10.1, 60 calls,
    slope over the second half, each arm in its own process):

        eager, factory rebuilt per step : 4 compiles/call, 4.32 MB/call, 121 ms
        eager, factory hoisted          : 4 compiles/call, 3.73 MB/call, 128 ms
        jit(value_and_grad)             : 0 compiles after the 1st, 0.000 MB/call, 14 ms

    i.e. hoisting the closure alone does NOT fix it (both eager arms leak;
    that A/B is the one reported on #1364) — the jit is what flattens it.
    This mirrors the already-shipped single-device fix in
    ``training_driver._build_train_step``, whose docstring records the same
    defect as "the documented ~1.5 GiB/sample leak".

    THE TRAP: this must not be called per step. ``jax.value_and_grad(loss_fn)``
    returns a NEW function object each call, and ``jit`` caches on the wrapped
    callable's identity — so a per-step ``eqx.filter_jit(jax.value_and_grad(...))``
    misses the cache every step and recompiles exactly as the eager path did.
    Build here, hoisted; call the result in the loop.

    ``eqx.filter_jit`` (not bare ``jax.jit``) matches the repo idiom and lets a
    sample carry non-array leaves. Every leaf the WB sample actually carries is
    an array (``_sample_to_host`` = ``jax.device_get``, so numpy), so nothing is
    silently frozen as static. No buffer donation (``donate="none"`` is the
    equinox default; donation conflicts with reverse-mode AD — the segment's
    ``.raw`` non-donating variant is used inside for the same reason).

    STATIC-LEAF HAZARD, and why the loop is already immune. ``eqx.is_array(1.0)
    is False``, so a per-sample-varying bare Python float/int leaf would be
    frozen as STATIC and retrace every step. MEASURED: three samples carrying a
    varying Python-float leaf give 3 traces in 3 calls. The loop's
    ``jax.device_put(sample)`` (#1286 fix A) converts EVERY leaf, Python scalars
    included, to ``ArrayImpl`` — the same three samples then give 1 trace. So
    #1286's host-resident transfer and this fix are coupled: dropping the
    ``device_put`` would reintroduce per-step retracing here. Locked by
    ``test_device_put_immunizes_python_scalar_leaf``.

    RETRACE GUARD. What ``device_put`` cannot normalize is a per-sample SHAPE
    change (a ragged shard, a stray sample at another resolution), which
    retraces and recompiles exactly as #1364 did. The returned callable
    therefore exposes ``.n_traces()``, the number of times ``loss_fn``'s body
    was traced; the training loop checks it and warns loudly, so a multi-hour
    job reports the cause in its log instead of being OOM-killed silently.
    """
    import equinox as eqx
    import jax

    traces = {"n": 0}

    def _counted(params, sample):
        # Python body -> runs once per TRACE, never per call. This is the
        # cheapest honest instrument for "did it retrace?" and needs no
        # JAX-internal compile counters (which move between versions).
        traces["n"] += 1
        return loss_fn(params, sample)

    jitted = eqx.filter_jit(jax.value_and_grad(_counted))

    def value_and_grad_fn(params, sample):
        return jitted(params, sample)

    value_and_grad_fn.n_traces = lambda: traces["n"]
    return value_and_grad_fn


_OPT_STEP_CACHE: list[tuple[object, object]] = []
_OPT_STEP_CACHE_MAX = 8


def _get_jitted_opt_step(optimizer):
    """Return a cached ``eqx.filter_jit``-compiled ``(grad, opt_state, params) ->
    (params, opt_state)`` step for ``optimizer``, avoiding hundreds of eager
    per-leaf elementwise kernels on every training step."""
    import equinox as eqx

    for opt_ref, fn in _OPT_STEP_CACHE:
        if opt_ref is optimizer:
            return fn

    def _opt_apply(grad, opt_state, params):
        updates, new_opt_state = optimizer.update(grad, opt_state, params)
        new_params = apply_param_updates(params, updates)
        return new_params, new_opt_state, updates

    fn = eqx.filter_jit(_opt_apply)
    if len(_OPT_STEP_CACHE) >= _OPT_STEP_CACHE_MAX:
        _OPT_STEP_CACHE.pop(0)
    _OPT_STEP_CACHE.append((optimizer, fn))
    return fn


def mpi_data_parallel_train_step(value_and_grad_fn, params, opt_state, optimizer,
                                 sample, num_processes, *, comm=None,
                                 grad_reduce="mpi"):
    """One data-parallel step: local value+grad on this rank's sample, mean the
    gradient across ranks, then ``optimizer.update`` + ``apply_updates``.

    ``value_and_grad_fn(params, sample) -> (loss, grad)`` — a PREBUILT callable
    (see :func:`build_dp_value_and_grad`), NOT a raw loss. The caller owns
    building it once outside the loop; constructing it here would recompile the
    rollout every step (#1364).

    The cross-rank average and the optimizer update stay OUTSIDE the jit: the
    gradient allreduce is one mpi4jax collective per dtype per step and its
    ordering semantics are unchanged by this fix.

    NON-FINITE GUARD. A single sample whose loss or gradient is non-finite
    must not poison the parameters: one NaN gradient element makes the
    optimizer update NaN, every later sample then reports a NaN loss, and
    the whole epoch is lost — exactly how the WeatherBench classical arm
    died twice (jobs 26929456/26956014: ERA5 scene 2016-09-01 06Z produces
    NaN gradients under XLA fusion while the de-optimized program is finite;
    the mechanism hunt continues on that pinned scene). The guard SKIPS the
    optimizer update for that sample, logs it loudly with the loss value,
    and returns a NaN loss so the caller can exclude it from the epoch mean
    — silently averaging it in would hide the skip. The finiteness check is
    agreed across ranks (allreduce MIN on the flag, plain control flow
    outside jit) so replicas never diverge on whether an update happened.

    ``grad_reduce``: how the gradient is summed, see :func:`all_reduce_grad_mean`.

    Because every rank applies the same cross-rank-averaged gradient, the
    replicas remain identical without any weight broadcast. Returns
    ``(params, opt_state, loss)`` — loss is NaN when the sample was skipped.
    """
    import jax
    import jax.numpy as jnp

    # Opt-in per-phase timing (LEGOESM_DP_PHASE_TIMING=1): each phase is
    # synchronised with block_until_ready so device work is charged to the
    # phase that launched it; off by default (the syncs cost a little).
    phases = _phase_clock()
    loss, grad = value_and_grad_fn(params, sample)
    phases("value_and_grad", (loss, grad))

    # LOCAL finiteness as ONE device scalar (single host sync), agreed
    # across ranks BEFORE the gradient allreduce — a poisoned gradient is
    # never transmitted, and the flag collective replaces (not adds to) the
    # wasted gradient reduction on bad steps (codex finding 2). The check
    # runs outside jit/grad, so the non-AD-safe MIN reduction is fine.
    _leaf_ok = [jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad)
                if hasattr(g, "shape")]
    finite = bool(jnp.isfinite(loss)
                  & jnp.all(jnp.stack(_leaf_ok)) if _leaf_ok
                  else jnp.isfinite(loss))
    if num_processes > 1:
        from legoesm.parallel.reductions import global_min_mpi
        finite = bool(float(global_min_mpi(
            jnp.asarray(1.0 if finite else 0.0), comm=comm)) > 0.5)
    if not finite:
        import logging
        logging.getLogger(__name__).warning(
            "NON-FINITE loss/gradient on this data-parallel step (local "
            "loss=%s; under MPI the bad sample may be another rank's) — "
            "optimizer update SKIPPED, parameters and optimizer state "
            "unchanged, LR schedule not advanced. Investigate the scene "
            "(per-sample scan: scripts/tmp/_probe_wb_grad_nan.py).",
            float(loss))
        return params, opt_state, jnp.asarray(float("nan"))
    phases("finite_check", None)

    grad = all_reduce_grad_mean(grad, num_processes, comm=comm,
                                grad_reduce=grad_reduce)
    phases("grad_allreduce", grad)
    import logging
    from legoesm.ml.training import part_norms
    logging.getLogger(__name__).info("gradient size before the cut: %s", " ".join(
        f"{k.strip(".[]'") or 'all'} {float(v):.6g}" for k, v in part_norms(grad).items()))
    params, opt_state, _ = optimizer_step(optimizer, grad, opt_state, params)
    phases("optimizer_update", params)
    if num_processes > 1:
        from legoesm.parallel.reductions import global_sum_mpi
        loss = global_sum_mpi(loss, comm=comm) / float(num_processes)
    phases("loss_allreduce", loss)
    phases.report()
    return params, opt_state, loss


def _phase_clock():
    """``clock(name, tree)`` charges the time since the previous call to
    ``name`` after ``block_until_ready(tree)``; ``clock.report()`` logs one
    line.  A no-op unless ``LEGOESM_DP_PHASE_TIMING=1``."""
    import os

    if os.environ.get("LEGOESM_DP_PHASE_TIMING", "") != "1":
        def clock(name, tree):
            return None
        clock.report = lambda: None
        clock.on = False
        return clock

    import logging
    import time

    import jax

    t = [time.perf_counter()]
    rows = []

    def clock(name, tree):
        if tree is not None:
            jax.block_until_ready(tree)
        now = time.perf_counter()
        rows.append(f"{name}={now - t[0]:.3f}")
        t[0] = now

    clock.report = lambda: logging.getLogger(__name__).info(
        "dp phases (s): %s", " ".join(rows))
    clock.on = True
    return clock


def optimizer_step(optimizer, grad, opt_state, params):
    """``optimizer.update`` + :func:`apply_param_updates`, compiled once per
    optimizer: returns ``(params, opt_state, updates)``.  The ONE compiled
    update the training step and the gradient-access gate share, so the
    gate's rehearsed steps are the run's steps bit for bit (an eager copy
    rounds differently from the compiled one)."""
    return _get_jitted_opt_step(optimizer)(grad, opt_state, params)


def apply_param_updates(params, updates):
    """Write an optimizer update into the parameters.  The ONE application the
    training step and the gradient-access gate share, so the gate's check that
    an update reaches the parameters tests the path the run actually takes."""
    import optax
    return optax.apply_updates(params, updates)


def _prefetched(samples, todo):
    """Yield ``(i_step, samples[k])`` for ``todo = [(i_step, k), ...]`` in
    order, reading the NEXT sample in one background thread while the caller
    works on the current one (host reads only; a lazy state-cache list costs
    ~1 s per record).  A read error re-raises here, in the caller's thread,
    at the step that needed the sample; the thread is joined on exit."""
    from concurrent.futures import ThreadPoolExecutor

    if not todo:
        return
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        nxt = pool.submit(samples.__getitem__, todo[0][1])
        for j, (i_step, _k) in enumerate(todo):
            cur = nxt.result()
            if j + 1 < len(todo):
                nxt = pool.submit(samples.__getitem__, todo[j + 1][1])
            yield i_step, cur
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def epoch_permutation(seed: int, epoch: int, n: int):
    """The sample order of ``epoch``: a permutation of ``range(n)`` that depends
    only on ``(seed, epoch, n)``."""
    import numpy as np
    return np.random.default_rng([int(seed), int(epoch)]).permutation(int(n))


def _ema_step(tree, params, decay):
    return _ema_jit()(tree, params, float(decay))


@functools.cache
def _ema_jit():
    # One compile per run: ``decay`` is a Python float, static under filter_jit.
    import equinox as eqx
    from legoesm.training.ema import ema_update
    return eqx.filter_jit(ema_update)


@mpi_abort_on_uncaught
def mpi_data_parallel_training_loop(loss_fn, params, opt_state, optimizer,
                                    local_samples, n_epochs, num_processes, *,
                                    comm=None, on_epoch=None, start_epoch=0,
                                    place=None, on_step=None,
                                    start_step=0, start_losses=(),
                                    start_skipped=0, epoch_order=None,
                                    value_and_grad_fn=None, ema=None,
                                    ema_decay=0.0, grad_reduce="mpi"):
    """Per-rank loop over this rank's ERA5 shard, gradients averaged across ranks
    each step. All ranks run lockstep (balanced shards from ``shard_samples`` with
    ``drop_remainder``), so the per-step ``allreduce`` never deadlocks. Rank-0
    logging/checkpointing belongs in ``on_epoch(epoch, mean_loss)``. Returns
    ``(params, opt_state, history)``.

    ``loss_fn(params, sample) -> scalar`` is jitted ONCE here, before the loops
    (:func:`build_dp_value_and_grad`); every sample then reuses that single
    traced forward+adjoint. Building it inside either loop reintroduces #1364.

    ``start_epoch`` resumes a run: epochs before it are not re-run, and the
    epoch INDEX passed to ``on_epoch`` keeps counting from where the previous
    job stopped, so its checkpoints do not overwrite that job's.  The learning
    -rate schedule is NOT re-derived from it — the schedule position lives in
    the optimizer state, which a resuming caller restores.

    ``place(sample)`` stages one host sample on the device(s); default
    ``jax.device_put``.  A column-sharded run passes its mesh placement here.

    Mid-epoch resume: ``start_step`` skips that many samples of epoch
    ``start_epoch`` (the sample order is fixed), seeding its running mean with
    ``start_losses`` and its skip count with ``start_skipped``.
    ``on_step(epoch, n_done, losses, n_skipped, params, opt_state)`` runs after
    every step on every rank and holds what such a resume needs.

    ``epoch_order(epoch) -> permutation of range(len(local_samples))`` visits
    the samples in that order (a per-epoch shuffle).  It must be a pure function
    of the epoch, so every process and every resume of an epoch draws the same
    order and ``start_step`` skips the same samples; None = the stored order.

    ``value_and_grad_fn``: a callable already built by
    :func:`build_dp_value_and_grad` from this ``loss_fn`` (the gradient-access
    gate builds it first; passing it here avoids a second compile).  None =
    build it here.

    ``ema``: a dict ``{"tree": params-shaped tree}`` updated in place after
    every ACCEPTED step as ``tree <- ema_decay * tree + (1 - ema_decay) *
    params`` (training/ema.py); a skipped (non-finite) step leaves it alone.
    It is updated before ``on_step``/``on_epoch`` run, so those see the EMA of
    the same step.  None = no EMA.

    ``grad_reduce``: passed to :func:`mpi_data_parallel_train_step`.
    """
    if not 0 <= start_epoch <= n_epochs:
        raise ValueError(
            f"start_epoch={start_epoch} outside [0, n_epochs={n_epochs}]")
    if not 0 <= start_step < max(1, len(local_samples)):
        raise ValueError(
            f"start_step={start_step} outside [0, {len(local_samples)})")
    if start_step and len(start_losses) + start_skipped != start_step:
        raise ValueError(
            f"start_step={start_step} but {len(start_losses)} losses + "
            f"{start_skipped} skipped were carried")
    import jax

    # #1364: ONE trace/compile for the whole run. Hoisted above BOTH loops --
    # inside either one it would be rebuilt per step and recompile every time.
    if value_and_grad_fn is None:
        value_and_grad_fn = build_dp_value_and_grad(loss_fn)
    place = jax.device_put if place is None else place
    n_traces = getattr(value_and_grad_fn, "n_traces", None)
    retrace_warned = False
    n_steps_done = 0

    history = []
    for epoch in range(start_epoch, n_epochs):
        first = epoch == start_epoch and start_step > 0
        losses = list(start_losses) if first else []
        n_skipped = start_skipped if first else 0
        order = (range(len(local_samples)) if epoch_order is None
                 else epoch_order(epoch))
        todo = [(i, k) for i, k in enumerate(order)
                if not (first and i < start_step)]
        for i_step, sample in _prefetched(local_samples, todo):
            import time as _time
            _t0 = _time.perf_counter()
            # #1286 fix A: samples are kept HOST-resident (numpy leaves) so the
            # whole training set is never parked in device memory; move ONE
            # sample onto the device here and let it free at the next iteration.
            # A no-op (cheap) when the sample is already device-resident (the
            # legacy eager path), so this is safe for both.
            sample = place(sample)
            params, opt_state, loss = mpi_data_parallel_train_step(
                value_and_grad_fn, params, opt_state, optimizer, sample,
                num_processes, comm=comm, grad_reduce=grad_reduce)
            # Non-finite-guard contract: NaN loss = the step SKIPPED this
            # sample's update (see mpi_data_parallel_train_step). Excluded
            # from the epoch mean — one poisoned scene must not turn the
            # epoch's reported loss into NaN — and counted loudly instead.
            if float(loss) != float(loss):   # NaN check without importing math
                n_skipped += 1
            else:
                losses.append(float(loss))
                if ema is not None:
                    ema["tree"] = _ema_step(ema["tree"], params, ema_decay)
            import logging as _logging
            _logging.getLogger(__name__).info(
                "epoch %d step %d/%d loss=%.6g %.1f s", epoch, i_step + 1,
                len(local_samples), float(loss), _time.perf_counter() - _t0)
            n_steps_done += 1
            if on_step is not None:
                on_step(epoch, i_step + 1, losses, n_skipped, params, opt_state)
            # #1364 retrace guard: with fixed-shape samples the rollout must be
            # traced exactly once for the whole run. More than that means a
            # per-sample leaf is going STATIC under filter_jit (a bare Python
            # float/int rather than an array), which recompiles + retains an
            # executable every step -- the leak this fix removes. Fail loud in
            # the log rather than let a multi-hour job get OOM-killed silently.
            if (not retrace_warned and n_traces is not None
                    and n_steps_done >= 2 and n_traces() > 1):
                import logging
                logging.getLogger(__name__).warning(
                    "#1364 RETRACE DETECTED: the loss was traced %d times in "
                    "%d steps (expected 1). This run recompiles the rollout "
                    "per step and will leak host RAM. Candidate causes, in "
                    "order: samples differ in SHAPE/dtype across steps; a "
                    "per-sample leaf is a bare Python float/int (static under "
                    "filter_jit) because the loop's device_put was removed; or "
                    "the jit was dropped/rebuilt inside the loop.",
                    n_traces(), n_steps_done)
                retrace_warned = True
        mean_loss = (sum(losses) / len(losses)
                     if losses else float("nan"))
        if n_skipped:
            import logging
            logging.getLogger(__name__).warning(
                "epoch %d: %d/%d data-parallel step(s) SKIPPED on a "
                "non-finite loss/gradient (on SOME rank, under MPI); the "
                "epoch mean covers the %d ACCEPTED steps. The LR schedule "
                "advances per accepted step, so it ends short by the "
                "cumulative skip count — accepted semantics (codex "
                "2026-08-16 guard review, finding 3).",
                epoch, n_skipped, n_skipped + len(losses), len(losses))
            # SKIP-RATE ABORT (GLM guard review): the guard exists for a few
            # pathological scenes. If a large fraction of an epoch skips, the
            # cause is systemic (diverged weights, a bad LR, a broken change)
            # and "training" has become a silent no-op — fail loudly instead.
            _total = n_skipped + len(losses)
            if n_skipped > max(1, int(_SKIP_ABORT_FRACTION * _total)):
                raise RuntimeError(
                    f"epoch {epoch}: {n_skipped}/{_total} steps skipped on "
                    f"non-finite loss/gradient (> "
                    f"{_SKIP_ABORT_FRACTION:.0%} abort threshold). This is "
                    "systemic — not the per-scene guard's job. Stop and "
                    "diagnose (per-sample scan: "
                    "scripts/tmp/_probe_wb_grad_nan.py).")
        history.append(mean_loss)
        if on_epoch is not None:
            on_epoch(epoch, mean_loss, params, opt_state)   # CURRENT params (not a stale closure)
    # #1364: report the trace count POSITIVELY. Reading the absence of the
    # warning above requires knowing the guard was wired in at all; this line
    # makes a healthy run state the fact ("traced 1x over N steps") in its own
    # log, so the leak's absence is evidence rather than an inference.
    if n_traces is not None:
        import logging
        logging.getLogger(__name__).info(
            "#1364: rollout traced %dx over %d steps (1 = compiled once, "
            "no per-step recompile)", n_traces(), n_steps_done)
    return params, opt_state, history


# ======================================================================
# Multi-GPU-PER-PROCESS sub-case: average across a process's LOCAL devices.
# STRICTLY local-device only -- does NOT average across MPI ranks/processes. For
# multi-node (1 GPU/rank) use the mpi_data_parallel_* path above. Composing the
# two (local pmean THEN cross-rank all_reduce_grad_mean) is possible but unused.
# ======================================================================

def data_parallel_value_and_grad(loss_fn, params, batched_args):
    """Per-device ``value_and_grad`` of ``loss_fn(params, x)`` over the leading
    axis of ``batched_args``, mean-reduced across devices.

    ``batched_args`` has a leading axis of size ``jax.local_device_count()`` (one
    sample slice per device). Returns ``(mean_loss, mean_grad)`` with the gradient
    averaged across this process's LOCAL devices only -- it does NOT reduce across
    MPI ranks/processes (use ``all_reduce_grad_mean`` for that).

    Single-device -> serial mean over the batch axis (no pmap), so the same code
    path runs on one GPU or a laptop.
    """
    import jax
    import jax.numpy as jnp

    n_dev = jax.local_device_count()

    leaves = jax.tree.leaves(batched_args)
    n_batch = int(leaves[0].shape[0]) if leaves and hasattr(leaves[0], "shape") and leaves[0].ndim >= 1 else n_dev
    n_use = min(n_dev, n_batch)

    if n_use <= 1:
        # serial: vmap value_and_grad over the batch axis, mean-reduce
        losses, grads = jax.vmap(
            jax.value_and_grad(loss_fn), in_axes=(None, 0))(params, batched_args)
        mean_grad = jax.tree_util.tree_map(lambda g: jnp.mean(g, axis=0), grads)
        return jnp.mean(losses), mean_grad

    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from legoesm.parallel.shard_map_compat import shard_map

    mesh = Mesh(jax.local_devices()[:n_use], ("data",))
    rep = NamedSharding(mesh, P())
    p_placed = jax.tree_util.tree_map(lambda a: jax.device_put(a, rep), params)
    b_placed = jax.tree_util.tree_map(
        lambda a: jax.device_put(
            a, NamedSharding(mesh, P("data", *([None] * (a.ndim - 1))))
        ),
        batched_args,
    )
    p_spec = jax.tree_util.tree_map(lambda _: P(), p_placed)
    b_spec = jax.tree_util.tree_map(
        lambda a: P("data", *([None] * (a.ndim - 1))), b_placed
    )

    def _step(p, x_slice):
        x_one = jax.tree_util.tree_map(lambda a: a[0], x_slice)
        loss, grad = jax.value_and_grad(loss_fn)(p, x_one)
        return jax.lax.pmean(loss, "data"), jax.lax.pmean(grad, "data")

    mean_loss, mean_grad = shard_map(
        _step,
        mesh=mesh,
        in_specs=(p_spec, b_spec),
        out_specs=(P(), p_spec),
        check_vma=False,
    )(p_placed, b_placed)
    return mean_loss, mean_grad


def data_parallel_training_loop(loss_fn, params, opt_state, optimizer,
                                sample_batches, n_epochs, *, on_epoch=None):
    """Data-parallel training over ``sample_batches`` for ``n_epochs``.

    Each batch has a leading device axis (``jax.local_device_count()``). Per step:
    average the gradient across devices/ranks, then ``optimizer.update`` +
    ``apply_updates`` — identical on every rank, so replicas stay in sync.

    ``on_epoch(epoch, mean_loss)`` is called once per epoch (rank-0 logging /
    checkpointing belongs there). Returns ``(params, opt_state, history)``.
    """
    import optax

    history = []
    for epoch in range(n_epochs):
        epoch_losses = []
        for batched_args in sample_batches:
            mean_loss, mean_grad = data_parallel_value_and_grad(
                loss_fn, params, batched_args)
            params, opt_state, _ = optimizer_step(
                optimizer, mean_grad, opt_state, params)
            epoch_losses.append(float(mean_loss))
        mean_epoch_loss = sum(epoch_losses) / max(len(epoch_losses), 1)
        history.append(mean_epoch_loss)
        if on_epoch is not None:
            on_epoch(epoch, mean_epoch_loss, params, opt_state)   # CURRENT params
    return params, opt_state, history


def _all_finite(tree, loss):
    import jax
    import jax.numpy as jnp

    ok = jnp.isfinite(loss)
    for leaf in jax.tree.leaves(tree):
        ok = ok & jnp.all(jnp.isfinite(leaf))
    return ok


def build_spmd_train_step(
    loss_fn,
    optimizer,
    mesh=None,
    *,
    n_accum: int = 1,
    donate: bool = False,
):
    """Build a single-program XLA-fused multi-GPU / Cloud TPU Pod training step.

    Uses ``jax.sharding.Mesh`` + ``shard_map`` with ``jax.lax.pmin`` (global
    finiteness agreement) and ``jax.lax.pmean`` (cross-device gradient and loss
    reduction) fused with ``optimizer.update`` + ``optax.apply_updates`` inside
    ONE ``eqx.filter_jit`` executable — eliminating ``mpi4jax`` host-staging on
    multi-node GPUs and working natively on Cloud TPU Pods.

    Parameters
    ----------
    loss_fn : callable
        ``loss_fn(params, sample) -> scalar loss``.
    optimizer : optax.GradientTransformation
        Optax optimizer.
    mesh : jax.sharding.Mesh or None
        1-D data-parallel mesh (defaults to ``Mesh(jax.devices(), ('data',))``).
    n_accum : int
        Number of microbatches to accumulate inside ``jax.lax.scan`` before a
        single cross-device ``pmean`` and optimizer update (default ``1``).
        When ``n_accum > 1``, each batch leaf has shape
        ``(n_devices, n_accum, ...)`` sharded over axis 0.
    donate : bool
        When True, donates ``params`` and ``opt_state`` input buffers via
        ``eqx.filter_jit(..., donate="all-except-first")`` to avoid peak 2×
        HBM duplication during optimizer updates (``batched_sample`` is never
        donated).

    Each batch passed to ``step_fn(params, opt_state, sharded_batch)`` has a
    leading axis of size ``mesh.devices.size`` sharded over ``("data",)`` (one
    per-device sample slice via ``sample_slice = batch_leaf[0]``).  Returns
    ``(new_params, new_opt_state, loss_or_nan)``, matching
    :func:`mpi_data_parallel_train_step`'s non-finite skip semantics.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax
    from jax.sharding import Mesh, PartitionSpec as P
    from legoesm.parallel.shard_map_compat import shard_map

    n_acc = int(n_accum)
    if n_acc < 1:
        raise ValueError(f"n_accum must be >= 1, got {n_accum!r}")
    if mesh is None:
        mesh = Mesh(jax.devices(), ("data",))
    axis = mesh.axis_names[0]
    traces = {"n": 0}

    def _per_sample(params, sample):
        traces["n"] += 1
        return loss_fn(params, sample)

    vg_fn = jax.value_and_grad(_per_sample)

    def _fused_step(batched_sample, params, opt_state):
        p_arr, p_static = eqx.partition(params, eqx.is_array)
        o_arr, o_static = eqx.partition(opt_state, eqx.is_array)
        s_arr, s_static = eqx.partition(batched_sample, eqx.is_array)

        p_spec = jax.tree.map(lambda _: P(), p_arr)
        o_spec = jax.tree.map(lambda _: P(), o_arr)
        s_spec = jax.tree.map(
            lambda x: P(axis, *([None] * (x.ndim - 1))) if x.ndim >= 1 else P(),
            s_arr,
        )

        def _shard_body(pa, oa, sa):
            p_full = eqx.combine(pa, p_static)
            sa_local = jax.tree.map(lambda x: x[0] if x.ndim >= 1 else x, sa)

            if n_acc == 1:
                s_full = eqx.combine(sa_local, s_static)
                loss_i, grad_i = vg_fn(p_full, s_full)
                grad_arr, _ = eqx.partition(grad_i, eqx.is_array)
                leaf_flags = [
                    jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad_arr)
                ]
                local_ok = (
                    jnp.isfinite(loss_i) & jnp.all(jnp.stack(leaf_flags))
                    if leaf_flags
                    else jnp.isfinite(loss_i)
                )
            else:
                def _accum_body(carry, micro_sa):
                    g_sum, l_sum, ok_so_far = carry
                    s_micro = eqx.combine(micro_sa, s_static)
                    l_m, g_m = vg_fn(p_full, s_micro)
                    g_m_arr, _ = eqx.partition(g_m, eqx.is_array)
                    flags = [
                        jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(g_m_arr)
                    ]
                    m_ok = (
                        jnp.isfinite(l_m) & jnp.all(jnp.stack(flags))
                        if flags
                        else jnp.isfinite(l_m)
                    )
                    # running MEAN: each term scaled before adding, so a sum
                    # of finite microbatch gradients cannot overflow when
                    # their mean is representable
                    g_next = jax.tree.map(
                        lambda a, b: a + b * inv_acc, g_sum, g_m_arr)
                    l_next = l_sum + l_m.astype(l_sum.dtype) * inv_acc
                    return (g_next, l_next, ok_so_far & m_ok), None

                inv_acc = 1.0 / float(n_acc)
                g_zero = jax.tree.map(jnp.zeros_like, pa)
                micro0 = eqx.combine(
                    jax.tree.map(lambda x: x[0], sa_local), s_static)
                l_dtype = eqx.filter_eval_shape(loss_fn, p_full, micro0).dtype
                (grad_arr, loss_i, local_ok), _ = jax.lax.scan(
                    _accum_body,
                    (g_zero, jnp.zeros((), dtype=l_dtype), jnp.bool_(True)),
                    sa_local,
                    length=n_acc,
                )
                acc_flags = [
                    jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad_arr)
                ]
                local_ok = local_ok & jnp.isfinite(loss_i)
                if acc_flags:
                    local_ok = local_ok & jnp.all(jnp.stack(acc_flags))

            # mean over devices as a sum of pre-scaled terms, checked finite
            # AFTER the reduction (pmean sums first and can overflow)
            inv_n = 1.0 / float(mesh.shape[axis])
            g_red = jax.lax.psum(
                jax.tree.map(lambda g: g * inv_n, grad_arr), axis)
            l_red = jax.lax.psum(loss_i * inv_n, axis)
            global_ok = jax.lax.pmin(
                jnp.where(local_ok & _all_finite(g_red, l_red),
                          jnp.int32(1), jnp.int32(0)), axis,
            ) > 0

            def _do_update(carry):
                pa_c, oa_c, g_mean_arr, l_mean = carry
                g_mean = eqx.combine(g_mean_arr, p_static)
                p_cur = eqx.combine(pa_c, p_static)
                o_cur = eqx.combine(oa_c, o_static)
                upd, o_next = optimizer.update(g_mean, o_cur, p_cur)
                p_next = optax.apply_updates(p_cur, upd)
                pa_next, _ = eqx.partition(p_next, eqx.is_array)
                oa_next, _ = eqx.partition(o_next, eqx.is_array)
                return pa_next, oa_next, l_mean

            def _skip_update(carry):
                pa_c, oa_c, _gi_arr, li = carry
                return pa_c, oa_c, jnp.full((), jnp.nan, dtype=li.dtype)

            return jax.lax.cond(
                global_ok,
                _do_update,
                _skip_update,
                (pa, oa, g_red, l_red),
            )

        new_pa, new_oa, out_loss = shard_map(
            _shard_body,
            mesh=mesh,
            in_specs=(p_spec, o_spec, s_spec),
            out_specs=(p_spec, o_spec, P()),
            check_vma=False,
        )(p_arr, o_arr, s_arr)
        return eqx.combine(new_pa, p_static), eqx.combine(new_oa, o_static), out_loss

    jitted = eqx.filter_jit(
        _fused_step,
        donate="all-except-first" if donate else "none",
    )

    def step_fn(params, opt_state, batched_sample):
        return jitted(batched_sample, params, opt_state)

    step_fn.n_traces = lambda: traces["n"]
    step_fn.mesh = mesh
    step_fn.n_accum = n_acc
    step_fn.donate = bool(donate)
    return step_fn


def create_hybrid_mesh(
    n_data: int,
    n_spatial: int,
    *,
    devices=None,
    axis_names: tuple[str, str] = ("data", "spatial"),
):
    """Build a 2-D ``(data, spatial)`` SPMD device mesh for hybrid training.

    Maps ``n_data * n_spatial`` devices into a ``(n_data, n_spatial)`` grid so
    each data-parallel replica spans ``n_spatial`` contiguous devices (keeping
    halo collectives on fast intra-node NVLink / ICI links while data-parallel
    gradient all-reduces span the outer ``data`` axis).
    """
    import jax
    import numpy as np
    from jax.sharding import Mesh

    nd = int(n_data)
    ns = int(n_spatial)
    if nd < 1 or ns < 1:
        raise ValueError(f"n_data and n_spatial must be >= 1, got ({nd}, {ns})")
    devs = list(jax.devices() if devices is None else devices)
    need = nd * ns
    if len(devs) < need:
        raise ValueError(
            f"create_hybrid_mesh({nd}, {ns}) needs {need} devices, "
            f"only {len(devs)} available"
        )
    return Mesh(np.array(devs[:need]).reshape(nd, ns), axis_names)


def build_hybrid_spmd_train_step(
    loss_fn,
    optimizer,
    mesh,
    *,
    spatial_grad_reduce: str = "mean",
    batch_spatial_axis: int | None = None,
    donate: bool = False,
):
    """Build a 2-D ``(data, spatial)`` hybrid SPMD XLA-fused training step.

    Combines data parallelism along ``mesh.axis_names[0]`` with spatial domain
    decomposition along ``mesh.axis_names[1]`` inside a single ``shard_map`` +
    ``eqx.filter_jit`` executable.  Parameters and optimizer state stay
    replicated across the full 2-D mesh; each batch leaf is sharded along
    ``data_axis`` on axis 0 and (when ``batch_spatial_axis`` is set) along
    ``spatial_axis`` on ``batch_spatial_axis``.

    Parameters
    ----------
    loss_fn : callable
        ``loss_fn(params, local_sample) -> scalar loss`` evaluated on each
        ``(data, spatial)`` shard (may invoke ``jax.lax.ppermute`` / ``psum``
        along ``spatial_axis``).
    optimizer : optax.GradientTransformation
        Optax optimizer.
    mesh : jax.sharding.Mesh
        2-D mesh with axes ``(data_axis, spatial_axis)``.
    spatial_grad_reduce : {'mean', 'sum', 'none'}
        How to combine gradients/losses across ``spatial_axis`` before the
        ``data_axis`` ``pmean``:
        - ``'mean'``: average across both ``(data_axis, spatial_axis)``
          (when each spatial shard computes a local mean loss).
        - ``'sum'``: sum across ``spatial_axis``, then mean across ``data_axis``
          (when each spatial shard computes a domain-partitioned sum loss).
        - ``'none'``: ``loss_fn`` already all-reduced its loss across
          ``spatial_axis`` (``psum`` or all-gathered inputs); gradients are
          averaged over both axes, which yields the global gradient in
          either case.
    batch_spatial_axis : int or None
        Optional batch tensor axis (>= 1) to shard along ``spatial_axis``
        (e.g. ``1`` for ``(n_data, n_lat, n_lon, ...)``).
    donate : bool
        When True, donates ``params`` and ``opt_state`` buffers.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import optax
    from jax.sharding import PartitionSpec as P
    from legoesm.parallel.shard_map_compat import shard_map

    if len(mesh.axis_names) != 2:
        raise ValueError(
            "build_hybrid_spmd_train_step requires a 2-D mesh, got "
            f"axis_names={mesh.axis_names!r}"
        )
    if spatial_grad_reduce not in ("mean", "sum", "none"):
        raise ValueError(
            f"spatial_grad_reduce must be 'mean', 'sum', or 'none'; "
            f"got {spatial_grad_reduce!r}"
        )
    if batch_spatial_axis is not None and int(batch_spatial_axis) < 1:
        raise ValueError(
            f"batch_spatial_axis must be >= 1 (axis 0 is data), got {batch_spatial_axis!r}"
        )

    data_axis, spatial_axis = mesh.axis_names
    both_axes = (data_axis, spatial_axis)
    traces = {"n": 0}

    def _per_shard(params, sample):
        traces["n"] += 1
        return loss_fn(params, sample)

    vg_fn = jax.value_and_grad(_per_shard)

    def _make_batch_spec(x):
        if x.ndim == 0:
            return P()
        axes = [None] * x.ndim
        axes[0] = data_axis
        if batch_spatial_axis is not None and batch_spatial_axis < x.ndim:
            axes[batch_spatial_axis] = spatial_axis
        return P(*axes)

    def _fused_step(batched_sample, params, opt_state):
        p_arr, p_static = eqx.partition(params, eqx.is_array)
        o_arr, o_static = eqx.partition(opt_state, eqx.is_array)
        s_arr, s_static = eqx.partition(batched_sample, eqx.is_array)

        p_spec = jax.tree.map(lambda _: P(), p_arr)
        o_spec = jax.tree.map(lambda _: P(), o_arr)
        s_spec = jax.tree.map(_make_batch_spec, s_arr)

        def _shard_body(pa, oa, sa):
            p_full = eqx.combine(pa, p_static)
            sa_one = jax.tree.map(lambda x: x[0] if x.ndim >= 1 else x, sa)
            s_full = eqx.combine(sa_one, s_static)
            loss_i, grad_i = vg_fn(p_full, s_full)
            grad_arr, _ = eqx.partition(grad_i, eqx.is_array)
            leaf_flags = [
                jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grad_arr)
            ]
            local_ok = (
                jnp.isfinite(loss_i) & jnp.all(jnp.stack(leaf_flags))
                if leaf_flags
                else jnp.isfinite(loss_i)
            )
            # 'sum' = spatial sum then data mean; 'mean'/'none' = mean over
            # both axes (a psum'd loss differentiates to n_spatial * the local
            # gradient per shard, whose spatial mean is the global gradient; a
            # loss built from all-gathered inputs has identical per-shard
            # gradients).  Pre-scaled sum, checked finite after the reduction.
            n_d = float(mesh.shape[data_axis])
            n_s = float(mesh.shape[spatial_axis])
            scale = 1.0 / n_d if spatial_grad_reduce == "sum" else 1.0 / (n_d * n_s)
            g_red = jax.lax.psum(
                jax.tree.map(lambda g: g * scale, grad_arr), both_axes)
            l_red = jax.lax.psum(loss_i * scale, both_axes)
            global_ok = jax.lax.pmin(
                jnp.where(local_ok & _all_finite(g_red, l_red),
                          jnp.int32(1), jnp.int32(0)), both_axes,
            ) > 0

            def _do_update(carry):
                pa_c, oa_c, g_red, l_red = carry
                g_mean = eqx.combine(g_red, p_static)
                p_cur = eqx.combine(pa_c, p_static)
                o_cur = eqx.combine(oa_c, o_static)
                upd, o_next = optimizer.update(g_mean, o_cur, p_cur)
                p_next = optax.apply_updates(p_cur, upd)
                pa_next, _ = eqx.partition(p_next, eqx.is_array)
                oa_next, _ = eqx.partition(o_next, eqx.is_array)
                return pa_next, oa_next, l_red

            def _skip_update(carry):
                pa_c, oa_c, _gi_arr, li = carry
                return pa_c, oa_c, jnp.full((), jnp.nan, dtype=li.dtype)

            return jax.lax.cond(
                global_ok,
                _do_update,
                _skip_update,
                (pa, oa, g_red, l_red),
            )

        new_pa, new_oa, out_loss = shard_map(
            _shard_body,
            mesh=mesh,
            in_specs=(p_spec, o_spec, s_spec),
            out_specs=(p_spec, o_spec, P()),
            check_vma=False,
        )(p_arr, o_arr, s_arr)
        return eqx.combine(new_pa, p_static), eqx.combine(new_oa, o_static), out_loss

    jitted = eqx.filter_jit(
        _fused_step,
        donate="all-except-first" if donate else "none",
    )

    def step_fn(params, opt_state, batched_sample):
        return jitted(batched_sample, params, opt_state)

    step_fn.n_traces = lambda: traces["n"]
    step_fn.mesh = mesh
    step_fn.donate = bool(donate)
    return step_fn


def spmd_data_parallel_training_loop(
    loss_fn,
    params,
    opt_state,
    optimizer,
    sample_batches,
    n_epochs: int,
    *,
    mesh=None,
    on_epoch=None,
    on_step=None,
):
    """Multi-GPU / Cloud TPU Pod data-parallel training loop via XLA SPMD.

    Places ``params`` / ``opt_state`` replicated on ``mesh`` (default
    ``Mesh(jax.devices(), ('data',))``) and shards each batch's leading axis
    across ``('data',)`` via ``multiprocess_safe_device_put``, executing the
    fused forward + backward + ``pmean`` + optimizer update inside a single JIT
    call per step.
    """
    import equinox as eqx
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from legoesm.parallel.mesh import multiprocess_safe_device_put

    if mesh is None:
        mesh = Mesh(jax.devices(), ("data",))
    axis = mesh.axis_names[0]
    rep = NamedSharding(mesh, P())
    step_fn = build_spmd_train_step(loss_fn, optimizer, mesh=mesh)

    def _replicate_tree(tree):
        arr, stat = eqx.partition(tree, eqx.is_array)
        arr = jax.tree.map(lambda x: multiprocess_safe_device_put(x, rep), arr)
        return eqx.combine(arr, stat)

    def _shard_batch(batch):
        arr, stat = eqx.partition(batch, eqx.is_array)
        arr = jax.tree.map(
            lambda x: multiprocess_safe_device_put(
                x,
                NamedSharding(
                    mesh, P(axis, *([None] * (x.ndim - 1))) if x.ndim >= 1 else P()
                ),
            ),
            arr,
        )
        return eqx.combine(arr, stat)

    params = _replicate_tree(params)
    opt_state = _replicate_tree(opt_state)
    history: list[float] = []

    for epoch in range(n_epochs):
        losses: list[float] = []
        n_skipped = 0
        for i_step, batch in enumerate(sample_batches):
            sharded_b = _shard_batch(batch)
            params, opt_state, loss = step_fn(params, opt_state, sharded_b)
            loss_val = float(loss)
            if loss_val != loss_val:
                n_skipped += 1
            else:
                losses.append(loss_val)
            if on_step is not None:
                on_step(epoch, i_step + 1, losses, n_skipped, params, opt_state)
        total = n_skipped + len(losses)
        if n_skipped and n_skipped > max(1, int(_SKIP_ABORT_FRACTION * total)):
            raise RuntimeError(
                f"epoch {epoch}: {n_skipped}/{total} steps skipped on "
                f"non-finite loss/gradient (> {_SKIP_ABORT_FRACTION:.0%} "
                "abort threshold). This is systemic."
            )
        mean_loss = sum(losses) / len(losses) if losses else float("nan")
        history.append(mean_loss)
        if on_epoch is not None:
            on_epoch(epoch, mean_loss, params, opt_state)
    return params, opt_state, history
