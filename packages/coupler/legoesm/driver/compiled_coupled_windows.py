"""Compiled multi-window coupled segment runner (zero per-window host sync).

Fuses ``n_windows`` consecutive coupled atmosphere-ocean-surface windows into
a single ``jax.jit(jax.lax.scan(...))`` executable so GPU/TPU dispatch stays
device-resident between diagnostic/checkpoint intervals instead of syncing to
the Python host every coupling window.

Supports:
- Forward production runs with opt-in ``donate_state=True`` (halving peak
  state HBM across chunks via ``donate_argnums=(0,)``).
- Differentiable adjoint/training runs with ``checkpoint=True`` (2-level
  :math:`O(\\sqrt{N})` activation checkpointing; ``donate_state`` must remain
  ``False``).
- Optional per-window external forcing sequences (``xs`` pytree with leading
  axis ``n_windows``) and in-graph finiteness checking once per chunk.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp


def _carry_all_finite(carry: Any) -> jax.Array:
    """Return a scalar bool True iff every floating array leaf in ``carry`` is finite."""
    leaves = [
        x for x in jax.tree.leaves(carry)
        if isinstance(x, jax.Array) and jnp.issubdtype(x.dtype, jnp.inexact)
    ]
    if not leaves:
        return jnp.bool_(True)
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]))


def build_compiled_coupled_window_runner(
    step_window_fn: Callable[..., Any],
    n_windows: int,
    *,
    has_forcing: bool = False,
    donate_state: bool = False,
    checkpoint: bool = False,
):
    """Compile ``n_windows`` coupled windows into a single ``jax.jit`` executable.

    Parameters
    ----------
    step_window_fn : callable
        Pure-JAX coupled window step:
        - ``step_window_fn(carry) -> carry`` when ``has_forcing=False``.
        - ``step_window_fn(carry, forcing_w) -> carry`` when ``has_forcing=True``.
    n_windows : int
        Static number of coupling windows per compiled chunk (``>= 1``).
    has_forcing : bool
        If True, the returned runner expects ``runner(carry, forcing_seq)``
        where every leaf of ``forcing_seq`` has leading axis ``n_windows``.
    donate_state : bool
        When True, passes ``donate_argnums=(0,)`` to ``jax.jit`` to recycle
        ``carry`` buffers in place on forward-only production runs.
        Incompatible with ``checkpoint=True``.
    checkpoint : bool
        When True, applies 2-level :math:`O(\\sqrt{N})` ``jax.checkpoint``
        across the ``n_windows`` scan for reverse-mode ``jax.grad``.

    Returns
    -------
    runner : callable
        ``runner(carry) -> (carry_out, all_finite)`` (or
        ``runner(carry, forcing_seq) -> (carry_out, all_finite)`` when
        ``has_forcing=True``).  Exposes ``runner.n_traces()`` and
        ``runner.n_windows``.
    """
    n_w = int(n_windows)
    if n_w < 1:
        raise ValueError(f"n_windows must be >= 1, got {n_windows!r}")
    if donate_state and checkpoint:
        raise ValueError(
            "donate_state=True cannot be combined with checkpoint=True "
            "(buffer donation conflicts with reverse-mode AD)"
        )

    traces = {"n": 0}
    step_fn = (
        functools.partial(jax.checkpoint, prevent_cse=False)(step_window_fn)
        if checkpoint
        else step_window_fn
    )

    def _run_raw(carry, forcing_seq=None):
        traces["n"] += 1
        if has_forcing:
            leads = {int(x.shape[0]) for x in jax.tree.leaves(forcing_seq)}
            if leads != {n_w}:
                raise ValueError(
                    f"forcing_seq leaves must all have leading axis n_windows={n_w}; "
                    f"got leading sizes {sorted(leads) or 'none (no forcing leaves)'}"
                )
            def _body(c, f_w):
                return step_fn(c, f_w), None

            if not checkpoint or n_w <= 3:
                out, _ = jax.lax.scan(_body, carry, forcing_seq, length=n_w)
            else:
                outer = max(1, math.isqrt(n_w))
                inner = n_w // outer
                rem = n_w - outer * inner
                n_main = outer * inner
                main_f = jax.tree.map(
                    lambda x: x[:n_main].reshape((outer, inner) + x.shape[1:]),
                    forcing_seq,
                )

                @functools.partial(jax.checkpoint, prevent_cse=False)
                def _chunk(c_in, f_chunk):
                    c_out, _ = jax.lax.scan(_body, c_in, f_chunk, length=inner)
                    return c_out, None

                out, _ = jax.lax.scan(_chunk, carry, main_f, length=outer)
                if rem > 0:
                    rem_f = jax.tree.map(lambda x: x[n_main:], forcing_seq)
                    out, _ = jax.lax.scan(_body, out, rem_f, length=rem)
        else:
            def _body_nf(c, _):
                return step_fn(c), None

            if not checkpoint or n_w <= 3:
                out, _ = jax.lax.scan(_body_nf, carry, xs=None, length=n_w)
            else:
                outer = max(1, math.isqrt(n_w))
                inner = n_w // outer
                rem = n_w - outer * inner

                @functools.partial(jax.checkpoint, prevent_cse=False)
                def _chunk_nf(c_in, _):
                    c_out, _ = jax.lax.scan(_body_nf, c_in, xs=None, length=inner)
                    return c_out, None

                out, _ = jax.lax.scan(_chunk_nf, carry, xs=None, length=outer)
                if rem > 0:
                    out, _ = jax.lax.scan(_body_nf, out, xs=None, length=rem)

        return out, _carry_all_finite(out)

    donate_args = (0,) if donate_state else ()
    if has_forcing:
        jitted = jax.jit(_run_raw, donate_argnums=donate_args)

        def runner(carry, forcing_seq):
            return jitted(carry, forcing_seq)
    else:
        jitted = jax.jit(lambda c: _run_raw(c, None), donate_argnums=donate_args)

        def runner(carry):
            return jitted(carry)

    runner.n_traces = lambda: traces["n"]
    runner.n_windows = n_w
    runner.donate_state = bool(donate_state)
    runner.checkpoint = bool(checkpoint)
    return runner


def run_compiled_coupled_windows(
    init_carry: Any,
    step_window_fn: Callable[..., Any],
    total_windows: int,
    windows_per_chunk: int,
    *,
    forcing_fn: Callable[[int, int], Any] | None = None,
    on_chunk: Callable[[int, int, Any, bool], None] | None = None,
    donate_state: bool = False,
) -> tuple[Any, str, int]:
    """Execute ``total_windows`` coupled windows in compiled chunks of ``windows_per_chunk``.

    Compiles at most two executables (one for ``windows_per_chunk`` and, if
    ``total_windows % windows_per_chunk != 0``, one for the tail chunk),
    eliminating per-window host syncs between diagnostic/checkpoint intervals.

    Returns ``(final_carry, status, completed_windows)`` where ``status`` is
    ``"COMPLETED"`` or ``"BLOWUP"``.
    """
    tot = int(total_windows)
    wpc = int(windows_per_chunk)
    if tot < 0:
        raise ValueError(f"total_windows must be >= 0, got {total_windows!r}")
    if wpc < 1:
        raise ValueError(f"windows_per_chunk must be >= 1, got {windows_per_chunk!r}")
    if tot == 0:
        return init_carry, "COMPLETED", 0

    has_forcing = forcing_fn is not None
    runners: dict[int, Callable] = {}

    def _get_runner(length: int):
        if length not in runners:
            runners[length] = build_compiled_coupled_window_runner(
                step_window_fn,
                length,
                has_forcing=has_forcing,
                donate_state=donate_state,
                checkpoint=False,
            )
        return runners[length]

    carry = init_carry
    done = 0
    chunk_idx = 0
    while done < tot:
        length = min(wpc, tot - done)
        runner = _get_runner(length)
        if has_forcing:
            f_seq = forcing_fn(done, length)
            carry, ok = runner(carry, f_seq)
        else:
            carry, ok = runner(carry)
        done += length
        ok_bool = bool(ok)
        if on_chunk is not None:
            on_chunk(chunk_idx, done, carry, ok_bool)
        if not ok_bool:
            return carry, "BLOWUP", done
        chunk_idx += 1
    return carry, "COMPLETED", done
