"""Opt-in measurements of the WB trainer's real deterministic loss. No updates."""
from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
import subprocess
import time

import jax
import jax.numpy as jnp
import numpy as np
import equinox as eqx


def timed(call):
    """Synchronize the whole result before stopping the wall clock."""
    t = time.perf_counter()
    result = call()
    jax.block_until_ready(result)
    return result, time.perf_counter() - t


def compare_values(reference, candidate):
    """Absolute and relative differences, retaining non-finite failures."""
    a, b = np.asarray(reference), np.asarray(candidate)
    delta = np.abs(b - a)
    return {"finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
            "max_abs": float(delta.max()),
            "max_rel": float((delta / np.maximum(np.abs(a), np.finfo(float).tiny)).max())}


def profile_loss(loss, params, sample, out, setup, *, days, date, names, fd_eps, fd_agrees):
    """Compile, warm, time and trace; fp32 is explicitly an experimental arm."""
    out = Path(out)
    mode = os.environ.get("OWB_PROFILE_PRECISION", "fp64")
    if mode not in ("fp64", "fp32"):
        raise ValueError(mode)
    record = {"precision": mode, "setup_s": setup, "days": days, "date": date,
              "job": os.environ.get("SLURM_JOB_ID"), "jax": jax.__version__,
              "sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "devices": [str(d) for d in jax.devices()], "names": list(names)}

    def save():
        (out / "profile.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        print(json.dumps(record, allow_nan=False), flush=True)

    # Persist partial evidence if the optional fp32 path or trace fails.
    save()
    ctx = jax.experimental.disable_x64() if mode == "fp32" else contextlib.nullcontext()
    with ctx:
        if mode == "fp32":
            cast = lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x
            params, sample = jax.tree.map(cast, (params, sample))
        fw, vg = jax.jit(loss), jax.jit(jax.value_and_grad(loss))
        for name, fn in (("forward", fw), ("value_and_grad", vg)):
            exe, seconds = timed(lambda: fn.lower(params, sample).compile())
            record[name + "_compile_s"] = seconds
            mem = exe.memory_analysis()
            record[name + "_executable_memory"] = {key: int(getattr(mem, key)) for key in (
                "argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes")}
            # Call the jitted wrapper so its cache can be inspected on repetitions.
            result, cold = timed(lambda: fn(params, sample))
            record[name + "_first_execution_s"] = cold
            runs = []
            for _ in range(2):
                result2, sec = timed(lambda: fn(params, sample))
                for a, b in zip(jax.tree.leaves(result), jax.tree.leaves(result2)):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
                runs.append(sec)
            record[name + "_warm_s"] = runs
            record[name + "_cache_size"] = fn._cache_size()
            if name == "value_and_grad":
                l0, grad = result
                record["loss"] = float(l0)
                record["gradients"] = np.asarray(grad.raw).tolist()
                if not np.isfinite(record["loss"]) or not np.isfinite(record["gradients"]).all():
                    raise RuntimeError("Non-finite profile loss or gradient")
            save()
        if mode == "fp64":
            t = time.perf_counter()
            gate = []
            for i, name in enumerate(names):
                for eps in fd_eps:
                    vals = [float(fw(eqx.tree_at(lambda p: p.raw, params, params.raw.at[i].add(sign * eps)), sample)) for sign in (1, -1)]
                    fd = (vals[0] - vals[1]) / (2 * eps)
                    ad = float(grad.raw[i])
                    gate.append(dict(name=name, eps=eps, ad=ad, fd=fd, passed=bool(fd_agrees(ad, fd))))
            record["ad_fd_gate_s"] = time.perf_counter() - t
            record["ad_fd_gate"] = gate
            save()
        record["memory_stats"] = jax.devices()[0].memory_stats()
        save()
        try:
            with jax.profiler.trace(str(out / "trace")):
                with jax.profiler.TraceAnnotation("profile_warm_forward"):
                    timed(lambda: fw(params, sample))
                with jax.profiler.TraceAnnotation("profile_warm_value_and_grad"):
                    timed(lambda: vg(params, sample))
            record["trace"] = str(out / "trace")
        except Exception as exc:
            record["trace_error"] = repr(exc)
        record["final_cache_sizes"] = [fw._cache_size(), vg._cache_size()]
        save()
