"""Opt-in measurements of the WB trainer's real deterministic loss. No updates."""
from __future__ import annotations

import contextlib
import gzip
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


def profile_loss(loss, params, sample, out, setup, *, days, date, names, fd_eps, fd_agrees, eval_fn=None, checkpoint_fn=None, dt=1800.0):
    """Compile, warm, time and trace; fp32 is explicitly an experimental arm."""
    out = Path(out)
    mode = os.environ.get("OWB_PROFILE_PRECISION", "fp64")
    if mode not in ("fp64", "fp32"):
        raise ValueError(mode)
    record = {"precision": mode, "setup_s": setup, "days": days, "date": date,
              "model_steps": round(days * 86400 / dt), "dt_s": dt,
              "job": os.environ.get("SLURM_JOB_ID"), "jax": jax.__version__,
              "sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
              "devices": [str(d) for d in jax.devices()], "names": list(names)}

    def save():
        (out / "profile.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        print(json.dumps(record, allow_nan=False), flush=True)

    # Persist partial evidence if the optional fp32 path or trace fails.
    save()
    ctx = jax.enable_x64(False) if mode == "fp32" else contextlib.nullcontext()
    with ctx:
        if mode == "fp32":
            cast = lambda x: x.astype(jnp.float32) if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating) else x
            params, sample = jax.tree.map(cast, (params, sample))
        fw, vg = jax.jit(loss), jax.jit(jax.value_and_grad(loss))
        batch_size = int(os.environ.get("OWB_PROFILE_BATCH", "1"))
        if batch_size not in (1, 2):
            raise ValueError("Only the registered batch sizes 1 and 2 are supported")
        record["batch_size"] = batch_size
        if batch_size == 2:
            from legoesm.training.data_parallel import data_parallel_value_and_grad
            sample = jax.tree.map(lambda v: jnp.stack([v, v]), sample)
            vg = jax.jit(lambda p, x: data_parallel_value_and_grad(loss, p, x))
        functions = ([("value_and_grad", vg)] if batch_size == 2 else
                     [("forward", fw), ("value_and_grad", vg)])
        if eval_fn is not None and batch_size == 1:
            functions.append(("epoch_mae", jax.jit(eval_fn)))
        for name, fn in functions:
            exe, seconds = timed(lambda: fn.lower(params, sample).compile())
            record[name + "_compile_s"] = seconds
            hlo = exe.as_text()
            record[name + "_hlo_f64_array_mentions"] = hlo.count("f64[")
            record[name + "_hlo_f32_array_mentions"] = hlo.count("f32[")
            with gzip.open(out / (name + ".hlo.txt.gz"), "wt") as artifact:
                artifact.write(hlo)
            mem = exe.memory_analysis()
            record[name + "_executable_memory"] = {key: int(getattr(mem, key)) for key in (
                "argument_size_in_bytes", "output_size_in_bytes", "temp_size_in_bytes", "alias_size_in_bytes")}
            # Call the jitted wrapper so its cache can be inspected on repetitions.
            result, cold = timed(lambda: fn(params, sample))
            record[name + "_first_execution_s"] = cold
            record[name + "_output_dtypes"] = [str(v.dtype) for v in jax.tree.leaves(result)]
            runs = []
            repeats_equal = True
            for _ in range(2):
                result2, sec = timed(lambda: fn(params, sample))
                for a, b in zip(jax.tree.leaves(result), jax.tree.leaves(result2)):
                    repeats_equal = repeats_equal and bool(np.array_equal(np.asarray(a), np.asarray(b)))
                runs.append(sec)
            record[name + "_warm_s"] = runs
            record[name + "_cache_size"] = fn._cache_size()
            record[name + "_repeats_equal"] = repeats_equal
            if name == "value_and_grad":
                l0, grad = result
                record["loss"] = float(l0)
                record["gradients"] = np.asarray(grad.raw).tolist()
                if not np.isfinite(record["loss"]) or not np.isfinite(record["gradients"]).all():
                    raise RuntimeError("Non-finite profile loss or gradient")
            save()
            if not repeats_equal:
                raise RuntimeError("Warm repeat changed outputs; timings saved for diagnosis")
        if mode == "fp64" and batch_size == 1:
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
            record["ad_fd_gate_passed"] = all(g["passed"] for g in gate)
            save()
        if checkpoint_fn is not None:
            _, seconds = timed(checkpoint_fn)
            record["checkpoint_write_s"] = seconds
        record["memory_stats"] = jax.devices()[0].memory_stats()
        save()
        try:
            with jax.profiler.trace(str(out / "trace")):
                if batch_size == 1:
                    with jax.profiler.TraceAnnotation("profile_warm_forward"):
                        timed(lambda: fw(params, sample))
                with jax.profiler.TraceAnnotation("profile_warm_value_and_grad"):
                    timed(lambda: vg(params, sample))
            record["trace"] = str(out / "trace")
        except Exception as exc:
            record["trace_error"] = repr(exc)
        record["final_cache_sizes"] = [fw._cache_size(), vg._cache_size()]
        save()


def profile_real6(vg, lead_mae, params, sample, out, *, days, date, names, fields,
                  setup, sample_index, epoch, wall_call, loss):
    """Measure the real sample and five-call MAE pattern without any updates.

    All samples are prepared by the trainer before selecting its first shuffled
    sample, preserving run-5 pooled normalizers. Batch capacity is a separate job.
    """
    batch = int(os.environ.get("OWB_PROFILE_BATCH", "1"))
    if days != 6 or batch not in (1, 2):
        raise ValueError("Real-six-day profiling requires six days and batch 1 or 2")
    record = dict(days=days, date=date, names=list(names), fields=list(fields),
                  sample_index=sample_index, epoch=epoch, batch_size=batch,
                  setup_s=setup, job=os.environ.get("SLURM_JOB_ID"), jax=jax.__version__,
                  sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  params=np.asarray(params.raw).tolist(), mode="real6_no_updates")
    out = Path(out)
    def save():
        (out/"real6.json").write_text(json.dumps(record, indent=2, allow_nan=False))
        print(json.dumps(record, allow_nan=False), flush=True)
    if batch == 2:
        from legoesm.training.data_parallel import data_parallel_value_and_grad
        vg = jax.jit(lambda p, x: data_parallel_value_and_grad(loss, p, x))
        sample = jax.tree.map(lambda x: jnp.stack([x, x]), sample)
    save()
    for name, fn in [("gradient", vg)] + ([("mae", lead_mae)] if batch == 1 else []):
        exe, sec = timed(lambda: fn.lower(params, sample).compile())
        record[name+"_compile_s"] = sec
        mem = exe.memory_analysis()
        record[name+"_temporary_bytes"] = mem.temp_size_in_bytes
        result, cold = timed(lambda: wall_call("profile_"+name+"_first", lambda: fn(params, sample),
                                              sample=sample_index, date=date))
        record[name+"_first_s"] = cold
        repeats = []
        equal = True
        for repeat in range(2):
            value, sec = timed(lambda: wall_call("profile_"+name, lambda: fn(params, sample),
                                                sample=sample_index, date=date, repeat=repeat))
            equal &= all(np.array_equal(np.asarray(a), np.asarray(b))
                         for a,b in zip(jax.tree.leaves(result),jax.tree.leaves(value)))
            repeats.append(sec)
        record[name+"_warm_s"] = repeats
        record[name+"_repeat_bitwise_equal"] = bool(equal)
        if name == "gradient":
            record["loss"] = float(result[0])
            record["gradients"] = np.asarray(result[1].raw).tolist()
            record["nonzero_finite_gradients"] = bool(np.isfinite(record["gradients"]).all()
                                                    and np.all(np.asarray(record["gradients"]) != 0))
        else:
            record["mae_five_call_s"] = []
            for repeat in range(2):
                values, sec = timed(lambda: {k: np.asarray(wall_call("profile_actual_mae",                    lambda: lead_mae(params, sample), sample=sample_index, date=date, field=k,                    repeat=repeat)[k]) for k in fields})
                record["mae_five_call_s"].append(sec)
        record["memory_stats"] = jax.devices()[0].memory_stats()
        save()
        if not equal:
            raise RuntimeError("Repeated profile values differ")
    record["status"] = "FIT" if batch == 2 else "COMPLETE"
    save()
