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


def profile_stat_sample(terms, loss, params, sample, out, *, metadata):
    """Measure the trainer's actual statistical closures, without optimizer updates.

    Scales come from THIS sample only; the training phase uses all samples.
    Timings are N=1 cost evidence, never a measured epoch or skill comparison.
    Save progress before each potentially failing compile/execution.
    """
    record = dict(metadata, status="STARTED", phase="setup", jax=jax.__version__,
                  job=os.environ.get("SLURM_JOB_ID"),
                  sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  dirty=subprocess.check_output(["git", "status", "--porcelain"], text=True),
                  devices=[str(d) for d in jax.devices()],
                  probe_only=True, updates=0, scale_scope="one probe sample only",
                  raw_params=np.asarray(params.raw).tolist())
    path = Path(out) / "stat_sample.json"

    def save(phase):
        record["phase"] = phase
        record["memory_stats"] = jax.devices()[0].memory_stats()
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(record, indent=2, allow_nan=False))
        tmp.replace(path)
        print("ENERGY_PROBE " + json.dumps(record, allow_nan=False), flush=True)

    save("setup")
    try:
        for name, fn in (("terms", jax.jit(terms)),
                         ("value_and_grad", jax.jit(jax.value_and_grad(loss)))):
            shapes, seconds = timed(lambda: jax.eval_shape(fn, params, sample))
            record[name + "_shape_s"] = seconds
            record[name + "_output_shapes"] = [
                dict(shape=list(v.shape), dtype=str(v.dtype))
                for v in jax.tree.leaves(shapes)]
            save(name + "_compile")
            exe, seconds = timed(lambda: fn.lower(params, sample).compile())
            record[name + "_compile_s"] = seconds
            mem = exe.memory_analysis()
            record[name + "_executable_memory"] = (None if mem is None else {
                k: int(getattr(mem, k)) for k in (
                    "argument_size_in_bytes", "output_size_in_bytes",
                    "temp_size_in_bytes", "alias_size_in_bytes")})
            save(name + "_first_execution")
            result, seconds = timed(lambda: exe(params, sample))
            record[name + "_first_s"] = seconds
            save(name + "_warm_execution")
            repeat, seconds = timed(lambda: exe(params, sample))
            record[name + "_warm_s"] = seconds
            if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves((result, repeat))):
                raise RuntimeError("Non-finite statistical probe result")
            record[name + "_repeat_equal"] = all(
                np.array_equal(np.asarray(a), np.asarray(b))
                for a, b in zip(jax.tree.leaves(result), jax.tree.leaves(repeat)))
            if not record[name + "_repeat_equal"]:
                raise RuntimeError("Statistical probe repeat changed outputs")
            if name == "terms":
                record["terms"] = {k: float(v) for k, v in result.items()}
                if not all(v > 0 for v in record["terms"].values()):
                    raise RuntimeError("Statistical scales must be finite and > 0")
                sample = dict(sample, scale={k: jnp.asarray(v) for k, v in result.items()})
            else:
                record["loss"] = float(result[0])
                record["gradients"] = np.asarray(result[1].raw).tolist()
            save(name + "_complete")
        record["status"] = "COMPLETE"
        save("complete")
    except Exception as exc:
        record.update(status="FAILED", error=str(exc))
        save(record["phase"])
        raise
    return record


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


def mae_pair_verdict(runs):
    """Require deterministic finite baselines before attributing a byte mismatch."""
    def equal(a, b):
        return a.keys() == b.keys() and all(
            a[k].dtype == b[k].dtype and a[k].shape == b[k].shape
            and a[k].tobytes() == b[k].tobytes() for k in a)
    if not all(np.isfinite(v).all() for run in runs for v in run.values()):
        return "INCONCLUSIVE_NONFINITE"
    if not equal(runs[0], runs[3]):
        return "INCONCLUSIVE_BASELINE_NONDETERMINISM"
    return "CONFIRM" if equal(runs[0], runs[1]) and equal(runs[3], runs[2]) else "REFUTE"


def profile_mae_pair(lead_mae, aggregate, params, samples, fields, wall_call, out, *,
                     days, dates, sample_indices, epoch, dt, normalizers, setup):
    """Paired historical/fixed MAE reports on the SAME executable; no updates."""
    import hashlib
    if days != 6 or len(samples) != 2 or dt != 1800.0:
        raise ValueError("Registered MAE pair requires two six-day, 1800 s samples")
    out = Path(out)
    record = dict(mode="mae_pair_no_updates", days=days, dt_s=dt, dates=dates,
                  sample_indices=sample_indices, epoch=epoch, normalizers=normalizers,
                  fields=list(fields), sample_count=len(samples), setup_s=setup,
                  params=np.asarray(params.raw).tolist(), job=os.environ.get("SLURM_JOB_ID"),
                  jax=jax.__version__, devices=[str(d) for d in jax.devices()],
                  sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                  order=["old", "new", "new", "old"])
    def save():
        (out / "mae_pair.json").write_text(json.dumps(record, indent=2, allow_nan=False))
    save()
    exe, sec = timed(lambda: lead_mae.lower(params, samples[0]).compile())
    record["compile_s"] = sec
    record["executable_sha256"] = hashlib.sha256(exe.as_text().encode()).hexdigest()
    # Prime every selected sample before timing either implementation.
    record["warmup_s"] = [timed(lambda: lead_mae(params, x))[1] for x in samples]
    record["cache_size_before"] = lead_mae._cache_size()
    runs, times, archives = [], [], {}
    for repeat, mode in enumerate(record["order"]):
        raw, calls = {}, []
        def logged(phase, call, **metadata):
            calls.append(metadata["sample"])
            result = wall_call("paired_" + mode + "_mae", call, repeat=repeat, **metadata)
            if mode == "new":
                result = {k: np.asarray(v) for k, v in result.items()}
                raw.update({f"sample{metadata['sample']}_{k}": v for k, v in result.items()})
            return result
        def old_field(k, j, x):
            v = np.asarray(logged("epoch_mae", lambda: lead_mae(params, x),
                                  tag="paired_old", field=k, sample=j)[k])
            raw[f"sample{j}_{k}"] = v
            return v
        def report():
            if mode == "old":
                # Exact historical field/sample ordering, np.asarray and np.mean.
                return {k: np.mean([old_field(k, j, x) for j, x in enumerate(samples)], axis=0)
                        for k in fields}
            return aggregate(lead_mae, params, samples, fields, logged, "paired_new")
        values, sec = timed(report)
        raw.update({"mean_" + k: v for k, v in values.items()})
        if len(calls) != len(samples) * (len(fields) if mode == "old" else 1):
            raise RuntimeError("Wrong rollout count in paired MAE instrument")
        times.append(dict(mode=mode, seconds=sec, calls=len(calls)))
        runs.append(raw)
        archives.update({f"run{repeat}_{k}": v for k, v in raw.items()})
        record["timings"] = times
        save()
    record["cache_size_after"] = lead_mae._cache_size()
    record["verdict"] = mae_pair_verdict(runs)
    if record["cache_size_after"] != record["cache_size_before"]:
        record["verdict"] = "INCONCLUSIVE_RECOMPILE"
    record["raw_arrays"] = str(out / "mae_pair_arrays.npz")
    np.savez(out / "mae_pair_arrays.npz", **archives)
    record["array_sha256"] = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in archives.items()}
    record["estimated_epoch_samples"] = 16
    record["estimated_epoch_s"] = {mode: float(np.mean([r["seconds"] for r in times if r["mode"] == mode]))
                                    * 16 / len(samples) for mode in ("old", "new")}
    save()
    print(json.dumps(record, allow_nan=False), flush=True)
    if record["verdict"] != "CONFIRM":
        raise RuntimeError("MAE pair did not confirm: " + record["verdict"])
