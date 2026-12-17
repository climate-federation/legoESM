"""Current WB stage loss timing; extends wt_wbcam6's _probe_wb_colmesh.py.

Run from the pinned runtime snapshot with its packages on PYTHONPATH. This
instrument does not update parameters. FWD and VG must use separate processes.
XLA dumps count launches, not component elapsed times. Dual review pending.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from numbers import Integral
from pathlib import Path
import time


def stage_spec(yml, stage):
    """Use the production curriculum and the first lead's segment length."""
    from legoesm.training.scale_build import curriculum_n_segs, supervised_leads
    leads = supervised_leads(yml, "spectral")
    stages = curriculum_n_segs(yml, leads, yml["n_epochs"])
    if not 1 <= stage <= len(stages):
        raise ValueError(f"stage must be in 1..{len(stages)}")
    return leads, stages[stage - 1]


def measure(call, args, repeats):
    """Synchronize the whole output tree, including distributed arrays."""
    import jax
    elapsed = []
    result = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        result = jax.block_until_ready(call(*args))
        elapsed.append(time.perf_counter() - t0)
    return elapsed, result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--deck", required=True)
    p.add_argument("--model-sha", required=True)
    p.add_argument("--devices", type=int, required=True)
    p.add_argument("--mode", choices=("fwd", "vg"), required=True)
    p.add_argument("--stage", type=int, default=1)
    p.add_argument("--adjoint-steps", type=int, default=6)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--shape-only", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.devices < 1 or a.repeats < 1 or a.adjoint_steps < 1:
        p.error("devices, repeats and adjoint-steps must be positive")
    # Apply the pinned runtime's NVIDIA defaults before distributed/PJRT
    # initialization. configure_backend() itself would initialize devices too
    # early for the trainer's distributed initializer.
    backend_policy_sha256 = None
    if os.environ.get("JAX_PLATFORMS") == "cuda":
        # Loading the leaf file avoids runtime/__init__ and its model imports:
        # the distributed initializer must precede those imports too.
        backend_path = Path("packages/core/legoesm/runtime/backend.py")
        policy_spec = importlib.util.spec_from_file_location("profile_backend", backend_path)
        policy = importlib.util.module_from_spec(policy_spec)
        policy_spec.loader.exec_module(policy)
        policy.set_xla_flags(policy.NVIDIA_GPU_XLA_FLAGS)
        backend_policy_sha256 = hashlib.sha256(backend_path.read_bytes()).hexdigest()
    effective_xla_flags = os.environ.get("XLA_FLAGS", "")
    import jax
    # An empty legoESM cache setting alone cannot disable an inherited JAX
    # cache directory. This is a cold-compile measurement in a fresh process.
    jax.config.update("jax_enable_compilation_cache", False)
    spec = importlib.util.spec_from_file_location(
        "wbtrain", "scripts/run/train_weatherbench_scale.py")
    wb = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(wb)
    if a.devices > 1:
        wb._init_distributed(a.devices)
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import numpy as np
    import yaml
    from legoesm.core.precision import get_policy
    from legoesm.training import scale_build as sb
    from evaluations.wb_forecast import diagnose_headline_fields

    # Match the production launcher: x64 enabled, policy not overridden.
    # Forcing fp64 here changes sigma construction and the state-cache tag.
    yml = yaml.safe_load(Path(a.deck).read_text())
    leads, n_segs = stage_spec(yml, a.stage)
    cfg = wb.build_scale_config_from_args([
        "--config", a.deck, "--mode", "physics", "--training-core", "spectral",
        "--column-devices", str(a.devices), "--adjoint-steps", str(a.adjoint_steps)])
    report = dict(model_sha=a.model_sha, probe_sha256=hashlib.sha256(
        Path(__file__).read_bytes()).hexdigest(), deck_sha256=hashlib.sha256(
        Path(a.deck).read_bytes()).hexdigest(), argv=vars(a) | {"out": str(a.out)},
        date_utc=datetime.now(timezone.utc).isoformat(),
        job=os.environ.get("SLURM_JOB_ID"), process=jax.process_index(),
        backend=jax.default_backend(), devices=[str(d) for d in jax.devices()],
        precision_policy={k: str(v) for k, v in get_policy()._asdict().items()},
        hardware=[d.device_kind for d in jax.devices()], jax=jax.__version__,
        jaxlib=importlib.metadata.version("jaxlib"),
        backend_policy_sha256=backend_policy_sha256,
        effective_xla_flags=effective_xla_flags,
        compile_protocol="cold; persistent JIT cache disabled; fresh process",
        persistent_jit_cache_enabled=bool(jax.config.jax_enable_compilation_cache),
        scale_build=sb.__file__, runtime_root=str(Path.cwd()),
        flags={k: os.environ.get(k) for k in (
            "XLA_FLAGS", "JAX_ENABLE_X64", "LEGOESM_JIT_CACHE_DIR",
            "JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR")})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Sidecar also covers raw HLO dumps and failures before setup completes.
    runtime_out = a.out.with_name(f"{a.out.stem}_runtime_rank{jax.process_index()}.json")
    runtime_out.write_text(json.dumps(report, indent=2))
    print("PROFILE_RUNTIME", json.dumps(report, default=str), flush=True)
    mesh = wb._init_column_mesh(a.devices) if a.devices > 1 else None
    t0 = time.perf_counter()
    _, grid, sigma, params, make_seg, loss_config, dt = sb.build_mode_components(
        cfg, yml, column_mesh=mesh)
    report["build_s"] = time.perf_counter() - t0
    steps = int(leads[0] * 3600 / dt)
    if a.adjoint_steps > steps:
        raise ValueError("adjoint exceeds segment")
    if a.adjoint_steps < yml["classical"]["rad_update_interval_steps"]:
        raise ValueError("adjoint omits a radiation refresh")
    report.update(grid=[int(grid.n_lat), int(grid.n_lon), sigma.n_levels],
                  dt=dt, segment_steps=steps, adjoint_per_segment=a.adjoint_steps,
                  scored_leads=list(leads[:n_segs]),
                  forecast_steps=steps * (leads[n_segs - 1] // leads[0]))
    t0 = time.perf_counter()
    make_seg(params)  # Existing probe's table warmup, outside all traces.
    report["table_warmup_s"] = time.perf_counter() - t0
    arr, static = eqx.partition(params, eqx.is_inexact_array)
    leaves = jax.tree.leaves(arr)
    report["trainable_arrays"] = len(leaves)
    report["trainable_scalars"] = sum(int(np.size(x)) for x in leaves)
    report["trainable_leaf_shapes"] = [
        dict(path=jax.tree_util.keystr(path), shape=list(x.shape), dtype=str(x.dtype),
             scalars=int(x.size))
        for path, x in jax.tree_util.tree_leaves_with_path(arr)]
    report["head_scalars"] = (sum(int(x.size) for x in jax.tree.leaves(arr.head))
                              if hasattr(arr, "head") else 0)
    report["core_scalars"] = report["trainable_scalars"] - report["head_scalars"]
    report["status"] = "setup_only"
    if os.environ.get("XLA_FLAGS", "") != effective_xla_flags:
        raise RuntimeError("XLA flags changed after backend initialization")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    setup_out = a.out.with_name(f"{a.out.stem}_setup_rank{jax.process_index()}.json")
    setup_out.write_text(json.dumps(report, indent=2))
    print("PROFILE_SETUP_COMPLETE", setup_out, flush=True)
    # One requested training scene; no synthetic substitute or deck mutation.
    # Four ICs of this one-day window are enumerated, sample 0 alone is read.
    sample_yml = dict(yml, train_windows=[[2015, 0, 1]])
    t0 = time.perf_counter()
    samples = sb.load_era5_samples(cfg, sample_yml, grid, sigma, host_resident=True)
    report["sample_list_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sample = samples[0]
    report["first_sample_read_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sample = samples[0]
    report["cached_sample_read_s"] = time.perf_counter() - t0
    report["scene"] = [2015, 0, "00UTC"]
    if mesh is None:
        place_sample, place_rep, in_trace_rep = jax.device_put, jax.device_put, lambda x: x
    else:
        place_sample, place_rep, in_trace_rep = wb._column_placers(
            mesh, int(grid.n_lat), int(grid.n_lat * grid.n_lon))
    t0 = time.perf_counter()
    sample, arr = jax.block_until_ready((place_sample(sample), place_rep(arr)))
    report["placement_s"] = time.perf_counter() - t0
    report["shardings"] = sorted({str(x.sharding) for x in jax.tree.leaves(sample)
                                       if hasattr(x, "sharding")})
    sigma_full = jnp.asarray(sigma.sigma_full)
    lead_weights = sb.wb_lead_weights(yml, leads)

    def loss_fn(arr_, sample_):
        trainable = in_trace_rep(eqx.combine(arr_, static))
        ic, target, forcing = sample_
        diag = sb.lead_diagnose_fn(diagnose_headline_fields, trainable, forcing,
                                  steps * dt)
        return sb.multi_lead_loss(
            make_seg(trainable), ic, target, forcing, n_segs=n_segs,
            seg_steps=steps, sigma_full=sigma_full, grid=grid, sigma=sigma,
            loss_config=loss_config, diagnose_fn=diag,
            adjoint_steps=a.adjoint_steps,
            lead_segs=tuple(h // leads[0] for h in leads), lead_weights=lead_weights)

    fn = loss_fn if a.mode == "fwd" else jax.value_and_grad(loss_fn)
    t0 = time.perf_counter()
    shape = jax.eval_shape(fn, arr, sample)
    report["shape_trace_s"] = time.perf_counter() - t0
    report["output_shapes"] = str(jax.tree.map(lambda x: (x.shape, str(x.dtype)), shape))
    if not a.shape_only:
        t0 = time.perf_counter()
        lowered = eqx.filter_jit(fn).lower(arr, sample)
        report["lower_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        compiled = lowered.compile()
        report["compile_s"] = time.perf_counter() - t0
        memory = compiled.compiled.memory_analysis()
        # JAX documents this result as backend/version dependent. Unknown
        # entries remain null, never zero or an invented capacity estimate.
        memory_fields = {}
        for key in ("temp_size_in_bytes", "argument_size_in_bytes",
                    "output_size_in_bytes", "alias_size_in_bytes"):
            value = memory.get(key) if isinstance(memory, dict) else getattr(memory, key, None)
            memory_fields[key] = int(value) if isinstance(value, Integral) else None
        report["executable_memory_bytes"] = None if memory is None else memory_fields
        report["status"] = "compiled_only"
        compiled_out = a.out.with_name(
            f"{a.out.stem}_compiled_rank{jax.process_index()}.json")
        compiled_out.write_text(json.dumps(report, indent=2))
        print("PROFILE_COMPILE_COMPLETE", compiled_out, flush=True)
        elapsed, result = measure(compiled, (arr, sample), a.repeats + 1)
        report.update(first_s=elapsed[0], warm_s=elapsed[1:],
                      warm_median_s=float(np.median(elapsed[1:])))
        value = result if a.mode == "fwd" else result[0]
        report["loss"] = float(value)
        if not np.isfinite(report["loss"]):
            raise RuntimeError("nonfinite loss; timing not accepted")
        if a.mode == "vg":
            # Reduction on device: a global gradient may be non-addressable.
            grad = jax.tree.leaves(result[1])
            report["nonfinite_grad_arrays"] = sum(
                not bool(jnp.all(jnp.isfinite(x))) for x in grad)
            report["nonzero_grad_arrays"] = sum(bool(jnp.any(x != 0)) for x in grad)
            if report["nonfinite_grad_arrays"]:
                raise RuntimeError("nonfinite gradient; timing not accepted")
    report["status"] = "shape_validated" if a.shape_only else "complete"
    out = a.out.with_name(f"{a.out.stem}_rank{jax.process_index()}.json")
    out.write_text(json.dumps(report, indent=2))
    print("PROFILE_COMPLETE " + str(out), flush=True)


if __name__ == "__main__":
    main()
