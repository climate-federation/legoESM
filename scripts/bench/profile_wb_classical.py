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
    p.add_argument("--diagnostic-steps", type=int,
                   help="startup runtime diagnostic only; retain real six-hour target, no skill claim")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--shape-only", action="store_true")
    p.add_argument("--compile-only", action="store_true")
    p.add_argument("--scene-days", type=int, nargs="+", default=[0])
    p.add_argument("--scene-cache-root", help="isolated diagnostic cache; unchanged fresh-record gate")
    p.add_argument("--capture-cuda", action="store_true",
                   help="CUDA profiler API capture of one warm call, first scene only")
    p.add_argument("--fp64", action="store_true")
    p.add_argument("--fwd-ulp", action="store_true",
                   help="FWD sensitivity: move each floating IC entry one ulp toward +inf")
    p.add_argument("--convection-off", action="store_true",
                   help="compile-only ablation using the factory's explicit unfilled-family escape")
    p.add_argument("--dycore", choices=("spectral_pe", "speedy"),
                   help="explicit WB dycore trial; absent preserves the deck")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    if a.convection_off and not a.compile_only:
        p.error("convection ablation is compile-only")
    if a.fwd_ulp and a.mode != "fwd":
        p.error("ulp sensitivity is FWD only")
    if a.fwd_ulp and a.capture_cuda:
        p.error("ulp contrast must use unprofiled baseline and perturbation calls")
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
    from legoesm.core.precision import get_policy, set_policy, PrecisionPolicy
    from legoesm.training import scale_build as sb
    from evaluations.wb_forecast import diagnose_headline_fields

    # Match the production launcher: x64 enabled, policy not overridden.
    # Forcing fp64 here changes sigma construction and the state-cache tag.
    yml = yaml.safe_load(Path(a.deck).read_text())
    if a.dycore is not None:
        yml.setdefault("spectral", {})["dycore"] = a.dycore
        if a.dycore == "speedy":
            yml["spectral"].setdefault("speedy_time_filter", [0.06, 1.0])
    if a.scene_cache_root:
        yml["state_cache_dir"] = str(Path(a.scene_cache_root).resolve())
    if a.fp64:
        set_policy(PrecisionPolicy.fp64())
        # Explicit precision-only diagnostic; production deck remains unchanged.
        yml["classical"]["rrtmgp_compute_fp32"] = False
    if a.convection_off:
        from legoesm.training import aimip_params
        original_factory = aimip_params.make_aimip_classical_spectral_physics

        def ablation_factory(*args, **kwargs):
            return original_factory(*args, **kwargs, allow_unfilled_families=True)

        aimip_params.make_aimip_classical_spectral_physics = ablation_factory
        yml["classical"]["convection"] = "none"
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
            "JAX_ENABLE_COMPILATION_CACHE", "JAX_COMPILATION_CACHE_DIR",
            "XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
            "XLA_PYTHON_CLIENT_ALLOCATOR", "XLA_PYTHON_CLIENT_PREALLOCATE")})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    # Sidecar also covers raw HLO dumps and failures before setup completes.
    runtime_out = a.out.with_name(f"{a.out.stem}_runtime_rank{jax.process_index()}.json")
    runtime_out.write_text(json.dumps(report, indent=2))
    print("PROFILE_RUNTIME", json.dumps(report, default=str), flush=True)
    mesh = wb._init_column_mesh(a.devices) if a.devices > 1 else None
    t0 = time.perf_counter()
    _, grid, sigma, params, make_seg, loss_config, dt = sb.build_mode_components(
        cfg, yml, column_mesh=mesh)
    report["resolved_classical"] = yml["classical"]
    report["resolved_dycore"] = yml.get("spectral", {}).get("dycore", "spectral_pe")
    report["prescribed_surface_fluxes"] = yml.get("era5_surface_fluxes", False)
    report["resolved_state_cache_root"] = str(sb.wb_state_cache_root(yml))
    report["build_s"] = time.perf_counter() - t0
    steps = int(leads[0] * 3600 / dt)
    if a.diagnostic_steps is not None:
        if not 1 <= a.diagnostic_steps <= steps:
            p.error("diagnostic steps must be positive and no longer than the original segment")
        steps = a.diagnostic_steps
        report["diagnostic_note"] = (
            "startup runtime only: shortened forecast against original ERA5 target; "
            "not a six-hour loss/skill comparison or full-window gradient gate")
    if a.adjoint_steps > steps:
        raise ValueError("adjoint exceeds segment")
    if a.adjoint_steps < yml["classical"]["rad_update_interval_steps"]:
        raise ValueError("adjoint omits a radiation refresh")
    report.update(grid=[int(grid.n_lat), int(grid.n_lon), sigma.n_levels],
                  dt=dt, segment_steps=steps, adjoint_per_segment=a.adjoint_steps,
                  scored_leads=list(leads[:n_segs]),
                  forecast_steps=steps * (leads[n_segs - 1] // leads[0]))
    t0 = time.perf_counter()
    warm_seg = make_seg(params)  # Existing table warmup, outside all traces.
    if hasattr(warm_seg, "dycore_config"):
        report["resolved_dycore_config"] = warm_seg.dycore_config._asdict()
    report["sigma_arrays"] = {
        name: dict(dtype=str(getattr(sigma, name).dtype),
                   values=np.asarray(getattr(sigma, name)).tolist())
        for name in ("sigma_half", "sigma_full", "dsigma")}
    report["table_warmup_s"] = time.perf_counter() - t0
    arr, static = eqx.partition(params, eqx.is_inexact_array)
    if a.fp64:
        arr = jax.tree.map(lambda x: x.astype(jnp.float64)
                           if eqx.is_inexact_array(x) else x, arr)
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
    # The persistent store is explicitly fp32, with fp32 sigma in its key.
    # Validate that original store under its own policy, then upcast the
    # validated scene for the precision diagnostic; never alias cache tags.
    sample_sigma = sigma
    if a.fp64:
        from legoesm.grids.vertical import create_sigma_coordinate
        sample_sigma = create_sigma_coordinate(sigma.n_levels, dtype=jnp.float32)
        set_policy(PrecisionPolicy.fp32())
    # One requested training scene; no synthetic substitute or deck mutation.
    # Four ICs of this one-day window are enumerated, sample 0 alone is read.
    sample_yml = dict(yml, train_windows=[[2015, a.scene_days[0], 1]])
    t0 = time.perf_counter()
    samples = sb.load_era5_samples(cfg, sample_yml, grid, sample_sigma, host_resident=True)
    report["sample_list_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sample = samples[0]
    report["first_sample_read_s"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    sample = samples[0]
    report["cached_sample_read_s"] = time.perf_counter() - t0
    if a.fp64:
        set_policy(PrecisionPolicy.fp64())
        sample = jax.tree.map(lambda x: x.astype(jnp.float64)
                             if hasattr(x, "dtype") and np.issubdtype(x.dtype, np.floating)
                             else x, sample)
    report["scene"] = [2015, a.scene_days[0], "00UTC"]
    if mesh is None:
        place_sample, place_rep, in_trace_rep = jax.device_put, jax.device_put, lambda x: x
    else:
        place_sample, place_rep, in_trace_rep = wb._column_placers(
            mesh, int(grid.n_lat), int(grid.n_lat * grid.n_lon))
    t0 = time.perf_counter()
    sample, arr = jax.block_until_ready((place_sample(sample), place_rep(arr)))
    report["placement_s"] = time.perf_counter() - t0
    report["sample_leaf_dtypes"] = sorted({str(x.dtype) for x in jax.tree.leaves(sample)
                                           if hasattr(x, "dtype")})
    if jax.process_count() == 1:
        digest = hashlib.sha256()
        for path, leaf in jax.tree_util.tree_leaves_with_path((arr, sample)):
            data = np.asarray(leaf)
            digest.update(jax.tree_util.keystr(path).encode())
            digest.update(str((data.shape, data.dtype)).encode())
            digest.update(data.tobytes())
        report["parameters_and_sample_sha256"] = digest.hexdigest()
        report["fingerprint_scene"] = report["scene"]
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
        if a.compile_only:
            print("PROFILE_COMPILE_ONLY_COMPLETE", compiled_out, flush=True)
            return
        scenes = []
        for scene_i, day in enumerate(a.scene_days):
            if scene_i:
                samples = sb.load_era5_samples(
                    cfg, dict(yml, train_windows=[[2015, day, 1]]), grid, sigma,
                    host_resident=True)
                sample = jax.block_until_ready(place_sample(samples[0]))
            elapsed, result = measure(compiled, (arr, sample), a.repeats + 1)
            scene = dict(scene=[2015, day, "00UTC"], first_s=elapsed[0],
                         warm_s=elapsed[1:], warm_median_s=float(np.median(elapsed[1:])),
                         warm_min_s=min(elapsed[1:]), warm_max_s=max(elapsed[1:]))
            if a.capture_cuda and scene_i == 0:
                # Preserve unprofiled results before a collector/importer can
                # block or fail inside cudaProfilerStop.
                warm_value = result if a.mode == "fwd" else result[0]
                if not np.isfinite(float(warm_value)):
                    raise RuntimeError("nonfinite warm loss")
                scene["unprofiled_warm_loss"] = float(warm_value)
                warm_out = a.out.with_name(f"{a.out.stem}_warm_rank{jax.process_index()}.json")
                warm_out.write_text(json.dumps(report | scene | {"status": "unprofiled_warm_complete"}, indent=2))
                print("PROFILE_WARM_COMPLETE", warm_out, flush=True)
                import ctypes
                import glob
                import sys
                libs = glob.glob(str(Path(sys.prefix) / "lib/python*/site-packages/nvidia/cuda_runtime/lib/libcudart.so*"))
                if not libs:
                    raise RuntimeError("no installed CUDA runtime library for profiler API")
                cudart = ctypes.CDLL(sorted(libs)[0])
                if cudart.cudaProfilerStart() != 0:
                    raise RuntimeError("cudaProfilerStart failed")
                capture_elapsed, result = measure(compiled, (arr, sample), 1)
                if cudart.cudaProfilerStop() != 0:
                    raise RuntimeError("cudaProfilerStop failed")
                scene["captured_call_s"] = capture_elapsed[0]
            value = result if a.mode == "fwd" else result[0]
            scene["loss"] = float(value)
            if not np.isfinite(scene["loss"]):
                raise RuntimeError("nonfinite loss; timing not accepted")
            if a.fwd_ulp:
                ic, targets, forcing = sample
                def next_ulp(x):
                    if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating):
                        return jnp.nextafter(x, jnp.full_like(x, jnp.inf))
                    return x
                perturbed = jax.block_until_ready((jax.tree.map(next_ulp, ic), targets, forcing))
                ulp_s, ulp_value = measure(compiled, (arr, perturbed), 1)
                repeat_s, repeat_value = measure(compiled, (arr, sample), 1)
                scene.update(ulp_evidence(scene["loss"], float(ulp_value), float(repeat_value)),
                             ulp_s=ulp_s[0], ulp_baseline_repeat_s=repeat_s[0])
            if a.mode == "vg":
                scene["gradient_leaves"] = gradient_records(arr, result[1])
                scene["nonfinite_grad_arrays"] = sum(not r["finite"] for r in scene["gradient_leaves"])
                scene["nonzero_grad_arrays"] = sum(r["nonzero"] for r in scene["gradient_leaves"])
                if scene["nonfinite_grad_arrays"]:
                    raise RuntimeError("nonfinite gradient; timing not accepted")
            scenes.append(scene)
            # Keep completed scenes if a later cache/data gate fails.
            report.update(scene)
            report["scenes"] = scenes
            scene_out = a.out.with_name(f"{a.out.stem}_day{day}_rank{jax.process_index()}.json")
            scene_out.write_text(json.dumps(report, indent=2))
            print("PROFILE_SCENE_COMPLETE", scene_out, flush=True)
    report["status"] = "shape_validated" if a.shape_only else "complete"
    out = a.out.with_name(f"{a.out.stem}_rank{jax.process_index()}.json")
    out.write_text(json.dumps(report, indent=2))
    print("PROFILE_COMPLETE " + str(out), flush=True)


def gradient_records(params, grads):
    """Flat leaf identity and device reductions; never gather global arrays."""
    import jax
    import jax.numpy as jnp
    p, p_tree = jax.tree_util.tree_flatten_with_path(params)
    g, g_tree = jax.tree_util.tree_flatten_with_path(grads)
    if p_tree != g_tree or [x[0] for x in p] != [x[0] for x in g]:
        raise ValueError("gradient leaf paths differ from parameter paths")
    return [dict(index=i, path=jax.tree_util.keystr(path), shape=list(x.shape),
                 dtype=str(x.dtype), finite=bool(jnp.all(jnp.isfinite(x))),
                 nonzero=bool(jnp.any(x != 0)), max_abs=float(jnp.max(jnp.abs(x))))
            for i, (path, x) in enumerate(g)]


def ulp_evidence(baseline, perturbed, repeated_baseline):
    """One fixed executable, no profiler: expose baseline drift rather than hide it."""
    import math
    if not all(math.isfinite(x) for x in (baseline, perturbed, repeated_baseline)):
        raise ValueError("nonfinite ULP control value")
    return dict(ulp_protocol="unprofiled_baseline_and_perturbation",
                ulp_baseline_loss=baseline, ulp_loss=perturbed,
                ulp_loss_delta=perturbed-baseline,
                ulp_baseline_repeat_loss=repeated_baseline,
                ulp_baseline_repeat_delta=repeated_baseline-baseline,
                ulp_repeatability_pass=repeated_baseline == baseline)


def combine_gradient_scenes(profiles, expected_days=(0, 90, 181)):
    """Reconcile completed scenes across retries; no historical identities invented."""
    import shlex
    keys = ("model_sha", "deck_sha256", "grid", "dt", "segment_steps",
            "forecast_steps", "adjoint_per_segment", "scored_leads",
            "precision_policy", "trainable_leaf_shapes", "trainable_arrays",
            "trainable_scalars", "jax", "jaxlib", "resolved_classical",
            "backend", "devices", "hardware")
    base = profiles[0]
    scenes, layout = {}, None
    def flags(record):
        return sorted(t for t in shlex.split(record["effective_xla_flags"])
                      if not t.startswith("--xla_dump_to="))
    for profile in profiles:
        if any(profile[k] != base[k] for k in keys) or flags(profile) != flags(base):
            raise ValueError("different full-gradient program inputs across scene records")
        for key in ("XLA_CLIENT_MEM_FRACTION", "XLA_PYTHON_CLIENT_MEM_FRACTION",
                    "XLA_PYTHON_CLIENT_ALLOCATOR", "XLA_PYTHON_CLIENT_PREALLOCATE"):
            if profile["flags"].get(key) != base["flags"].get(key):
                raise ValueError("different allocator protocol across scene records")
        for scene in profile["scenes"]:
            ident = tuple(scene["scene"])
            if ident in scenes:
                raise ValueError("duplicate gradient scene")
            rows = scene["gradient_leaves"]
            current = [(r["index"], r["path"], r["shape"], r["dtype"]) for r in rows]
            if (len(rows) != base["trainable_arrays"] or
                    [r["index"] for r in rows] != list(range(len(rows))) or
                    any(not r["finite"] for r in rows)):
                raise ValueError("incomplete or nonfinite gradient leaf census")
            if layout is not None and current != layout:
                raise ValueError("gradient leaf identity mismatch")
            layout = current
            scenes[ident] = scene
    if set(scenes) != {(2015, day, "00UTC") for day in expected_days}:
        raise ValueError("missing or unexpected climatic scene")
    ordered = [scenes[(2015, day, "00UTC")] for day in expected_days]
    zero_sets = [{r["index"] for r in s["gradient_leaves"] if not r["nonzero"]}
                 for s in ordered]
    common = set.intersection(*zero_sets)
    return dict(scenes=ordered,
                zero_by_scene={str(day): sorted(z) for day, z in zip(expected_days, zero_sets)},
                zero_intersection=[dict(index=i, path=layout[i][1]) for i in sorted(common)])


if __name__ == "__main__":
    main()
