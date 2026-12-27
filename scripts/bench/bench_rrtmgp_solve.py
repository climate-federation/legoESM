"""Time one RRTMGP solve, forward and optionally reverse mode."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.extend.core import jaxprs_in_params  # noqa: E402

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.physics.radiation.config import RRTMGPConfig  # noqa: E402
from legoesm.atmosphere.physics.radiation.rrtmgp.optics import gas_optics, optics  # noqa: E402
from legoesm.atmosphere.physics.radiation.rrtmgp.rrtmgp import RRTMGP  # noqa: E402


def inputs(ncol, nlay):
    ph = jnp.tile(jnp.linspace(225.0, 1.0e5, nlay + 1), (ncol, 1))
    pf = 0.5 * (ph[:, 1:] + ph[:, :-1])
    temperature = 200.0 + 90.0 * pf / 1e5
    on = (jnp.arange(ncol) % 2 == 0)[:, None]
    liq = jnp.where(on & (pf > 8.5e4) & (pf < 9.2e4), 0.05, 0.0)
    ice = jnp.where(on & (pf > 2.0e4) & (pf < 3.0e4), 0.01, 0.0)
    return temperature, dict(
        p_full=pf, p_half=ph, q_v=1e-2 * (pf / 1e5) ** 3, cloud_path_liq=liq, cloud_path_ice=ice,
        cloud_r_eff_liq=jnp.full_like(pf, 1e-5), cloud_r_eff_ice=jnp.full_like(pf, 4e-5),
        cos_zenith=jnp.full((ncol,), 0.5), sfc_albedo=0.1, sfc_emissivity=0.98)


def gas_group_widths(lib):
    """Static key-pair and individual-band widths for choosing map cohorts."""
    result = {}
    for spectrum in ("lw", "sw"):
        lookup = getattr(lib, f"gas_optics_{spectrum}")
        result[spectrum] = [len(gpts) for _, gpts in gas_optics._band_groups(lookup)]
        limits = np.asarray(lookup.bnd_lims_gpt)
        result[f"{spectrum}_bands"] = (limits[:, 1] - limits[:, 0] + 1).tolist()
    return result


def equation_counts(jaxpr, callsite_owner=None):
    """Count nested equations once per call site, attributed to repository functions.

    Loop bodies count once, not once per iteration. Counts describe the traced
    program, not optimized HLO. Attribution uses the innermost legoESM frame;
    transpose equations retain the source of the primal operation. Jitted
    callees are charged to their call site: shared JAX helpers otherwise carry
    the model source of whichever invocation first populated their trace cache.
    """
    counts = Counter()
    for eqn in jaxpr.eqns:
        frames = eqn.source_info.traceback
        codes, _ = frames.raw_frames() if frames is not None else ([], [])
        owner = callsite_owner or next(
            (f"{Path(c.co_filename).name}:{c.co_qualname}" for c in codes
             if "/legoesm/" in c.co_filename), "other")
        counts[owner] += 1
        for sub in jaxprs_in_params(eqn.params):
            counts.update(equation_counts(
                sub, owner if eqn.primitive.name == "jit" else callsite_owner))
    return counts


def profile(ncol, nlay, output):
    """Profile ONE default-config radiation call in a fresh CPU process.

    The two differentiated parameters are a temperature offset [K] and a
    multiplier on the existing humidity profile. Save every forward leaf and
    the gradient for array-level comparisons between revisions. RSS is the
    cumulative process high-water mark, including table loading and tracing.
    """
    path = Path(output)
    root = Path(__file__).resolve().parents[2]
    source = Path(gas_optics.__file__).resolve()
    if not source.is_relative_to(root):
        raise RuntimeError(f"Profiling another checkout: {source}, expected {root}")
    if jax.default_backend() != "cpu":
        raise RuntimeError("The registered compile/RSS comparison is CPU-only")
    jax.config.update("jax_enable_compilation_cache", False)
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=root)
    path.with_suffix(".patch").write_bytes(diff)
    temperature, kw = inputs(ncol, nlay)
    humidity = kw.pop("q_v")
    config = RRTMGPConfig()
    solver = RRTMGP.from_legoesm_config(config)
    theta = jnp.array([0.0, 1.0], dtype=temperature.dtype)

    def forward(x):
        t = temperature + x[0]
        return solver.solve_columns(T=t, sfc_temperature=t[:, -1],
                                    q_v=humidity * x[1], **kw)

    def loss(x):
        out = forward(x)
        return jnp.sum(out.lw_flux_up[:, 0] + out.sw_flux_up[:, 0])

    stats = dict(ncol=ncol, nlay=nlay, config=config._asdict(),
                 key_pair_group_widths=gas_group_widths(solver.optics_lib),
                 gas_optics_source=str(source), compilation_cache=False,
                 cpu_affinity=sorted(os.sched_getaffinity(0)),
                 environment={k: os.environ.get(k) for k in (
                     "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS",
                     "JAX_PLATFORMS", "JAX_ENABLE_X64", "LEGOESM_TEST_CPU_CAP")},
                 jax=jax.__version__, backend=jax.default_backend(),
                 x64=jax.config.jax_enable_x64,
                 tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
                 sha=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=root).strip())
    arrays = {}
    compiled_forward = None
    print("SHAPES", jax.eval_shape(forward, theta), flush=True)
    for name, fn in (("forward", forward), ("value_grad", jax.value_and_grad(loss))):
        t0 = time.perf_counter()
        jp = jax.make_jaxpr(fn)(theta)
        counts = equation_counts(jp.jaxpr)
        stats[name] = dict(equations=sum(counts.values()), by_function=dict(counts),
                           trace_s=time.perf_counter() - t0)
        print("COUNTS", name, json.dumps(stats[name]), flush=True)
        t0 = time.perf_counter()
        lowered = jax.jit(fn).lower(theta)
        stats[name]["lower_s"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        executable = lowered.compile()
        stats[name]["compile_s"] = time.perf_counter() - t0
        stats[name]["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        result = jax.block_until_ready(executable(theta))
        if name == "forward":
            compiled_forward = executable
            # Upward-positive flux, TOA-first faces: atmospheric heating is
            # bottom net flux minus top net flux, less the overhead sink.
            net = np.asarray(result.lw_flux_up - result.lw_flux_down
                             + result.sw_flux_up - result.sw_flux_down)
            storage = np.sum(np.asarray(result.heating_rate)
                             * np.diff(np.asarray(kw["p_half"]), axis=-1), axis=-1)
            storage = storage * constants.c_pd / constants.g
            residual = (net[:, -1] - net[:, 0] - storage
                        - np.asarray(result.sw_absorbed_above_top)
                        - np.asarray(result.lw_absorbed_above_top))
            stats["column_energy_residual_W_m2"] = residual.tolist()
        for i, leaf in enumerate(jax.tree.leaves(result)):
            arrays[f"{name}_{i}"] = np.asarray(leaf)
        times = []
        for _ in range(101):
            t0 = time.perf_counter()
            jax.block_until_ready(executable(theta))
            times.append(time.perf_counter() - t0)
        stats[name]["median_ms"] = float(np.median(times)) * 1000
        print("PROFILE", name, json.dumps(stats[name]), flush=True)
        if name == "value_grad":
            fd = []
            # Centered differences away from interpolation knots; temperature
            # and fractional humidity steps have different physical units.
            for i, step in enumerate((1e-3, 1e-4)):
                delta = jnp.zeros_like(theta).at[i].set(step)
                plus, minus = compiled_forward(theta + delta), compiled_forward(theta - delta)
                difference = ((plus.lw_flux_up[:, 0] + plus.sw_flux_up[:, 0])
                              - (minus.lw_flux_up[:, 0] + minus.sw_flux_up[:, 0]))
                fd.append(float(jnp.sum(difference) / (2 * step)))
            stats["finite_difference"] = fd
    np.savez(path.with_suffix(".npz"), **arrays)
    path.write_text(json.dumps(stats, indent=2, default=str) + "\n")
    print("RESULT", json.dumps(stats, default=str), flush=True)


def compare_profiles(before, after, *, callable_profile=False):
    """Check saved forward/adjoint arrays and both finite differences."""
    before, after = Path(before), Path(after)
    old, new = json.loads(before.read_text()), json.loads(after.read_text())
    metadata = (("metadata",) if callable_profile else ("ncol", "nlay", "config"))
    for key in (*metadata, "jax", "backend", "x64", "cpu_affinity", "environment"):
        assert old[key] == new[key], (key, old[key], new[key])
    differences, fd_checks = {}, {}
    with np.load(before.with_suffix(".npz")) as a, np.load(after.with_suffix(".npz")) as b:
        assert a.files == b.files
        for key in a.files:
            assert a[key].shape == b[key].shape and a[key].dtype == b[key].dtype, key
            assert np.isfinite(a[key]).all() and np.isfinite(b[key]).all(), key
            np.testing.assert_allclose(a[key], b[key], rtol=1e-12, atol=1e-12)
            differences[key] = dict(bitwise=a[key].tobytes() == b[key].tobytes(),
                                    max_abs=float(np.max(np.abs(a[key] - b[key]))))
        for label, saved, arrays in (("before", old, a), ("after", new, b)):
            if callable_profile:
                for key in arrays.files:
                    if key.startswith("value_grad_") and key != "value_grad_0":
                        assert np.all(arrays[key] != 0), (label, key, arrays[key])
            else:
                ad = arrays["value_grad_1"]
                assert np.all(ad != 0), (label, ad)
                np.testing.assert_allclose(ad, saved["finite_difference"], rtol=1e-6, atol=1e-8)
                fd_checks[label] = dict(ad=ad.tolist(), fd=saved["finite_difference"],
                                       relative_error=(np.abs(ad - saved["finite_difference"]) / np.abs(ad)).tolist())
    ratios = {phase: {k: new[phase][k] / old[phase][k] for k in (
        "equations", "compile_s", "peak_rss_gib", "median_ms")}
              for phase in ("forward", "value_grad")}
    return dict(arrays=differences, finite_differences=fd_checks, ratios=ratios,
                forward_runtime_ratio=new["forward"]["median_ms"] / old["forward"]["median_ms"])


def paired_forward(ncol, nlay, reference_source, output, reps, *, control=False,
                   candidate_source=None, reference_optics_source=None,
                   candidate_optics_source=None):
    """Interleave default-solver timings against a saved, trusted gas module.

    Replay both the gas entrypoints and their original with_all_gpts driver
    while tracing the reference; restore them before execution. Both executables use the same solver,
    atmosphere, precision, process and CPU placement. ``control`` compiles the
    reference twice to measure baseline-versus-baseline timing noise.
    """
    root = Path(__file__).resolve().parents[2]
    candidate = Path(gas_optics.__file__).resolve()
    if not candidate.is_relative_to(root) or jax.default_backend() != "cpu":
        raise RuntimeError(f"Paired CPU benchmark must import this checkout: {candidate}")
    jax.config.update("jax_enable_compilation_cache", False)
    source_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    tracked_diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=root)
    if reference_optics_source is None:
        raise ValueError("Reference optics.py is required for an isolated source replay")
    if candidate_source and candidate_optics_source is None:
        raise ValueError("Saved candidate gas source also requires its optics.py")
    optics_source = Path(reference_optics_source).read_bytes()
    optics_namespace = dict(vars(optics))
    exec(compile(optics_source, str(reference_optics_source), "exec"), optics_namespace)
    current_driver = optics.RRTMOptics.with_all_gpts
    candidate_driver = current_driver
    measured_optics = Path(candidate_optics_source or optics.__file__)
    if candidate_optics_source:
        candidate_optics_namespace = dict(vars(optics))
        exec(compile(measured_optics.read_bytes(), str(measured_optics), "exec"), candidate_optics_namespace)
        candidate_driver = candidate_optics_namespace["RRTMOptics"].with_all_gpts
    second_optics = Path(reference_optics_source) if control else measured_optics
    second_optics_digest = hashlib.sha256(second_optics.read_bytes()).hexdigest()
    source = Path(reference_source).read_bytes()
    namespace = dict(vars(gas_optics))
    exec(compile(source, str(reference_source), "exec"), namespace)
    names = ("optical_depth_all_gpts", "planck_fraction_all_gpts",
             "rayleigh_optical_depth_all_gpts", "compute_planck_sources")
    current = {name: getattr(gas_optics, name) for name in names}
    candidate_functions = current
    measured_source = Path(candidate_source) if candidate_source else candidate
    if candidate_source:
        candidate_namespace = dict(vars(gas_optics))
        exec(compile(measured_source.read_bytes(), str(measured_source), "exec"), candidate_namespace)
        candidate_functions = {name: candidate_namespace[name] for name in names}
    second_source = Path(reference_source) if control else measured_source
    second_digest = hashlib.sha256(second_source.read_bytes()).hexdigest()
    temperature, kw = inputs(ncol, nlay)
    config = RRTMGPConfig()
    solver = RRTMGP.from_legoesm_config(config)
    executables, compile_s = [], []
    try:
        for reference in (True, control):
            optics.RRTMOptics.with_all_gpts = (
                optics_namespace["RRTMOptics"].with_all_gpts if reference else candidate_driver)
            for name in names:
                setattr(gas_optics, name, namespace[name] if reference else candidate_functions[name])
            # A fresh function identity ensures retracing under each binding.
            fn = lambda t: solver.solve_columns(T=t, sfc_temperature=t[:, -1], **kw)
            t0 = time.perf_counter()
            executables.append(jax.jit(fn).lower(temperature).compile())
            compile_s.append(time.perf_counter() - t0)
    finally:
        optics.RRTMOptics.with_all_gpts = current_driver
        for name in names:
            setattr(gas_optics, name, current[name])
    outputs = [jax.block_until_ready(fn(temperature)) for fn in executables]
    differences = []
    for a, b in zip(jax.tree.leaves(outputs[0]), jax.tree.leaves(outputs[1])):
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape
        assert np.isfinite(a).all() and np.isfinite(b).all()
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-12)
        differences.append(dict(bitwise=a.tobytes() == b.tobytes(),
                                max_abs=float(np.max(np.abs(a - b)))))
    times = [[], []]
    for i in range(reps):
        for side in ((0, 1) if i % 2 == 0 else (1, 0)):
            t0 = time.perf_counter()
            jax.block_until_ready(executables[side](temperature))
            times[side].append(time.perf_counter() - t0)
    result = dict(ncol=ncol, nlay=nlay, reps=reps, control=control,
                  config=config._asdict(), jax=jax.__version__, backend=jax.default_backend(),
                  x64=jax.config.jax_enable_x64,
                  source_sha256=hashlib.sha256(source).hexdigest(),
                  reference_optics_sha256=hashlib.sha256(optics_source).hexdigest(),
                  candidate_optics_sha256=second_optics_digest,
                  candidate_source=str(second_source), candidate_sha256=second_digest,
                  sha=source_sha,
                  tracked_diff_sha256=hashlib.sha256(tracked_diff).hexdigest(),
                  environment={k: os.environ.get(k) for k in (
                      "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS",
                      "JAX_PLATFORMS", "JAX_ENABLE_X64", "LEGOESM_TEST_CPU_CAP")},
                  cpu_affinity=sorted(os.sched_getaffinity(0)), compile_s=compile_s,
                  peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                  arrays=differences, times_s=times,
                  median_ms=[float(np.median(t)) * 1000 for t in times],
                  ratio=float(np.median(times[1]) / np.median(times[0])))
    Path(output).write_text(json.dumps(result, indent=2, default=str) + "\n")
    print("PAIRED_FORWARD", json.dumps(result, default=str), flush=True)
    return result


def profile_callable(fn, x, output, metadata):
    """Compile an explicitly supplied scalar workload; save forward/AD evidence."""
    root = Path(__file__).resolve().parents[2]
    if jax.default_backend() != "cpu":
        raise RuntimeError("The registered compile/RSS comparison is CPU-only")
    jax.config.update("jax_enable_compilation_cache", False)
    stats = dict(metadata=metadata, backend=jax.default_backend(), jax=jax.__version__,
                 x64=jax.config.jax_enable_x64, cpu_affinity=sorted(os.sched_getaffinity(0)),
                 sha=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
                 tracked_diff_sha256=hashlib.sha256(subprocess.check_output(
                     ["git", "diff", "--binary", "HEAD"], cwd=root)).hexdigest(),
                 gas_source_sha256=hashlib.sha256(Path(gas_optics.__file__).read_bytes()).hexdigest(),
                 optics_source_sha256=hashlib.sha256(Path(optics.__file__).read_bytes()).hexdigest(),
                 environment={k: os.environ.get(k) for k in (
                     "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "XLA_FLAGS", "JAX_PLATFORMS",
                     "JAX_ENABLE_X64", "LEGOESM_TEST_CPU_CAP")})
    arrays = {}
    for name, evaluate in (("forward", fn), ("value_grad", jax.value_and_grad(fn))):
        counts = equation_counts(jax.make_jaxpr(evaluate)(x).jaxpr)
        stats[name] = dict(equations=sum(counts.values()), by_function=dict(counts))
        print("CALLABLE_TRACE", name, json.dumps(stats[name]), flush=True)
        t0 = time.perf_counter()
        executable = jax.jit(evaluate).lower(x).compile()
        stats[name]["compile_s"] = time.perf_counter() - t0
        stats[name]["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        result = jax.block_until_ready(executable(x))
        for i, leaf in enumerate(jax.tree.leaves(result)):
            arrays[f"{name}_{i}"] = np.asarray(leaf)
            assert np.isfinite(arrays[f"{name}_{i}"]).all()
        times = []
        for _ in range(5):
            t0 = time.perf_counter()
            jax.block_until_ready(executable(x))
            times.append(time.perf_counter() - t0)
        stats[name]["median_ms"] = float(np.median(times)) * 1000
        print("CALLABLE_PROFILE", name, json.dumps(stats[name]), flush=True)
    np.savez(Path(output).with_suffix(".npz"), **arrays)
    Path(output).write_text(json.dumps(stats, indent=2, default=str) + "\n")
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ncol", type=int, default=4096)
    ap.add_argument("--nlay", type=int, default=32)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--no-checkpoint", action="store_true", help="plain g-point scan, as the CPU deck")
    ap.add_argument("--grad", action="store_true", help="also time reverse mode")
    ap.add_argument("--profile-output", help="profile default-config compile/RSS and save JSON + NPZ")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"), help="compare saved profiles")
    a = ap.parse_args()
    if a.compare:
        print("COMPARISON", json.dumps(compare_profiles(*a.compare)))
        return
    if a.profile_output:
        profile(a.ncol, a.nlay, a.profile_output)
        return
    temperature, kw = inputs(a.ncol, a.nlay)
    solver = RRTMGP.from_legoesm_config(RRTMGPConfig(
        compute_fp32=True, overhead_layer=True, use_scan=True, include_clouds=True,
        gpoint_batch_size=a.batch, gpoint_checkpoint=not a.no_checkpoint))
    f = jax.jit(lambda t: solver.solve_columns(T=t, sfc_temperature=t[:, -1], **kw).heating_rate)
    t0 = time.time()
    f(temperature).block_until_ready()
    compile_s = time.time() - t0
    ts = []
    for i in range(a.reps):
        t0 = time.time()
        f(temperature + 0.01 * i).block_until_ready()
        ts.append(time.time() - t0)
    extra = {}
    if a.grad:
        g = jax.jit(jax.grad(lambda t: jnp.sum(f(t))))
        g(temperature).block_until_ready()
        gs = []
        for i in range(3):
            t0 = time.time()
            r = g(temperature + 0.01 * i)
            r.block_until_ready()
            gs.append(time.time() - t0)
        extra = dict(grad_ms=min(gs) * 1e3, grad_finite=bool(jnp.isfinite(r).all()))
    stats = jax.devices()[0].memory_stats() or {}
    extra["peak_gb"] = stats.get("peak_bytes_in_use", 0) / 2**30
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    print("RESULT " + json.dumps(dict(vars(a), step_ms=min(ts) * 1e3, median_ms=sorted(ts)[len(ts) // 2] * 1e3,
                                      compile_s=compile_s, device=str(jax.devices()[0]), sha=sha, **extra)), flush=True)


if __name__ == "__main__":
    main()
