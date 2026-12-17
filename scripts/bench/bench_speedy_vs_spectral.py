"""CPU dry dycore comparison, not a CAM6 training benchmark.

Both arms use the WB T63 grid, 32 identical midpoint-sigma levels, dt=1800,
fp64, common legoESM constants and initial state. SPEEDY retains its own time
scheme and diffusion; the spectral arm uses v9's SI RK3 / three substeps.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

# The immutable model snapshot has its own regular `scripts` package; make
# this instrument's shared timing module importable without changing model paths.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.bench.profile_wb_classical import measure


def build_case(n_max, nlev, dt, deck="config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml"):
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.core.precision import PrecisionPolicy, set_policy
    from legoesm.grids.gaussian import create_gaussian_grid
    from legoesm.grids.vertical import create_sigma_coordinate
    from legoesm.atmosphere.dynamics.gcm import speedy_pe as sp
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import SpectralPrimitiveEquationModel
    from legoesm.training import scale_build as sb
    import yaml

    set_policy(PrecisionPolicy.fp64())
    grid = create_gaussian_grid(n_max)
    sigma = create_sigma_coordinate(nlev)
    speedy_cfg = sp.SpeedyDycoreConfig(
        rgas=constants.R_d, akap=constants.kappa, grav=constants.g)
    speedy = sp.SpeedyPrimitiveEquationModel(grid, sigma, speedy_cfg)
    # Use the actual training resolver, including its pinned 0.667 cut;
    # constructing the library config directly silently selects full band.
    spectral_cfg = sb._spectral_pe_config(yaml.safe_load(Path(deck).read_text()))
    spectral = SpectralPrimitiveEquationModel(grid, sigma, spectral_cfg,
                                             allow_unsupported_backend=True)
    # These are precisely step()'s four eager precomputations; avoid tracing
    # the mutating public wrapper. Defaults fix_mass=False, no mass snapshot.
    spectral._ensure_si_data(dt)
    spectral._ensure_sponge_factor(dt)
    spectral._ensure_hyperdiff_filter(dt)
    spectral._ensure_tracer_filter(dt)
    base = sp.speedy_rest_state(grid, sigma, cfg=speedy_cfg)
    # Non-rest, deterministic and bandlimited; shared input to both arms.
    state = base._replace(T_hat=base.T_hat.replace(
        data=base.T_hat.data.at[3, :].add(0.1)))
    carry = sp.speedy_carry(state, state, grid, sigma.dsigma)

    def spectral_step(st):
        return spectral._step_jit(st, dt)

    def speedy_step(c):
        return sp.speedy_leapfrog_step(c, grid, sigma, speedy.ops, speedy_cfg, dt)

    def speedy_start(st):
        return sp.speedy_startup(st, grid, sigma, speedy.ops, speedy_cfg, dt)

    def objective(st):
        return jnp.sum(jnp.abs(st.div_hat.data) ** 2)

    # A common nonzero perturbation derivative, not a physics-parameter grad.
    def loss(eps, arm):
        st = state._replace(T_hat=state.T_hat.replace(
            data=state.T_hat.data.at[3, :].add(eps)))
        if arm == "spectral":
            return objective(spectral_step(st))
        c = sp.speedy_carry(st, st, grid, sigma.dsigma)
        return objective(speedy_step(c).curr)

    return (grid, sigma, state, carry, spectral_step, speedy_step, speedy_start,
            loss, spectral_cfg, speedy_cfg)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n-max", type=int, default=63)
    p.add_argument("--nlev", type=int, default=32)
    p.add_argument("--dt", type=float, default=1800.0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--cpu-threads", type=int, default=16)
    p.add_argument("--deck", default="config/wb/campaign/spectral_t63_cam6_tier3_v9.yaml")
    p.add_argument("--model-sha", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args(argv)
    # SLURM batch shells may retain the whole node mask. Bind before creating
    # XLA's pools, which can otherwise exceed OpenBLAS's thread-region limit.
    available = sorted(os.sched_getaffinity(0))
    if not 1 <= a.cpu_threads <= len(available):
        p.error("cpu-threads must fit the available affinity mask")
    os.sched_setaffinity(0, available[:a.cpu_threads])
    import jax
    import numpy as np
    jax.config.update("jax_enable_compilation_cache", False)
    if jax.default_backend() != "cpu":
        raise RuntimeError("CPU probe; GPU work needs its own resource preregistration")
    if a.repeats < 1:
        p.error("repeats must be positive")
    t0 = time.perf_counter()
    (grid, sigma, state, carry, spectral_step, speedy_step, startup, loss,
     spectral_cfg, speedy_cfg) = build_case(a.n_max, a.nlev, a.dt, a.deck)
    result = dict(model_sha=a.model_sha,
                  date_utc=datetime.now(timezone.utc).isoformat(),
                  probe_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  timing_helper_sha256=hashlib.sha256(
                      Path(sys.modules[measure.__module__].__file__).read_bytes()).hexdigest(),
                  deck_sha256=hashlib.sha256(Path(a.deck).read_bytes()).hexdigest(),
                  argv=vars(a) | {"out": str(a.out)},
                  flags={k: os.environ.get(k) for k in (
                      "XLA_FLAGS", "JAX_PLATFORMS", "JAX_ENABLE_X64", "JAX_DISABLE_JIT",
                      "LEGOESM_JIT_CACHE_DIR", "JAX_ENABLE_COMPILATION_CACHE",
                      "JAX_COMPILATION_CACHE_DIR", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                  effective_xla_flags=os.environ.get("XLA_FLAGS", ""),
                  compile_protocol="cold; persistent JIT cache disabled; fresh process",
                  persistent_jit_cache_enabled=bool(jax.config.jax_enable_compilation_cache),
                  model_source=__import__("legoesm.atmosphere.dynamics.gcm.speedy_pe",
                      fromlist=["__file__"]).__file__,
                  setup_s=time.perf_counter() - t0, backend=jax.default_backend(),
                  hostname=os.uname().nodename, cpu_affinity=sorted(os.sched_getaffinity(0)),
                  devices=[str(d) for d in jax.devices()], jax=jax.__version__,
                  jaxlib=importlib.metadata.version("jaxlib"), numpy=np.__version__,
                  job=os.environ.get("SLURM_JOB_ID"),
                  grid=[grid.n_lat, grid.n_lon, sigma.n_levels], n_max=grid.n_max, dt=a.dt,
                  sigma_half=np.asarray(sigma.sigma_half).tolist(),
                  spectral_config=spectral_cfg._asdict(),
                  speedy_config=speedy_cfg._asdict(),
                  physics="none", tracers=0,
                  grad_objective="sum(abs(div_hat)**2), common T mode perturbation",
                  scope="PROVISIONAL pending Claude + GLM review; CPU dry kernels only",
                  timings={})
    calls = [("spectral_fwd", spectral_step, state),
             ("speedy_steady_fwd", speedy_step, carry),
             ("speedy_startup_fwd", startup, state)]
    for arm in ("spectral", "speedy"):
        def loss_arm(eps, arm=arm):
            return loss(eps, arm)
        calls.append((arm + "_vg", jax.value_and_grad(loss_arm), 0.1))
    for name, call, arg in calls:
        fn = jax.jit(call)
        jax.eval_shape(fn, arg)
        t0 = time.perf_counter()
        lower = fn.lower(arg)
        lower_s = time.perf_counter() - t0
        t0 = time.perf_counter()
        compiled = lower.compile()
        compile_s = time.perf_counter() - t0
        times, out = measure(compiled, (arg,), a.repeats + 1)
        row = dict(lower_s=lower_s, compile_s=compile_s, first_s=times[0],
                   warm_s=times[1:], median_s=float(np.median(times[1:])),
                   min_s=min(times[1:]), max_s=max(times[1:]))
        if name.endswith("_vg"):
            val, grad = map(float, out)
            h = 1e-3  # Same finite-difference interval as the existing SPEEDY AD test.
            fd = float((call(0.1 + h)[0] - call(0.1 - h)[0]) / (2 * h))
            row.update(value=val, grad=grad, fd=fd)
            if not np.isfinite([val, grad, fd]).all() or grad == 0:
                raise RuntimeError(f"{name}: invalid perturbation gradient")
            np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=0)
        else:
            if not all(np.isfinite(np.asarray(x)).all() for x in jax.tree.leaves(out)):
                raise RuntimeError(f"{name}: nonfinite state")
        result["timings"][name] = row
        print(name, row, flush=True)
    result["spectral_over_speedy_fwd"] = (
        result["timings"]["spectral_fwd"]["median_s"] /
        result["timings"]["speedy_steady_fwd"]["median_s"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=2, default=str))
    print("BENCH_COMPLETE " + str(a.out), flush=True)


if __name__ == "__main__":
    main()
