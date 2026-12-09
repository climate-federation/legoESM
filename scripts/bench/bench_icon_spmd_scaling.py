"""Scaling bench for the device-sharded ICON-NH step (``icon_nh_spmd``).

One process benches ONE device count and appends a JSON line (device count
is fixed at process start). Strong scaling: fixed ``--level``, sweep
``--n-devices``. Weak scaling: one level = 4x the triangles, so level L on
4n devices matches level L-1 on n devices per device.

Workload: perturbed Jablonowski-Williamson wave over a 2 km mountain, no
tracers, ``ndyn_substeps`` from ICONNHConfig. Timing: ``--warmup`` steps
discarded, then ``--steps`` steps each ended by ``block_until_ready``;
median ms/step reported.

  single process:  python bench_icon_spmd_scaling.py --level 6 --n-devices 2
  multi-controller (one process per GPU): srun -n 4 python ... --multicontroller
"""
from __future__ import annotations

import argparse
import json
import math
import time


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--level", type=int, default=6, help="icosahedral subdivision")
    p.add_argument("--nlev", type=int, default=60)
    p.add_argument("--n-devices", type=int, required=True)
    p.add_argument("--depth", type=int, required=True, help="halo rings")
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--dt", type=float, default=None,
                   help="step [s]; default 600 * 2**(6 - level)")
    p.add_argument("--multicontroller", action="store_true")
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--profile-dir", type=str, default=None,
                   help="after timing, trace 3 more steps into <dir>/rank<k>/ "
                        "(for analyze_jax_trace_gaps.py)")
    a = p.parse_args()

    import jax
    import jax.numpy as jnp
    if a.multicontroller:
        from legoesm.parallel.early_init import init_jax_distributed_with_fallback
        init_jax_distributed_with_fallback()
    import numpy as np
    from jax.sharding import Mesh

    from legoesm.atmosphere.dynamics.gcm import icon_nh as nh
    from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (
        ICONVerticalConfig,
        build_icon_metrics,
    )
    from legoesm.atmosphere.dynamics.gcm.icon_nh_spmd import ICONShardedStep
    from legoesm.grids.icon_grid import create_icon_grid

    devs = jax.devices()
    if len(devs) < a.n_devices or (a.multicontroller and len(devs) != a.n_devices):
        raise SystemExit(f"need {a.n_devices} devices, have {len(devs)}")
    dt = a.dt if a.dt is not None else 600.0 * 2.0 ** (6 - a.level)
    g = create_icon_grid(a.level)
    lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
    r = np.arccos(np.clip(np.sin(lat) * np.sin(math.pi / 4) + np.cos(lat) * np.cos(math.pi / 4)
                          * np.cos(lon - 1.5 * math.pi), -1, 1))
    topo = np.where(r < math.pi / 4, 1000.0 * (1 + np.cos(4 * r)), 0.0)
    m = build_icon_metrics(g, ICONVerticalConfig(
        num_levels=a.nlev, model_top_height=30000.0, flat_height=16000.0,
        rayleigh_damping_height=22000.0), topography=topo)
    model = nh.ICONNonhydrostaticModel(g, m)
    st = ic.jablonowski_williamson(g, m, perturbed=True)
    t_setup = time.perf_counter()
    sh = ICONShardedStep(model, Mesh(np.array(devs[:a.n_devices]), ("device",)), a.depth)
    s = sh.shard(st)
    t_setup = time.perf_counter() - t_setup
    t0 = time.perf_counter()
    s, _ = sh.step(s, dt)
    jax.block_until_ready(s)
    t_first = time.perf_counter() - t0
    for _ in range(a.warmup):
        s, _ = sh.step(s, dt)
    jax.block_until_ready(s)
    ms = []
    for _ in range(a.steps):
        t0 = time.perf_counter()
        s, _ = sh.step(s, dt)
        jax.block_until_ready(s)
        ms.append((time.perf_counter() - t0) * 1e3)
    if a.profile_dir:
        # Separate from the timed loop so the trace never perturbs ms_per_step.
        import pathlib
        pdir = pathlib.Path(a.profile_dir) / f"rank{jax.process_index()}"
        pdir.mkdir(parents=True, exist_ok=True)
        jax.profiler.start_trace(str(pdir))
        for _ in range(3):
            s, _ = sh.step(s, dt)
        jax.block_until_ready(s)
        jax.profiler.stop_trace()
    if jax.process_count() > 1:
        # A step ends when its slowest controller does.
        from jax.experimental.multihost_utils import process_allgather
        ms = np.asarray(process_allgather(np.asarray(ms))).max(axis=0).tolist()
    lay = sh.lay
    # Global reduction over every owned prognostic row on every device and
    # controller; the result is replicated, so each process reads it locally.
    finite = bool(jax.jit(lambda t: jnp.all(jnp.stack([
        jnp.all(jnp.isfinite(x)) for x in jax.tree.leaves(t)])))(s))
    rec = dict(level=a.level, nlev=a.nlev, n_devices=a.n_devices, depth=a.depth, dt=dt,
               n_cells=g.n_cells, cells_per_device=lay.per["c"],
               local_cells=lay.max_l["c"], halo_overhead=lay.max_l["c"] / lay.per["c"] - 1,
               n_rounds=lay.schedule["n_rounds"], ms_per_step=float(np.median(ms)),
               ms_min=float(np.min(ms)), ms_max=float(np.max(ms)),
               first_step_s=t_first, setup_s=t_setup, finite=finite,
               x64=bool(jax.config.read("jax_enable_x64")),
               backend=jax.default_backend(), device=str(devs[0].device_kind),
               processes=jax.process_count())
    if jax.process_index() == 0:
        print(json.dumps(rec), flush=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
