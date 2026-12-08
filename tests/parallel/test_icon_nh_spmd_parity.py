"""Sharded ICON-NH step (icon_nh_spmd) == single-device step on the owned
rows: perturbed JW wave over a 2 km mountain with two tracers, 3 steps
(first-step w advection, both Marchuk orders), fp64, virtual CPU devices.

HALO_DEPTH is the measured minimum: one ring less must break parity, so the
pin cannot pass vacuously.
"""

import json
import os
import subprocess
import sys
import textwrap

import pytest

HALO_DEPTH = 3   # measured: depth 2 misses by 3e-3..3e-2, depth 3..9 bitwise

CASE = textwrap.dedent('''
    import json, math, sys
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, PartitionSpec as P
    from legoesm.parallel.shard_map_compat import shard_map
    from legoesm.atmosphere.dynamics.gcm import icon_nh as nh, icon_nh_ic as ic
    from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (ICONVerticalConfig,
                                                                 build_icon_metrics)
    from legoesm.atmosphere.dynamics.gcm.icon_nh_spmd import ICONShardedStep
    from legoesm.grids.icon_grid import create_icon_grid

    def run_case(level, n_dev, depth, steps=3, dt=900.0):
        g = create_icon_grid(level)
        lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
        r = np.arccos(np.clip(np.sin(lat) * np.sin(math.pi / 4) + np.cos(lat)
                              * np.cos(math.pi / 4) * np.cos(lon - 1.5 * math.pi), -1, 1))
        topo = np.where(r < math.pi / 4, 1000.0 * (1 + np.cos(4 * r)), 0.0)
        m = build_icon_metrics(g, ICONVerticalConfig(
            num_levels=20, model_top_height=30000.0, flat_height=16000.0,
            rayleigh_damping_height=22000.0), topography=topo)
        st = ic.jablonowski_williamson(g, m, perturbed=True)
        q = jnp.stack([jnp.broadcast_to(jnp.asarray(0.5 * (1 + np.sin(2 * lat) * np.cos(lon)))
                                        [:, None], st.rho.shape),
                       jnp.ones_like(st.rho)], axis=2)
        st = st._replace(tracers=q, marchuk_even=jnp.asarray(0.0, st.rho.dtype))
        model = nh.ICONNonhydrostaticModel(g, m)
        # Reference: the GLOBAL step, every input replicated, run inside a
        # shard_map over the SAME devices.  XLA:CPU compiles a multi-device
        # program differently from a single-device jit: on its own that moves
        # every field by ~1 ulp (w / ddt_w_adv ~1e-11 relative to their max),
        # identically to the sharded step (results/icon_gpu/spmd
        # spmd_compile_probe), so only this reference can be bitwise.
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        leaves, tdef = jax.tree.flatten((g, m, model.lsq_pinv))
        isarr = [hasattr(x, "shape") and x.ndim > 0 for x in leaves]
        arrs = [jnp.asarray(x) for x, f in zip(leaves, isarr) if f]

        def glob(s, dt, arrs):
            it = iter(arrs)
            gg, mm, lp = tdef.unflatten([next(it) if f else x for x, f in zip(leaves, isarr)])
            return nh.icon_nh_step(s, dt, grid=gg, metrics=mm, cfg=model.config,
                                   tracer_cfg=model.tracer_config, lsq_pinv=lp)
        rep = jax.tree.map(lambda _: P(), st)
        ref_step = jax.jit(shard_map(glob, mesh=mesh, in_specs=(rep, P(), [P()] * len(arrs)),
                                     out_specs=(rep, nh.ICONPrepAdv(P(), P(), P())),
                                     check_vma=False))
        sh = ICONShardedStep(model, mesh, depth)
        ref, s = st, sh.shard(st)
        n = {"c": g.n_cells, "e": g.n_edges}
        out = {"rounds": sh.lay.schedule["n_rounds"], "max_l": sh.lay.max_l["c"],
               "per": sh.lay.per["c"]}
        for i in range(steps):
            ref, pr = ref_step(ref, jnp.asarray(dt, st.rho.dtype), arrs)
            s, ps = sh.step(s, dt)
            a, b = nh.ICONNHState(*ref)._asdict(), sh.unshard(s, n)._asdict()
            a.update(pr._asdict()); b.update(sh.unshard(ps, n)._asdict())
            for k in a:
                if a[k] is None or k == "initial":
                    continue
                x, y = np.asarray(a[k]), np.asarray(b[k])
                out[f"{k}@{i}"] = float(np.max(np.abs(x - y)) / max(np.max(np.abs(x)), 1e-300))
                out[f"bitwise_{k}@{i}"] = bool(np.array_equal(x, y))
        return out

    if __name__ == "__main__":
        print("RESULT " + json.dumps(run_case(*map(json.loads, sys.argv[1:]))))
''')


def _run(level, n_dev, depth):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "PMI", "PMIX", "OMPI_"))}
    env.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=8")
    p = subprocess.run([sys.executable, "-c", CASE, str(level), str(n_dev), str(depth)],
                       env=env, capture_output=True, text=True, timeout=3600)
    line = [x for x in p.stdout.splitlines() if x.startswith("RESULT ")]
    assert p.returncode == 0 and line, p.stderr[-3000:]
    return json.loads(line[0][7:])


def _worst(r):
    return max(v for k, v in r.items() if "@" in k and not k.startswith("bitwise_"))


@pytest.mark.parametrize("level,n_dev", [(3, 2), (3, 4), (3, 8), (4, 4)])
def test_sharded_step_matches_global(level, n_dev):
    r = _run(level, n_dev, HALO_DEPTH)
    assert r["rounds"] >= 1
    assert all(v for k, v in r.items() if k.startswith("bitwise_")), r


def test_one_ring_less_breaks_parity():
    r = _run(3, 4, HALO_DEPTH - 1)
    assert _worst(r) > 1e-10, r
