"""Sharded ICON-NH step (icon_nh_spmd) is bitwise equal on real owned
rows to the global step replicated inside the same shard_map: perturbed JW
wave over a 2 km mountain with two tracers, 3 steps
(first-step w advection, both Marchuk orders), fp64, virtual CPU devices.

HALO_DEPTH is the measured minimum: one ring less must break parity, so the
pin cannot pass vacuously.
"""

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

GRAD_RTOL = 1e-10  # measured 3.4e-13 (n=3, = compile floor); depth 3: 1.1e-7
HALO_DEPTH = 4   # measured: depth 3 misses by 8.7e-9, depth 4 and 5 bitwise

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

    def initial_case(level):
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
        return g, m, st

    def global_reference(g, m, model, st, mesh):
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
        return ref_step, arrs

    def run_case(level, n_dev, depth, steps=3, dt=900.0):
        g, m, st = initial_case(level)
        model = nh.ICONNonhydrostaticModel(g, m)
        # Reference: the GLOBAL step, every input replicated, run inside a
        # shard_map over the SAME devices.  XLA:CPU compiles a multi-device
        # program differently from a single-device jit: on its own that moves
        # every field by ~1 ulp (w / ddt_w_adv ~1e-11 relative to their max),
        # identically to the sharded step (results/icon_gpu/spmd
        # spmd_compile_probe), so only this reference can be bitwise.
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        ref_step, arrs = global_reference(g, m, model, st, mesh)
        sh = ICONShardedStep(model, mesh, depth, allow_shallow=True)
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
                out[f"bitwise_{k}@{i}"] = (x.shape == y.shape and x.dtype == y.dtype
                                            and x.tobytes() == y.tobytes())
        return out

    def run_case32(level, n_dev, depth):
        """``run_case`` in fp32, with the heat that a cell still owes."""
        global initial_case
        wide = initial_case

        def initial_case(level):
            g, m, st = jax.tree.map(
                lambda x: jnp.asarray(x, jnp.float32)
                if getattr(x, "dtype", None) == jnp.float64 else x, wide(level))
            return g, m, st._replace(heat_lo=jnp.zeros_like(st.rho))
        return run_case(level, n_dev, depth)

    def run_grad(level, n_dev, depth, dt=900.0):
        """d/d(state) of sum(rho * (theta_v^2 + sum(q^2))) over terrain:
        sharded vs replicated global step on the same devices. The public
        single-device compilation is reported separately. Max relative errors."""
        g, m, st = initial_case(level)
        # The second tracer varies here: a constant one sits on the kink of the
        # slope limiter, where one ulp of compilation picks the derivative (the
        # single-device and the replicated program differ by 1.7e-4).
        lat, lon = g.cell_lat[:, None], g.cell_lon[:, None]
        q = 1.0 + 0.2 * jnp.cos(lat) * jnp.sin(lon) + 0.3 * m.z_mc / jnp.max(m.z_mc)
        st = st._replace(tracers=jnp.stack([st.tracers[..., 0], q], axis=-1))
        model = nh.ICONNonhydrostaticModel(g, m)
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        sh = ICONShardedStep(model, mesh, depth, allow_shallow=True)
        ref_step, arrs = global_reference(g, m, model, st, mesh)
        own = sh.real_weights["c"]
        for k, count in (("c", g.n_cells), ("e", g.n_edges)):
            weight = sh.real_weights[k]
            assert float(jnp.sum(weight)) == count
            assert float(jnp.sum(1.0 - weight)) > 0  # actual padding, both entities
        assert np.max(m.topography) > 0
        assert st.tracers.shape[-1] == 2

        def loss_ref(s):
            new = model.step(s, dt)
            return jnp.sum(new.rho * (new.theta_v ** 2 + jnp.sum(new.tracers ** 2, axis=-1)))

        def loss_sh(s):
            new, _ = sh.step(s, dt)
            return jnp.sum(own[:, None] * new.rho
                           * (new.theta_v ** 2 + jnp.sum(new.tracers ** 2, axis=-1)))
        def loss_replicated(s):
            new, _ = ref_step(s, jnp.asarray(dt, st.rho.dtype), arrs)
            return jnp.sum(new.rho * (new.theta_v ** 2 + jnp.sum(new.tracers ** 2, axis=-1)))
        public = jax.grad(loss_ref)(st)
        ga = jax.grad(loss_replicated)(st)
        gb = sh.unshard(jax.grad(loss_sh)(sh.shard(st)), {"c": g.n_cells, "e": g.n_edges})
        out = {}
        for k in ("vn", "w", "rho", "exner", "theta_v", "exner_pr", "tracers"):
            x, y = np.asarray(getattr(ga, k)), np.asarray(getattr(gb, k))
            out[k] = float(np.max(np.abs(x - y)) / max(np.max(np.abs(x)), 1e-300))
            out["finite_" + k] = bool(np.isfinite(y).all() and np.max(np.abs(x)) > 0)
            z = np.asarray(getattr(public, k))
            out["public_" + k] = float(np.max(np.abs(z - x)) / max(np.max(np.abs(x)), 1e-300))
            if k == "tracers":
                for iq in range(x.shape[-1]):
                    out[f"tracer_{iq}"] = float(np.max(np.abs(x[..., iq] - y[..., iq]))
                        / max(np.max(np.abs(x[..., iq])), 1e-300))
                    out[f"public_tracer_{iq}"] = float(np.max(np.abs(z[..., iq] - x[..., iq]))
                        / max(np.max(np.abs(x[..., iq])), 1e-300))
        return out

    def run_diagnose(level, n_dev, depth, dt=900.0):
        """Issue 2982: compilation, seeds, directional FD and limiter control."""
        import functools, hashlib
        from legoesm.atmosphere.dynamics.gcm import icon_nh_tracers as tr
        g, m, st0 = initial_case(level)
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        out = {"dtype": str(st0.rho.dtype), "devices": n_dev,
               "level": level, "nlev": m.nlev, "dt": dt}
        original = tr._min_nonneg
        for intervention in ("original", "origin", "near_origin"):
            if intervention != "original":
                cutoff = 0.0 if intervention == "origin" else 1e-12
                @functools.partial(jax.custom_jvp, nondiff_argnums=(2,))
                def controlled_min(a, b, width):
                    return original(a, b, width)
                @controlled_min.defjvp
                def controlled_jvp(width, primals, tangents):
                    a, b = primals
                    value, tangent = jax.jvp(lambda aa, bb: original(aa, bb, width),
                                              primals, tangents)
                    return value, jnp.where(a + b <= cutoff, 0.0, tangent)
                tr._min_nonneg = controlled_min
            # New model/new trace for each probe-only intervention.
            model = nh.ICONNonhydrostaticModel(g, m)
            ref, arrs = global_reference(g, m, model, st0, mesh)
            public = lambda s: model.step(s, dt)
            replicated = lambda s: ref(s, jnp.asarray(dt, s.rho.dtype), arrs)[0]
            for tracer in ("constant", "smooth"):
                lat, lon = g.cell_lat[:, None], g.cell_lon[:, None]
                q = (jnp.ones_like(st0.rho) if tracer == "constant" else
                     1.0 + 0.2 * jnp.cos(lat) * jnp.sin(lon)
                     + 0.3 * m.z_mc / jnp.max(m.z_mc))
                st = st0._replace(tracers=jnp.stack([st0.tracers[..., 0], q], axis=-1))
                a, b = public(st), replicated(st)
                loss = lambda new: jnp.sum(new.rho * new.tracers[..., 1] ** 2)
                grads = [jax.grad(lambda s: loss(fn(s)))(st).tracers[..., 1]
                         for fn in (public, replicated)]
                scale = float(jnp.max(jnp.abs(grads[0])))
                item = {"forward_hashes": [hashlib.sha256(b"".join(
                            np.asarray(x).tobytes() for x in jax.tree.leaves(new))).hexdigest()
                            for new in (a, b)],
                        "gradient_gap": float(jnp.max(jnp.abs(grads[0]-grads[1]))) / scale,
                        "forward_q_gap": float(jnp.max(jnp.abs(a.tracers-b.tracers))),
                        "q_min": float(jnp.min(q)), "q_max": float(jnp.max(q))}
                # Identical explicit seed bypasses the loss reduction entirely.
                seed = jax.tree.map(jnp.zeros_like, a)._replace(
                    tracers=jnp.zeros_like(a.tracers).at[..., 1].set(
                        2 * a.rho * a.tracers[..., 1]))
                seeded = [jax.vjp(fn, st)[1](seed)[0].tracers[..., 1]
                          for fn in (public, replicated)]
                item["common_seed_gap"] = float(jnp.max(jnp.abs(seeded[0]-seeded[1]))) / scale
                idx = np.unravel_index(np.argmax(np.abs(np.asarray(grads[0]-grads[1]))), q.shape)
                item["worst_index"] = list(map(int, idx))
                item["worst_gradients"] = [float(x[idx]) for x in grads]
                directions = {"smooth": jnp.cos(lat) * jnp.cos(lon) *
                              (0.5 + m.z_mc / jnp.max(m.z_mc)),
                              "coordinate": jnp.zeros_like(q).at[idx].set(1.0)}
                for name, direction in directions.items():
                    ad = [float(jnp.sum(x * direction)) for x in grads]
                    fd = []
                    for fn in (public, replicated):
                        values = []
                        for h in (1e-4, 5e-5):
                            plus = st._replace(tracers=st.tracers.at[..., 1].add(h*direction))
                            minus = st._replace(tracers=st.tracers.at[..., 1].add(-h*direction))
                            values.append(float((loss(fn(plus))-loss(fn(minus)))/(2*h)))
                        fd.append(values)
                    item[name] = {"ad": ad, "fd": fd}
                out[intervention + "/" + tracer] = item
            tr._min_nonneg = original
        return out

    def run_branches(level, n_dev, depth, dt=900.0):
        """Probe-only observation of the slope limiter's actual local partials.

        The callback can change optimization; the observed gradient gap is
        reported so its effect is visible rather than assumed absent.
        """
        from legoesm.atmosphere.dynamics.gcm import icon_nh_tracers as tr
        g, m, st = initial_case(level)
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        original = tr._min_nonneg
        records = []
        def record(a, b, da, db):
            a, b, da, db = map(np.asarray, (a, b, da, db))
            # Retain both tracers; record maxima and near-origin counts.
            records.append({"near_origin": int(np.sum(a+b <= 1e-12)),
                "max_a": float(np.max(a)), "max_b": float(np.max(b)),
                "zero_sum": int(np.sum(a+b == 0)), "size": a.size,
                "partials_at_3_18": [float(x[3,18]) for x in (a,b,da,db)],
                "partial_counts": {"da_zero": int(np.sum(da == 0)),
                    "da_one": int(np.sum(da == 1)), "db_zero": int(np.sum(db == 0)),
                    "db_one": int(np.sum(db == 1))},
                "samples": [[int(i),int(k),float(a[i,k]),float(b[i,k]),
                             float(da[i,k]),float(db[i,k])]
                            for i,k in np.argwhere(a+b > 0)[:12]]})
        def observed(a,b,width):
            fn = lambda aa,bb: original(aa,bb,width)
            primals = (a,b)
            value = fn(a,b)
            da = jax.jvp(fn, primals, (jnp.ones_like(a),jnp.zeros_like(b)))[1]
            db = jax.jvp(fn, primals, (jnp.zeros_like(a),jnp.ones_like(b)))[1]
            jax.debug.callback(record,a,b,da,db)
            return value
        tr._min_nonneg = observed
        model = nh.ICONNonhydrostaticModel(g,m)
        ref,arrs = global_reference(g,m,model,st,mesh)
        out,grads = {},[]
        for name,fn in (("single",lambda s:model.step(s,dt)),
                        ("replicated",lambda s:ref(s,jnp.asarray(dt,s.rho.dtype),arrs)[0])):
            records.clear()
            def observed_loss(s):
                new = fn(s)
                return jnp.sum(new.rho * new.tracers[...,1]**2)
            grad = jax.grad(observed_loss)(st)
            jax.block_until_ready(grad)
            jax.effects_barrier()
            grads.append(np.asarray(grad.tracers[...,1]))
            out[name] = list(records)
        tr._min_nonneg = original
        out["observed_gradient_gap"] = float(np.max(np.abs(grads[0]-grads[1]))/np.max(np.abs(grads[0])))
        width = model.tracer_config.limiter_width
        zero = jnp.asarray(0.0, st.rho.dtype)
        out["origin_partials"] = [float(x) for x in jax.grad(
            lambda a,b: original(a,b,width), argnums=(0,1))(zero,zero)]
        h = jnp.asarray(1e-14, st.rho.dtype)
        out["origin_one_sided"] = [float(original(a*h,b*h,width)/h)
                                   for a,b in ((1,0),(0,1),(1,1))]
        out["diagonal_expected"] = 1-width/4
        return out

    def run_fill(level, n_dev, depth):
        from legoesm.parallel.sharded_dynamics import ppermute_halo_fill
        g, m, st = initial_case(level)
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        sh = ICONShardedStep(nh.ICONNonhydrostaticModel(g, m), mesh, depth)
        # Distinct exact sentinels in scalar, profile and tracer-shaped fields.
        owned = sh.shard(st._replace(
            rho=jnp.arange(g.n_cells * m.nlev, dtype=st.rho.dtype).reshape(st.rho.shape) + 1,
            tracers=jnp.arange(g.n_cells * m.nlev * 2, dtype=st.rho.dtype).reshape(st.tracers.shape) + 10000,
            vn=jnp.arange(g.n_edges * m.nlev, dtype=st.rho.dtype).reshape(st.vn.shape) + 20000))
        cells = (owned.rho[:, 0], owned.rho, owned.tracers)
        edges = (owned.vn,)
        perms = sh.lay.schedule["ppermute_perms"]
        lc, le = sh.lay.max_l["c"], sh.lay.max_l["e"]
        def fill(cs, es, sl):
            c, e = ppermute_halo_fill(cs, es, sl, perms, lc, le)
            cp = jnp.concatenate([cs[0][:, None], cs[1], cs[2].reshape(cs[2].shape[0], -1)], axis=1)
            a, b = ppermute_halo_fill(cp, es[0], sl, perms, lc, le)
            packed = jnp.concatenate([c[0][:, None], c[1], c[2].reshape(lc, -1)], axis=1)
            return packed, e[0], a, b
        fn = jax.jit(shard_map(fill, mesh=mesh,
            in_specs=((P("device"),) * 3, (P("device"),),
                      jax.tree.map(lambda _: P("device"), sh._halo_args)),
            out_specs=(P("device"),) * 4, check_vma=False))
        c, e, a, b = fn(cells, edges, sh._halo_args)
        assert sh.lay.schedule["n_rounds"] > 0
        return {"cell_equal": bool(jnp.array_equal(c, a)),
                "edge_equal": bool(jnp.array_equal(e, b))}

    def run_reject(level, n_dev, depth):
        g, m, st = initial_case(level)
        mesh = Mesh(np.array(jax.devices()[:n_dev]), ("device",))
        sh = ICONShardedStep(nh.ICONNonhydrostaticModel(g, m), mesh, depth)
        # Planted negative air mass: accepting it or merely failing to trace
        # does not prove that the physical runtime guard still executes.
        bad = st._replace(rho=st.rho.at[0, 0].set(-st.rho[0, 0]))
        try:
            jax.block_until_ready(sh.step(sh.shard(bad), 900.0))
        except Exception as exc:
            if "ICON tracer transport: inadmissible step" not in str(exc):
                raise
            return {"runtime_guard_fired": True}
        return {"runtime_guard_fired": False}

    if __name__ == "__main__":
        fn = {"branches": run_branches, "diagnose": run_diagnose, "grad": run_grad, "fill": run_fill, "case": run_case, "case32": run_case32, "reject": run_reject}[sys.argv[1]]
        print("RESULT " + json.dumps(fn(*map(json.loads, sys.argv[2:]))))
''')


def _run(level, n_dev, depth, kind="case"):
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("SLURM_", "PMI", "PMIX", "OMPI_"))}
    env.update(JAX_ENABLE_X64="1", JAX_PLATFORMS="cpu",
               XLA_FLAGS="--xla_force_host_platform_device_count=8")
    p = subprocess.run([sys.executable, "-c", CASE, kind, str(level), str(n_dev), str(depth)],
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


def test_sharded_single_precision_step_matches_global():
    r = _run(3, 4, HALO_DEPTH, kind="case32")
    assert all(v for k, v in r.items() if k.startswith("bitwise_")) and "bitwise_heat_lo@2" in r, r


def test_one_ring_less_breaks_parity():
    r = _run(3, 4, HALO_DEPTH - 1)
    assert _worst(r) > 1e-10, r


def test_gradient_matches_global():
    r = _run(3, 3, HALO_DEPTH, kind="grad")
    assert all(v for k, v in r.items() if k.startswith("finite_")), r
    print("GRAD_REL", json.dumps(r))
    assert max(v for k, v in r.items() if not k.startswith(("finite_", "public_"))) < GRAD_RTOL, r


def test_shallow_halo_and_mpas_debug_switches_refused(monkeypatch):
    import jax
    from jax.sharding import Mesh

    from legoesm.atmosphere.dynamics.gcm.icon_nh_spmd import ICONShardedStep
    mesh = Mesh(np.array(jax.devices()[:1]), ("device",))
    with pytest.raises(ValueError, match="halo depth 3"):
        ICONShardedStep(None, mesh, 3)
    monkeypatch.setenv("LEGOESM_MPAS_HALO_NOCOMM", "1")
    with pytest.raises(ValueError, match="NOCOMM"):
        ICONShardedStep(None, mesh, HALO_DEPTH)


def test_tuple_and_array_halo_fill_match():
    r = _run(1, 3, HALO_DEPTH, kind="fill")
    assert r["cell_equal"] and r["edge_equal"], r


def test_runtime_admissibility_guard_still_fires():
    r = _run(1, 3, HALO_DEPTH, kind="reject")
    assert r["runtime_guard_fired"], r


def test_compilation_gradient_finite_differences():
    """A vertically and horizontally varying tracer avoids the constant kink.

    Both central step sizes must match each compilation's adjoint. This
    measurement also records constant-field and probe-only origin controls.
    """
    r = _run(3, 3, HALO_DEPTH, kind="diagnose")
    print("ICON_GRAD_DIAG", json.dumps(r, sort_keys=True))
    for direction in ("smooth", "coordinate"):
        data = r["original/smooth"][direction]
        for ad, fd in zip(data["ad"], data["fd"]):
            np.testing.assert_allclose(fd, ad, rtol=1e-5, atol=1e-7)
            # Planted nonzero adjoint error: the same FD gate must reject it.
            assert abs(ad) > 0
            with pytest.raises(AssertionError):
                np.testing.assert_allclose(fd, 1.01*ad, rtol=1e-5, atol=1e-7)
    print("FD_CONTROL caught 1% nonzero adjoint error in both compilations")
    branches = _run(3, 3, HALO_DEPTH, kind="branches")
    print("ICON_BRANCH_DIAG", json.dumps(branches, sort_keys=True))
    assert branches["single"] and branches["replicated"], branches
    np.testing.assert_array_equal(branches["origin_partials"], [0.0, 0.0])
    np.testing.assert_allclose(branches["origin_one_sided"],
                               [0.0, 0.0, branches["diagonal_expected"]], rtol=1e-12, atol=0)
