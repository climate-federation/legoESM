"""How many halo rings each ICON SPMD halo field actually needs.

For every fill site (step start, the in-scan substep refresh, the final
refresh) and every field it exchanges, overwrite that field's halo rows in
rings > d right after the fill and run the sharded step.  The field needs
depth d at that site when the owned rows of the new state and of the
transport fluxes stay bitwise identical to the unpoisoned run, under BOTH
poisons: NaN (propagates through arithmetic) and a large random change
(also reaches data-dependent branches that a NaN comparison would skip).

    JAX_ENABLE_X64=1 python scripts/bench/probe_icon_halo_reach.py --level 3 --n-devices 2

Prints one JSON line per (site, entity, field): the smallest passing depth.
CPU only (virtual devices); a measurement, not a proof for other states.
"""
import argparse
import json
import math
import os

p = argparse.ArgumentParser()
p.add_argument("--level", type=int, default=3)
p.add_argument("--n-devices", type=int, default=2)
p.add_argument("--steps", type=int, default=2)
p.add_argument("--dt", type=float, default=900.0)
a = p.parse_args()
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_FLAGS"] = (os.environ.get("XLA_FLAGS", "")
                           + f" --xla_force_host_platform_device_count={a.n_devices}")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from jax.sharding import Mesh  # noqa: E402

from legoesm.atmosphere.dynamics.gcm import icon_nh as nh  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import icon_nh_spmd as spmd  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (  # noqa: E402
    ICONVerticalConfig, build_icon_metrics)
from legoesm.grids.icon_grid import create_icon_grid  # noqa: E402

if not jax.config.jax_enable_x64:
    raise SystemExit("run with JAX_ENABLE_X64=1")

# Same case as tests/parallel/test_icon_nh_spmd_parity.py (terrain, tracers).
g = create_icon_grid(a.level)
lat, lon = np.asarray(g.cell_lat), np.asarray(g.cell_lon)
r = np.arccos(np.clip(np.sin(lat) * np.sin(math.pi / 4) + np.cos(lat)
                      * np.cos(math.pi / 4) * np.cos(lon - 1.5 * math.pi), -1, 1))
topo = np.where(r < math.pi / 4, 1000.0 * (1 + np.cos(4 * r)), 0.0)
m = build_icon_metrics(g, ICONVerticalConfig(
    num_levels=20, model_top_height=30000.0, flat_height=16000.0,
    rayleigh_damping_height=22000.0), topography=topo)
st = ic.jablonowski_williamson(g, m, perturbed=True)
q = jnp.stack([jnp.broadcast_to(jnp.asarray(0.5 * (1 + np.sin(2 * lat) * np.cos(lon)))
                                [:, None], st.rho.shape), jnp.ones_like(st.rho)], axis=2)
st = st._replace(tracers=q, marchuk_even=jnp.asarray(0.0, st.rho.dtype))
model = nh.ICONNonhydrostaticModel(g, m)
mesh = Mesh(np.array(jax.devices()[:a.n_devices]), ("device",))
n_glob = {"c": g.n_cells, "e": g.n_edges}
orig_fill = spmd.ppermute_halo_fill


def run(target=None):
    """target = (site, entity, field, depth, kind) or None."""
    sizes = []          # per traced fill site: (n cell fields, n edge fields)

    def fill(cells, edges, halo_sl, perms, max_lc, max_le):
        cl, el = orig_fill(cells, edges, halo_sl, perms, max_lc, max_le)
        site = len(sizes)
        sizes.append((len(cells), len(edges)))
        if target is None or target[0] != site:
            return cl, el
        _, ent, fi, depth, kind = target
        out = list(cl if ent == "c" else el)
        ring = jnp.asarray(sh.lay.ring[ent])[jax.lax.axis_index("device")]
        bad = (ring > depth).reshape((-1,) + (1,) * (out[fi].ndim - 1))
        x = out[fi]
        if kind == "nan":
            y = jnp.full_like(x, jnp.nan)
        else:
            k = jax.random.fold_in(jax.random.PRNGKey(0), jax.lax.axis_index("device"))
            y = -3.0 * x + jnp.std(x) * 10.0 * jax.random.normal(k, x.shape, x.dtype)
        out[fi] = jnp.where(bad, y, x)
        return (tuple(out), el) if ent == "c" else (cl, tuple(out))

    spmd.ppermute_halo_fill = fill
    try:
        global sh
        sh = spmd.ICONShardedStep(model, mesh, 3, allow_shallow=True)
        s = sh.shard(st)
        outs = []
        for _ in range(a.steps):
            s, pr = sh.step(s, a.dt)
            outs.append((sh.unshard(s, n_glob), sh.unshard(pr, n_glob)))
        return outs, sizes
    finally:
        spmd.ppermute_halo_fill = orig_fill


def same(x, y):
    for (s1, p1), (s2, p2) in zip(x, y):
        for t1, t2 in ((s1, s2), (p1, p2)):
            for f in t1._fields:
                u, v = getattr(t1, f), getattr(t2, f)
                if u is None or f in ("initial", "marchuk_even"):
                    continue
                if np.asarray(u).tobytes() != np.asarray(v).tobytes():
                    return False
    return True


ref, n_fields = run()

for site, (nc, ne) in enumerate(n_fields):
    for ent, nf in (("c", nc), ("e", ne)):
        for fi in range(nf):
            need = 3
            for depth in range(3):
                if all(same(ref, run((site, ent, fi, depth, kind))[0]) for kind in ("nan", "rand")):
                    need = depth
                    break
            print(json.dumps({"level": a.level, "n_devices": a.n_devices, "site": site,
                              "entity": ent, "field": fi, "depth_needed": need}), flush=True)
