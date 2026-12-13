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
``--joint`` instead runs the step with icon_nh_spmd.HALO_RINGS, as is and
with every skipped ring of every field poisoned at every fill at once, and
reports whether the owned outputs still match the whole-halo run bitwise.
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
p.add_argument("--joint", action="store_true",
               help="use the ring table and poison every ring it skips, all at once")
p.add_argument("--lower", default="",
               help="with --joint: SITE:ENTITY:FIELD (name or index) one ring lower")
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


SITES = ("start", "refresh", "final")
payload = []        # ppermute elements per traced fill, last run
FULL = {"start": ({k: 3 for k in spmd._CELL}, (3,)),
        "refresh": ((3,) * 6, (3,) * 3), "final": ((3,) * 7, (3,) * 5)}


def site_rings(table, site, n_cells):
    rc, re = table[site]
    if site == "start":   # every _CELL field is present in this case
        rc = tuple(rc[k] for k in spmd._CELL[:n_cells])
    return {"c": tuple(rc), "e": tuple(re)}


def run(targets=(), kind="nan", table=FULL):
    """Poison, after each fill, the rings beyond ``depth`` of every
    ``(site, entity, field, depth)`` in ``targets``; ``table`` is the ring
    table the step itself uses (FULL = whole halo for every field)."""
    sizes = []          # per traced fill site: (n cell fields, n edge fields)
    payload.clear()

    def fill(cells, edges, halo_sl, perms, max_lc, max_le, rows=None, trim=True):
        # Payload check: what ppermute really carries vs what rows promise.
        sent, real_pp = [], jax.lax.ppermute
        jax.lax.ppermute = lambda x, *a, **k: (sent.append(x.size), real_pp(x, *a, **k))[1]
        try:
            cl, el = orig_fill(cells, edges, halo_sl, perms, max_lc, max_le, rows=rows,
                               trim=trim)
        finally:
            jax.lax.ppermute = real_pp
        rc_n, re_n = rows if rows is not None else ((None,) * len(cells), (None,) * len(edges))
        want = [sum((n[r] if n is not None else sl[col].shape[-1]) * (a.size // a.shape[0])
                    for fields, ns, col in ((cells, rc_n, 0), (edges, re_n, 2))
                    for a, n in zip(fields, ns))
                for r, sl in enumerate(halo_sl)]
        if sent != want:
            raise AssertionError(f"ppermute payload {sent} != row counts {want}")
        payload.append(sum(sent))
        site = len(sizes)
        sizes.append((len(cells), len(edges)))
        out = {"c": list(cl), "e": list(el)}
        for t_site, ent, fi, depth in targets:
            if t_site != site:
                continue
            ring = jnp.asarray(sh.lay.ring[ent])[jax.lax.axis_index("device")]
            x = out[ent][fi]
            bad = (ring > depth).reshape((-1,) + (1,) * (x.ndim - 1))
            if kind == "nan":
                y = jnp.full_like(x, jnp.nan)
            else:   # absolute term too, so an all-zero field is still perturbed
                k = jax.random.fold_in(jax.random.PRNGKey(site * 100 + fi),
                                       jax.lax.axis_index("device"))
                y = (-3.0 * x + (10.0 * jnp.std(x) + 1.0)
                     * jax.random.normal(k, x.shape, x.dtype))
            out[ent][fi] = jnp.where(bad, y, x)
        return tuple(out["c"]), tuple(out["e"])

    saved = spmd.HALO_RINGS
    spmd.ppermute_halo_fill, spmd.HALO_RINGS = fill, table
    try:
        global sh
        sh = spmd.ICONShardedStep(model, mesh, 3)
        s = sh.shard(st)
        outs = []
        for _ in range(a.steps):
            s, pr = sh.step(s, a.dt)
            outs.append((sh.unshard(s, n_glob), sh.unshard(pr, n_glob)))
        return outs, sizes
    finally:
        spmd.ppermute_halo_fill, spmd.HALO_RINGS = orig_fill, saved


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

if a.joint:
    # The step uses the ring table; every ring it no longer sends is poisoned
    # at every fill at once, against the whole-halo run.
    table = {k: (dict(v[0]) if isinstance(v[0], dict) else list(v[0]), list(v[1]))
             for k, v in spmd.HALO_RINGS.items()}
    if a.lower:
        site, ent, key = a.lower.split(":")
        part = table[site][0 if ent == "c" else 1]
        key = key if isinstance(part, dict) else int(key)
        part[key] -= 1
    targets = []
    for si, (nc, ne) in enumerate(n_fields):
        rings = site_rings(table, SITES[si], nc)
        for ent, nf in (("c", nc), ("e", ne)):
            targets += [(si, ent, fi, rings[ent][fi]) for fi in range(nf) if rings[ent][fi] < 3]
    full = sum(payload)     # whole-halo payload of the last run (ref)
    res = {"production": same(ref, run((), "nan", table)[0])}
    shipped = sum(payload)
    res.update({kind: same(ref, run(targets, kind, table)[0]) for kind in ("nan", "rand")})
    print(json.dumps({"level": a.level, "n_devices": a.n_devices, "steps": a.steps,
                      "lower": a.lower, "n_targets": len(targets), "joint_bitwise": res,
                      "payload": {"shipped": shipped, "full": full}}))
    raise SystemExit(0)

for site, (nc, ne) in enumerate(n_fields):
    for ent, nf in (("c", nc), ("e", ne)):
        for fi in range(nf):
            need = 3
            for depth in range(3):
                if all(same(ref, run([(site, ent, fi, depth)], kind)[0]) for kind in ("nan", "rand")):
                    need = depth
                    break
            print(json.dumps({"level": a.level, "n_devices": a.n_devices, "site": SITES[site],
                              "entity": ent, "field": fi, "depth_needed": need}), flush=True)
