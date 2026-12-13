"""Device-sharded ICON-NH step: :func:`icon_nh_step` on each device's
owned + halo triangles (:mod:`legoesm.parallel.icon_partition`), halos
refreshed by the MPAS ppermute fill before every substep and before
diffusion/transport.

The sharded state holds OWNED rows only, ``(n_dev * per, ...)`` under
``P("device")``; :meth:`ICONShardedStep.shard` / :meth:`unshard` convert to and
from the global :class:`ICONNHState`.  Owned rows match the single-device
step exactly once the halo is deep enough (the parity test pins the depth).
"""

from __future__ import annotations

import os

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from legoesm.atmosphere.dynamics.gcm.icon_nh import ICONPrepAdv, icon_nh_step
from legoesm.parallel.icon_partition import (halo_ring_counts, local_tables,
                                             partition_icon_grid)
from legoesm.parallel.shard_map_compat import shard_map
from legoesm.parallel.sharded_dynamics import ppermute_halo_fill

_AX = "device"
# Measured minimum halo depth (vertex rings) for bitwise parity with the
# global step: depth 2 misses by 3e-3..3e-2 (tests/parallel/test_icon_nh_spmd_parity.py).
MIN_HALO_DEPTH = 3
_CELL = ("w", "rho", "exner", "theta_v", "exner_pr", "ddt_w_adv", "tracers")
# Halo rings each field needs at each fill site, measured with
# scripts/bench/probe_icon_halo_reach.py (poison the rings beyond, owned
# outputs must stay bitwise) and gated jointly by
# tests/parallel/test_icon_halo_rings.py.  Order: "start" cells by name, then
# vn; "refresh" / "final" in icon_nh._refresh_carry order (cells: w, rho,
# exner, theta_v, exner_pr, ddt_w_corr[, mass_flx_ic]; edges: vn, vt,
# ddt_vn_corr[, vn_traj, mass_flx_me]).
HALO_RINGS = {
    "start": ({"w": 3, "rho": 3, "exner": 3, "theta_v": 3, "exner_pr": 3,
               "ddt_w_adv": 2, "tracers": 2}, (3,)),
    "refresh": ((2, 3, 3, 3, 3, 2), (2, 2, 2)),
    "final": ((1, 0, 0, 1, 0, 0, 2), (3, 0, 0, 1, 1)),
}


def _check_env():
    # Read at construction AND at every trace: the shared MPAS fill resolves
    # these switches while tracing.
    for v in ("LEGOESM_MPAS_HALO_NOCOMM", "LEGOESM_MPAS_HALO_NOSTAGE"):
        if os.environ.get(v, "") not in ("", "0"):
            raise ValueError(f"{v} is an MPAS measurement switch; it breaks ICON halos")


def _put(a, sharding):
    """Place a host array on ``sharding`` (works single- and multi-process:
    every process holds the same host copy and supplies its own shards)."""
    a = np.asarray(a)
    return jax.make_array_from_callback(a.shape, sharding, lambda i: a[i])


def _entity(name):
    return "e" if name in ("vn", "vn_traj", "mass_flx_me") else "c"


class ICONShardedStep:
    """``step(state, dt) -> (state, ICONPrepAdv)`` on a 1-D ``("device",)``
    mesh for an :class:`ICONNonhydrostaticModel`."""

    def __init__(self, model, mesh, depth: int = MIN_HALO_DEPTH, allow_shallow: bool = False):
        if depth < MIN_HALO_DEPTH and not allow_shallow:
            raise ValueError(f"halo depth {depth} < {MIN_HALO_DEPTH} corrupts owned rows")
        _check_env()
        g, m = model.grid, model.metrics
        self.mesh = mesh
        self.lay = lay = partition_icon_grid(g, mesh.devices.size, depth)
        sizes = {"c": g.n_cells, "e": g.n_edges, "v": g.n_vertices}
        tables = (g, m, model.lsq_pinv)
        local = tuple(local_tables(t, lay, sizes, m.nlev) for t in tables)
        orig, treedef = jax.tree.flatten(tables)
        loc = treedef.flatten_up_to(local)
        self._sharded = [hasattr(o, "shape") and o.ndim > 0 and o.shape[0] in sizes.values()
                         for o in orig]
        dev = NamedSharding(mesh, P(_AX))
        sh_args = [_put(a, dev) for a, s in zip(loc, self._sharded) if s]
        static = [a for a, s in zip(loc, self._sharded) if not s]
        sched = lay.schedule
        halo_args = tuple(tuple(_put(sched[k][r], dev) for k in (
            "send_cell_idx", "recv_cell_pos", "send_edge_idx", "recv_edge_pos"))
            for r in range(sched["n_rounds"]))
        # fix maps every unused row of a device to one real row (row 0, or
        # the first halo row on a device owning no edges). "unused" holds
        # that source row, then the unused rows (padded with the dummy row,
        # itself unused), for the cheap refresh-site repair.
        n_un = {k: max(int((~lay.real[k][d]).sum()) for d in range(lay.n_dev)) for k in "ce"}
        unused = {k: np.stack([np.concatenate([
            [lay.fix[k][d, -1]], np.flatnonzero(~lay.real[k][d]),
            np.full(n_un[k] - int((~lay.real[k][d]).sum()), lay.max_l[k] - 1)])
            for d in range(lay.n_dev)]) for k in "ce"}
        for k in "ce":
            for d, u in enumerate(unused[k]):
                if not (lay.real[k][d, u[0]] and (lay.fix[k][d, u[1:]] == u[0]).all()):
                    raise AssertionError("fix must map every unused row to one real row")
        fix = tuple(_put(lay.fix[k], dev) for k in "ce") + tuple(_put(unused[k], dev) for k in "ce")
        perms, per, max_l = sched["ppermute_perms"], lay.per, lay.max_l
        cfg, tcfg, flags = model.config, model.tracer_config, self._sharded

        def counts(k, rings):
            return tuple(None if d >= lay.depth else halo_ring_counts(lay, k, d) for d in rings)

        def fill(cells, edges, halo_sl, cfix, efix, rows, cun=None, eun=None):
            _check_env()
            if len({a.dtype for a in cells + edges}) > 1:
                raise ValueError(f"halo fields mix dtypes {sorted({str(a.dtype) for a in cells + edges})}")
            # The schedule's padded receives target the last (dummy) row, so
            # full-length buffers need no pad or trim.
            cl, el = ppermute_halo_fill(tuple(cells), tuple(edges), halo_sl, perms,
                                        max_l["c"] - 1, max_l["e"] - 1, rows=rows,
                                        trim=False)
            if cfix is None:
                # Unused rows back to their fix source (what the fix gather
                # gives them), so nothing a skipped ring leaves there reaches
                # owned rows.
                return (tuple(a.at[cun[1:]].set(a[cun[0]]) for a in cl),
                        tuple(a.at[eun[1:]].set(a[eun[0]]) for a in el))
            # Per-field row gather. A mask select carrying the same values
            # (fix is identity on real rows) broke the bitwise parity test at
            # ~1e-11 relative on CPU, so the gather stays.
            return tuple(a[cfix] for a in cl), tuple(a[efix] for a in el)

        def body(state, dt, sh, halo_sl, cfix, efix, cun, eun):
            sh, cfix, efix, cun, eun = [a[0] for a in sh], cfix[0], efix[0], cun[0], eun[0]
            halo_sl = tuple(tuple(a for a in r) for r in halo_sl)
            it_sh, it_st = iter(sh), iter(static)
            grid_l, m_l, lsq_l = treedef.unflatten(
                [next(it_sh) if f else next(it_st) for f in flags])

            def halo(cells, edges, site):
                rc, re = HALO_RINGS[site]
                # Whole local arrays: rings a field does not need keep their
                # previous finite local values (zeros would divide by zero,
                # theta_v, in rows nobody reads). Unused rows are reset to
                # their fix source instead of re-gathering every row; without that reset
                # the poison gate fails (skipped rings reach owned rows).
                return fill(tuple(cells), tuple(edges), halo_sl, None, None,
                            (counts("c", rc), counts("e", re)), cun, eun)

            names = [n for n in _CELL if getattr(state, n) is not None]
            rc, re = HALO_RINGS["start"]
            cl, (vn,) = fill(tuple(getattr(state, n) for n in names), (state.vn,),
                             halo_sl, cfix, efix,
                             (counts("c", [rc[n] for n in names]), counts("e", re)))
            loc_state = state._replace(vn=vn, **dict(zip(names, cl)))
            new, prep = icon_nh_step(loc_state, dt, grid=grid_l, metrics=m_l, cfg=cfg,
                                     tracer_cfg=tcfg, lsq_pinv=lsq_l, halo=halo)
            own = new._replace(vn=new.vn[:per["e"]], **{
                n: getattr(new, n)[:per["c"]] for n in names})
            return own, ICONPrepAdv(prep.vn_traj[:per["e"]], prep.mass_flx_me[:per["e"]],
                                    prep.mass_flx_ic[:per["c"]])

        self._fix, self._sh_args, self._halo_args = fix, sh_args, halo_args
        self._body = body
        self._fns = {}

    def _spec(self, state):
        return state._replace(**{n: (None if getattr(state, n) is None else P(_AX))
                                 for n in ("vn",) + _CELL},
                              initial=P(), marchuk_even=(
                                  None if state.marchuk_even is None else P()))

    def step(self, state, dt):
        key = (state.tracers is None, state.marchuk_even is None)
        if key not in self._fns:
            spec = self._spec(state)
            prep_spec = ICONPrepAdv(P(_AX), P(_AX), P(_AX))
            fn = shard_map(self._body, mesh=self.mesh,
                           in_specs=(spec, P(), [P(_AX)] * len(self._sh_args),
                                     jax.tree.map(lambda _: P(_AX), self._halo_args),
                                     P(_AX), P(_AX), P(_AX), P(_AX)),
                           out_specs=(spec, prep_spec))
            self._fns[key] = jax.jit(fn)
        return self._fns[key](state, jnp.asarray(dt, state.rho.dtype), self._sh_args, self._halo_args,
                              *self._fix)

    def shard(self, state):
        lay, dev, rep = self.lay, NamedSharding(self.mesh, P(_AX)), NamedSharding(self.mesh, P())

        def put(name, a):
            if a is None:
                return None
            if name in ("initial", "marchuk_even"):
                return _put(a, rep)
            k = _entity(name)
            idx = lay.src[k][:, :lay.per[k]].reshape(-1)
            return _put(np.asarray(a)[idx], dev)
        return type(state)(*(put(f, getattr(state, f)) for f in state._fields))

    def unshard(self, state, n_global: dict):
        lay = self.lay

        def get(name, a):
            if a is not None and hasattr(a, "is_fully_addressable") and not a.is_fully_addressable:
                raise ValueError("unshard needs every shard on this process (single controller)")
            if a is None or name in ("initial", "marchuk_even"):
                return a
            k = _entity(name)
            real = lay.real[k][:, :lay.per[k]].reshape(-1)
            out = np.empty((n_global[k],) + a.shape[1:], np.asarray(a).dtype)
            out[lay.src[k][:, :lay.per[k]].reshape(-1)[real]] = np.asarray(a)[real]
            return out
        return type(state)(*(get(f, getattr(state, f)) for f in state._fields))
