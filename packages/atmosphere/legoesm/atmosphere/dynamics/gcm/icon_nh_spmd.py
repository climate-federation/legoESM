"""Device-sharded ICON-NH step: :func:`icon_nh_step` on each device's
owned + halo triangles (:mod:`legoesm.parallel.icon_partition`), halos
refreshed by the MPAS ppermute fill before every substep and before
diffusion/transport.

The sharded state holds OWNED rows only, ``(n_dev * per, ...)`` under
``P("device")``; :meth:`ICONShardedStep.shard` / :meth:`unshard` convert to and
from the global :class:`ICONNHState`. Padding copies a real row for valid
halo arithmetic. Reductions MUST use ``real_weights["c"]`` for cells and
``real_weights["e"]`` for edges to exclude these copies. Real owned rows
match the global step replicated inside the same shard_map bitwise once
the halo is deep enough. Separate single-device compilation is reported
independently by the gradient diagnostic.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from legoesm.atmosphere.dynamics.gcm.icon_nh import ICONPrepAdv, icon_nh_step
from legoesm.core.conservation import order_free_sum
from legoesm.parallel.icon_partition import check_icon_halo_env, local_tables, partition_icon_grid
from legoesm.parallel.shard_map_compat import shard_map
from legoesm.parallel.sharded_dynamics import ppermute_halo_fill

_AX = "device"
# Measured minimum halo depth (vertex rings) for bitwise parity with the
# global step: the energy closure (icon_nh.close_energy) reads the new wind of the
# neighbour cells, so depth 3 misses by 9e-9 (without it, depth 2 by 3e-3..3e-2;
# tests/parallel/test_icon_nh_spmd_parity.py).
MIN_HALO_DEPTH = 4
_CELL = ("w", "rho", "exner", "theta_v", "exner_pr", "ddt_w_adv", "tracers", "heat_lo")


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
        check_icon_halo_env()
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
        # State rows include owned padding; these JAX weights are the public
        # reduction mask (not an area/volume weight). Broadcast over trailing axes.
        self.real_weights = {
            k: _put(lay.real[k][:, :lay.per[k]].reshape(-1), dev)
            for k in "ce"}
        sh_args = [_put(a, dev) for a, s in zip(loc, self._sharded) if s]
        static = [a for a, s in zip(loc, self._sharded) if not s]
        sched = lay.schedule
        halo_args = tuple(tuple(_put(sched[k][r], dev) for k in (
            "send_cell_idx", "recv_cell_pos", "send_edge_idx", "recv_edge_pos"))
            for r in range(sched["n_rounds"]))
        fix = (*(_put(lay.fix[k], dev) for k in "ce"), self.real_weights["c"])
        perms, per, max_l = sched["ppermute_perms"], lay.per, lay.max_l
        cfg, tcfg, flags = model.config, model.tracer_config, self._sharded
        n_cells = g.n_cells

        def fill(cells, edges, halo_sl, cfix, efix):
            check_icon_halo_env()
            if len({a.dtype for a in cells + edges}) > 1:
                raise ValueError(f"halo fields mix dtypes {sorted({str(a.dtype) for a in cells + edges})}")

            # Per-field row gather. A mask select carrying the same values
            # (fix is identity on real rows) broke the bitwise parity test at
            # ~1e-11 relative on CPU, so the gather stays.
            cl, el = ppermute_halo_fill(tuple(cells), tuple(edges), halo_sl, perms,
                                        max_l["c"], max_l["e"])
            return tuple(a[cfix] for a in cl), tuple(a[efix] for a in el)

        def body(state, dt, sh, halo_sl, cfix, efix, real_c):
            sh, cfix, efix = [a[0] for a in sh], cfix[0], efix[0]
            halo_sl = tuple(tuple(a for a in r) for r in halo_sl)
            it_sh, it_st = iter(sh), iter(static)
            grid_l, m_l, lsq_l = treedef.unflatten(
                [next(it_sh) if f else next(it_st) for f in flags])

            def halo(cells, edges):
                return fill(tuple(a[:per["c"]] for a in cells),
                            tuple(a[:per["e"]] for a in edges), halo_sl, cfix, efix)

            def totals(columns):
                return [order_free_sum(jnp.where(real_c, x[:per["c"]], 0.0), n_cells, _AX)
                        for x in columns]

            names = [n for n in _CELL if getattr(state, n) is not None]
            cl, (vn,) = fill(tuple(getattr(state, n) for n in names), (state.vn,),
                             halo_sl, cfix, efix)
            loc_state = state._replace(vn=vn, **dict(zip(names, cl)))
            new, prep = icon_nh_step(loc_state, dt, grid=grid_l, metrics=m_l, cfg=cfg,
                                     tracer_cfg=tcfg, lsq_pinv=lsq_l, halo=halo,
                                     totals=totals)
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
        key = (state.tracers is None, state.marchuk_even is None, state.heat_lo is None)
        if key not in self._fns:
            spec = self._spec(state)
            prep_spec = ICONPrepAdv(P(_AX), P(_AX), P(_AX))
            fn = shard_map(self._body, mesh=self.mesh,
                           in_specs=(spec, P(), [P(_AX)] * len(self._sh_args),
                                     jax.tree.map(lambda _: P(_AX), self._halo_args),
                                     P(_AX), P(_AX), P(_AX)),
                           # Equinox error_if uses pure_callback in its error
                           # branch, which has no manual-axis type. Match the
                           # shared MPAS step's VMA setting; runtime guards stay on.
                           out_specs=(spec, prep_spec), check_vma=False)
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
