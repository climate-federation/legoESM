"""Probe: which physics module amplifies the forward tangent in one model step?

Forward-mode twin of ``probe_wb_cam6_nan_taps.py``.  Runs
``scripts/validate/wb_gradient_fd_check.py --jvp --jvp-steps`` on ONE scene
(``TAP_SCENE``, default 3) with every spectral physics module wrapped in
identity taps whose jvp rule prints, per floating leaf, the largest |tangent|
and where it sits.  Within a step, a module whose ``.out`` tangent is orders of
magnitude above its ``.in_state`` tangent is the amplifier.

Each line is ``TAP {json}``; ``RUN k=<step>`` lines mark the step being run.

    python scripts/tmp/probe_wb_jvp_module_taps.py <wb_gradient_fd_check argv>
"""
import json
import os
import pickle
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "validate"))
import wb_gradient_fd_check as F  # noqa: E402

F._strip_custom_vjp()   # before anything imports legoesm

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

_SCENE = int(os.environ.get("TAP_SCENE", "3"))


def _report(label, names, shapes):
    def cb(mx, am, pm):
        mx, am, pm = np.asarray(mx), np.asarray(am), np.asarray(pm)
        rec = {n: [float(mx[j]), float(pm[j]),
                   [int(v) for v in np.unravel_index(int(am[j]), shapes[j])]]
               for j, n in enumerate(names) if mx[j] > 0}
        print("TAP " + json.dumps({"tap": label, "leaves": rec}), flush=True)
    return cb


def tap(label, tree):
    pl, treedef = jax.tree_util.tree_flatten_with_path(tree)
    leaves = [x for _, x in pl]
    idx = [i for i, x in enumerate(leaves) if hasattr(x, "dtype")
           and jnp.issubdtype(x.dtype, jnp.inexact) and x.size]
    if not idx:
        return tree
    names = [jax.tree_util.keystr(pl[i][0]) for i in idx]
    shapes = [leaves[i].shape for i in idx]

    @jax.custom_jvp
    def ident(xs):
        return xs

    @ident.defjvp
    def _jvp(primals, tangents):
        (xs,), (ts,) = primals, tangents
        jax.debug.callback(
            _report(label, names, shapes),
            jnp.stack([jnp.max(jnp.abs(t)) for t in ts]),
            jnp.stack([jnp.argmax(jnp.abs(t).reshape(-1)) for t in ts]),
            jnp.stack([jnp.max(jnp.abs(x)) for x in xs]))
        return xs, ts

    out = ident(tuple(leaves[i] for i in idx))
    for j, i in enumerate(idx):
        leaves[i] = out[j]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def wrap(fn, label):
    def w(st, grid, sigma, *a, **kw):
        st = tap(f"{label}.in_state", st)
        if kw.get("phys_state") is not None:
            kw["phys_state"] = tap(f"{label}.in_phys_state", kw["phys_state"])
        return tap(f"{label}.out", fn(st, grid, sigma, *a, **kw))
    w.__dict__.update(getattr(fn, "__dict__", {}))
    return w


def _patch_makers():
    from legoesm.atmosphere.physics import combined as C
    for name, label in (("make_convection_physics", "conv"),
                        ("make_turbulence_physics", "turb"),
                        ("make_microphysics_physics", "micro"),
                        ("make_gwd_physics", "gwd"),
                        ("make_radiation_physics", "rad")):
        orig = getattr(C, name)
        setattr(C, name, (lambda o, lab: lambda *a, **k: wrap(o(*a, **k), lab))(
            orig, label))


# --- dump of the microphysics scheme's own inputs/outputs at one step ------
_K = {"k": -1, "site": 0}
_DUMP_K = int(os.environ.get("DUMP_K", "-1"))
_DUMP_DIR = os.environ.get("DUMP_DIR", "")
_NLON = int(os.environ.get("DUMP_NLON", "192"))
# DUMP_NLON=0: no column window, every array saved whole.
_WIN = (np.array([la * _NLON + lo for la in (78, 79, 80) for lo in range(92, 105)])
        if _NLON else None)
_SEQ = {}


def _saver(kind, site, names):
    def cb(*arrs):
        n = len(names)
        seq = _SEQ[(kind, site)] = _SEQ.get((kind, site), -1) + 1
        d = {}
        for j, nm in enumerate(names):
            d[f"x{j}"] = np.asarray(arrs[j])
            d[f"t{j}"] = np.asarray(arrs[n + j])
        np.savez(os.path.join(_DUMP_DIR, f"{kind}_{site:03d}_{seq:02d}.npz"),
                 names=np.array(names), **d)
        print(f"DUMP {kind} site={site} seq={seq}", flush=True)
    return cb


def _win(x, ncol):
    return x[_WIN] if (_WIN is not None and ncol and x.ndim and x.shape[0] == ncol) else x


def _dump_tap(kind, site, tree, ncol):
    pl, treedef = jax.tree_util.tree_flatten_with_path(tree)
    leaves = [x for _, x in pl]
    idx = [i for i, x in enumerate(leaves) if isinstance(x, jax.Array)
           and jnp.issubdtype(x.dtype, jnp.inexact) and x.size
           and (_WIN is None or x.size < 4096 or (x.ndim and x.shape[0] == ncol))]
    names = [jax.tree_util.keystr(pl[i][0]) for i in idx]
    static = {jax.tree_util.keystr(pth): repr(x) for pth, x in pl
              if not isinstance(x, jax.Array)}
    try:   # skeleton for an offline replay: array leaves become "__ARR__<j>"
        slot = {i: f"__ARR__{j}" for j, i in enumerate(idx)}
        skel = jax.tree_util.tree_unflatten(treedef, [
            slot.get(i, None if isinstance(x, jax.Array) else x)
            for i, x in enumerate(leaves)])
        with open(os.path.join(_DUMP_DIR, f"{kind}_{site:03d}_skel.pkl"), "wb") as fh:
            pickle.dump(skel, fh)
    except Exception as e:  # noqa: BLE001 - a probe must not die on its dump
        print(f"DUMP skeleton not saved ({kind} {site}): {e!r}", flush=True)
    with open(os.path.join(_DUMP_DIR, f"{kind}_{site:03d}_static.json"), "w") as fh:
        json.dump({"names": names, "static": static,
                   "shapes": [list(leaves[i].shape) for i in idx]}, fh, indent=1)

    @jax.custom_jvp
    def ident(xs):
        return xs

    @ident.defjvp
    def _jvp(primals, tangents):
        (xs,), (ts,) = primals, tangents
        jax.debug.callback(_saver(kind, site, names),
                           *[_win(x, ncol) for x in xs], *[_win(t, ncol) for t in ts])
        return xs, ts

    out = ident(tuple(leaves[i] for i in idx))
    for j, i in enumerate(idx):
        leaves[i] = out[j]
    return jax.tree_util.tree_unflatten(treedef, leaves)


def dump_wrap(orig):
    """``orig`` with its array arguments and outputs (primal and tangent, the
    column window ``_WIN``) saved under ``DUMP_DIR`` while step ``DUMP_K`` is
    being traced.  One static ``site`` id per traced call."""
    def dumped(*a, **kw):
        if _K["k"] != _DUMP_K or not _DUMP_DIR:
            return orig(*a, **kw)
        site = _K["site"]
        _K["site"] += 1
        ncol = int(a[0].shape[0]) if a[0].ndim == 2 else 0
        a, kw = _dump_tap("in", site, (a, kw), ncol)
        return _dump_tap("out", site, orig(*a, **kw), ncol)
    return dumped


def _patch_morrison():
    from legoesm.atmosphere.physics.microphysics import integration as I
    I.morrison_microphysics = dump_wrap(I.morrison_microphysics)


def _jvp_steps(step, flat, t_flat, carry, n, aux, cache):
    """``F._jvp_steps`` with a ``RUN k`` marker before each step and a block
    after it, so the tap lines of step ``k`` sit between two markers."""
    import equinox as eqx

    rows, t_c = [], None
    for k in range(n):
        dc, sc = eqx.partition(carry, eqx.is_inexact_array)
        if t_c is None:
            t_c = jax.tree.map(jnp.zeros_like, dc)
        if k not in cache:
            cache[k] = eqx.filter_jit(
                lambda fl, d, s_, x, tf, td, k=k: jax.jvp(
                    lambda f_, d_: step(k, f_, eqx.combine(d_, s_), x),
                    (fl, d), (tf, td)))
        _K["k"] = k
        print(f"RUN k={k}", flush=True)
        (carry, rep), (t_out, t_rep) = cache[k](flat, dc, sc, aux, t_flat, t_c)
        jax.block_until_ready((carry, t_out))
        jax.effects_barrier()
        t_c = eqx.partition(t_out, eqx.is_inexact_array)[0]
        rows.append(F._tangent_stats(rep, t_rep))
    return rows


def main():
    _patch_makers()
    _patch_morrison()
    report = F._jvp_steps_report

    def one_scene(a, step, start, roll, leaves, names, samples, *rest):
        a.n_scenes = 1
        return report(a, step, start, roll, leaves, names,
                      samples[_SCENE:_SCENE + 1], *rest)
    F._jvp_steps_report = one_scene
    F._jvp_steps = _jvp_steps
    F.main()


if __name__ == "__main__":
    main()
