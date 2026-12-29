"""Linear fits of a dynamical core's change over one step, for the emulator's --linear-guess.

Fit 1: for every spherical degree one complex matrix, the same for all zonal wavenumbers,
from scalar fields of the start (``LinearGuess`` in ``train_sfno_dycore_emulator.py``) to
the change.  A further fit also sees the change by the fit before it and what one
semi-Lagrangian step towards that change finds, which brings in the nonlinear part.

The matrices minimise the squared error over the training pairs, solved exactly.  An
optimizer does not get there: the large terms of the flow cancel to a small rest.  The
ridge of each degree and variable, relative to every input's own power, is the one that
does best on training pairs kept out.  Its floor keeps weight off inputs that hold
nothing at a degree (the constant, latitude), where single precision leaves only noise.

Signs and units as in the stores: changes = end - start, wind eastward and northward.

    python scripts/run/fit_sfno_linear_guess.py --data DIR --carry-hours 3 --fits 2 --out FILE.npz

Run again with the same FILE, the finished fits in it are kept.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import equinox as eqx
import numpy as np

RIDGES = 10.0 ** np.arange(-7, 1)
RIDGE_FLOOR = 1e-11     # of an input's largest power over the degrees
DEGREES_AT_ONCE = 32


def _trainer():
    name = "train_sfno_dycore_emulator"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def coefficients(grid, guess, x, y):
    """Spherical coefficients ``(harmonic, field)`` of a further fit's inputs and of the
    change from ``x`` to ``y``: ps, t, delz, q and the two parts of the wind."""
    import jax
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_analysis_3d, vordiv_from_uv_3d
    tr, dtype = _trainer(), grid.weights.dtype
    d = tr.unpack_native((y.astype(jnp.float64) - x.astype(jnp.float64)).astype(dtype))
    with jax.default_matmul_precision("highest"):
        shown = sh_analysis_3d(grid, guess.steps(grid, tr.unpack_native(x.astype(dtype)))[0])
        change = sh_analysis_3d(grid, jnp.concatenate(
            [d["ps"][..., None], d["t"], d["delz"], d["q"]], axis=-1))
        wind = jnp.concatenate(vordiv_from_uv_3d(grid, d["u"], d["v"]), axis=-1)
    return shown, jnp.concatenate(
        [change, (tr._degree_scale(grid)[:, None] * wind).astype(change.dtype)], axis=-1)


def degree_blocks(size):
    edges = [*range(0, size, DEGREES_AT_ONCE), size]
    return list(zip(edges[:-1], edges[1:]))


def normal_equations(grid, guess, pairs, label=""):
    """``[(X^H X, X^H Y, |Y|^2)]`` for blocks of degrees, summed over ``pairs`` (stores)
    and the zonal wavenumbers, both signs."""
    import jax
    import jax.numpy as jnp
    tr = _trainer()
    ls, ms = np.asarray(grid.ls), np.asarray(grid.ms)
    size = int(ls.max()) + 1
    where = [np.flatnonzero((ls >= a) & (ls < b)) for a, b in degree_blocks(size)]

    @eqx.filter_jit
    def shapes(grid, guess, x, y):
        return coefficients(grid, guess, x, y)

    @eqx.filter_jit(donate="all-except-first")
    def add(kept, sums, x, y):
        hats = [(h * np.where(ms > 0, np.sqrt(2.0), 1.0)[:, None]).astype(jnp.complex128)
                for h in coefficients(*kept, x, y)]
        out = []
        for (a, b), at, (xx, xy, yy) in zip(degree_blocks(size), where, sums):
            p, q = (jnp.zeros((b - a, b, h.shape[-1]), h.dtype).at[ls[at] - a, ms[at]].set(h[at])
                    for h in hats)
            out.append((xx + jnp.einsum("lmi,lmj->lij", p.conj(), p),
                        xy + jnp.einsum("lmi,lmo->lio", p.conj(), q),
                        yy + (jnp.abs(q) ** 2).sum(1)))
        return out

    n_in, n_out = (h.shape[-1] for h in jax.eval_shape(
        lambda x, y: shapes(grid, guess, x, y), *tr.load_pair(pairs[0])))
    sums = [(jnp.zeros((b - a, n_in, n_in), jnp.complex128),
             jnp.zeros((b - a, n_in, n_out), jnp.complex128), jnp.zeros((b - a, n_out)))
            for a, b in degree_blocks(size)]
    tic = time.perf_counter()
    for i, (x, y) in enumerate(tr.prefetch(tr.load_pair, pairs, depth=6)):
        sums = add((grid, guess), sums, jnp.asarray(x), jnp.asarray(y))
        if i % 100 == 0:
            jax.block_until_ready(sums)
            print(f"[SUMS] {label} {i + 1} of {len(pairs)} pairs, {time.perf_counter() - tic:.0f} s",
                  flush=True)
    return sums


def solve(sums, held, groups):
    """``(weights (degree, output, input), missed)``: least squares on ``sums``; ridge per
    degree and group of outputs from ``held``; ``missed`` = squared error there and power."""
    import jax
    import jax.numpy as jnp
    size = {k: b.stop - b.start for k, b in groups.items()}
    top = jnp.max(jnp.stack([jnp.einsum("lii->li", s[0]).real.max(0) for s in sums]), axis=0)
    floor = jnp.where(top > 0.0, RIDGE_FLOOR * top, 1.0)    # any number for an input that is zero

    @jax.jit
    def fit(xx, xy, ridge):
        power = jnp.einsum("lii->li", xx).real
        return jnp.linalg.solve(xx + jax.vmap(jnp.diag)(ridge * power + floor), xy)

    @jax.jit
    def error(w, xx, xy, yy):
        return (yy - 2.0 * jnp.einsum("lio,lio->lo", w.conj(), xy).real
                + jnp.einsum("lio,lio->lo", w.conj(), jnp.einsum("lij,ljo->lio", xx, w)).real)

    weights, missed = [], []
    for (xx, xy, _), kept in zip(sums, held):
        kept = tuple(jnp.asarray(a) for a in kept)
        best = None
        for ridge in RIDGES:
            w = fit(xx, xy, ridge)
            e = error(w, *kept)
            total = jnp.concatenate([jnp.repeat(e[:, b].sum(1, keepdims=True), size[k], 1)
                                     for k, b in groups.items()], axis=1)
            best = (total, w, e) if best is None else (
                jnp.minimum(total, best[0]), jnp.where((total < best[0])[:, None], w, best[1]),
                jnp.where(total < best[0], e, best[2]))
        weights.append(np.asarray(best[1].transpose(0, 2, 1), np.complex64))
        missed.append(np.stack([np.asarray(best[2]), np.asarray(kept[2])]))
    return np.concatenate(weights), np.concatenate(missed, axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, nargs="+", help="directories of native-level pairs")
    ap.add_argument("--carry-hours", type=float, required=True, help="the data's forecast length")
    ap.add_argument("--fits", type=int, default=2)
    ap.add_argument("--held-out", type=int, default=150, help="training pairs that choose the ridge")
    ap.add_argument("--pairs", type=int, default=None, help="at most so many training pairs")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    tr = _trainer()
    static = np.load(Path(args.data[0]) / "grid_static.npz")
    if "ak_pa" not in static.files or not all(
            tr.same_grid(Path(d) / "grid_static.npz", Path(args.data[0]) / "grid_static.npz")
            for d in args.data[1:]):
        raise SystemExit("model-level pairs on one grid are needed")
    pairs = [p for d in args.data for p in tr.split_stores(d)["train"]]
    pairs = [pairs[i] for i in np.random.default_rng(0).permutation(len(pairs))][:args.pairs]
    if not 0 < args.held_out < len(pairs) or tr.step_hours(pairs) != args.carry_hours:
        raise SystemExit("too few training pairs, or --carry-hours is not their length")
    grid = tr.make_grid(static, "single", True)
    n = static["ak_pa"].size - 1
    groups = {"ps": slice(0, 1), "t": slice(1, 1 + n), "delz": slice(1 + n, 1 + 2 * n),
              "q": slice(1 + 2 * n, 1 + 3 * n), "wind": slice(1 + 3 * n, 1 + 5 * n)}
    out, dtype = Path(args.out), grid.weights.dtype
    if out.exists():
        guess = tr.read_linear_guess(out, static, dtype, args.carry_hours)
    else:
        some = pairs[:16]
        extra = tr.extra_inputs({"wind_scalars": "both", "carry_hours": args.carry_hours}, static, dtype)
        s, e = tr.compute_stats(some, grid.weights), tr.extra_input_std(some, grid, extra)
        at = np.r_[0, 1 + 2 * n:1 + 4 * n, 1 + 5 * n:1 + 6 * n]     # ps, t, delz, q
        c = e["carried_std"]                                        # of t, q, u, v and the wind's parts
        guess = tr.LinearGuess([], np.r_[s["mean"][at], np.zeros(3 + 8 * n)], np.r_[
            s["std"][at], np.ones(3), e["wind_scalar_std"], c[:2 * n], c[4 * n:]], static, dtype,
            args.carry_hours)
    while len(guess.fits) < args.fits:
        k = len(guess.fits) + 1
        # one set at a time on the device: a second fit's matrices take 25 GB at 0.5 degrees
        held = jax.tree.map(np.asarray, normal_equations(
            grid, guess, pairs[:args.held_out], f"fit {k}, held out"))
        weights, (error, power) = solve(normal_equations(
            grid, guess, pairs[args.held_out:], f"fit {k}"), held, groups)
        guess = eqx.tree_at(lambda g: g.fits, guess, (*guess.fits, jnp.asarray(weights)))
        for name, b in groups.items():
            share = [100.0 * np.sqrt(error[a:z, b].sum() / max(power[a:z, b].sum(), 1e-300))
                     for a, z in ((0, None), (1, 21), (21, 41), (41, 71), (71, 121), (121, None))]
            print(f"[FIT] {k} {name}: missed of the change on {args.held_out} pairs kept out "
                  f"{share[0]:.1f} % (degrees 1-20 {share[1]:.1f}, 21-40 {share[2]:.1f}, 41-70 "
                  f"{share[3]:.1f}, 71-120 {share[4]:.1f}, above {share[5]:.1f})", flush=True)
        part = out.with_name(out.name + ".part.npz")
        np.savez(part, mean=np.asarray(guess.mean), scale=np.asarray(guess.scale),
                 **{f"fit_{i + 1}": np.asarray(f) for i, f in enumerate(guess.fits)})
        part.replace(out)
    print(f"[FIT] {len(guess.fits)} fits in {out}", flush=True)


if __name__ == "__main__":
    main()
