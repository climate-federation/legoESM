"""Linear fits of a dynamical core's change over one step, for the emulator's --linear-guess.

Fit 1: for every spherical degree one real matrix, the same for all zonal wavenumbers,
from scalar fields of the start (``LinearGuess`` in ``train_sfno_dycore_emulator.py``) to
the change.  A further fit also sees the change by the fit before it and what one
semi-Lagrangian step towards that change finds, which brings in the nonlinear part.
Every fit sees rates of change from the hydrostatic equations (``rate_fields``): what the
vertical motion that the wind demands and the pressure force do.

The matrices minimise the squared error over the training pairs, solved exactly.  An
optimizer does not get there: the large terms of the flow cancel to a small rest.  The
ridge of each degree and variable, relative to every input's own power, is the one that
does best on training pairs kept out.  Its floor keeps weight off inputs that hold
nothing at a degree (the constant, latitude), where single precision leaves only noise.

Real starts keep balances (layer height with temperature, wind with pressure) that a fit's
own forecasts break; fitted to real starts alone it answers such an imbalance with a change
out of all proportion and a second step explodes.  With --own-starts the pairs also start
from the forecasts of earlier fits, and end at the core's state one step later.
--noise F adds random fields to every start, independent in each field, level and
coefficient, of F times the variance of those forecasts' error; the change removes them.
--draws R uses every pair R times with other random fields: little to read, and with few
pairs the forecasts are far better and hold longer.

--network EPOCH_FILE shows the fits the last hidden fields of a trained network: what it has
learned beyond the linear part stays, its last layer is solved anew, against --noise too.

Signs and units as in the stores: changes = end - start, wind eastward and northward.

    python scripts/run/fit_sfno_linear_guess.py --data DIR DIR2 --carry-hours 3 --fits 2 --out FIRST.npz
    python scripts/run/fit_sfno_linear_guess.py --data DIR DIR2 --carry-hours 3 --fits 2 --out FILE.npz \
        --own-starts DIR2 --forecasts-by FIRST.npz

Run again with the same FILE and settings, the finished fits in it are kept.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from functools import partial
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
    tr = _trainer()
    return (guess.steps(grid, tr.unpack_native(x.astype(grid.weights.dtype)))[0],
            tr.change_coefficients(grid, x, y))


def degree_blocks(size):
    edges = [*range(0, size, DEGREES_AT_ONCE), size]
    return list(zip(edges[:-1], edges[1:]))


def load(sample):
    """``(start, end)``, and for an own start the core's state between them: ``(x, y, z)``."""
    tr = _trainer()
    store, following = sample
    x, y = tr.load_pair(store)
    return (x, y, None) if following is None else (x, y, tr.load_pair(following)[1])


def normal_equations(grid, guess, samples, label="", before=None, own_spread=1.0, own_weight=1.0,
                     deviation=None, seed=0, draws=1):
    """``[(X^T X, X^T Y, |Y|^2)]`` for blocks of degrees, summed over ``samples``
    ``[(store, None)]``, the zonal wavenumbers, both signs, and real and imaginary parts:
    the matrices are real, a complex one would turn zonal means imaginary.  A sample ``(store,
    following)`` starts from the forecast of the fits ``before`` from ``store``, its
    error taken ``own_spread`` times, and ends where ``following`` does.  With
    ``deviation`` every start also gets the trainer's ``random_state``, ``draws`` of them,
    one after the other."""
    import jax
    import jax.numpy as jnp
    tr = _trainer()
    ls, ms = np.asarray(grid.ls), np.asarray(grid.ms)
    size = int(ls.max()) + 1
    where = [np.flatnonzero((ls >= a) & (ls < b)) for a, b in degree_blocks(size)]

    @eqx.filter_jit
    def shapes(grid, guess, x, y):
        return coefficients(grid, guess, x, y)

    @eqx.filter_jit
    def own_start(grid, before, x, y):
        return (y + own_spread * (tr.guess_forecast(grid, before, x) - y)).astype(jnp.float32)

    @eqx.filter_jit
    def disturbed(grid, x, key, deviation):
        return x + tr.random_state(grid, key, deviation).astype(x.dtype)

    @eqx.filter_jit
    def rows(grid, guess, x, y):
        return [jnp.stack([h.real, h.imag]) for h in coefficients(grid, guess, x, y)]

    # one block of degrees per call: all in one hold a second copy of every sum, 38 GB for
    # a second fit at 0.5 degrees
    @partial(jax.jit, static_argnums=0, donate_argnums=1)
    def add(k, sums, hats, weight):
        (a, b), at, (xx, xy, yy) = degree_blocks(size)[k], where[k], sums
        scale = jnp.sqrt(weight * np.where(ms[at] > 0, 2.0, 1.0))[:, None]
        p, q = (jnp.zeros((b - a, 2, b, h.shape[-1])).at[ls[at] - a, :, ms[at]].set(
            (h[:, at] * scale).transpose(1, 0, 2)).reshape(b - a, 2 * b, -1) for h in hats)
        return (xx + jnp.einsum("lmi,lmj->lij", p, p),
                xy + jnp.einsum("lmi,lmo->lio", p, q), yy + (q ** 2).sum(1))

    n_in, n_out = (h.shape[-1] for h in jax.eval_shape(
        lambda x, y: shapes(grid, guess, x, y), *load(samples[0])[:2]))
    sums = [(jnp.zeros((b - a, n_in, n_in)), jnp.zeros((b - a, n_in, n_out)), jnp.zeros((b - a, n_out)))
            for a, b in degree_blocks(size)]
    tic = time.perf_counter()
    for i, (x, y, z) in enumerate(tr.prefetch(load, samples, depth=6)):
        x, y = jnp.asarray(x), jnp.asarray(y)
        if z is not None:
            x, y = own_start(grid, before, x, y), jnp.asarray(z)
        for k in range(draws):
            start = x if deviation is None else disturbed(
                grid, x, jax.random.fold_in(jax.random.PRNGKey(seed), i + k * len(samples)), deviation)
            hats, weight = rows(grid, guess, start, y), jnp.asarray(1.0 if z is None else own_weight)
            sums = [add(b, s, hats, weight) for b, s in enumerate(sums)]
            del hats                            # 2 GB that the next pair needs
        if i % 100 == 0:
            jax.block_until_ready(sums)
            print(f"[SUMS] {label} {i + 1} of {len(samples)} pairs, {time.perf_counter() - tic:.0f} s",
                  flush=True)
    return sums


def solve(sums, held, groups):
    """``(weights (degree, output, input), missed)``: least squares on ``sums``; ridge per
    degree and group of outputs from ``held``; ``missed`` = squared error there and power."""
    import jax
    import jax.numpy as jnp
    size = {k: b.stop - b.start for k, b in groups.items()}
    top = jnp.max(jnp.stack([jnp.einsum("lii->li", s[0]).max(0) for s in sums]), axis=0)
    floor = jnp.where(top > 0.0, RIDGE_FLOOR * top, 1.0)    # any number for an input that is zero

    @jax.jit
    def fit(xx, xy, ridge):
        power = jnp.einsum("lii->li", xx)
        return jnp.linalg.solve(xx + jax.vmap(jnp.diag)(ridge * power + floor), xy)

    @jax.jit
    def error(w, xx, xy, yy):
        return (yy - 2.0 * jnp.einsum("lio,lio->lo", w, xy)
                + jnp.einsum("lio,lio->lo", w, jnp.einsum("lij,ljo->lio", xx, w)))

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
        weights.append(np.asarray(best[1].transpose(0, 2, 1), np.float32))
        missed.append(np.stack([np.asarray(best[2]), np.asarray(kept[2])]))
    return np.concatenate(weights), np.concatenate(missed, axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, nargs="+", help="directories of native-level pairs")
    ap.add_argument("--carry-hours", type=float, required=True, help="the data's forecast length")
    ap.add_argument("--fits", type=int, default=2)
    ap.add_argument("--held-out", type=int, default=150, help="training starts that choose the ridge")
    ap.add_argument("--pairs", type=int, default=None, help="at most so many training pairs")
    ap.add_argument("--own-starts", default=None, metavar="DIR",
                    help="continuations: pairs that start where those of --data of the same name end")
    ap.add_argument("--forecasts-by", default=None, metavar="FILE", help="fits that forecast to there")
    ap.add_argument("--own-spread", type=float, default=1.0, help="their error is taken so many times")
    ap.add_argument("--own-weight", type=float, default=1.0, help="of an own start against a pair")
    ap.add_argument("--noise", type=float, default=0.0, help="independent errors in every start, see above")
    ap.add_argument("--draws", type=int, default=1, help="how often every pair is used, with new --noise each time")
    ap.add_argument("--network", default=None, metavar="EPOCH_FILE",
                    help="a trained emulator of one stage: its last hidden fields are inputs too")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    tr = _trainer()
    static = np.load(Path(args.data[0]) / "grid_static.npz")
    if "ak_pa" not in static.files or not all(
            tr.same_grid(Path(d) / "grid_static.npz", Path(args.data[0]) / "grid_static.npz")
            for d in (*args.data[1:], *filter(None, [args.own_starts]))):
        raise SystemExit("model-level pairs on one grid are needed")
    pairs = [p for d in args.data for p in tr.split_stores(d)["train"]]
    pairs = [pairs[i] for i in np.random.default_rng(0).permutation(len(pairs))][:args.pairs]
    # all that begins at one date is on one side: the end of a pair starts its continuation
    kept_out = set(list(dict.fromkeys(p.name for p in pairs))[:args.held_out])
    if not 0 < args.held_out < len({p.name for p in pairs}) or tr.step_hours(pairs) != args.carry_hours:
        raise SystemExit("too few training pairs, or --carry-hours is not their length")
    if args.draws < 1 or (args.draws > 1 and not args.noise):
        ap.error("--draws must be at least 1, and more than 1 needs --noise")
    if (args.own_starts or args.noise) and not args.forecasts_by:
        raise SystemExit("--own-starts and --noise need --forecasts-by")
    samples, before = [(p, None) for p in pairs], None
    if args.own_starts:
        if tr.step_hours(tr.split_stores(args.own_starts)["train"]) != args.carry_hours:
            raise SystemExit("--own-starts: forecasts of another length")
        samples += [(p, Path(args.own_starts) / p.name) for p in pairs
                    if p.parent.resolve() != Path(args.own_starts).resolve()
                    and (Path(args.own_starts) / p.name).exists()]
        if len(samples) == len(pairs):
            raise SystemExit("--own-starts: no pair of --data goes on there")
        samples = [samples[i] for i in np.random.default_rng(1).permutation(len(samples))]
        print(f"[FIT] {len(pairs)} pairs and {len(samples) - len(pairs)} own starts", flush=True)
    grid = tr.make_grid(static, "single", True)
    if args.forecasts_by:
        before = tr.read_linear_guess(args.forecasts_by, static, grid.weights.dtype, args.carry_hours)
    parts = [[q for q in samples if (q[0].name in kept_out) == held] for held in (True, False)]
    # where the own starts come from: those fits may know no other kind of start
    some = ([p for p, following in parts[1] if following] or [p for p, _ in parts[1]])[:60]
    deviation = jnp.asarray(np.sqrt(args.noise * tr.guess_error_variance(grid, before, some)),
                            grid.weights.dtype) if args.noise else None
    n = static["ak_pa"].size - 1
    groups = {"ps": slice(0, 1), "t": slice(1, 1 + n), "delz": slice(1 + n, 1 + 2 * n),
              "q": slice(1 + 2 * n, 1 + 3 * n), "wind": slice(1 + 3 * n, 1 + 5 * n)}
    out, dtype = Path(args.out), grid.weights.dtype
    settings = {k: v for k, v in vars(args).items() if k not in ("fits", "out")} | {
        "data": [str(Path(d).resolve()) for d in args.data], "samples": len(samples),
        "own_starts": args.own_starts and str(Path(args.own_starts).resolve()),
        "network": args.network and str(Path(args.network).resolve()),
        "network_sha256": args.network and tr.network_sha256(args.network), "rates": True,
        **{k: path and hashlib.sha256(Path(path).read_bytes()).hexdigest() for k, path in (
            ("grid_static", Path(args.data[0]) / "grid_static.npz"), ("forecasts_by", args.forecasts_by))}}
    if out.exists():
        with np.load(out) as f:
            if json.loads(str(f["settings"])) != settings:
                raise SystemExit(f"{out} was made with other settings")
        guess = tr.read_linear_guess(out, static, dtype, args.carry_hours)
    else:
        some = pairs[:16]
        extra = tr.extra_inputs({"wind_scalars": "both", "carry_hours": args.carry_hours}, static, dtype)
        extra["rate_std"] = tr.rate_fields(static, dtype, args.carry_hours)
        s, e = tr.compute_stats(some, grid.weights), tr.extra_input_std(some, grid, extra)
        at = np.r_[0, 1 + 2 * n:1 + 4 * n, 1 + 5 * n:1 + 6 * n]     # ps, t, delz, q
        c = e["carried_std"]                                        # of t, q, u, v and the wind's parts
        scale = np.r_[s["std"][at], np.ones(3), e["wind_scalar_std"], c[:2 * n], c[4 * n:],
                      e["rate_std"]]
        guess = tr.LinearGuess([], np.r_[s["mean"][at], np.zeros(scale.size - 1 - 3 * n)],
                               np.where(scale > 0.0, scale, 1.0), static, dtype, args.carry_hours,
                               args.network and tr.TrainedHidden(args.network, static, dtype), rates=True)
    while len(guess.fits) < args.fits:
        k = len(guess.fits) + 1
        # one set at a time on the device: a second fit's matrices take 12 GB at 0.5 degrees
        def sums(i):
            return normal_equations(grid, guess, parts[i], f"fit {k}, {('held out', 'used')[i]}", before,
                                    args.own_spread, args.own_weight, deviation, seed=i, draws=args.draws)

        held = jax.tree.map(np.asarray, sums(0))
        weights, (error, power) = solve(sums(1), held, groups)
        guess = eqx.tree_at(lambda g: g.fits, guess, (*guess.fits, jnp.asarray(weights)))
        for name, b in groups.items():
            share = [100.0 * np.sqrt(error[a:z, b].sum() / max(power[a:z, b].sum(), 1e-300))
                     for a, z in ((0, None), (1, 21), (21, 41), (41, 71), (71, 121), (121, None))]
            print(f"[FIT] {k} {name}: missed of the change on {len(parts[0])} pairs kept out "
                  f"{share[0]:.1f} % (degrees 1-20 {share[1]:.1f}, 21-40 {share[2]:.1f}, 41-70 "
                  f"{share[3]:.1f}, 71-120 {share[4]:.1f}, above {share[5]:.1f})", flush=True)
        part = out.with_name(out.name + ".part.npz")
        np.savez(part, settings=json.dumps(settings), mean=np.asarray(guess.mean),
                 scale=np.asarray(guess.scale),
                 **{f"fit_{i + 1}": np.asarray(f) for i, f in enumerate(guess.fits)})
        part.replace(out)
    print(f"[FIT] {len(guess.fits)} fits in {out}", flush=True)


if __name__ == "__main__":
    main()
