#!/usr/bin/env python
"""Score a trained SFNO dycore emulator on held-out samples.

Reads a run directory of ``scripts/run/train_sfno_dycore_emulator.py`` and
the remapped stores it was trained on, and writes to ``--out-dir``:

* ``scores.json``: per channel, the area-weighted RMSE of the emulator and of
  persistence (prediction = the input state; zero for the vertical velocity,
  which is zero in every input), over the entries of the ``--split`` samples
  where both the target and the input have a value; the error of the global-mean surface pressure (mass);
  a pressure-level energy PROXY (see ``column_energy``); seconds per step.
  ``--precision`` is the precision of the inference (weights cast,
  transforms on a grid of that precision), whatever the run trained in.
* ``loss.png`` (epoch means), ``skill.png`` (RMSE / persistence RMSE),
  ``maps.png`` (truth change, predicted change, error for one sample).

With ``--then`` the emulator goes on from its own result, one step per directory, and
all of this is about the end of that forecast.

The emulator sees 13 pressure levels, so its energy is not the model's
conserved total: the proxy is computed identically for prediction and truth
and only their difference is reported.  For model-level data the emulator's
conservation step is applied, and the changes of the global air mass, vapour
mass and closed energy from the input state are reported instead.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

OKABE_ITO = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442")
MAP_CHANNELS = ("ps", "z500", "t850", "u500", "w500", "q850",
                "t_50", "u_40", "delz_50", "w_40", "q_50")


def _trainer():
    name = "train_sfno_dycore_emulator"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            name, Path(__file__).resolve().parents[1] / "run" / f"{name}.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def area_mean(field, lat_weights):
    """Area mean over ``(lat, lon)`` of the finite entries (leading axes)."""
    w = np.asarray(lat_weights)[:, None] * np.isfinite(field)
    return np.sum(np.where(np.isfinite(field), field, 0.0) * w, (0, 1)) / np.sum(w, (0, 1))


def column_energy(state, plev_pa, valid):
    """Proxy column energy [J/m2] ``(lat, lon)``: trapezoid over the pressure
    levels flagged ``valid`` ``(lat, lon, plev)`` of ``c_p T + (u^2 + v^2)/2``,
    divided by g.  ``state`` = ``(lat, lon, channel)`` in the stores' order."""
    from legoesm import constants
    n = plev_pa.size
    t, u, v = (state[..., 1 + i * n:1 + (i + 1) * n] for i in (1, 2, 3))
    e = np.where(valid, float(constants.c_pd) * t + 0.5 * (u * u + v * v), 0.0)
    both = valid[..., 1:] & valid[..., :-1]
    return np.sum(0.5 * (e[..., 1:] + e[..., :-1]) * np.diff(plev_pa) * both, -1) / float(constants.g)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="the trainer's --out-dir")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--split", required=True, choices=("validation", "train", "all"),
                    help="'all' = every sample of --data, which is then required")
    ap.add_argument("--data", default=None,
                    help="another remapped directory on the run's grid (e.g. shifted "
                    "ERA5 starts) to score instead of the run's own data; only with "
                    "--split all, and never the run's own directory (its test years)")
    ap.add_argument("--hold-constant-inputs", action="store_true",
                    help="--data holds starts the core has already run, with a vertical wind the "
                    "run's own starts lack: the network does not see it (see the trainer)")
    ap.add_argument("--then", nargs="+", default=[], metavar="DIR",
                    help="model-level data: score a forecast of several steps. Each directory holds "
                    "the continuation of the pairs of the one before, under the same names")
    ap.add_argument("--hours", type=float, required=True, help="length of the emulated step")
    ap.add_argument("--timing-calls", type=int, required=True)
    ap.add_argument("--precision", required=True, choices=("double", "single"),
                    help="precision of the network's transforms (the weights are the run's)")
    args = ap.parse_args(argv)

    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import equinox as eqx
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from legoesm.ml.training import load_checkpoint
    tr = _trainer()

    sh_env = {k: os.environ.get(k, "") for k in tr.SH_ENV}
    if sh_env["LEGOESM_SH_GEMM_BF16"] not in ("", "0"):
        raise SystemExit("LEGOESM_SH_GEMM_BF16 is set: not a single/double comparison")
    run_dir, out = Path(args.run), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    run = json.loads((run_dir / "run.json").read_text())
    data = Path(args.data or run["data"])
    if (args.split == "all") != (args.data is not None):
        raise SystemExit("--split all goes with --data, and --data with --split all")
    if args.data is not None and data.resolve() in {Path(d).resolve() for d in tr.trained_on(run)}:
        raise SystemExit("--data is one of the run's own directories: score its splits instead")
    if not tr.same_grid(data / "grid_static.npz", Path(run["data"]) / "grid_static.npz"):
        raise SystemExit(f"{data} is not on the grid the run was trained on")
    if not all(tr.same_grid(Path(d) / "grid_static.npz", data / "grid_static.npz") for d in args.then):
        raise SystemExit("--then: not on the grid of the data")
    static = np.load(data / "grid_static.npz")
    if args.then and "ak_pa" not in static.files:
        raise SystemExit("--then needs model-level data")
    full = run.get("full_truncation", False)
    grid = tr.make_grid(static, args.precision, full)      # the precision evaluated
    plev, names = static["plev_pa"], [str(c) for c in static["channels"]]
    n_plev, n_state = plev.size, len(names)
    stats = dict(np.load(run_dir / "stats.npz"))
    mean, std = tr.normalisation(stats)
    features = tr.make_features(stats, static, n_plev,
                                tr.extra_inputs(run, static, grid.weights.dtype), grid,
                                args.hold_constant_inputs or run.get("hold_constant_inputs", False)
                                or bool(args.then))
    const = np.flatnonzero(tr.constant_inputs(stats))
    native = "ak_pa" in static.files
    project = None
    if native:
        from legoesm.grids.neural_conservation import native_totals
        geometry = tr.native_geometry(static)
        project = tr.make_projection(static, stats, run["conserve_q_width"], args.hours)
        budget = {"air_rel": [], "vapour_rel": [], "energy_w_m2": [], "momentum_rel": []}
    model, optimizer = tr.build(run, n_state, n_plev, const,
                                tr.make_grid(static, run["precision"], full), project, stats, static)
    newest = sorted(run_dir.glob("epoch_*.eqx"))[-1]
    model, _, epoch = load_checkpoint(
        (model, optimizer.init(eqx.filter(model, eqx.is_array)), jnp.asarray(0)), newest)
    model = tr.cast_precision(model, args.precision)
    stores = (sorted(data.glob("*.zarr")) if args.split == "all"
              else [data / name for name in run[args.split]])
    if not stores:
        raise SystemExit(f"the run has no {args.split} samples")
    if native:                          # the mountains' torque acts for this long
        import xarray as xr
        length = float(xr.open_zarr(stores[0]).attrs["hours"])
        if length != args.hours:
            raise SystemExit(f"--hours {args.hours}: the data's forecasts are {length} h")
    # the grid as an argument: its tables as constants would not fit beside a preallocated pool
    forward = eqx.filter_jit(lambda m, g, x, start: m(x, g, start))
    lat_w = np.asarray(grid.weights, dtype=np.float64)   # sums in fp64 at either precision

    # weight, emulator, persistence, target, target squared
    sums = np.zeros((5, n_state))
    per_store = []                       # the same five sums of each sample
    ps_err, energy_err, first = [], [], None
    seconds = (1 + len(args.then)) * args.hours * 3600.0
    for store in stores:
        x, y = (a.astype(np.float64) for a in tr.load_ahead(store, args.then))
        pred, totals = x, []
        for _ in range(1 + len(args.then)):
            inp, start = features(pred, y)[0], jnp.asarray(pred) if native else None
            pred = np.asarray(forward(model, grid, inp, start), dtype=np.float64) * std + mean
            if native:
                totals += [native_totals(tr.unpack_native(jnp.asarray(s)), *geometry)
                           for s in (start, pred)]
        # scored where the target AND the input have a value, for both
        # (a missing input gives persistence nothing to persist)
        valid = np.isfinite(y) & np.isfinite(x)
        base = np.where(valid, x, 0.0)                  # persistence
        w = lat_w[:, None, None] * valid
        per_store.append([w.sum((0, 1)),
                          (np.where(valid, pred - y, 0.0) ** 2 * w).sum((0, 1)),
                          (np.where(valid, base - y, 0.0) ** 2 * w).sum((0, 1)),
                          (np.where(valid, y, 0.0) * w).sum((0, 1)),
                          (np.where(valid, y, 0.0) ** 2 * w).sum((0, 1))])
        sums += per_store[-1]
        ps_err.append(float(area_mean(pred[..., 0] - y[..., 0], lat_w)))
        if native:
            a, b = totals[0], totals[-1]
            budget["air_rel"].append(float(b["air"] / a["air"] - 1.0))
            budget["vapour_rel"].append(float(b["vapour"] / a["vapour"] - 1.0))
            budget["energy_w_m2"].append(float(b["energy"] - a["energy"])
                                         / (geometry[3].sum() * seconds))
            # what the mountains' torque (mean of each step's two ends) does not explain
            turned = sum(1800.0 * args.hours * float(t["torque"]) for t in totals)
            budget["momentum_rel"].append(
                float(b["momentum"] - a["momentum"] - turned) / float(a["momentum"]))
        else:
            ok = valid[..., 1 + n_plev:1 + 2 * n_plev]
            energy_err.append(float(area_mean(
                column_energy(pred, plev, ok) - column_energy(y, plev, ok), lat_w)) / seconds)
        if first is None:
            first = (store.name, x, y, pred, inp, start)
    rmse, rmse_p = np.sqrt(sums[1] / sums[0]), np.sqrt(sums[2] / sums[0])
    # area-weighted std of the targets over all scored samples: the 1 % bar's unit
    spread = np.sqrt(np.maximum(sums[4] / sums[0] - (sums[3] / sums[0]) ** 2, 0.0))
    coverage = sums[0] / (len(stores) * lat_w.sum() * grid.n_lon)

    # a step from the state on the device: the extra inputs, then the network
    extra = tr.extra_inputs(run, static, grid.weights.dtype)

    @eqx.filter_jit
    def inputs(g, x):
        state = tr.unpack_native(x.astype(g.weights.dtype))
        return [f(g, state) for f in extra.values()]

    times, times_extra = [], []
    for _ in range(args.timing_calls + 1):              # the first one only warms up
        tic = time.perf_counter()
        if extra:
            jax.block_until_ready(inputs(grid, first[5]))
        times_extra.append(time.perf_counter() - tic)
        forward(model, grid, *first[4:]).block_until_ready()
        times.append(time.perf_counter() - tic)
    times, times_extra = times[1:], times_extra[1:]

    scores = {"run": str(run_dir), "checkpoint": newest.name, "epoch": int(epoch),
              "split": args.split, "data": str(data.resolve()), "n_samples": len(stores),
              "steps": 1 + len(args.then), "then": [str(Path(d).resolve()) for d in args.then],
              "grid": [grid.n_lat, grid.n_lon], "device": str(jax.devices()[0]),
              "sh_env": sh_env, "scored_area_fraction": dict(zip(names, coverage.tolist())),
              "rmse": dict(zip(names, rmse.tolist())),
              "rmse_persistence": dict(zip(names, rmse_p.tolist())),
              "ps_mean_error_pa": {"mean": float(np.mean(ps_err)),
                                   "max_abs": float(np.max(np.abs(ps_err)))},
              "target_spread": dict(zip(names, spread.tolist())),
              **({"budget_max_abs": {k: float(np.max(np.abs(v))) for k, v in budget.items()}}
                 if native else
                 {"energy_proxy_error_w_m2": {"mean": float(np.mean(energy_err)),
                                              "std": float(np.std(energy_err)),
                                              "max_abs": float(np.max(np.abs(energy_err)))}}),
              "seconds_per_step": {"median": float(np.median(times)), "min": float(np.min(times)),
                                   "calls": args.timing_calls,
                                   "extra_inputs": float(np.median(times_extra)) if extra else 0.0},
              "precision": args.precision, "trained_in": run["precision"]}
    (out / "scores.json").write_text(json.dumps(scores, indent=1))
    np.savez(out / "per_sample.npz", start=np.array([Path(s).stem for s in stores]),
             channel=np.array(names), **dict(zip(
                 ("weight", "sq_err", "sq_err_persistence", "target", "target_sq"),
                 np.asarray(per_store).transpose(1, 0, 2))))
    print(f"[SCORES] {json.dumps({k: scores[k] for k in ('epoch', 'precision', 'n_samples', 'ps_mean_error_pa', 'energy_proxy_error_w_m2', 'budget_max_abs', 'seconds_per_step') if k in scores})}")

    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogy([r["epoch"] for r in rows], [r["train_loss"] for r in rows],
                color=OKABE_ITO[0], label="training (epoch mean)")
    if rows[0]["validation_loss"] is not None:
        ax.semilogy([r["epoch"] for r in rows], [r["validation_loss"] for r in rows],
                    color=OKABE_ITO[1], label="validation (held-out years)")
    ax.set_xlabel("epoch"); ax.set_ylabel("loss"); ax.legend()
    fig.savefig(out / "loss.png", dpi=130, bbox_inches="tight")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.axhline(1.0, color="0.4", lw=0.8)
    ax.plot([0], [rmse[0] / rmse_p[0]], "o", color=OKABE_ITO[6], mec="k", label="ps")
    if native:                                          # mid-levels at 1000 hPa surface pressure
        half = static["ak_pa"] + 1.0e5 * static["bk"]
        plev, n_plev = 0.5 * (half[1:] + half[:-1]), half.size - 1
    for i, var in enumerate(("u", "v", "t", "delz", "w", "q") if native
                            else ("z", "t", "u", "v", "w", "q")):
        sl = slice(1 + i * n_plev, 1 + (i + 1) * n_plev)
        ax.plot(plev / 100.0, rmse[sl] / rmse_p[sl], "o-", color=OKABE_ITO[i], label=var)
    ax.set_xlabel("pressure level (hPa); ps at 0"); ax.set_ylabel("RMSE / persistence RMSE")
    ax.set_yscale("log"); ax.legend(ncol=4)
    ax.set_title(f"{args.split}: {len(stores)} samples, epoch {int(epoch)}")
    fig.savefig(out / "skill.png", dpi=130, bbox_inches="tight")

    name, x, y, pred = first[:4]
    chans = [c for c in MAP_CHANNELS if c in names] or names[:1]
    fig, axes = plt.subplots(len(chans), 3, figsize=(15, 2.6 * len(chans)), squeeze=False)
    for row, c in zip(axes, chans):
        i = names.index(c)
        both = np.isfinite(x[..., i]) & np.isfinite(y[..., i])     # as scored
        panels = [np.where(both, f, np.nan) for f in
                  (y[..., i] - x[..., i], pred[..., i] - x[..., i], pred[..., i] - y[..., i])]
        lim = np.nanpercentile(np.abs(panels[0]), 99.5)
        for a, f, title in zip(row, panels, ("truth change", "emulator change", "error")):
            im = a.pcolormesh(static["lon_deg"], static["lat_deg"], f,
                              cmap="cividis", vmin=-lim, vmax=lim, rasterized=True)
            a.set_title(f"{c}: {title}", fontsize=9)
            fig.colorbar(im, ax=a)
    fig.suptitle(name)
    fig.savefig(out / "maps.png", dpi=110, bbox_inches="tight")
    print(f"[PLOT] {out / 'loss.png'} {out / 'skill.png'} {out / 'maps.png'}")


if __name__ == "__main__":
    main()
