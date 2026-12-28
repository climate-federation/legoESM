#!/usr/bin/env python3
"""LandBench's simple AI baseline at the flux towers: one LSTM for all towers, written as a submission for score_towers.py.

A daily LSTM reads the completed days before a day, HISTORY of them for the first day of a WINDOW and up to WINDOW - 1 more for the
others (daily means of the seven weather variables of the benchmark's tower forcing), and what is known of the site: vegetation class, latitude, soil texture of the surface map, mean weather of 2000-2014.  A
small network turns its state, the current half-hour's weather, the local time of day and the site into the nine target variables.
No leaf area, no CO2, no measured flux of any day as input; a held-out tower is predicted like any other.

Training: training towers in the training years only (nothing else is read).  Loss: squared error over the measured half-hours of
a WINDOW of days, each variable in units of its training standard deviation; towers are drawn with equal probability, and every
variable measured in a window counts the same, however few its values (the scores are medians over towers per variable).  Hourly
towers are compared with the mean of both half-hours, like in the scorer.  Early stopping on a tenth of the training towers (whole 40 km clusters, all
years) and on VAL_YEARS of the others, half and half; neither is trained on.  Submission = mean of the runs of several seeds.
Voted by author, codex and GLM, 2026-12-25 (network size, optimizer and lengths: author).

Run (Slurm, GPU): run_landbench_lstm.py train CKPT.eqx --seed S | predict OUT.zarr CKPT.eqx [CKPT.eqx ...]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import xarray as xr
import zarr

_REPO = pathlib.Path(__file__).resolve().parents[2]
sys.path[:0] = [str(_REPO), str(_REPO / "scripts/validate/landbench"), str(_REPO / "scripts/data/landbench")]
import build_tower_store as bt  # noqa: E402
import score_towers as st  # noqa: E402
from legoesm.grids.surfdata_schema import with_organic_carbon_pct  # noqa: E402
from legoesm.land.boundary_data.point import surface_params_at_point  # noqa: E402
from legoesm.land.forcing.landbench import UNITS as WEATHER  # noqa: E402
from legoesm.ml.training import TrainingConfig, create_optimizer  # noqa: E402

FORCING = "/burg/glab/projects/LandBench/forcing/towers_met_hh.zarr"
SURFDATA = "/burg-archive/glab/users/pg2328/legoESM/data/legoesm_surfdata_c260716.nc"
TARGETS = tuple(st.UNITS)
FIRST_DAY, LAST_DAY = "2000-01-01", "2020-12-31"
VAL_YEARS, VAL_SHARE = (2013, 2014), 0.1
HISTORY, WINDOW = 365, 30         # days
HIDDEN, BATCH, STEPS, EVERY = 128, 128, 20000, 500
LEARNING_RATE = 1e-3
LEAP_DAY = 59                     # index of 29 February 2000


class Net(eqx.Module):
    cell: eqx.nn.LSTMCell
    head: eqx.nn.MLP

    def __init__(self, n_static: int, key):
        a, b = jax.random.split(key)
        self.cell = eqx.nn.LSTMCell(len(WEATHER) + n_static, HIDDEN, dtype=jnp.float32, key=a)
        self.head = eqx.nn.MLP(HIDDEN + len(WEATHER) + 2 + n_static, len(TARGETS), HIDDEN, 2, dtype=jnp.float32, key=b)

    def __call__(self, daily, now, site):
        """daily (HISTORY + days - 1, 7), now (days, 48, 7 + 2), site (n_static,) -> (days, 48, 9).  A day sees completed days only."""
        if len(daily) != HISTORY + len(now) - 1:
            raise ValueError(f"{len(daily)} days of history for {len(now)} days: expected {HISTORY + len(now) - 1}")

        def day(state, x):
            state = self.cell(jnp.concatenate([x, site]), state)
            return state, state[0]
        zero = jnp.zeros(self.cell.hidden_size, jnp.float32)
        h = jax.lax.scan(day, (zero, zero), daily)[1][-now.shape[0]:]
        x = jnp.concatenate([jnp.broadcast_to(h[:, None], (*now.shape[:2], h.shape[-1])), now, jnp.broadcast_to(site, (*now.shape[:2], site.size))], -1)
        return jax.vmap(jax.vmap(self.head))(x)


# --- data ------------------------------------------------------------------------------------------------------------
def days_of(first, last) -> pd.DatetimeIndex:
    return pd.date_range(first, last)


def read(store, sites, variables, last) -> np.ndarray:
    """(site, day, 48, variable) float32 from FIRST_DAY to last."""
    d = xr.open_zarr(store, chunks=None).sel(site=list(sites), time=slice(FIRST_DAY, f"{last}T23:30"))
    if not d.indexes["time"].equals(pd.date_range(FIRST_DAY, periods=48 * len(days_of(FIRST_DAY, last)), freq="30min")):
        raise ValueError(f"{store} does not have every half-hour of {FIRST_DAY} .. {last} once and in order")
    out = np.empty((len(sites), d.sizes["time"] // 48, 48, len(variables)), "f4")
    for i, v in enumerate(variables):
        out[..., i] = d[v].values.reshape(len(sites), -1, 48)
    return out


def scale(x, axis) -> tuple[np.ndarray, np.ndarray]:
    """(mean, standard deviation) over the axes, ignoring gaps."""
    x = np.asarray(x, "f8")
    return np.nanmean(x, axis).astype("f4"), np.nanstd(x, axis).astype("f4")


def static(listed, igbp, daily, train) -> tuple[np.ndarray, np.ndarray]:
    """(tower, feature): vegetation class (one-hot over the training towers' classes, else none), latitude, soil, mean weather;
    scaled with the training towers (bool mask); and the numbers that scaled them."""
    cls = np.array([str(k)[:3] for k in igbp])
    names = sorted(set(cls[train]) - {""})
    with xr.open_dataset(SURFDATA) as ds:
        ds = with_organic_carbon_pct(ds)[["pft_frac", "monthly_lai", "sand_pct", "clay_pct", "organic_carbon_pct", "soil_color"]].load()
        soil = [surface_params_at_point("", a, b, dataset=ds) for a, b in zip(listed.lat, listed.lon)]
    x = np.array([[a, abs(a), p.sand_pct, p.clay_pct, p.organic_carbon_pct] for a, p in zip(listed.lat, soil)])
    x = np.concatenate([x, daily[:, days_of(FIRST_DAY, LAST_DAY).year <= max(st_years())].mean(1)], 1)
    m, s = scale(x[train], 0)
    if not (s > 0).all():
        raise ValueError(f"a site feature that is the same at all training towers: standard deviations {s}")
    return np.concatenate([np.nan_to_num((x - m) / s), cls[:, None] == np.array(names)], 1).astype("f4"), np.concatenate([m, s])  # no soil in the map: the mean


def st_years() -> range:
    """The training years of the split."""
    return range(2000, min(json.loads(pathlib.Path(st.SPLITS).read_text())["test_years"]))


def inputs(towers, forcing):
    """(tower table, mask of the training towers, daily (tower, day, 7), now (tower, day, 48, 9), static) scaled on training data, and the
    numbers that scaled them."""
    s, listed = st.load_split(st.SPLITS, st.SITES)
    train = np.isin(listed.site, s["train"])
    x = read(forcing, listed.site, list(WEATHER), LAST_DAY)
    if not np.isfinite(x).all():
        raise ValueError(f"{forcing}: missing weather")
    early = days_of(FIRST_DAY, LAST_DAY).year <= max(st_years())
    daily = x.mean(2)
    fixed, by = static(listed, xr.open_zarr(towers).igbp.sel(site=listed.site.values).values.astype(str), daily, train)
    m, d = scale(x[train][:, early], (0, 1, 2))
    x = (x - m) / d
    dm, dd = scale(daily[train][:, early], (0, 1))
    clock = 2 * np.pi * (np.arange(48) + 0.5) / 48
    now = np.concatenate([x, np.broadcast_to(np.stack([np.sin(clock), np.cos(clock)], 1).astype("f4"), (*x.shape[:3], 2))], -1)
    return listed, train, ((daily - dm) / dd).astype("f4"), now, fixed, np.concatenate([m, d, dm, dd, by]).tolist()


def validation_towers(names, clusters, rng) -> np.ndarray:
    """Mask of a VAL_SHARE of the towers, in whole clusters; a tower of no cluster is its own."""
    groups = [[n for n in c if n in set(names)] for c in clusters]
    groups = [g for g in groups if g] + [[n] for n in names if not any(n in c for c in clusters)]
    chosen = []
    for i in rng.permutation(len(groups)):
        if len(chosen) >= VAL_SHARE * len(names):
            break
        chosen += groups[i]
    return np.isin(names, chosen)


def windows(measured, allowed) -> np.ndarray:
    """(tower, first day) of every window of allowed days (tower, day) with a measured value; measured (tower, day) bool."""
    n = measured.shape[1] - WINDOW + 1
    c, a = (np.cumsum(np.pad(x, ((0, 0), (1, 0))), 1) for x in (measured, ~allowed))
    return np.argwhere((c[:, WINDOW:] - c[:, :n] > 0) & (a[:, WINDOW:] - a[:, :n] == 0))


def past(first_days) -> np.ndarray:
    """(.., HISTORY + WINDOW - 1) indices of the days the LSTM reads for the WINDOW days from first_days; 1999: the same dates of 2000."""
    i = np.asarray(first_days)[..., None] + np.arange(-HISTORY, WINDOW - 1)
    j = i + 365
    return np.where(i < 0, j + (j >= LEAP_DAY), i)


# --- training --------------------------------------------------------------------------------------------------------
def loss(net, daily, now, site, y, hourly):
    """Mean over all (window, variable) with a measurement of the mean squared error over the measured half-hours; on hourly days
    (window, day) the value stored at the full hour stands for both halves."""
    ok, p = jnp.isfinite(y), jax.vmap(net)(daily, now, site)
    p = p.at[:, :, ::2].set(jnp.where(hourly[:, :, None, None], (p[:, :, ::2] + p[:, :, 1::2]) / 2, p[:, :, ::2]))
    e = jnp.where(ok, p - jnp.where(ok, y, 0), 0) ** 2
    n = ok.sum((1, 2))
    return (e.sum((1, 2)) / jnp.maximum(n, 1)).sum() / jnp.maximum((n > 0).sum(), 1)


def train(ckpt, seed: int, steps=STEPS, towers=st.TOWERS, forcing=FORCING) -> dict:
    rng = np.random.default_rng(seed)
    pathlib.Path(f"{ckpt}.json").unlink(missing_ok=True)  # new weights must not stand beside the description of older ones
    listed, is_train, daily, now, fixed, scaling = inputs(towers, forcing)
    names, years = listed.site.values[is_train], st_years()
    daily, now, fixed = daily[is_train], now[is_train], fixed[is_train]
    y = read(towers, names, TARGETS, f"{max(years)}-12-31")  # training towers and years, nothing else
    val = validation_towers(names, json.loads(pathlib.Path(st.SPLITS).read_text())["clusters"], np.random.default_rng(0))  # the same for every seed
    year = days_of(FIRST_DAY, f"{max(years)}-12-31").year.values
    late, hourly = np.isin(year, VAL_YEARS), xr.open_zarr(towers).dt_native_year.sel(site=names, year=year).values == 60
    m, d = scale(y[~val][:, ~late], (0, 1, 2))
    if not (np.isfinite([m, d]).all() and (d > 0).all()):
        raise ValueError(f"a variable without training data, or always the same: mean {m}, standard deviation {d}")
    y, measured = (y - m) / d, np.isfinite(y).any((2, 3))
    fit = windows(measured, ~val[:, None] & ~late)
    check = [windows(measured, a) for a in (val[:, None] & np.ones_like(late), ~val[:, None] & late)]
    check = [c[np.random.default_rng(1).permutation(len(c))[:8 * BATCH]] for c in check]
    by_tower = {i: fit[fit[:, 0] == i, 1] for i in np.unique(fit[:, 0])}
    print(f"{len(by_tower)} towers to fit, {val.sum()} to validate, {len(fit)} windows; {fixed.shape[1]} static inputs, {jax.default_backend()}", flush=True)

    def put(i, k):
        """Batch of the windows that start on day k at tower i."""
        days = k[:, None] + np.arange(WINDOW)
        return [jnp.asarray(a) for a in (daily[i[:, None], past(k)], now[i[:, None], days], fixed[i], y[i[:, None], days], hourly[i[:, None], days])]

    net = Net(fixed.shape[1], jax.random.PRNGKey(seed))
    opt = create_optimizer(TrainingConfig(lr=LEARNING_RATE, total_steps=steps, warmup_steps=steps // 20))
    state = opt.init(eqx.filter(net, eqx.is_array))

    @eqx.filter_jit
    def update(net, state, batch):
        v, g = eqx.filter_value_and_grad(loss)(net, *batch)
        u, state = opt.update(g, state, eqx.filter(net, eqx.is_array))
        return eqx.apply_updates(net, u), state, v
    evaluate = eqx.filter_jit(loss)
    best, history, running, ids = np.inf, [], [], np.array(list(by_tower))
    for step in range(1, steps + 1):
        i = rng.choice(ids, BATCH)
        net, state, v = update(net, state, put(i, np.array([rng.choice(by_tower[a]) for a in i])))
        running.append(v)
        if step % EVERY == 0 or step == steps:
            e = [float(np.mean([evaluate(net, *put(*c[b:b + BATCH].T)) for b in range(0, len(c), BATCH)])) for c in check]
            history.append({"step": step, "fit": float(np.mean(running)), "new_towers": e[0], "new_years": e[1]})
            print(history[-1], flush=True)
            if not np.isfinite(sum(e)):
                raise FloatingPointError(f"validation loss {e} at step {step}")
            if sum(e) < best:
                best = sum(e)
                eqx.tree_serialise_leaves(ckpt, net)
                meta = {"seed": seed, "step": step, "new_towers": e[0], "new_years": e[1], "mean": m.tolist(), "std": d.tolist(), "input_scaling": scaling, "n_static": int(fixed.shape[1]), "validation_towers": names[val].tolist(), "fitted_towers": names[ids].tolist(), "git_sha": bt._git_sha(), "fitted_on": st.fitted_on(towers, st.load_split(st.SPLITS, st.SITES)[0])}
            running = []
    meta["history"] = history
    pathlib.Path(f"{ckpt}.json").write_text(json.dumps(meta))
    return meta


# --- prediction ------------------------------------------------------------------------------------------------------
def predict(out, ckpts, towers=st.TOWERS, forcing=FORCING) -> None:
    listed, _, daily, now, fixed, scaling = inputs(towers, forcing)
    metas = [json.loads(pathlib.Path(f"{c}.json").read_text()) for c in ckpts]
    if None in (on := [m.get("fitted_on") for m in metas]) or any(x != st.fitted_on(towers, st.load_split(st.SPLITS, st.SITES)[0]) for x in on):
        raise ValueError("the runs do not say what they were fitted on, or were fitted on different tower stores or splits than these")
    if not all(np.allclose(m.get("input_scaling", np.nan), scaling, rtol=1e-5, atol=0) for m in metas):
        raise ValueError("the weather or the site features are not those that the runs were trained on, or they do not say: train again")
    nets = [eqx.tree_deserialise_leaves(c, Net(a["n_static"], jax.random.PRNGKey(0))) for c, a in zip(ckpts, metas)]
    run = eqx.filter_jit(lambda net, *x: jax.vmap(net)(*x))
    time = pd.date_range(FIRST_DAY, periods=48 * daily.shape[1], freq="30min")
    st.create_store(out, listed.site.values.astype(str), time, TARGETS, title=f"LandBench tower baseline: LSTM, mean of {len(ckpts)} runs", fitted_on=on[0], runs=json.dumps([{k: a[k] for k in ("seed", "step", "new_towers", "new_years", "git_sha")} for a in metas]))
    g, n = zarr.open_group(out), daily.shape[1]
    starts = np.append(np.arange(0, n - WINDOW, WINDOW), n - WINDOW)  # the last window may overlap the one before, whose days stay
    for i in range(len(listed)):
        x = [jnp.asarray(daily[i][past(starts)]), jnp.asarray(now[i][starts[:, None] + np.arange(WINDOW)]), jnp.asarray(np.broadcast_to(fixed[i], (len(starts), fixed.shape[1])))]
        y = np.mean([np.asarray(run(net, *x)) * np.array(a["std"]) + np.array(a["mean"]) for net, a in zip(nets, metas)], 0)
        z = np.empty((n, 48, len(TARGETS)), "f4")
        for k, b in zip(starts[::-1], y[::-1]):
            z[k:k + WINDOW] = b
        for j, v in enumerate(TARGETS):
            g[v][i] = z[..., j].ravel()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("train")
    q.add_argument("ckpt")
    q.add_argument("--seed", type=int, required=True)
    q.add_argument("--steps", type=int, default=STEPS)
    q = sub.add_parser("predict")
    q.add_argument("out")
    q.add_argument("ckpt", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "train":
        train(a.ckpt, a.seed, a.steps)
    else:
        predict(a.out, a.ckpt)


if __name__ == "__main__":
    main()
