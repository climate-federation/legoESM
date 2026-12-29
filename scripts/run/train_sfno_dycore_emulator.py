#!/usr/bin/env python
"""Train an SFNO to emulate one 3 h step of the dynamical core.

Data: the stores ``scripts/data/remap_fv3_duo_pairs_to_gaussian.py`` writes
(``x`` = state at the start, ``y`` = state after the step, on a Gaussian
grid, NaN where a pressure level has no value).  The grid and the model size
are arguments; nothing here fixes them.

Network input, per cell: the normalised state (missing values filled with
zero, i.e. the channel mean), one validity flag per pressure level, the
surface height and sin/cos latitude.  Output: the normalised state after the
step, as input + correction.

A state channel that is the same constant in every training input carries no
information (the vertical velocity: ERA5 start states have none, so it is
zero in every input and non-zero after the step).  Such a channel is not fed
to the network, the correction is its whole prediction, and it is normalised
with the statistics of the targets (vote author / GLM / codex, 2-1).

Loss: the shared area-weighted squared error, with per-entry weights
``valid(target) * 1 / variance(3 h change of that channel)`` (scaled so the
largest channel weight is one), so every channel's 3 h change counts alike
and no missing value is scored.

Model-level data (``remap ... --native``: no missing values, no level flags)
needs ``--conserve-q-width``: the state the emulator delivers passes through
``conserve_native_totals``, which gives it exactly the input's global air mass,
vapour mass and closed energy, and the angular momentum that the mountains'
torque leaves it.  The loss is on the network's raw output.  With
that step inside the loss, vapour cells predicted below zero (10 % of all, half
of them at some levels) had no gradient, and the delivered vapour error on the
training pairs was larger (median over levels 12.3 against 10.8 % of spread,
width 256, 25 epochs, 20 pairs).

Held-out whole years, by the date of the start (vote author / GLM / codex, 2-1
for the spread): validation 1958, 1978, 1998, 2018; test 1959, 1979, 1999,
2020.  Forecasts from the test years are never read here.

``--extra-data`` adds further directories on the same grid (e.g. starts
shifted by a uniform temperature change), split by the same year rule and
mixed uniformly into the training samples; the normalisation statistics come
from the training samples of ``--data`` only, and the validation loss is also
reported per directory (votes author / codex / GLM recorded in the commit).

``--start-from`` continues from another run's weights.  ``--own-starts`` then trains
on the network's own output, where one that knows only the core's states adds up its
small-scale errors from step to step: the network makes a forecast of its own,
without a gradient through it, and from its end one more step has to reach the
core's state at the end of that step.

Every epoch writes ``epoch_NNNN.eqx`` = (model, optimizer state, epoch): a
full resumable state. With ``--checkpoint-every-steps N``, an atomic rolling
``partial.eqx`` also preserves the exact next batch, permutation, shuffle RNG,
loss history and global optimizer step. Epoch files retain their legacy format.
``run.json`` records the settings, the sample lists and the hashes of the
statistics and of the grid file; ``--resume`` refuses anything that differs.
The first step refuses to train if any trainable leaf has an identically zero
or non-finite gradient.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import equinox as eqx
import numpy as np

VALIDATION_YEARS = (1958, 1978, 1998, 2018)
TEST_YEARS = (1959, 1979, 1999, 2020)
N_STATIC = 3  # surface height, sin(lat), cos(lat)
WIND_SCALARS = ("inputs", "both")
# the settings that say what a network's weights mean
NETWORK = ("embed_dim", "n_blocks", "spectral_weights", "precision", "full_truncation",
           "wind_scalars", "carry_hours", "stages", "linear_guess")
# two stages: highest degree (470 km) at which the forces act in the semi-Lagrangian step
FORCE_DEGREE = 85
# Environment switches that change how the transforms are summed; part of the
# run's identity.
PRECISIONS = ("double", "single")
SH_ENV = ("LEGOESM_SH_GEMM", "LEGOESM_SH_GEMM_BF16", "LEGOESM_SH_CHUNK_SIZE")


def split_stores(data_dir):
    """``{"train": [...], "validation": [...], "test": [...]}`` by start year."""
    out = {"train": [], "validation": [], "test": []}
    for p in sorted(Path(data_dir).glob("*.zarr")):
        year = int(p.name[:4])
        out["validation" if year in VALIDATION_YEARS else
            "test" if year in TEST_YEARS else "train"].append(p)
    return out


def same_grid(a, b):
    """Two ``grid_static.npz`` (paths or opened files) agree in every entry except
    ``source_settings`` (how the samples were generated)."""
    a, b = (np.load(f) if isinstance(f, (str, Path)) else f for f in (a, b))
    return sorted(a.files) == sorted(b.files) and all(
        np.array_equal(a[k], b[k]) for k in a.files if k != "source_settings")


def trained_on(run):
    """Every data directory the run recorded in ``run`` (run.json) has learnt from."""
    return [run["data"], *run.get("extra_data", []), *run.get("own_starts", []),
            *run.get("trained_before_on", [])]


def load_pair(store):
    import xarray as xr
    ds = xr.open_zarr(str(store))
    return ds["x"].values, ds["y"].values


def step_hours(stores):
    """The length [h] of the forecasts in ``stores``, which must be the same in all."""
    import xarray as xr
    hours = {float(xr.open_zarr(str(s)).attrs["hours"]) for s in stores}
    if len(hours) != 1:
        raise ValueError(f"forecasts of different lengths: {sorted(hours)} h")
    return hours.pop()


def load_ahead(store, directories):
    """``(x, y)``: the start of the pair ``store`` and the state its forecast has reached
    at the end of the last of ``directories``.  Each holds a pair of the same name, which
    must start where the one before ends and be as long."""
    import xarray as xr
    first = last = xr.open_zarr(str(store))
    for d in directories:
        then = xr.open_zarr(str(Path(d) / Path(store).name))
        if (then.attrs["hours"], then.attrs.get("lead_hours")) != (
                last.attrs["hours"], last.attrs.get("lead_hours", 0.0) + last.attrs["hours"]):
            raise ValueError(f"{store} is not continued by the pair in {d}")
        last = then
    return first["x"].values, last["y"].values


def own_lengths(seed, epoch, n_own, n_samples, longest):
    """For every training sample of ``epoch`` the number of steps the network takes by
    itself before it: 0 to ``longest`` for the first ``n_own``, none for the others."""
    drawn = np.random.default_rng([seed, epoch, 1]).integers(longest + 1, size=n_samples)
    return np.where(np.arange(n_samples) < n_own, drawn, 0)


def compute_stats(stores, lat_weights):
    """Per channel, over the valid cells of ``stores`` (area weighted): mean and
    std of the input state, of the 3 h change, and of the target state."""
    import jax
    import jax.numpy as jnp
    w = jnp.asarray(np.asarray(lat_weights, dtype=np.float64))[:, None, None]

    @jax.jit
    def moments(x, y):
        x, y = x.astype(jnp.float64), y.astype(jnp.float64)
        out = []
        for a in (x, y - x, y):
            ok = jnp.isfinite(a)
            a = jnp.where(ok, a, 0.0)
            out.append(jnp.stack([(ok * w).sum((0, 1)), (a * w).sum((0, 1)),
                                  (a * a * w).sum((0, 1))]))
        return jnp.stack(out)

    acc = sum(np.asarray(moments(*pair)) for pair in prefetch(load_pair, stores))
    out = {}
    for name, (n, s1, s2) in zip(("", "change_", "target_"), acc):
        out[name + "mean"] = s1 / n
        # a constant channel is exactly zero, not round-off
        out[name + "std"] = np.sqrt(np.maximum(s2 / n - (s1 / n) ** 2, 0.0))
    return out


def constant_inputs(stats):
    """State channels with no spread over the training inputs."""
    return stats["std"] == 0.0


def normalisation(stats):
    """``(mean, std)`` per state channel: the inputs' own, or the targets' for
    a constant input channel."""
    const = constant_inputs(stats)
    return (np.where(const, stats["target_mean"], stats["mean"]),
            np.where(const, stats["target_std"], stats["std"]))


def _degree_scale(grid):
    """``radius / sqrt(l (l + 1))`` of each harmonic, 0 for the mean."""
    import jax.numpy as jnp
    ll = grid.ls * (grid.ls + 1.0)
    return jnp.where(ll > 0, grid.radius / jnp.sqrt(jnp.where(ll > 0, ll, 1.0)), 0.0)


def wind_scalars(grid, u, v):
    """The rotational and the divergent part of the wind ``u, v`` ``(lat, lon,
    level)`` as scalars, then the same of the wind times sin(lat) (its Coriolis
    force): ``(lat, lon, 4 level)``.  They are vorticity and divergence times
    ``radius / sqrt(l (l + 1))``: units and spectrum of the wind.

    The network's filters hold one matrix per degree l; on their own they do
    not take these parts out of the two wind components."""
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_synthesis_3d, vordiv_from_uv_3d
    s = grid.sin_lat[:, None, None]
    vor, div = vordiv_from_uv_3d(grid, *(jnp.concatenate([a, s * a], -1) for a in (u, v)))
    n = u.shape[-1]
    hat = jnp.concatenate([vor[:, :n], div[:, :n], vor[:, n:], div[:, n:]], -1)
    dtype = jnp.result_type(u.dtype, jnp.complex64)
    return sh_synthesis_3d(grid, (_degree_scale(grid)[:, None] * hat).astype(dtype))


def wind_from_scalars(grid, scalars):
    """``(u, v)`` whose rotational and divergent parts, as :func:`wind_scalars`
    gives them, are the two halves of ``scalars`` ``(lat, lon, 2 level)``."""
    from legoesm.grids.gaussian import sh_analysis_3d
    return wind_from_coefficients(grid, sh_analysis_3d(grid, scalars), scalars.dtype)


def wind_from_coefficients(grid, hat, dtype):
    """:func:`wind_from_scalars` of the scalars' spherical coefficients."""
    import jax.numpy as jnp
    from legoesm.grids.gaussian import uv_from_vordiv_3d
    scale = _degree_scale(grid)
    hat = jnp.where(scale > 0, 1.0 / jnp.where(scale > 0, scale, 1.0), 0.0)[:, None] * hat
    parts = uv_from_vordiv_3d(
        grid, *jnp.split(hat.astype(jnp.result_type(dtype, jnp.complex64)), 2, axis=-1))
    return tuple((a / grid.cos_lat[:, None, None]).astype(dtype) for a in parts)


def native_levels(static, dtype):
    from legoesm.grids.vertical import create_hybrid_coordinate
    p_ref = 1e5
    return create_hybrid_coordinate(static["bk"].size - 1, static["ak_pa"] / p_ref, static["bk"],
                                    p_ref, dtype=dtype)


def carried_fields(static, dtype, hours):
    """``(grid, state, change=None) -> (lat, lon, 6 level)``: how temperature, humidity,
    the two wind components and the wind's rotational and divergent part
    (:func:`wind_scalars`) would change if the start's own wind carried them along
    the levels for ``hours``.
    With ``change`` (of every field of ``state``), a first guess: by how much one
    semi-Lagrangian step from the start towards ``state + change`` differs from it.
    Surface pressure in it is kept above half of the start's.

    The network's filters hold one matrix per degree and its other layers act
    point by point: neither moves a pattern by a distance that differs from
    place to place."""
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.semi_lagrangian_gaussian import (
        carried,
        semi_lagrangian_step,
    )
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    levels, seconds = native_levels(static, dtype), 3600.0 * hours
    ground = jnp.asarray(FV3_GRAV * static["surface_height_m"], dtype)

    def fields(grid, state, change=None):
        # in TF32, a GPU's default for these products, the pressure force of the
        # small scales is lost in the rounding of the geopotential
        with jax.default_matmul_precision("highest"):
            if change is None:
                old, new = state, carried(grid, levels, state, seconds)
            else:
                old = {k: state[k] + change[k] for k in ("ps", "t", "q", "u", "v")}
                old["ps"] = jnp.maximum(old["ps"], 0.5 * state["ps"])   # finite for any guess
                new = semi_lagrangian_step(grid, levels, state, old, seconds, ground,
                                           FORCE_DEGREE)
            d = {k: new[k] - old[k] for k in ("t", "q", "u", "v")}
            parts = wind_scalars(grid, d["u"], d["v"])[..., :2 * d["u"].shape[-1]]
        return jnp.concatenate([*d.values(), parts], axis=-1)

    return fields


def rate_fields(static, dtype, hours):
    """``(grid, state, change=None) -> (lat, lon, field)``: changes over ``hours`` at the rate
    of the start, from the hydrostatic equations.  By the vertical motion that the wind
    demands: temperature, surface pressure, humidity and the parts of the wind; by the
    pressure force and the Coriolis term: the parts of the wind.
    With ``change``, a first guess: only temperature and surface pressure, at the mean
    rate of the two ends (:func:`carried_fields` brings the others then)."""
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.semi_lagrangian_gaussian import forces, vertical_motion
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    levels, seconds = native_levels(static, dtype), 3600.0 * hours
    ground = jnp.asarray(FV3_GRAV * static["surface_height_m"], dtype)

    def fields(grid, state, change=None):
        now = vertical_motion(grid, levels, state, seconds)
        if change is not None:
            end = {k: state[k] + change[k] for k in ("ps", "t", "q", "u", "v")}
            end["ps"] = jnp.maximum(end["ps"], 0.5 * state["ps"])
            then = vertical_motion(grid, levels, end, seconds)
            return jnp.concatenate([(now["t"] + then["t"]) / 2.0,
                                    (now["ps"] + then["ps"])[..., None] / 2.0], axis=-1)
        with jax.default_matmul_precision("highest"):       # as in carried_fields
            pushed = forces(grid, levels, state, seconds, ground)
        parts = [wind_scalars(grid, *w)[..., :2 * state["t"].shape[-1]]
                 for w in ((now["u"], now["v"]), pushed)]
        return jnp.concatenate([now["t"], now["ps"][..., None], now["q"], *parts], axis=-1)

    return fields


class LinearGuess(eqx.Module):
    """``(grid, state) -> (lat, lon, 11 level + 1)``: the change by linear fits, see
    ``scripts/run/fit_sfno_linear_guess.py``: of surface pressure, temperature, layer
    height and humidity, of the wind as :func:`wind_scalars`, all in physical units,
    then, unless ``alone``, what :func:`carried_fields` finds for that change (compiled,
    the step that finds it then costs nothing).

    A fit is one real matrix per spherical degree, the same for every zonal wavenumber
    (so it knows no longitude), on scalar fields: the state, surface height, latitude, the
    parts of the wind and the fields it carries, and all of these times sin(lat).  A
    further fit also sees the change by the one before it and what :func:`carried_fields`
    finds for it.  With ``rates`` the inputs also hold :func:`rate_fields`, of the start and
    for a further fit of both ends.  With ``hidden`` they also hold the last hidden fields of a trained
    network, which bring what it has learned beyond the linear part.
    The matrices are given, not trained: the sums cancel to a small rest, which an
    optimizer's steps of equal size in every weight would drown."""
    fits: tuple                             # (degree, output, input)
    mean: object                            # of the first fit's inputs
    scale: object
    fixed: object
    carry: object = eqx.field(static=True)
    hidden: object = None
    alone: bool = eqx.field(static=True, default=False)
    rates: object = eqx.field(static=True, default=None)

    def __init__(self, fits, mean, scale, static, dtype, hours, hidden=None, alone=False,
                 rates=False):
        import jax.numpy as jnp
        self.fits = tuple(jnp.asarray(f, jnp.result_type(dtype, f.dtype)) for f in fits)
        self.mean, self.scale = jnp.asarray(mean, dtype), jnp.asarray(scale, dtype)
        self.fixed = jnp.asarray(fixed_fields(static), dtype)
        self.carry = carried_fields(static, dtype, hours)
        self.hidden, self.alone = hidden, alone
        self.rates = rate_fields(static, dtype, hours) if rates else None

    def __call__(self, grid, state):
        import jax.numpy as jnp
        _, change, later = self.steps(grid, state)
        return change if self.alone else jnp.concatenate([change, later], axis=-1)

    def steps(self, grid, state):
        """``(coefficients of a further fit's inputs, change by the last fit, what carrying
        finds for it)``."""
        import jax
        import jax.numpy as jnp
        from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d
        n, dtype = state["t"].shape[-1], state["t"].dtype

        def scalars(*of):                   # no wind components
            z = self.carry(grid, *of)
            return [z[..., :2 * n], z[..., 4 * n:], *([self.rates(grid, *of)] if self.rates else [])]

        base = jnp.concatenate([
            state["ps"][..., None], state["t"], state["delz"], state["q"], self.fixed,
            wind_scalars(grid, state["u"], state["v"]), *scalars(state)], axis=-1)
        base = jnp.concatenate([jnp.ones_like(base[..., :1]), (base - self.mean) / self.scale], -1)
        base = [base, grid.sin_lat[:, None, None] * base]
        if self.hidden is not None:         # in the products' own precision, as in its training
            base.append(self.hidden(grid, state).astype(dtype))
        change = later = None
        with jax.default_matmul_precision("highest"):
            shown = start = sh_analysis_3d(grid, jnp.concatenate(base, axis=-1))
            for fit in self.fits:
                size = fit.shape[0]
                parts = jnp.zeros((2, size, size, shown.shape[-1]), dtype).at[
                    :, grid.ls, grid.ms].set(jnp.stack([shown.real, shown.imag]))
                parts = jnp.einsum("loi,clmi->clmo", fit, parts)[:, grid.ls, grid.ms]
                hat = parts[0] + 1j * parts[1]
                change = sh_synthesis_3d(grid, hat).astype(dtype)
                ps, t, delz, q, _ = jnp.split(change, [1, 1 + n, 1 + 2 * n, 1 + 3 * n], axis=-1)
                u, v = wind_from_coefficients(grid, hat[:, 1 + 3 * n:], dtype)
                guessed = {"ps": ps[..., 0], "t": t, "delz": delz, "q": q, "u": u, "v": v,
                           "w": jnp.zeros_like(t)}
                later = self.carry(grid, state, guessed)
                shown = jnp.concatenate([start, hat, sh_analysis_3d(
                    grid, jnp.concatenate(scalars(state, guessed), axis=-1))], axis=-1)
        return shown, change, later


def read_linear_guess(path, static, dtype, hours, alone=False):
    with np.load(path) as f:
        settings = json.loads(str(f["settings"]))
        if settings["carry_hours"] != hours:
            raise SystemExit(f"{path}: fits of another forecast length")
        return LinearGuess([f[f"fit_{k + 1}"] for k in range(sum("fit_" in k for k in f.files))],
                           f["mean"], f["scale"], static, dtype, hours,
                           settings.get("network") and TrainedHidden(
                               settings["network"], static, dtype, settings["network_sha256"]), alone,
                           settings.get("rates", False))


class TrainedHidden(eqx.Module):
    """``(grid, state) -> (lat, lon, channel)``: the last hidden fields of the one-stage
    network whose weights are in ``checkpoint`` (an epoch file of this script)."""
    net: eqx.Module
    keep: tuple = eqx.field(static=True)
    normalise: object = eqx.field(static=True)

    def __init__(self, checkpoint, static, dtype, sha256=None):
        checkpoint = Path(checkpoint)
        if sha256 not in (None, network_sha256(checkpoint)):
            raise SystemExit(f"{checkpoint} is not the network these fits were made with")
        run = json.loads((checkpoint.parent / "run.json").read_text())
        stats = dict(np.load(checkpoint.parent / "stats.npz"))
        if run.get("stages", 1) != 1 or run.get("linear_guess") or not run.get("full_truncation"):
            raise SystemExit("a network of one stage with --full-truncation, without a linear guess")
        if not same_grid(Path(run["data"]) / "grid_static.npz", static):
            raise SystemExit(f"{checkpoint} was trained on another grid")
        grid = make_grid(static, run["precision"], True)
        model = eqx.filter_eval_shape(lambda m: m, build(
            run, static["channels"].size, 0, np.flatnonzero(constant_inputs(stats)), grid,
            stats=stats, static=static)[0])
        # the weights come first in the file; what follows is that run's optimizer
        model = cast_precision(eqx.tree_deserialise_leaves(checkpoint, model),
                               "double" if dtype == np.float64 else "single")
        self.net = eqx.tree_at(lambda n: n.decoder, model.net, eqx.nn.Identity())
        self.keep = model.keep
        self.normalise = make_normalise(stats, static, 0, extra_inputs(run, static, dtype))

    def __call__(self, grid, state):
        import jax.numpy as jnp
        x = jnp.concatenate([state["ps"][..., None], *(
            state[k] for k in ("u", "v", "t", "delz", "w", "q"))], axis=-1)
        return self.net(self.normalise(grid, x, x)[0][..., jnp.asarray(self.keep)], grid)


def network_sha256(checkpoint):
    """Of all that makes a trained network: its weights, settings and statistics."""
    of = hashlib.sha256()
    for path in (Path(checkpoint), *(Path(checkpoint).parent / k for k in ("run.json", "stats.npz"))):
        with open(path, "rb") as f:
            of.update(hashlib.file_digest(f, "sha256").digest())
    return of.hexdigest()


def guess_forecast(grid, guess, x):
    """The state after ``x`` by the fits ``guess``, without a vertical wind like every start."""
    import jax.numpy as jnp
    n = (x.shape[-1] - 1) // 6
    change = guess(grid, unpack_native(x.astype(grid.weights.dtype)))
    ps, t, delz, q, wind = jnp.split(
        change[..., :1 + 5 * n], [1, 1 + n, 1 + 2 * n, 1 + 3 * n], axis=-1)
    y = x + jnp.concatenate([ps, *wind_from_scalars(grid, wind), t, delz, 0.0 * t, q], axis=-1)
    return y.at[..., 1 + 4 * n:1 + 5 * n].set(0.0)


def change_coefficients(grid, x, y):
    """``(harmonic, output)``: the change from ``x`` to ``y`` as :class:`LinearGuess` gives it."""
    import jax
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_analysis_3d, vordiv_from_uv_3d
    d = unpack_native((y.astype(jnp.float64) - x.astype(jnp.float64)).astype(grid.weights.dtype))
    with jax.default_matmul_precision("highest"):
        change = sh_analysis_3d(grid, jnp.concatenate(
            [d["ps"][..., None], d["t"], d["delz"], d["q"]], axis=-1))
        wind = jnp.concatenate(vordiv_from_uv_3d(grid, d["u"], d["v"]), axis=-1)
    return jnp.concatenate(
        [change, (_degree_scale(grid)[:, None] * wind).astype(change.dtype)], axis=-1)


def guess_error_variance(grid, guess, stores):
    """``(degree, output)``: variance per coefficient of the error of forecasts by ``guess``."""
    import jax
    import jax.numpy as jnp
    ls, ms = np.asarray(grid.ls), np.asarray(grid.ms)

    @eqx.filter_jit
    def power(grid, guess, x, y):
        hat = change_coefficients(grid, y, guess_forecast(grid, guess, x))
        return jax.ops.segment_sum((jnp.abs(hat) ** 2 * np.where(ms > 0, 2.0, 1.0)[:, None]).astype(
            jnp.float64), ls, int(ls.max()) + 1)

    total = sum(power(grid, guess, jnp.asarray(x), jnp.asarray(y)) for x, y in
                prefetch(load_pair, stores))
    return np.asarray(total) / (len(stores) * (2.0 * np.arange(int(ls.max()) + 1) + 1.0))[:, None]


def random_state(grid, key, deviation):
    """A state of random fields, independent in every field, level and coefficient, whose
    coefficients have the ``deviation`` ``(degree, output)``; no vertical wind."""
    import jax
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_synthesis_3d
    n = (deviation.shape[1] - 1) // 5
    a, b = jax.random.normal(key, (2, grid.ls.size, deviation.shape[1]), deviation.dtype)
    m = (grid.ms > 0)[:, None]
    hat = deviation[grid.ls] * jnp.where(m, (a + 1j * b) / jnp.sqrt(2.0), a)
    ps, t, delz, q, wind = jnp.split(sh_synthesis_3d(grid, hat.astype(
        jnp.result_type(deviation.dtype, jnp.complex64))), [1, 1 + n, 1 + 2 * n, 1 + 3 * n], axis=-1)
    return jnp.concatenate(
        [ps, *wind_from_scalars(grid, wind), t, delz, 0.0 * t, q], axis=-1)


def extra_inputs(run, static, dtype):
    """``{statistics key: (grid, state) -> (lat, lon, channel)}``: the inputs beyond
    the state itself that ``run`` (run.json) asks for.  The grid is an argument
    because its transform tables, as constants of a compiled function, do not fit
    beside the memory that JAX reserves on a GPU."""
    extra = {}
    if run.get("wind_scalars"):
        extra["wind_scalar_std"] = lambda grid, state: wind_scalars(grid, state["u"], state["v"])
    if run.get("carry_hours"):
        extra["carried_std"] = carried_fields(static, dtype, run["carry_hours"])
    if run.get("linear_guess"):
        extra["guess_std"] = read_linear_guess(run["linear_guess"], static, dtype, run["carry_hours"],
                                               alone=not run["n_blocks"])
    return extra


def extra_input_std(stores, grid, extra):
    """``{statistics key: std}``, area-weighted, of each channel over ``stores``."""
    import jax.numpy as jnp

    @eqx.filter_jit                         # the grid holds plain integers: static
    def moments(grid, extra, x):
        w = grid.weights.astype(jnp.float64)[:, None, None]
        state = unpack_native(x.astype(grid.weights.dtype))
        return {k: jnp.stack([(a * w).sum((0, 1)), (a * a * w).sum((0, 1))])
                / (w.sum() * grid.n_lon)
                for k, a in ((k, f(grid, state).astype(jnp.float64)) for k, f in extra.items())}

    all_moments = [moments(grid, extra, load_pair(p)[0]) for p in stores]
    mean = {k: np.mean([np.asarray(m[k]) for m in all_moments], axis=0) for k in extra}
    return {k: np.sqrt(m[1] - m[0] ** 2) for k, m in mean.items()}


def fixed_fields(static):
    """``(lat, lon, 3)``: surface height over its std, sine and cosine of latitude."""
    lat = np.deg2rad(static["lat_deg"])[:, None]
    oro = np.asarray(static["surface_height_m"], dtype=np.float64)
    if not oro.std() > 0.0:
        raise ValueError("surface height is flat or not finite")
    return np.stack(np.broadcast_arrays(oro / oro.std(), np.sin(lat), np.cos(lat)), axis=-1)


def make_normalise(stats, static, n_plev, extra=None):
    """``(grid, x, y) -> (network input, target, loss weights)`` of physical states,
    see :func:`make_features`; ``x`` may be a result of the network itself."""
    import jax.numpy as jnp
    const = constant_inputs(stats)
    mean, std = normalisation(stats)
    for key, v in (("std", std), ("change_std", stats["change_std"])):
        bad = np.flatnonzero(~(np.isfinite(v) & (v > 0.0)))
        if bad.size:
            raise ValueError(f"{key} is not positive and finite for channels {bad.tolist()}")
    cw = (std / stats["change_std"]) ** 2
    cw = (cw / cw.max()).astype(np.float32)
    fixed = fixed_fields(static).astype(np.float32)

    @eqx.filter_jit                         # the grid holds plain integers: static
    def with_extra(grid, extra, x, y):
        valid_y = jnp.isfinite(y)
        xn = jnp.where(jnp.isfinite(x) & ~const, (x.astype(jnp.float64) - mean) / std,
                       0.0).astype(jnp.float32)
        yn = jnp.where(valid_y, (y.astype(jnp.float64) - mean) / std, 0.0).astype(jnp.float32)
        # level validity: the temperature channels (u, v, w, q have the same
        # pattern; z is valid wherever they are, and slightly further down)
        flags = jnp.isfinite(x[..., 1 + n_plev:1 + 2 * n_plev]).astype(jnp.float32)
        more = []
        if extra:
            state = unpack_native(x.astype(grid.weights.dtype))
            more = [(f(grid, state) / stats[k]).astype(jnp.float32) for k, f in extra]
        return jnp.concatenate([xn, flags, fixed, *more], axis=-1), yn, valid_y * cw

    # a tuple: a dict would come back from jit in the order of its names
    return lambda grid, x, y: with_extra(grid, tuple((extra or {}).items()), x, y)


def make_features(stats, static, n_plev, extra=None, grid=None, hold=False):
    """``(x, y) -> (network input, target, loss weights)``, all fp32, computed
    on the device (in numpy it took ten times the training step).
    The input keeps every state channel (zeros for the constant ones, see
    :class:`Emulator`), then the level flags, the fixed fields and the
    :func:`extra_inputs` on ``grid`` over their std.  ``hold``: the constant
    channels may have other values in ``x``; the input is the same."""
    const = constant_inputs(stats)
    normalise = make_normalise(stats, static, n_plev, extra)

    def features(x, y):
        held = x[..., const]                # not shown to the network: must really be constant
        if not hold and np.any(
                np.isfinite(held) & (held != stats["mean"][const].astype(x.dtype))):
            raise ValueError("an input channel constant over the training statistics varies here")
        return normalise(grid if extra else None, x, y)

    return features


class NoNetwork(eqx.Module):
    """In the network's place where linear fits alone make the forecast: adds nothing.
    The vertical wind, which the fits leave out, then gets its mean change."""
    out_channels: int = eqx.field(static=True)

    def __call__(self, x, grid):
        import jax.numpy as jnp
        return jnp.zeros((*x.shape[:2], self.out_channels), x.dtype)


class Emulator(eqx.Module):
    """``state + network(the input channels in ``keep``)``: the constant state
    channels are not shown to the network and get the correction alone.
    With ``wind_std`` the network's last channels are wind scalars, and the wind
    they stand for is added to the change of ``u`` and ``v``.
    With ``guess_scale`` the change by :class:`LinearGuess`, which the input holds from
    channel ``guess_at`` on, times these scales is added to the network's output.
    With ``second`` that change is a first guess.  It joins the input of a second
    network, whose output corrects it, with what ``later`` (:func:`carried_fields`)
    finds there; with ``guess`` the result is ``(state, first guess)`` as the
    networks give them, for the training loss.
    Otherwise, given ``start``, the input state in physical units, the result is the
    delivered state: ``project`` (:func:`make_projection`) is applied last."""
    net: eqx.Module
    keep: tuple = eqx.field(static=True)
    n_state: int = eqx.field(static=True)
    project: object = eqx.field(static=True, default=None)
    wind_std: tuple = eqx.field(static=True, default=())  # scalars (2 level), then u, v (2 level)
    second: eqx.Module = None
    later: object = eqx.field(static=True, default=None)
    scales: tuple = eqx.field(static=True, default=())    # state mean, state std, std of ``later``
    guess_scale: tuple = eqx.field(static=True, default=())
    guess_at: int = eqx.field(static=True, default=0)

    def __call__(self, x, grid, start=None, guess=False):
        import jax.numpy as jnp
        shown = x[..., jnp.asarray(self.keep)]
        out = self.net(shown, grid)
        if self.guess_scale:                # ps, t, delz, q and the two parts of the wind
            scale = jnp.asarray(self.guess_scale, out.dtype)
            n = (scale.size - 1) // 5
            at = np.r_[0, 1 + 2 * n:1 + 4 * n, 1 + 5 * n:1 + 6 * n, self.n_state:self.n_state + 2 * n]
            out = out.at[..., at].add(x[..., self.guess_at:self.guess_at + 1 + 5 * n] * scale)
        first = change = self.change(out, grid)
        if self.second is not None:
            mean, std, later_std = (jnp.asarray(a, x.dtype) for a in self.scales)
            later = eqx.filter_checkpoint(self.later)(
                grid, unpack_native(x[..., :self.n_state] * std + mean), unpack_native(change * std))
            change = change + self.change(self.second(
                jnp.concatenate([shown, change, later / later_std], axis=-1), grid), grid)
        y = x[..., :self.n_state] + change
        if guess:
            return y, x[..., :self.n_state] + first
        return y if start is None else self.project(y, start)

    def change(self, out, grid):
        """A network's output as the change of the state channels."""
        import jax.numpy as jnp
        if not self.wind_std:
            return out
        std = jnp.asarray(self.wind_std, out.dtype)
        n = std.size // 4
        wind = jnp.concatenate(wind_from_scalars(
            grid, out[..., self.n_state:] * std[:2 * n]), axis=-1) / std[2 * n:]
        return out[..., :self.n_state].at[..., 1:1 + 2 * n].add(wind)


def unpack_native(state):
    """``(lat, lon, channel)`` in the order of the native stores -> fields."""
    import jax.numpy as jnp
    parts = jnp.split(state[..., 1:], 6, axis=-1)
    return {"ps": state[..., 0], **dict(zip(("u", "v", "t", "delz", "w", "q"), parts))}


def native_geometry(static):
    """``phis, ak, bk, area, lat`` for :func:`native_totals`, in fp64 whatever the run's precision."""
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    grid = make_grid(static, "double")
    return (FV3_GRAV * np.asarray(static["surface_height_m"], dtype=np.float64), static["ak_pa"],
            static["bk"], np.asarray(grid.grid_area), np.asarray(grid.lat))


def make_projection(static, stats, q_width, hours):
    """``(y, start) -> y`` in normalised units and fp64 (casting it down breaks
    the closure), with the global air mass, vapour mass and closed energy of
    ``start``, the input state in physical units, and its angular momentum
    changed by the mountains' torque over the step of ``hours``."""
    import jax.numpy as jnp
    from legoesm.grids.neural_conservation import conserve_native_totals, native_totals
    mean, std = normalisation(stats)
    geometry = native_geometry(static)

    def project(y, start):
        fixed = conserve_native_totals(
            unpack_native(y.astype(jnp.float64) * std + mean),
            native_totals(unpack_native(start), *geometry), *geometry, q_width=q_width,
            seconds=3600.0 * hours)
        out = jnp.concatenate([fixed["ps"][..., None]] + [
            fixed[k] for k in ("u", "v", "t", "delz", "w", "q")], axis=-1)
        return (out - mean) / std

    return project


def prefetch(make, items, depth=4):
    """``make(item)`` in order, the next ``depth`` made in background threads
    (an error surfaces at its own item)."""
    with ThreadPoolExecutor(depth) as pool:
        ahead = deque()
        for item in items:
            ahead.append(pool.submit(make, item))
            if len(ahead) > depth:
                yield ahead.popleft().result()
        while ahead:
            yield ahead.popleft().result()


def named_leaves(tree):
    import jax
    return {jax.tree_util.keystr(p): v
            for p, v in jax.tree.leaves_with_path(eqx.filter(tree, eqx.is_array))}


def make_grid(static, precision, full_truncation=False):
    """The data's Gaussian grid with transforms in ``precision``; with
    ``full_truncation`` at the highest degree its latitudes carry (n_lat - 1)
    instead of the data's dealiased ``n_max``: the same cells, finer filters."""
    import jax.numpy as jnp
    from legoesm.grids.gaussian import create_gaussian_grid
    n_max, rule = int(static["n_max"]), str(static["dealiasing"])
    if full_truncation:
        n_max, rule = static["lat_deg"].size - 1, "linear"
    return create_gaussian_grid(
        n_max, dealiasing=rule,
        run_dtype={"double": jnp.float64, "single": jnp.float32}[precision])


def cast_precision(tree, precision):
    """Every floating-point array leaf of ``tree`` in ``precision``."""
    import jax
    import jax.numpy as jnp
    dtype = {"double": jnp.float64, "single": jnp.float32}[precision]
    return jax.tree.map(
        lambda a: a.astype(dtype)
        if eqx.is_array(a) and jnp.issubdtype(a.dtype, jnp.floating) else a, tree)


def build(run, n_state, n_plev, const, grid, project=None, stats=None, static=None):
    """``(model, optimizer)`` of the run recorded in ``run`` (run.json), the
    model in the run's precision; ``const`` = indices of the constant input
    state channels.  ``grid`` must be in the same precision.  With
    ``grad_clip_norm`` in ``run``, the first element of the optimizer state is
    the last gradient's global norm before the cap.  ``stats`` is needed for a
    run with wind scalars, and ``static`` (the grid file) for two stages, which
    share the blocks."""
    import jax
    import jax.numpy as jnp
    import optax
    from legoesm.ml.sfno import SFNO, SFNOConfig
    from legoesm.ml.training import TrainingConfig, create_optimizer
    drop = set(np.asarray(const).tolist())
    n_lev = (n_state - 1) // 6
    n_extra = 4 * n_lev * bool(run.get("wind_scalars")) + 6 * n_lev * bool(run.get("carry_hours"))
    guess_at = n_state + n_plev + N_STATIC + n_extra
    if run.get("linear_guess"):
        n_extra += 1 + (11 if run["n_blocks"] else 5) * n_lev
    keep = tuple(i for i in range(n_state + n_plev + N_STATIC + n_extra) if i not in drop)
    wind_std = ()
    if run.get("wind_scalars") == "both":
        wind_std = tuple(np.concatenate([stats["wind_scalar_std"][:2 * n_lev],
                                         normalisation(stats)[1][1:1 + 2 * n_lev]]).tolist())
    stages = run.get("stages", 1)
    config = SFNOConfig(in_channels=len(keep), out_channels=n_state + len(wind_std) // 2,
                        embed_dim=run["embed_dim"], n_blocks=run["n_blocks"] // stages,
                        mlp_expansion=4, residual_prediction=False,   # added in Emulator
                        gradient_checkpoint=run.get("gradient_checkpoint", False), dropout=0.0,
                        spectral_weights=run["spectral_weights"])
    steps_per_epoch = -(-len(run["train"]) // run["batch_size"])
    tconf = TrainingConfig(warmup_steps=run["warmup_steps"],
                           total_steps=run["epochs"] * steps_per_epoch)
    if run.get("learning_rate"):
        tconf = tconf._replace(lr=run["learning_rate"])
    cap = run.get("grad_clip_norm")
    if cap is not None:
        tconf = tconf._replace(grad_clip_norm=cap)
    print(f"[CONFIG] {config} {tconf} grid {grid.n_lat}x{grid.n_lon} "
          f"batch {run['batch_size']} seed {run['seed']} precision {run['precision']}",
          flush=True)
    # same initial weights in either precision (drawn in double, then cast)
    net, more = (SFNO(config, grid, key=jax.random.PRNGKey(run["seed"])) if config.n_blocks
                 else NoNetwork(config.out_channels)), {}
    if stages == 2:
        # a small first guess: the step towards a random one would be far out of range
        net = eqx.tree_at(lambda m: (m.decoder.weight, m.decoder.bias), net,
                          (0.01 * net.decoder.weight, 0.01 * net.decoder.bias))
        config = config._replace(in_channels=len(keep) + n_state + 6 * n_lev)
        print(f"[CONFIG] second stage {config}", flush=True)
        more = dict(second=SFNO(config, grid, key=jax.random.PRNGKey(run["seed"] + 1)),
                    later=carried_fields(static, grid.weights.dtype, run["carry_hours"]),
                    scales=tuple(tuple(np.asarray(a, np.float64).tolist())
                                 for a in (*normalisation(stats), stats["carried_std"])))
    if run.get("linear_guess"):
        std = normalisation(stats)[1]
        std = np.r_[std[0], std[1 + 2 * n_lev:1 + 4 * n_lev], std[1 + 5 * n_lev:], wind_std[:2 * n_lev]]
        more.update(guess_scale=tuple((stats["guess_std"][:1 + 5 * n_lev] / std).tolist()),
                    guess_at=guess_at)
    model = Emulator(net, keep, n_state, project, wind_std, **more)
    optimizer = create_optimizer(tconf)
    if cap is not None:
        optimizer = optax.chain(optax.GradientTransformation(
            lambda params: jnp.zeros((), jnp.float32),
            lambda grads, state, params=None: (
                grads, optax.global_norm(grads).astype(jnp.float32))), optimizer)
    return cast_precision(model, run["precision"]), optimizer


def require_finite(tree, what):
    """Every element of every leaf, not one per leaf."""
    import jax.numpy as jnp
    bad = [k for k, v in named_leaves(tree).items() if not bool(jnp.all(jnp.isfinite(v)))]
    if bad:
        raise SystemExit(f"non-finite {what}: {bad}")


def epoch_order(seed, epoch, n):
    """Existing PCG64 shuffle and its state immediately after permutation."""
    rng = np.random.default_rng([seed, epoch])
    order = rng.permutation(n)
    state = json.dumps(rng.bit_generator.state, sort_keys=True).encode()
    # Fixed shape permits an Equinox reload template independent of RNG values.
    return order, np.frombuffer(state.ljust(512, b"\0"), dtype=np.uint8).copy()


def progress_template(run):
    """Array-only rolling state; optimizer includes Adam and schedule counters.

    There is no stochastic forward RNG: build fixes dropout=0. Seed/epoch
    generate the next epoch's shuffle; the current exact permutation and PCG64
    state are both retained and checked, including the NumPy version in run.json.
    """
    n = len(run["train"])
    return {"version": np.asarray(1), "epoch": np.asarray(0),
            "next_sample": np.asarray(0), "global_step": np.asarray(0),
            "order": np.zeros(n, dtype=np.int64),
            "rng_state": np.zeros(512, dtype=np.uint8),
            "losses": np.zeros(-(-n // run["batch_size"]), dtype=np.float64),
            "run_hash": np.frombuffer(hashlib.sha256(
                json.dumps(run, sort_keys=True).encode()).digest(), dtype=np.uint8).copy()}


def validate_progress(p, run):
    """Refuse inconsistent progress instead of silently restarting an epoch."""
    n, bs = len(run["train"]), run["batch_size"]
    e, s, g = (int(p[k]) for k in ("epoch", "next_sample", "global_step"))
    template = progress_template(run)
    if (int(p["version"]) != 1 or not 0 <= e < run["epochs"]
            or not 0 < s <= n or (s != n and s % bs)
            or g != e * len(p["losses"]) + -(-s // bs)
            or not np.array_equal(p["run_hash"], template["run_hash"])):
        raise SystemExit("--resume: invalid partial identity/position/step")
    order, state = epoch_order(run["seed"], e, n)
    if not (np.array_equal(p["order"], order) and np.array_equal(p["rng_state"], state)):
        raise SystemExit("--resume: partial data order/RNG differs")
    if not np.all(np.isfinite(p["losses"][: -(-s // bs)])):
        raise SystemExit("--resume: partial losses are non-finite")


def record_epoch(out, row):
    """Publish metrics before the epoch state; replay replaces unfinished rows."""
    path = out / "metrics.jsonl"
    rows = ([json.loads(line) for line in path.read_text().splitlines()]
            if path.exists() else [])
    rows = [r for r in rows if r["epoch"] < row["epoch"]] + [row]
    tmp = path.with_suffix(".jsonl.tmp")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, path)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", required=True, help="directory of remapped stores")
    ap.add_argument("--extra-data", nargs="*", required=True,
                    help="further directories of stores on the same grid (none: pass the flag empty)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--embed-dim", type=int, required=True)
    ap.add_argument("--n-blocks", type=int, required=True)
    ap.add_argument("--spectral-weights", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch-size", type=int, required=True)
    ap.add_argument("--warmup-steps", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--precision", required=True, choices=PRECISIONS,
                    help="precision of the whole network (weights, transforms, loss)")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the latest epoch or atomic partial state")
    ap.add_argument("--checkpoint-every-steps", type=int, default=0,
                    help="atomic partial checkpoint cadence; 0 = epoch files only")
    ap.add_argument("--stats-data", default=None,
                    help="normalise with the training samples of this directory (same grid) "
                    "instead of --data's; the statistics also weight the loss")
    ap.add_argument("--keep-checkpoints", type=int, default=0,
                    help="delete all but the newest N epoch files after each save; 0 = keep all")
    ap.add_argument("--grad-clip-norm", type=float, default=None,
                    help="cap on the gradient's global norm (absent: the optimizer's "
                    "default); every update that reaches it is logged")
    ap.add_argument("--conserve-q-width", type=float, default=None,
                    help="model-level data only, required there and recorded for the scorer: "
                    "width [kg/kg] of the positivity of vapour in the conservation step")
    ap.add_argument("--wind-scalars", choices=WIND_SCALARS, default=None,
                    help="model-level data only: show the network the rotational and divergent "
                    "parts of the wind and of its Coriolis force; 'both' also lets it change "
                    "the wind through them")
    ap.add_argument("--carry-hours", type=float, default=None,
                    help="model-level data only: show the network how the start would change if its "
                    "own wind carried it along the levels for this long: the data's forecast length")
    ap.add_argument("--stages", type=int, choices=(1, 2), default=1,
                    help="2: half of the blocks make a first guess, the other half corrects it and "
                    "also sees a semi-Lagrangian step towards it (needs --carry-hours); the training "
                    "loss is the sum of both errors, the validation loss the final one")
    ap.add_argument("--linear-guess", default=None, metavar="NPZ",
                    help="linear fits of the change (fit_sfno_linear_guess.py): the network sees their "
                    "result and corrects it (needs --carry-hours, --wind-scalars both and one stage). "
                    "With --n-blocks 0 there is no network and nothing to train: the fits alone")
    ap.add_argument("--start-noise", type=float, default=None, metavar="F",
                    help="with --linear-guess: every training start gets random fields, independent in "
                    "each field, level and coefficient, of up to F times the variance of the guess's "
                    "error (their size drawn anew from 0 to its root); its end stays: errors shrink")
    ap.add_argument("--hold-constant-inputs", action="store_true",
                    help="the data also hold starts the core has already run: there the state "
                    "channels that are constant over the statistics (the vertical wind of ERA5 "
                    "starts) vary, and the network gets them as constant, as on its own output")
    ap.add_argument("--start-from", default=None, metavar="CHECKPOINT",
                    help="epoch file of another run: its weights and statistics to start with, "
                    "the same network settings, a new optimizer and schedule")
    ap.add_argument("--learning-rate", type=float, default=None,
                    help="peak learning rate, instead of the default")
    ap.add_argument("--own-starts", nargs="+", default=None, metavar="DIR",
                    help="with --start-from: a pair of --data starts from the network's own forecast "
                    "from there, 0 to as many steps long as directories are given (drawn anew in "
                    "every epoch, no gradient through them), and ends at the core's state one step "
                    "later: after no own steps the pair's own end, after n the end of the pair of "
                    "the same name in the n-th DIR, each of which continues the pairs of the one "
                    "before")
    ap.add_argument("--full-truncation", action="store_true",
                    help="spectral filters up to degree n_lat - 1 instead of the data's "
                    "dealiased truncation")
    ap.add_argument("--gradient-checkpoint", action="store_true",
                    help="recompute each block in the backward pass (less memory, slower)")
    args = ap.parse_args(argv)
    if (min(args.checkpoint_every_steps, args.keep_checkpoints) < 0
            or args.batch_size <= 0 or args.epochs <= 0):
        ap.error("checkpoint cadence and count must be >=0; batch size and epochs must be >0")
    if args.grad_clip_norm is not None and not 0.0 < args.grad_clip_norm < np.inf:
        ap.error("--grad-clip-norm must be positive and finite")
    if args.learning_rate is not None and not 0.0 < args.learning_rate < np.inf:
        ap.error("--learning-rate must be positive and finite")
    if args.start_from and args.stats_data:
        ap.error("--start-from brings its own statistics: no --stats-data")
    if args.own_starts:
        if not args.start_from:
            ap.error("--own-starts needs --start-from: an untrained network's result is no start")
        args.hold_constant_inputs = True    # what the core has run has a vertical wind

    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from legoesm.ml.loss import area_weighted_mse
    from legoesm.ml.training import load_checkpoint, make_train_step, save_checkpoint
    from legoesm.training.inert_params import assert_no_inert

    data, out = Path(args.data), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    static = np.load(data / "grid_static.npz")
    grid = make_grid(static, args.precision, args.full_truncation)
    n_plev, n_state = static["plev_pa"].size, static["channels"].size
    if ("ak_pa" in static.files) != (args.conserve_q_width is not None):
        raise SystemExit("--conserve-q-width goes with model-level data, and only with it")
    if args.conserve_q_width is not None and not 0.0 < args.conserve_q_width < np.inf:
        raise SystemExit("--conserve-q-width must be positive and finite")
    if args.wind_scalars or args.carry_hours is not None:
        if "ak_pa" not in static.files:
            raise SystemExit("--wind-scalars and --carry-hours need model-level data")
        if not np.allclose(np.sin(np.deg2rad(static["lat_deg"])), grid.sin_lat, atol=1e-5):
            raise SystemExit("--wind-scalars, --carry-hours: the data's rows do not run as the grid's")
    if args.stages == 2 and (args.carry_hours is None or args.n_blocks % 2):
        raise SystemExit("--stages 2 needs --carry-hours and an even --n-blocks")
    if args.linear_guess:
        if args.carry_hours is None or args.wind_scalars != "both" or args.stages != 1:
            raise SystemExit("--linear-guess needs --carry-hours, --wind-scalars both and one stage")
        args.linear_guess = str(Path(args.linear_guess).resolve())
    if not args.n_blocks and (not args.linear_guess or args.epochs != 1 or args.start_from):
        raise SystemExit("--n-blocks 0, no network: needs --linear-guess, and --epochs 1 to validate")
    if args.start_noise is not None and not (args.linear_guess and 0.0 < args.start_noise < np.inf):
        raise SystemExit("--start-noise must be positive and needs --linear-guess")
    extra = extra_inputs(vars(args), static, grid.weights.dtype)
    dirs = [data, *map(Path, args.extra_data)]
    if len({d.resolve() for d in dirs}) != len(dirs):
        raise SystemExit("a data directory is given twice")
    for d in dirs[1:]:
        if not same_grid(d / "grid_static.npz", data / "grid_static.npz"):
            raise SystemExit(f"{d} is not on the grid of {data}")
    if args.stats_data:
        stats_data = Path(args.stats_data)
        if not same_grid(stats_data / "grid_static.npz", data / "grid_static.npz"):
            raise SystemExit(f"{stats_data} is not on the grid of {data}")
        if not split_stores(stats_data)["train"]:
            raise SystemExit(f"no training samples in {stats_data}")
        args.stats_data = str(stats_data.resolve())
    split = {d: split_stores(d) for d in dirs}
    train = [p for d in dirs for p in split[d]["train"]]
    if args.carry_hours is not None and step_hours(train) != args.carry_hours:
        raise SystemExit(f"--carry-hours {args.carry_hours}: the data's forecasts are "
                         f"{step_hours(train)} h")
    if args.start_from:
        args.start_from = str(Path(args.start_from).resolve())
    if args.own_starts:
        args.own_starts = [str(Path(d).resolve()) for d in args.own_starts]
        if "ak_pa" not in static.files or not all(
                same_grid(Path(d) / "grid_static.npz", data / "grid_static.npz")
                for d in args.own_starts):
            raise SystemExit("--own-starts: for model-level data, on the same grid")
        lacking = [f"{d}/{p.name}" for d in args.own_starts for p in split[data]["train"]
                   if not (Path(d) / p.name).exists()]
        if lacking:
            raise SystemExit(f"--own-starts: {len(lacking)} pairs are missing: {lacking[:3]}")
    val = [p for d in dirs for p in split[d]["validation"]]
    for d in dirs:
        if not split[d]["train"]:
            raise SystemExit(f"no training samples in {d}")
    for d in dirs:
        print(f"[SPLIT] {d}: train {len(split[d]['train'])} validation "
              f"{len(split[d]['validation'])} test {len(split[d]['test'])} (not read)", flush=True)

    # run.json is the run's identity: settings, sample lists, statistics.  A
    # resume must match it exactly (the schedule length, the shuffling and the
    # normalisation all follow from it).
    stats_file, run_file = out / "stats.npz", out / "run.json"
    saved = sorted(out.glob("epoch_*.eqx"))
    partial = out / "partial.eqx"
    if not args.resume:
        if saved or partial.exists() or run_file.exists():
            raise SystemExit(f"{out} holds a run; pass --resume or use a new directory")
        if args.start_from:
            stats_file.write_bytes((Path(args.start_from).parent / "stats.npz").read_bytes())
        else:
            sample = split_stores(stats_data)["train"] if args.stats_data else split[data]["train"]
            computed = compute_stats(sample, grid.weights)
            if extra:                       # scales, not statistics the loss uses
                computed.update(extra_input_std(sample[:16], grid, extra))
            np.savez(stats_file, **computed)
    elif not ((saved or partial.exists()) and run_file.exists() and stats_file.exists()):
        raise SystemExit(f"--resume: no complete run (checkpoint, run.json, stats.npz) in {out}")
    run = {**{k: v for k, v in vars(args).items()
              if k not in ("resume", "keep_checkpoints") and (
                  k not in ("checkpoint_every_steps", "conserve_q_width", "stats_data",
                            "gradient_checkpoint", "full_truncation", "grad_clip_norm",
                            "wind_scalars", "carry_hours", "hold_constant_inputs",
                            "start_from", "learning_rate", "own_starts",
                            "linear_guess", "start_noise") or v)
              if (k, v) != ("stages", 1)},
           # resolved, so a scorer elsewhere recognises the directories trained on
           "data": str(data.resolve()), "extra_data": [str(d.resolve()) for d in dirs[1:]],
           "train": [str(p.resolve()) for p in train], "validation": [str(p.resolve()) for p in val],
           "sh_env": {k: os.environ.get(k, "") for k in SH_ENV},
           "stats_sha256": hashlib.sha256(stats_file.read_bytes()).hexdigest(),
           "grid_static_sha256": hashlib.sha256(
               (data / "grid_static.npz").read_bytes()).hexdigest()}
    if args.linear_guess:
        run["linear_guess_sha256"] = hashlib.sha256(Path(args.linear_guess).read_bytes()).hexdigest()
    if args.conserve_q_width is not None:
        run["loss_on"] = "raw output"       # refuses to resume a run trained through the step
    if args.checkpoint_every_steps:
        run["shuffle_numpy_version"] = np.__version__
    if run["sh_env"]["LEGOESM_SH_GEMM_BF16"] not in ("", "0"):
        raise SystemExit("LEGOESM_SH_GEMM_BF16 is for inference only; unset it to train")
    if args.start_from and args.resume:     # that run may be gone by now
        run["trained_before_on"] = json.loads(run_file.read_text()).get("trained_before_on")
    elif args.start_from:
        origin = json.loads((Path(args.start_from).parent / "run.json").read_text())
        differ = [k for k in NETWORK if run.get(k) != origin.get(k)]
        if not same_grid(Path(origin["data"]) / "grid_static.npz", data / "grid_static.npz"):
            differ.append("grid or channels")
        if differ:
            raise SystemExit(f"--start-from: another network, {differ} differ")
        run["trained_before_on"] = trained_on(origin)
    if args.resume:
        if json.loads(run_file.read_text()) != run:
            raise SystemExit(f"--resume: settings, samples or statistics differ from {run_file}")
    else:
        run_file.write_text(json.dumps(run, indent=1))
    stats = dict(np.load(stats_file))
    features = make_features(stats, static, n_plev, extra, grid, args.hold_constant_inputs)
    const = np.flatnonzero(constant_inputs(stats))
    print(f"[INPUT] constant over the statistics' inputs, not fed to the network: "
          f"{[str(static['channels'][i]) for i in const]}", flush=True)

    def batch(pairs):
        return tuple(jnp.stack(c) for c in zip(*(features(*p) for p in pairs)))

    def shapes(tree):
        return jax.tree.map(lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype)
                            if eqx.is_array(v) else v, tree)

    model, optimizer = build(run, n_state, n_plev, const, grid, stats=stats, static=static)
    # the grid is an argument: as a closure its tables would be constants of each
    # compiled program, which the GPU loads outside the memory JAX reserves
    def loss_of(m, grid, x, y, w):
        return area_weighted_mse(jax.vmap(lambda v: m(v, grid))(x), y, grid.weights, w)

    def trained_loss(m, grid, x, y, w):     # with two stages the first guess is a forecast too
        ends = jax.vmap(lambda v: m(v, grid, guess=True))(x)
        return sum(area_weighted_mse(p, y, grid.weights, w) for p in ends[:args.stages])

    if args.own_starts:
        mean, std = normalisation(stats)
        normalise = make_normalise(stats, static, n_plev, extra)
        project = make_projection(static, stats, args.conserve_q_width, step_hours(train))

        @eqx.filter_jit
        def ahead(m, grid, x):              # one step of a forecast: the delivered state
            return project(m(normalise(grid, x, x)[0], grid), x) * std + mean

        def from_own(m, samples):
            """``[(start, target)]`` of ``(x, target, number of its own steps from x)``.  The
            starts are kept as the stores hold them: fp32, and off the device, whose memory
            the update needs."""
            made = []
            for x, y, n in samples:
                for _ in range(n):
                    x = ahead(m, grid, jnp.asarray(x, jnp.float64))
                made.append((np.asarray(x, np.float32), y))
            return made

    if args.start_noise:
        some = [train[i] for i in np.random.default_rng(args.seed).permutation(len(train))[:40]]
        deviation = jnp.asarray(np.sqrt(args.start_noise * guess_error_variance(
            grid, extra["guess_std"], some)), grid.weights.dtype)

        @eqx.filter_jit
        def disturbed(grid, x, key):
            size, fields = jax.random.split(key)
            return x + (jax.random.uniform(size) * random_state(
                grid, fields, deviation)).astype(x.dtype)

    if args.start_from and not args.resume:
        template = shapes(model)
        del model                           # as below: no second copy on the device
        # the weights come first in the file; what follows is that run's optimizer
        model = eqx.tree_deserialise_leaves(args.start_from, template)
        print(f"[START] weights of {args.start_from}", flush=True)
    if not args.resume and args.n_blocks:   # before the optimizer state takes its memory
        order = np.random.default_rng([args.seed, 0]).permutation(len(train))
        # compiled: op by op it holds far more memory
        grads = eqx.filter_jit(eqx.filter_grad(trained_loss))(
            model, grid, *batch([load_pair(train[i]) for i in order[:args.batch_size]]))
        assert_no_inert(named_leaves(grads))
        require_finite(grads, "gradient at step one")
        print(f"[GRADCHECK] {len(named_leaves(grads))} trainable leaves, "
              "all with non-zero finite gradient", flush=True)
        del grads

    opt_state = optimizer.init(eqx.filter(model, eqx.is_array))
    first, progress = 0, None
    if args.resume:
        # Shapes only: a second copy of the state on the device, even if freed,
        # fragments its memory and the medium model's step no longer fits.
        template = shapes((model, opt_state))
        del model, opt_state
        first = int(saved[-1].stem.removeprefix("epoch_")) + 1 if saved else 0
        if partial.exists():
            state = load_checkpoint((*template, progress_template(run)), partial)
            validate_progress(state[2], run)
            if int(state[2]["epoch"]) > first:
                raise SystemExit("--resume: partial skips an unpublished epoch")
            if int(state[2]["epoch"]) == first:
                model, opt_state, progress = state
                print(f"[RESUME] partial epoch {first} next sample "
                      f"{int(progress['next_sample'])}", flush=True)
            del state                       # stale: freed before the epoch file is read
        if progress is None:
            model, opt_state, done = load_checkpoint((*template, jnp.asarray(0)), saved[-1])
            if int(done) + 1 != first:
                raise SystemExit(f"--resume: {saved[-1]} holds epoch {int(done)}")
            print(f"[RESUME] {saved[-1].name}", flush=True)

    step = make_train_step(optimizer, grid, trained_loss)
    validate = eqx.filter_jit(loss_of)
    for epoch in range(first, args.epochs):
        tic = time.perf_counter()
        order, rng_state = epoch_order(args.seed, epoch, len(train))
        start = int(progress["next_sample"]) if progress is not None else 0
        losses = (list(np.asarray(progress["losses"])[: -(-start // args.batch_size)])
                  if progress is not None else [])
        firsts = range(start, len(train) if args.n_blocks else 0, args.batch_size)
        norms = []                          # since the last (re)start, logged only
        if args.own_starts:
            own = own_lengths(args.seed, epoch, len(split[data]["train"]), len(train),
                              len(args.own_starts))

        def sample(i):
            if args.own_starts:
                return *load_ahead(train[i], args.own_starts[:own[i]]), own[i]
            return load_pair(train[i])
        for s, pairs in zip(firsts, prefetch(
                lambda s: [sample(i) for i in order[s:s + args.batch_size]], firsts)):
            if args.own_starts:
                pairs = from_own(model, pairs)
            if args.start_noise:
                keys = jax.random.split(jax.random.fold_in(jax.random.fold_in(
                    jax.random.PRNGKey(args.seed), epoch), s), len(pairs))
                pairs = [(disturbed(grid, jnp.asarray(x), k), y) for k, (x, y) in zip(keys, pairs)]
            model, opt_state, loss = step(model, opt_state, *batch(pairs))
            losses.append(float(loss))
            if not np.isfinite(losses[-1]):
                raise SystemExit(f"non-finite loss at epoch {epoch} step {len(losses) - 1}")
            global_step = epoch * -(-len(train) // args.batch_size) + len(losses)
            if args.grad_clip_norm is not None:
                norms.append(float(opt_state[0]))
                if norms[-1] >= args.grad_clip_norm:
                    print(f"[CAP] update {global_step} gradient norm {norms[-1]:.4g} loss "
                          f"{losses[-1]:.4g} {[p.name for p in (train[i] for i in order[s:s + args.batch_size])]}",
                          flush=True)
            if args.checkpoint_every_steps and global_step % args.checkpoint_every_steps == 0:
                require_finite((model, opt_state), f"state at step {global_step}")
                p = progress_template(run)
                p.update(epoch=np.asarray(epoch),
                         next_sample=np.asarray(min(s + args.batch_size, len(train))),
                         global_step=np.asarray(global_step), order=order, rng_state=rng_state)
                p["losses"][:len(losses)] = losses
                save_checkpoint((model, opt_state, p), partial)
        by_dir = {str(d): [float(validate(model, grid, *batch([p])))
                           for p in prefetch(load_pair, split[d]["validation"])]
                  for d in dirs}
        row = {"epoch": epoch, "train_loss": float(np.mean(losses or [np.nan])),
               "validation_loss": (float(np.mean(sum(by_dir.values(), []))) if val else None),
               "validation_loss_by_dir": {d: float(np.mean(v)) for d, v in by_dir.items() if v},
               "seconds": time.perf_counter() - tic,
               "peak_gib": (jax.devices()[0].memory_stats() or {}).get(
                   "peak_bytes_in_use", 0) / 2 ** 30}
        require_finite((model, opt_state), f"state after epoch {epoch} (not checkpointed)")
        record_epoch(out, row)
        save_checkpoint((model, opt_state, jnp.asarray(epoch)), out / f"epoch_{epoch:04d}.eqx")
        if args.keep_checkpoints:
            for old in sorted(out.glob("epoch_*.eqx"))[:-args.keep_checkpoints]:
                old.unlink()
        progress = None
        print(f"[EPOCH] {json.dumps(row)}", flush=True)
        if norms:
            print(f"[NORM] epoch {epoch}, last {len(norms)} updates: median {np.median(norms):.4g} "
                  f"99% {np.quantile(norms, 0.99):.4g} largest {max(norms):.4g}, at the cap "
                  f"{sum(n >= args.grad_clip_norm for n in norms)}", flush=True)


if __name__ == "__main__":
    main()
