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
vapour mass and closed energy.  The loss is on the network's raw output.  With
that step inside the loss, vapour cells predicted below zero (10 % of all, half
of them at some levels) had no gradient, and the delivered vapour error on the
training pairs was larger (median over levels 12.3 against 10.8 % of spread,
width 256, 25 epochs, 20 pairs).

Held-out whole years (vote author / GLM / codex, 2-1 for the spread):
validation 1958, 1978, 1998, 2018; test 1959, 1979, 1999, 2020.  The test
years are never read here.

``--extra-data`` adds further directories on the same grid (e.g. starts
shifted by a uniform temperature change), split by the same year rule and
mixed uniformly into the training samples; the normalisation statistics come
from the training samples of ``--data`` only, and the validation loss is also
reported per directory (votes author / codex / GLM recorded in the commit).

``--start-from`` continues from another run's weights and ``--second-step`` then
trains through two forecasts in a row, the second from the network's own result:
on its own output a network trained on single steps only grows its small-scale
errors from step to step.  ``--own-starts`` trains on such states without a gradient
through the steps that lead there: the network makes a forecast of its own, and from
its end one more step has to reach the core's state at the end of that step.

Every epoch writes ``epoch_NNNN.eqx`` = (model, optimizer state, epoch): a
full resumable state. With ``--checkpoint-every-steps N``, an atomic rolling
``partial.eqx`` also preserves the exact next batch, permutation, shuffle RNG,
loss history and global optimizer step. Epoch files retain their legacy format.
``run.json`` records the settings, the sample lists
and the hashes of the statistics and of the grid file; ``--resume`` refuses anything that differs.  The first step refuses to train if any trainable leaf
has an identically zero or non-finite gradient.
"""
from __future__ import annotations

import argparse
import functools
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
           "wind_scalars", "start_rates", "carry_hours", "stages", "substeps")
# two stages: highest degree (470 km) of the predicted change that the rates see, and of the forces
# in the semi-Lagrangian step
LATER_DEGREE = 85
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
    """Two ``grid_static.npz`` files agree in every entry except
    ``source_settings`` (how the samples were generated)."""
    a, b = np.load(a), np.load(b)
    return sorted(a.files) == sorted(b.files) and all(
        np.array_equal(a[k], b[k]) for k in a.files if k != "source_settings")


def trained_on(run):
    """Every data directory the run recorded in ``run`` (run.json) has learnt from."""
    return [run["data"], *run.get("extra_data", []), *filter(None, [run.get("second_step")]),
            *run.get("own_starts", []),
            *run.get("trained_before_on", [])]


def load_pair(store):
    import xarray as xr
    ds = xr.open_zarr(str(store))
    return ds["x"].values, ds["y"].values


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


def load_two_steps(store, directory):
    """``(x, y, y2)``: the pair ``store`` and the end of its continuation in ``directory``."""
    return *load_pair(store), load_ahead(store, [directory])[1]


def own_lengths(seed, epoch, n_own, n_samples, longest):
    """For every training sample of ``epoch`` the number of steps the network takes by
    itself before it: 0 to ``longest`` for the first ``n_own``, none for the others."""
    drawn = np.random.default_rng([seed, epoch, 1]).integers(longest + 1, size=n_samples)
    return np.where(np.arange(n_samples) < n_own, drawn, 0)


def forecast_loss(m, grid, x, y, w, *, stages):
    """``(loss, result)`` of one forecast.  With two stages the first guess is
    trained as a forecast too: the rates are computed there."""
    import jax
    from legoesm.ml.loss import area_weighted_mse
    result, guess = jax.vmap(lambda v: m(v, grid, guess=True))(x)
    return sum(area_weighted_mse(p, y, grid.weights, w)
               for p in ((result, guess) if stages == 2 else (result,))), result


def move(tree, kind):
    """The arrays of ``tree`` in the GPU's memory ("device") or the host's
    ("pinned_host"); like a donated argument, ``tree`` itself is gone afterwards."""
    import jax
    if jax.default_backend() != "gpu":              # one memory
        return tree
    there = jax.block_until_ready(jax.device_put(tree, jax.sharding.SingleDeviceSharding(
        jax.devices()[0], memory_kind=kind)))
    for a in jax.tree.leaves(tree):
        a.delete()
    return there


def forecast_parts(start, stages):
    """One forecast as parts for :func:`gradient_in_parts`.  ``start(carry, grid, *data)``
    gives its input, target and loss weights: a part of its own, as the gradient of the
    transport among the inputs needs much memory too.  The losses add up to
    :func:`forecast_loss`."""
    import jax
    from legoesm.ml.loss import area_weighted_mse

    def inputs(m, carry, grid, *data):
        return 0.0, start(carry, grid, *data)

    def whole(m, carry, grid, *data):
        x, y, w = carry
        result = jax.vmap(lambda v: m(v, grid))(x)
        return area_weighted_mse(result, y, grid.weights, w), result

    def guess(m, carry, grid, *data):
        x, y, w = carry
        change = jax.vmap(lambda v: m.first_guess(v, grid))(x)
        return (area_weighted_mse(x[..., :m.n_state] + change, y, grid.weights, w),
                (x, y, w, change))

    def correct(m, carry, grid, *data):
        x, y, w, change = carry
        result = jax.vmap(lambda v, c: m(v, grid, first=c))(x, change)
        return area_weighted_mse(result, y, grid.weights, w), result
    return [inputs, *([guess, correct] if stages == 2 else [whole])]


def gradient_in_parts(parts):
    """``f(m, *data) -> (loss, gradient)`` of ``parts`` that run one after another,
    each ``(m, carry, *data) -> (loss, carry)`` with the carry of the one before
    (None for the first); the losses are added.

    Every part is differentiated in a compiled call of its own, with the gradient
    of what follows as the cotangent of its carry: only its own layers have to fit
    in the GPU's memory (two forecasts in one call asked for 104 GiB).  The sum of
    the gradients is donated from part to part, so it exists once."""
    import jax
    import jax.numpy as jnp

    def backward(part):
        def f(kept, before):
            m, carry, seed, data = kept

            def total(a):
                loss, out = part(*a, *data)
                pull = [jnp.vdot(o, s) for o, s in zip(jax.tree.leaves(out), jax.tree.leaves(seed),
                                                       strict=True)] if seed is not None else []
                return loss + sum(pull), loss
            (_, loss), (grads, seed) = eqx.filter_value_and_grad(total, has_aux=True)((m, carry))
            return loss, grads if before is None else jax.tree.map(jnp.add, before, grads), seed
        return eqx.filter_jit(f, donate="all-except-first")
    ahead, back = [eqx.filter_jit(p) for p in parts[:-1]], [backward(p) for p in parts]

    def gradient(m, *data):
        carries = [None]
        for f in ahead:
            carries.append(f(m, carries[-1], *data)[1])
        total, grads, seed = 0.0, None, None
        for f in reversed(back):
            loss, grads, seed = f((m, carries.pop(), seed, data), grads)
            total += loss
        return total, grads
    return gradient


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
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_analysis_3d, uv_from_vordiv_3d
    scale = _degree_scale(grid)
    hat = jnp.where(scale > 0, 1.0 / jnp.where(scale > 0, scale, 1.0), 0.0)[:, None] \
        * sh_analysis_3d(grid, scalars)
    dtype = jnp.result_type(scalars.dtype, jnp.complex64)
    parts = uv_from_vordiv_3d(grid, *jnp.split(hat.astype(dtype), 2, axis=-1))
    return tuple((a / grid.cos_lat[:, None, None]).astype(scalars.dtype) for a in parts)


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
    With ``change`` (the same fields), a first guess: by how much one
    semi-Lagrangian step from the start towards ``state + change`` differs from it.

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
        # as in start_rates: TF32 would lose the pressure force of the small scales
        with jax.default_matmul_precision("highest"):
            if change is None:
                old, new = state, carried(grid, levels, state, seconds)
            else:
                old = {k: state[k] + change[k] for k in ("ps", "t", "q", "u", "v")}
                old["ps"] = jnp.maximum(old["ps"], 0.5 * state["ps"])   # finite for any guess
                new = semi_lagrangian_step(grid, levels, state, old, seconds, ground,
                                           LATER_DEGREE)
            d = {k: new[k] - old[k] for k in ("t", "q", "u", "v")}
            parts = wind_scalars(grid, d["u"], d["v"])[..., :2 * d["u"].shape[-1]]
        return jnp.concatenate([*d.values(), parts], axis=-1)

    return fields


def start_rates(static, dtype):
    """``(grid, state, change=None) -> (lat, lon, 4 level + 1)``: how fast the hydrostatic
    primitive equations change a model-level state: temperature, humidity, the rotational
    and the divergent part of the wind (:func:`wind_scalars`) and log surface
    pressure, per second.  The spectral core's own tendencies without damping,
    for the scales up to 2/3 of ``grid``'s degree, whose products do not alias.
    Humidity is carried along only, as in the FV3 runs that are learned
    (``zvir = 0``): it does not change the weight of the air.
    With ``change`` (the same fields) the rates are those of ``state + change``,
    of which only degrees up to ``LATER_DEGREE`` count: a prediction's errors at
    finer scales are out of balance and would swamp the rates.

    Advection and the pressure force are products of gradients, which filters
    with one matrix per degree and pointwise layers do not form by themselves."""
    import jax
    import jax.numpy as jnp
    from legoesm.atmosphere.dynamics.gcm.spectral_pe import (
        SpectralHydrostaticState,
        SpectralPEConfig,
        spectral_pe_tendencies,
    )
    from legoesm.core.field import Field
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    from legoesm.grids.gaussian import (
        dealiasing_mask,
        sh_analysis_3d,
        sh_synthesis_3d,
        vordiv_from_uv_3d,
    )
    n, levels = static["bk"].size - 1, native_levels(static, dtype)
    height = jnp.asarray(static["surface_height_m"], dtype)[..., None]
    config = SpectralPEConfig(dealiasing_fraction=0.0)      # the mask is applied here

    def rates(grid, state, change=None):
        resolved = dealiasing_mask(grid)[:, None].astype(dtype)
        large = resolved * (grid.ls <= LATER_DEGREE)[:, None]
        # in TF32, a GPU's default for these products, the pressure force of the
        # small scales is lost in the rounding of the geopotential
        with jax.default_matmul_precision("highest"):
            hat = resolved * sh_analysis_3d(grid, jnp.concatenate(
                [state["t"], state["q"], jnp.log(state["ps"])[..., None], FV3_GRAV * height], axis=-1))
            vor, div = (resolved * a for a in vordiv_from_uv_3d(grid, state["u"], state["v"]))
            if change is not None:
                # d(log ps) to first order (ps changes by 0.2 %): finite for any guess
                hat = hat + large * sh_analysis_3d(grid, jnp.concatenate(
                    [change["t"], change["q"], (change["ps"] / state["ps"])[..., None],
                     0.0 * height], axis=-1))
                vor, div = (a + large * b for a, b in zip((vor, div), vordiv_from_uv_3d(
                    grid, change["u"], change["v"])))
            t, q, lnps, phis = jnp.split(hat, (n, 2 * n, 2 * n + 1), axis=-1)
            d = spectral_pe_tendencies(SpectralHydrostaticState(
                Field(vor), Field(div), Field(t), Field(lnps[:, 0]), Field(phis[:, 0]),
                {"passive": Field(sh_synthesis_3d(grid, q))}), grid, levels, config)
            scale = _degree_scale(grid)[:, None]
            out = resolved * jnp.concatenate(
                [d.T_hat.data, sh_analysis_3d(grid, d.tracers["passive"].data),
                 scale * d.vor_hat.data, scale * d.div_hat.data, d.lnps_hat.data[:, None]], axis=-1)
            return sh_synthesis_3d(grid, out.astype(jnp.result_type(dtype, jnp.complex64)))

    return rates


def extra_inputs(run, static, dtype):
    """``{statistics key: (grid, state) -> (lat, lon, channel)}``: the inputs beyond
    the state itself that ``run`` (run.json) asks for.  The grid is an argument
    because its transform tables, as constants of a compiled function, do not fit
    beside the memory that JAX reserves on a GPU."""
    extra = {}
    if run.get("wind_scalars"):
        extra["wind_scalar_std"] = lambda grid, state: wind_scalars(grid, state["u"], state["v"])
    if run.get("start_rates"):
        extra["start_rate_std"] = start_rates(static, dtype)
    if run.get("carry_hours"):
        extra["carried_std"] = carried_fields(static, dtype, run["carry_hours"])
    return extra


def extra_input_std(stores, grid, extra):
    """``{statistics key: std}``, area-weighted, of each channel over ``stores``."""
    import jax.numpy as jnp

    @eqx.filter_jit                         # the grid holds plain integers: static
    def moments(grid, x):
        w = grid.weights.astype(jnp.float64)[:, None, None]
        state = unpack_native(x.astype(grid.weights.dtype))
        return {k: jnp.stack([(a * w).sum((0, 1)), (a * a * w).sum((0, 1))])
                / (w.sum() * grid.n_lon)
                for k, a in ((k, f(grid, state).astype(jnp.float64)) for k, f in extra.items())}

    all_moments = [moments(grid, load_pair(p)[0]) for p in stores]
    mean = {k: np.mean([np.asarray(m[k]) for m in all_moments], axis=0) for k in extra}
    return {k: np.sqrt(m[1] - m[0] ** 2) for k, m in mean.items()}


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
    lat = np.deg2rad(static["lat_deg"])[:, None]
    oro = np.asarray(static["surface_height_m"], dtype=np.float64)
    if not oro.std() > 0.0:
        raise ValueError("surface height is flat or not finite")
    fixed = np.stack(np.broadcast_arrays(oro / oro.std(), np.sin(lat), np.cos(lat)),
                     axis=-1).astype(np.float32)

    @eqx.filter_jit                         # the grid holds plain integers: static
    def normalise(grid, x, y):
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
            more = [(f(grid, state) / stats[k]).astype(jnp.float32) for k, f in extra.items()]
        return jnp.concatenate([xn, flags, fixed, *more], axis=-1), yn, valid_y * cw

    return normalise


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


class Emulator(eqx.Module):
    """``state + network(the input channels in ``keep``)``: the constant state
    channels are not shown to the network and get the correction alone.
    With ``wind_std`` the network's last channels are wind scalars, and the wind
    they stand for is added to the change of ``u`` and ``v``.
    With ``second`` that change is a first guess.  It joins the input of a second
    network, whose output corrects it, with what the functions ``later`` find there
    (:func:`start_rates`, :func:`carried_fields`); with ``guess`` the result is
    ``(state, first guess)``.
    With ``steps`` > 1 the forecast is made in as many equal steps: the network is
    applied again to its own result, with the inputs ``later`` recomputed there and
    the constant state channels back at their constant.
    ``first`` is the :meth:`first_guess`, if it is known already.
    Given ``start``, the input state in physical units, the result is the
    delivered state: ``project`` (:func:`make_projection`) is applied last."""
    net: eqx.Module
    keep: tuple = eqx.field(static=True)
    n_state: int = eqx.field(static=True)
    project: object = eqx.field(static=True, default=None)
    wind_std: tuple = eqx.field(static=True, default=())  # scalars (2 level), then u, v (2 level)
    second: eqx.Module = None
    later: tuple = eqx.field(static=True, default=())
    scales: tuple = eqx.field(static=True, default=())    # state mean, state std, std of ``later``
    steps: int = eqx.field(static=True, default=1)

    def first_guess(self, x, grid):
        """The first network's change of the state."""
        import jax.numpy as jnp
        return self.change(self.net(x[..., jnp.asarray(self.keep)], grid), grid)

    def __call__(self, x, grid, start=None, guess=False, first=None):
        import jax.numpy as jnp
        shown = x[..., jnp.asarray(self.keep)]
        first = change = self.first_guess(x, grid) if first is None else first
        if self.scales:
            mean, std, later_std = (jnp.asarray(a, x.dtype) for a in self.scales)

            def seen(*state):
                return jnp.concatenate([eqx.filter_checkpoint(f)(grid, *state)
                                        for f in self.later], axis=-1) / later_std
        for _ in range(self.steps - 1):
            held = sorted(set(range(self.n_state)) - set(self.keep))
            change = change.at[..., jnp.asarray(held, int)].set(0.0)
            there = x[..., :self.n_state] + change
            state = unpack_native(there * std + mean)
            # keeps ``later`` finite in a network's worst moments: ps changes by 0.2 % in 3 h
            state["ps"] = jnp.maximum(state["ps"], 0.5 * (x[..., 0] * std[0] + mean[0]))
            again = jnp.concatenate([there, x[..., self.n_state:x.shape[-1] - later_std.size],
                                     *([seen(state)] if self.later else [])], axis=-1)
            change = change + self.change(self.net(again[..., jnp.asarray(self.keep)], grid), grid)
        if self.second is not None:
            later = seen(unpack_native(x[..., :self.n_state] * std + mean), unpack_native(change * std))
            change = change + self.change(self.second(
                jnp.concatenate([shown, change, later], axis=-1), grid), grid)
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


def make_projection(static, stats, q_width):
    """``(y, start) -> y`` in normalised units and fp64 (casting it down breaks
    the closure), with the global air mass, vapour mass and closed energy of
    ``start``, the input state in physical units."""
    import jax.numpy as jnp
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    from legoesm.grids.neural_conservation import conserve_native_totals, native_totals
    mean, std = normalisation(stats)
    geometry = (FV3_GRAV * np.asarray(static["surface_height_m"], dtype=np.float64),
                static["ak_pa"], static["bk"],
                np.asarray(make_grid(static, "double").grid_area))   # whatever the run's precision

    def project(y, start):
        fixed = conserve_native_totals(
            unpack_native(y.astype(jnp.float64) * std + mean),
            native_totals(unpack_native(start), *geometry), *geometry, q_width=q_width)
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
    share the blocks, and for ``substeps``, which use the same ones."""
    import jax
    import jax.numpy as jnp
    import optax
    from legoesm.ml.sfno import SFNO, SFNOConfig
    from legoesm.ml.training import TrainingConfig, create_optimizer
    drop = set(np.asarray(const).tolist())
    n_lev = (n_state - 1) // 6
    n_extra = (4 * n_lev * bool(run.get("wind_scalars")) + (4 * n_lev + 1) * bool(run.get("start_rates"))
               + 6 * n_lev * bool(run.get("carry_hours")))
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
    net, more = SFNO(config, grid, key=jax.random.PRNGKey(run["seed"])), {}
    steps = run.get("substeps", 1)
    if stages == 2 or steps > 1:
        # a small first guess: the rates of a random one would be far out of range
        net = eqx.tree_at(lambda m: (m.decoder.weight, m.decoder.bias), net,
                          (0.01 * net.decoder.weight, 0.01 * net.decoder.bias))
        # a new step needs all inputs anew; the second network sees the start's wind scalars
        extra = extra_inputs({**run, "wind_scalars": run.get("wind_scalars") if steps > 1 else None},
                             static, grid.weights.dtype)
        later_std = np.concatenate([np.zeros(0), *(stats[k] for k in extra)])
        more = dict(later=tuple(extra.values()), steps=steps, scales=tuple(
            tuple(np.asarray(a, np.float64).tolist()) for a in (*normalisation(stats), later_std)))
    if stages == 2:
        config = config._replace(in_channels=len(keep) + n_state + later_std.size)
        print(f"[CONFIG] second stage {config}", flush=True)
        more["second"] = SFNO(config, grid, key=jax.random.PRNGKey(run["seed"] + 1))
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
    ap.add_argument("--start-rates", action="store_true",
                    help="model-level data only: show the network how fast the primitive "
                    "equations change the start (temperature, humidity, wind, surface pressure)")
    ap.add_argument("--carry-hours", type=float, default=None,
                    help="model-level data only: show the network how the start would change if its "
                    "own wind carried it along the levels for this long: the length of the network's "
                    "step (the data's forecast length over --substeps)")
    ap.add_argument("--stages", type=int, choices=(1, 2), default=1,
                    help="2: half of the blocks make a first guess, the other half corrects it and "
                    "also sees the rates of --start-rates there and with --carry-hours a "
                    "semi-Lagrangian step towards it; the training loss is the sum of both "
                    "errors, the validation loss the final one")
    ap.add_argument("--substeps", type=int, default=1,
                    help="model-level data only: apply the network so many times in a row, to its "
                    "own result, for one forecast of the data, and train it through all of them "
                    "on the state at the end")
    ap.add_argument("--hold-constant-inputs", action="store_true",
                    help="the data also hold starts the core has already run: there the state "
                    "channels that are constant over the statistics (the vertical wind of ERA5 "
                    "starts) vary, and the network gets them as constant, as on its own output")
    ap.add_argument("--start-from", default=None, metavar="CHECKPOINT",
                    help="epoch file of another run: its weights and statistics to start with, "
                    "the same network settings, a new optimizer and schedule")
    ap.add_argument("--learning-rate", type=float, default=None,
                    help="peak learning rate, instead of the default")
    ap.add_argument("--second-step", default=None, metavar="DIR",
                    help="train through two steps, with --start-from: the second starts from the "
                    "network's own result, its target is the end of the pair of the same name "
                    "in DIR, which starts where the first pair ends")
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
    if args.second_step and not args.start_from:
        ap.error("--second-step needs --start-from: an untrained network's result is no start")
    if args.own_starts:
        if not args.start_from or args.second_step:
            ap.error("--own-starts needs --start-from, and is not for --second-step")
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
    if args.substeps != 1 and (args.substeps < 1 or args.stages == 2
                               or "ak_pa" not in static.files):
        raise SystemExit("--substeps: at least 1, for model-level data, not with --stages 2")
    if args.wind_scalars or args.start_rates or args.carry_hours is not None:
        if "ak_pa" not in static.files:
            raise SystemExit("--wind-scalars, --start-rates and --carry-hours need model-level data")
        if not np.allclose(np.sin(np.deg2rad(static["lat_deg"])), grid.sin_lat, atol=1e-5):
            raise SystemExit("--wind-scalars, --start-rates, --carry-hours: the data's rows do "
                             "not run as the grid's")
    if args.stages == 2 and (not args.start_rates and args.carry_hours is None or args.n_blocks % 2):
        raise SystemExit("--stages 2 needs --start-rates or --carry-hours, and an even --n-blocks")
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
    if args.carry_hours is not None:
        import xarray as xr
        length = {float(xr.open_zarr(split[d]["train"][0]).attrs["hours"]) for d in dirs}
        if length != {args.carry_hours * args.substeps}:
            raise SystemExit(f"--carry-hours {args.carry_hours} in {args.substeps} step(s): "
                             f"the data's forecasts are {length} h")
    train = [p for d in dirs for p in split[d]["train"]]
    load = load_pair
    if args.start_from:
        args.start_from = str(Path(args.start_from).resolve())
    if args.second_step:
        args.second_step = str(Path(args.second_step).resolve())
        if "ak_pa" not in static.files or not same_grid(Path(args.second_step) / "grid_static.npz",
                                                        data / "grid_static.npz"):
            raise SystemExit("--second-step: for model-level data, on the same grid")
        lacking = [p.name for p in train if not (Path(args.second_step) / p.name).exists()]
        if lacking:
            raise SystemExit(f"--second-step: {len(lacking)} pairs lack one: {lacking[:3]}")
        load = functools.partial(load_two_steps, directory=args.second_step)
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
                            "wind_scalars", "start_rates", "carry_hours",
                            "hold_constant_inputs", "start_from", "learning_rate",
                            "second_step", "own_starts") or v)
              if not (k in ("stages", "substeps") and v == 1)},
           # resolved, so a scorer elsewhere recognises the directories trained on
           "data": str(data.resolve()), "extra_data": [str(d.resolve()) for d in dirs[1:]],
           "train": [str(p.resolve()) for p in train], "validation": [str(p.resolve()) for p in val],
           "sh_env": {k: os.environ.get(k, "") for k in SH_ENV},
           "stats_sha256": hashlib.sha256(stats_file.read_bytes()).hexdigest(),
           "grid_static_sha256": hashlib.sha256(
               (data / "grid_static.npz").read_bytes()).hexdigest()}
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
        cols = zip(*(features(*p[:2]) for p in pairs))
        x, y, w = (jnp.stack(c) for c in cols)
        return x, (y, jnp.stack([p[2] for p in pairs])) if len(pairs[0]) == 3 else y, w

    def shapes(tree):
        return jax.tree.map(lambda v: jax.ShapeDtypeStruct(v.shape, v.dtype)
                            if eqx.is_array(v) else v, tree)

    model, optimizer = build(run, n_state, n_plev, const, grid, stats=stats, static=static)
    # the grid is an argument: as a closure its tables would be constants of each
    # compiled program, which the GPU loads outside the memory JAX reserves
    def loss_of(m, grid, x, y, w):
        return area_weighted_mse(jax.vmap(lambda v: m(v, grid))(x), y, grid.weights, w)

    one_step = functools.partial(forecast_loss, stages=args.stages)

    def trained_loss(m, grid, x, y, w):
        return one_step(m, grid, x, y, w)[0]

    if args.second_step:
        mean, std = normalisation(stats)
        normalise = make_normalise(stats, static, n_plev, extra)
        def onward(result, grid, x, y, w):  # the inputs that follow from the first result
            return jax.vmap(lambda a, b: normalise(grid, a * std + mean, b))(result, y[1])

        in_parts = gradient_in_parts(
            [*forecast_parts(lambda _, grid, x, y, w: (x, y[0], w), args.stages),
             *forecast_parts(onward, args.stages)])

        def gradient(m, x, y, w):
            return in_parts(m, grid, x, y, w)
    else:                                   # compiled: op by op it holds far more memory
        def gradient(m, x, y, w):
            return eqx.filter_jit(eqx.filter_value_and_grad(trained_loss))(m, grid, x, y, w)

    if args.own_starts:
        mean, std = normalisation(stats)
        normalise = make_normalise(stats, static, n_plev, extra)
        project = make_projection(static, stats, args.conserve_q_width)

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

    if args.start_from and not args.resume:
        template = shapes(model)
        del model                           # as below: no second copy on the device
        # the weights come first in the file; what follows is that run's optimizer
        model = eqx.tree_deserialise_leaves(args.start_from, template)
        print(f"[START] weights of {args.start_from}", flush=True)
    if not args.resume:                     # before the optimizer state takes its memory
        order = np.random.default_rng([args.seed, 0]).permutation(len(train))
        grads = gradient(model, *batch([load(train[i]) for i in order[:args.batch_size]]))[1]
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

    if args.second_step:
        @eqx.filter_jit(donate="all")
        def update(m, opt_state, grads):
            updates, opt_state = optimizer.update(grads, opt_state, m)
            return eqx.apply_updates(m, updates), opt_state

        def step(m, opt_state, x, y, w):
            waiting = move(opt_state, "pinned_host")    # its place is needed for the layers
            loss, grads = gradient(m, x, y, w)
            return *update(m, move(waiting, "device"), grads), loss
    else:
        step = make_train_step(optimizer, grid, trained_loss)
    validate = eqx.filter_jit(loss_of)
    for epoch in range(first, args.epochs):
        tic = time.perf_counter()
        order, rng_state = epoch_order(args.seed, epoch, len(train))
        start = int(progress["next_sample"]) if progress is not None else 0
        losses = (list(np.asarray(progress["losses"])[: -(-start // args.batch_size)])
                  if progress is not None else [])
        firsts = range(start, len(train), args.batch_size)
        norms = []                          # since the last (re)start, logged only
        if args.own_starts:
            own = own_lengths(args.seed, epoch, len(split[data]["train"]), len(train),
                              len(args.own_starts))

        def sample(i):
            if args.own_starts:
                return *load_ahead(train[i], args.own_starts[:own[i]]), own[i]
            return load(train[i])
        for s, pairs in zip(firsts, prefetch(
                lambda s: [sample(i) for i in order[s:s + args.batch_size]], firsts)):
            model, opt_state, loss = step(model, opt_state, *batch(
                from_own(model, pairs) if args.own_starts else pairs))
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
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)),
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
