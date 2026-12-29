"""``neural_gcm.scales``: the optimizer works on the column network with inputs of
mean 0 and spread 1 and outputs in units of the tendency they should give."""
from __future__ import annotations

import ast
import copy
import pathlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from legoesm.atmosphere.physics import neural_physics as nph
from legoesm.training.column_units import (
    column_units,
    natural_units,
    to_model,
    to_natural,
)

jax.config.update("jax_enable_x64", True)

NLEV = 4
KEPT = ("T", "q_v", "u", "v")
SCALES = {
    "inputs": {
        "T": {"mean": [220.0, 250.0, 270.0, 285.0], "std": [8.0, 9.0, 10.0, 12.0]},
        "u": {"mean": [10.0, 8.0, 3.0, 0.0], "std": [15.0, 12.0, 8.0, 6.0]},
        "v": {"mean": [0.1, 0.0, 0.0, 0.2], "std": [10.0, 8.0, 5.0, 5.0]},
        "q_v": {"mean": [3e-6, 5e-4, 4e-3, 8e-3], "std": [1e-6, 6e-4, 3e-3, 5e-3]},
        "p_s": {"mean": 9.8e4, "std": 6e3}, "solar": {"mean": 340.0, "std": 380.0},
        "T_sfc": {"mean": 288.0, "std": 14.0}, "sic": {"mean": 0.05, "std": 0.2},
        "sin_lat": {"mean": 0.0, "std": 0.6}, "cos_lat": {"mean": 0.8, "std": 0.2},
        "land_frac": {"mean": 0.3, "std": 0.45},
        "orography_km": {"mean": 0.2, "std": 0.6},
    },
    "outputs": {"T": [6e-5, 3e-5, 3e-5, 5e-5], "q_v": [1e-10, 5e-9, 2e-8, 3e-8],
                "u": [3e-4, 7e-5, 6e-5, 1e-4], "v": [3e-4, 7e-5, 6e-5, 1e-4]},
}
N = 40


def _net(**kw):
    args = dict(spatial_embedding=True, n_columns=N, kept_outputs=KEPT) | kw
    net = nph.build_column_physics(NLEV, 16, 2, key=jax.random.PRNGKey(0), **args)
    k = iter(jax.random.split(jax.random.PRNGKey(1), 99))   # no zero last layer
    return jax.tree.map(lambda a: a + 0.05 * jax.random.normal(next(k), a.shape, a.dtype)
                        if eqx.is_inexact_array(a) else a, net)


def _deck(scales=SCALES):
    return {"neural_gcm": {"scales": scales}}


def _columns():
    """Physical columns with the spread that SCALES states, and their z = (x - mean)
    / std in pack order."""
    r = np.random.default_rng(0)
    z = {k: r.normal(size=(N, np.size(v["mean"]))) for k, v in SCALES["inputs"].items()}
    x = {k: np.asarray(v["mean"]) + np.asarray(v["std"]) * z[k]
         for k, v in SCALES["inputs"].items()}
    x["sic"] = np.clip(x["sic"], 0.0, 1.0)      # what the forward pass does
    z["sic"] = (x["sic"] - 0.05) / 0.2
    cols = [jnp.asarray(x[k]) for k in ("T", "u", "v", "q_v")]
    cols += [jnp.asarray(x[k][:, 0]) for k in ("p_s", "solar", "T_sfc", "sic")]
    extra = jnp.asarray(np.concatenate([x[k] for k in (
        "sin_lat", "cos_lat", "land_frac", "orography_km")], 1))
    return cols, extra, np.concatenate([z[k] for k in SCALES["inputs"]], 1)


def test_natural_weights_see_scaled_inputs_and_give_scaled_outputs():
    """The network with converted weights equals the hand-written network on
    (x - mean) / std whose outputs count in units of the stated size."""
    natural = _net()
    model = to_model(natural, column_units(_deck(), natural))
    cols, extra, z = _columns()
    y = nph.neural_column_forward(model, *cols, extra_col=extra)
    h = jnp.concatenate([jnp.asarray(z), natural.pos_embed], 1)
    for layer in natural.layers[:-1]:
        h = jax.nn.gelu(h @ layer.weight.T + layer.bias)
    raw = h @ natural.layers[-1].weight.T + natural.layers[-1].bias
    head = {"T": (0, 1.0), "q_v": (1, 1e-4), "u": (4, 1e-2), "v": (5, 1e-2)}
    for i, name in enumerate(KEPT):
        place, factor = head[name]
        got = y[:, place * NLEV:(place + 1) * NLEV] * factor
        size = np.array(SCALES["outputs"][name])
        limit = 5 * 0.01 * factor                    # the network's own tanh cap
        want = limit * jnp.tanh(size * raw[:, i * NLEV:(i + 1) * NLEV] / limit)
        np.testing.assert_allclose(got, want, rtol=1e-8, atol=1e-10 * size.max())
        assert float(jnp.max(jnp.abs(want))) > 0.01 * size.max()


def test_natural_steps_equal_training_the_scaled_network():
    """Five optimizer steps on the network's own weights are those of the same
    optimizer on the natural weights, decay and clipping included."""
    start = to_model(_net(), column_units(_deck(), _net()))
    units = column_units(_deck(), start)
    cols, extra, _ = _columns()
    want = jnp.asarray(np.random.default_rng(1).normal(size=(N, 6 * NLEV + 6)))
    arr, static = eqx.partition(start, eqx.is_inexact_array)
    size = np.r_[np.full(NLEV, 5e-5), np.full(NLEV, 2e-4), np.ones(2 * NLEV),
                 np.full(2 * NLEV, 1e-2), np.ones(6)]

    def loss(a):
        y = nph.neural_column_forward(eqx.combine(a, static), *cols, extra_col=extra)
        return jnp.mean((y / size - want) ** 2)

    def train(params, optimizer, objective):
        state = optimizer.init(params)
        for _ in range(5):
            step, state = optimizer.update(jax.grad(objective)(params), state, params)
            params = optax.apply_updates(params, step)
        return params

    inner = optax.chain(optax.clip_by_global_norm(0.3), optax.adamw(1e-2, weight_decay=0.1))
    a = train(arr, natural_units(inner, units), loss)
    b = to_model(train(to_natural(arr, units), inner,
                       lambda p: loss(to_model(p, units))), units)
    plain = train(arr, inner, loss)
    for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-7, atol=1e-12)
    assert not np.allclose(a.layers[-1].weight, plain.layers[-1].weight, rtol=1e-2)
    assert natural_units(inner, None) is inner


def test_conversion_is_reversible_and_only_touches_first_and_last_layer():
    net = _net()
    units = column_units(_deck(), net)
    back = to_natural(to_model(net, units), units)
    for x, y in zip(jax.tree.leaves(eqx.filter(net, eqx.is_array)),
                    jax.tree.leaves(eqx.filter(back, eqx.is_array)), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-13)
    there = to_model(net, units)
    np.testing.assert_array_equal(there.pos_embed, net.pos_embed)
    np.testing.assert_array_equal(there.layers[1].weight, net.layers[1].weight)
    # the learned embedding is an input too, but it has no scale
    np.testing.assert_array_equal(there.layers[0].weight[:, -8:],
                                  net.layers[0].weight[:, -8:])


@pytest.mark.parametrize("change, message", [
    (lambda s: s["inputs"].pop("solar"), "inputs must be"),
    (lambda s: s["outputs"].pop("u"), "outputs"),
    (lambda s: s.pop("outputs"), "blocks inputs and outputs"),
    (lambda s: s["inputs"]["T"].update(std=[1.0, 1.0]), "needs 4"),
    (lambda s: s["inputs"]["p_s"].update(std=0.0), "> 0"),
    (lambda s: s["outputs"].update(q_v=[0.0, 1e-9, 1e-8, 1e-8]), "> 0"),
    (lambda s: s["inputs"]["u"].update(mean=[0.0, float("nan"), 0.0, 0.0]), "finite"),
])
def test_bad_scales_are_refused(change, message):
    scales = copy.deepcopy(SCALES)
    change(scales)
    with pytest.raises(ValueError, match=message):
        column_units(_deck(scales), _net())


@pytest.mark.parametrize("kw", [dict(kept_outputs=None), dict(spatial_embedding=False),
                                dict(era5_surface_fluxes=True),
                                dict(kept_outputs=("T", "q_v", "q_c", "u", "v"))])
def test_scales_need_the_layout_they_describe(kw):
    with pytest.raises(ValueError, match="scales needs"):
        column_units(_deck(), _net(**kw))
    assert column_units({"neural_gcm": {}}, _net(**kw)) is None


def test_the_speedy_deck_states_the_scales_of_its_own_network():
    """The committed deck that selects the option, against the network it builds."""
    from types import SimpleNamespace

    import yaml
    from legoesm.training.scale_build import build_mode_components

    root = pathlib.Path(__file__).parents[2]
    yml = yaml.safe_load((root / "config/wb/campaign/spectral_t63_ngcm_v11_speedy.yaml")
                         .read_text())
    params = build_mode_components(
        SimpleNamespace(mode="neural_gcm", training_core="spectral"), yml)[3]
    units, net = column_units(yml, params), params.core
    assert units.mean.shape == units.std.shape == (net.layers[0].weight.shape[1],)
    assert units.out.shape == (net.layers[-1].weight.shape[0],)
    # the misfit this option removes: an output of 1 is far above the missing T tendency
    assert units.out[:net.nlev - net.top_layers_without_output].max() < 0.05
    assert units.std[:net.nlev].max() < 0.1
    # the limit on the inputs uses the same means and spreads
    mean, std, limit = net.input_range
    assert limit == 10.0 and len(mean) == net.n_input - net.n_embed
    np.testing.assert_array_equal(units.mean[:len(mean)], mean)
    np.testing.assert_array_equal(units.std[:len(std)], std)


def test_the_trainer_uses_the_units_for_every_optimizer_it_builds():
    root = pathlib.Path(__file__).parents[2]
    tree = ast.parse((root / "scripts/run/train_weatherbench_scale.py").read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    name = lambda n: getattr(n.func, "id", None)  # noqa: E731
    made = [n for n in calls if name(n) == "create_optimizer"]
    wrapped = [n.args[0] for n in calls if name(n) == "natural_units"]
    assert made and all(any(m is w for w in wrapped) for m in made)
    assert [n for n in calls if name(n) == "to_model"]     # a new network's start
