"""``batch_windows``: several windows per process and update in the WeatherBench trainer."""
from __future__ import annotations

import ast
import pathlib

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from legoesm.training.data_parallel import mpi_data_parallel_training_loop

import scripts.run.train_weatherbench_scale as mod


def _windows(n):
    r = np.random.default_rng(0)
    return [(r.normal(size=(5, 3)), {"y": r.normal(size=5)}) for _ in range(n)]


def _loss(params, window):
    x, target = window
    return jnp.mean((jnp.tanh(x @ params["w"]) - target["y"]) ** 2)


def test_a_batch_holds_windows_far_apart_and_leaves_out_the_rest():
    windows = [(np.array([i]), {"y": np.array(float(i))}) for i in range(11)]
    batches = mod._Batches(windows, 3)
    assert len(batches) == 3
    assert [b[0][:, 0].tolist() for b in batches] == [[0, 3, 6], [1, 4, 7], [2, 5, 8]]
    assert batches[1][1]["y"].tolist() == [1.0, 4.0, 7.0]
    with pytest.raises(IndexError):
        batches[3]
    with pytest.raises(SystemExit, match="exceeds"):
        mod._Batches(windows, 12)


def test_one_update_per_batch_with_the_mean_gradient():
    """The loop on batches of 4 = by hand: the mean of four single gradients per
    update, in the order of the batches."""
    windows, opt = _windows(9), optax.adam(1e-2)
    p0 = {"w": jnp.asarray([0.3, -0.2, 0.1])}
    batches = mod._Batches(windows, 4)
    got, _, history = mpi_data_parallel_training_loop(
        mod._mean_over_windows(_loss, 4), p0, opt.init(p0), opt, batches, 2, 1)
    p, state, means = p0, opt.init(p0), []
    for _ in range(2):
        losses = []
        for i in range(2):
            pairs = [jax.value_and_grad(_loss)(p, windows[i + 2 * m]) for m in range(4)]
            losses.append(np.mean([float(v) for v, _ in pairs]))
            grad = jax.tree.map(lambda *g: sum(g) / 4, *(g for _, g in pairs))
            step, state = opt.update(grad, state, p)
            p = optax.apply_updates(p, step)
        means.append(np.mean(losses))
    np.testing.assert_allclose(got["w"], p["w"], rtol=1e-6)
    np.testing.assert_allclose(history, means, rtol=1e-6)
    assert not np.allclose(got["w"], p0["w"], atol=1e-3)


def test_one_window_leaves_the_loss_as_it_is():
    assert mod._mean_over_windows(_loss, 1) is _loss


def test_the_trainer_uses_the_batches_everywhere_it_counts_or_differentiates():
    src = pathlib.Path(mod.__file__).read_text()
    tree = ast.parse(src)
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    name = lambda n: getattr(n.func, "id", None)  # noqa: E731
    # training loss and reachability probe; the validation scores single windows
    assert len([n for n in calls if name(n) == "_mean_over_windows"]) == 2
    made = [n.lineno for n in calls if name(n) == "_Batches"]
    order = [n.lineno for n in calls if name(n) == "_epoch_order_from"]
    assert len(made) == 1 and made[0] < min(order)
    # the statistics and the fingerprint (a cached data set is not read for it)
    # take the single windows
    stats = [n for n in calls if name(n) == "wb_sfno_full_norm_stats"]
    assert stats and all(n.args[0].id == "_windows" for n in stats)
    prints = [n for n in calls if name(n) == "_sample_fingerprint" and n.args
              and getattr(getattr(n.args[0], "func", None), "id", None) == "_Chained"]
    assert prints and all(n.args[0].args[0].id == "_windows" for n in prints)
    warmup = [n for n in calls if name(n) == "_resolve_warmup"]
    assert warmup and all("_k_win" in ast.unparse(n.args[2]) for n in warmup)


def test_the_number_of_windows_is_checked():
    assert mod._windows_per_update({}, 4) == mod._windows_per_update({"batch_windows": 1}, 4) == 1
    assert mod._windows_per_update({"batch_windows": 8}, 0) == 8
    for deck, devices in (({"batch_windows": 0}, 0), ({"batch_windows": 2.5}, 0),
                          ({"batch_windows": True}, 0), ({"batch_windows": 2}, 1)):
        with pytest.raises(SystemExit, match="batch_windows"):
            mod._windows_per_update(deck, devices)
