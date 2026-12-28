"""The dycore-emulator trainer: split, statistics, features, checkpoints, resume."""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)

from legoesm.grids.gaussian import create_gaussian_grid  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "train_sfno_dycore_emulator",
    Path(__file__).resolve().parents[2] / "scripts/run/train_sfno_dycore_emulator.py")
trainer = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = trainer          # the module's dataclass needs to find it
_spec.loader.exec_module(trainer)

N_PLEV, N_STATE = 2, 13
W = [9, 10]            # ps, z z, t t, u u, v v, w w, q q
TAGS = ("1957-01-01T00", "1957-06-01T06", "1958-01-01T00", "1959-01-01T00", "1960-03-01T12")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("gauss")
    grid = create_gaussian_grid(6, dealiasing="quadratic")
    lat = np.rad2deg(np.asarray(grid.lat))
    rng = np.random.default_rng(0)
    np.savez(root / "grid_static.npz", lat_deg=lat, lon_deg=np.rad2deg(np.asarray(grid.lon)),
             surface_height_m=rng.uniform(0.0, 2000.0, (grid.n_lat, grid.n_lon)).astype(np.float32),
             channels=np.array([f"c{i}" for i in range(N_STATE)]),
             plev_pa=np.array([5e4, 1e5]), n_max=6, dealiasing="quadratic")
    scale = np.linspace(1.0, 50.0, N_STATE)
    for tag in TAGS:
        x = (rng.normal(size=(grid.n_lat, grid.n_lon, N_STATE)) * scale + 10.0 * scale)
        x[..., W] = 0.0                                      # no vertical velocity at the start
        y = x + 0.1 * scale * rng.normal(size=x.shape)
        for a in (x, y):
            a[:2, :5, 2::2] = np.nan                         # lower level missing there
        xr.Dataset({"x": (("lat", "lon", "channel"), x.astype(np.float32)),
                    "y": (("lat", "lon", "channel"), y.astype(np.float32))}
                   ).to_zarr(str(root / f"{tag}.zarr"), mode="w")
    return root, grid


def _args(root, out, epochs, *extra):
    return ["--data", str(root), "--extra-data", "--out-dir", str(out), "--embed-dim", "4", "--n-blocks", "1",
            "--spectral-weights", "per_degree", "--epochs", str(epochs), "--batch-size", "2",
            "--warmup-steps", "1", "--seed", "3", "--precision", "double", *extra]   # a later --precision wins


def test_split_holds_out_whole_years(data):
    root, _ = data
    s = trainer.split_stores(root)
    assert [p.name[:4] for p in s["train"]] == ["1957", "1957", "1960"]
    assert [p.name[:4] for p in s["validation"]] == ["1958"]
    assert [p.name[:4] for p in s["test"]] == ["1959"]
    assert not set(trainer.VALIDATION_YEARS) & set(trainer.TEST_YEARS)


def test_stats_are_the_masked_area_weighted_moments(data):
    root, grid = data
    stores = trainer.split_stores(root)["train"]
    got = trainer.compute_stats(stores, grid.weights)
    x = np.stack([trainer.load_pair(p)[0] for p in stores]).astype(np.float64)
    y = np.stack([trainer.load_pair(p)[1] for p in stores]).astype(np.float64)
    w = np.broadcast_to(np.asarray(grid.weights)[None, :, None, None], x.shape)
    for key, a in (("", x), ("change_", y - x), ("target_", y)):
        ok = np.isfinite(a)
        mean = np.nansum(a * w, axis=(0, 1, 2)) / (ok * w).sum((0, 1, 2))
        var = np.nansum((a - mean) ** 2 * w, axis=(0, 1, 2)) / (ok * w).sum((0, 1, 2))
        np.testing.assert_allclose(got[key + "mean"], mean, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(got[key + "std"], np.sqrt(var), rtol=1e-7, atol=1e-12)
    assert np.flatnonzero(trainer.constant_inputs(got)).tolist() == W


def test_features_fill_flag_and_weight(data):
    root, grid = data
    stores = trainer.split_stores(root)["train"]
    stats = trainer.compute_stats(stores, grid.weights)
    static = np.load(root / "grid_static.npz")
    x, y = trainer.load_pair(stores[0])
    inp, target, weight = trainer.make_features(stats, static, N_PLEV)(x, y)
    assert inp.shape == (grid.n_lat, grid.n_lon, N_STATE + N_PLEV + 3)
    assert target.shape == weight.shape == x.shape
    assert all(a.dtype == np.float32 for a in (inp, target, weight))
    assert np.all(np.isfinite(inp)) and np.all(np.isfinite(target))
    missing = np.isnan(x)
    assert missing.any() and np.all(inp[..., :N_STATE][missing] == 0.0)
    assert np.all(weight[np.isnan(y)] == 0.0) and weight.max() == 1.0
    np.testing.assert_array_equal(inp[..., N_STATE:N_STATE + N_PLEV],
                                  np.isfinite(x[..., 1 + N_PLEV:1 + 2 * N_PLEV]))
    # a constant input channel: zeros in, target normalised by the targets' statistics
    assert np.all(inp[..., W] == 0.0)
    keep = np.isfinite(y[..., W[0]])
    np.testing.assert_allclose(
        target[..., W[0]][keep],
        ((y[..., W[0]] - stats["target_mean"][W[0]]) / stats["target_std"][W[0]])[keep], rtol=1e-5)
    # weight of a channel = (std / std of its change)^2, largest scaled to one
    std = np.where(trainer.constant_inputs(stats), stats["target_std"], stats["std"])
    cw = (std / stats["change_std"]) ** 2
    np.testing.assert_allclose(weight[-1, -1], cw / cw.max(), rtol=1e-6)
    np.testing.assert_allclose(inp[..., -2], np.sin(np.deg2rad(static["lat_deg"]))[:, None]
                               * np.ones(grid.n_lon), rtol=1e-6)


def _leaves(path, template):
    return jax.tree.leaves(eqx.tree_deserialise_leaves(str(path), template))


def test_train_checkpoints_every_epoch_and_resumes_exactly(data, tmp_path, capsys, monkeypatch):
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, grid = data
    a, b = tmp_path / "a", tmp_path / "b"
    trainer.main(_args(root, a, 2))
    log = capsys.readouterr().out
    assert "[GRADCHECK]" in log and "train 3 validation 1 test 1 (not read)" in log
    assert "not fed to the network: ['c9', 'c10']" in log
    rows = [json.loads(line) for line in (a / "metrics.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == [0, 1]
    assert all(np.isfinite(r["train_loss"]) and np.isfinite(r["validation_loss"]) for r in rows)
    assert sorted(p.name for p in a.glob("epoch_*.eqx")) == ["epoch_0000.eqx", "epoch_0001.eqx"]
    with pytest.raises(SystemExit, match="--resume"):
        trainer.main(_args(root, a, 2))
    # a resume that is not the same run is refused: schedule length, seed
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(root, a, 3, "--resume"))
    with pytest.raises(SystemExit, match="differ"):
        trainer.main([("9" if v == "3" else v) for v in _args(root, a, 2, "--resume")])
    # ... nor one whose static inputs (surface height) changed
    import shutil
    other = tmp_path / "other_data"
    shutil.copytree(root, other)
    st = dict(np.load(other / "grid_static.npz"))
    np.savez(other / "grid_static.npz", **{**st, "surface_height_m": st["surface_height_m"] + 1})
    run = json.loads((a / "run.json").read_text())
    (a / "run.json").write_text(json.dumps({**run, "data": str(other)}, indent=1))
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(other, a, 2, "--resume"))
    (a / "run.json").write_text(json.dumps(run, indent=1))
    # ... nor one with another transform summation
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(root, a, 2, "--resume"))
    monkeypatch.delenv("LEGOESM_SH_GEMM")
    monkeypatch.setenv("LEGOESM_SH_GEMM_BF16", "1")
    with pytest.raises(SystemExit, match="inference only"):
        trainer.main(_args(root, tmp_path / "bf16", 2))
    monkeypatch.delenv("LEGOESM_SH_GEMM_BF16")
    with pytest.raises(SystemExit, match="no complete run"):
        trainer.main(_args(root, tmp_path / "empty", 2, "--resume"))

    # the same run, stopped after epoch 0 and resumed: the same epoch 1
    trainer.main(_args(root, b, 2))
    (b / "epoch_0001.eqx").unlink()
    trainer.main(_args(root, b, 2, "--resume"))
    assert "[RESUME] epoch_0000.eqx" in capsys.readouterr().out
    import jax.numpy as jnp
    model, opt = trainer.build(json.loads((a / "run.json").read_text()), N_STATE, N_PLEV, W, grid)
    # the network never sees the constant channels; the state passes through
    x = jax.random.normal(jax.random.PRNGKey(1), (grid.n_lat, grid.n_lon, N_STATE + N_PLEV + 3),
                          dtype=jnp.float32)
    np.testing.assert_allclose(model(x, grid), model(x.at[..., jnp.asarray(W)].add(5.0), grid)
                               - 5.0 * np.isin(np.arange(N_STATE), W), atol=1e-5)
    template = (model, opt.init(eqx.filter(model, eqx.is_array)), jnp.asarray(0))
    la, lb = _leaves(a / "epoch_0001.eqx", template), _leaves(b / "epoch_0001.eqx", template)
    l0 = _leaves(a / "epoch_0000.eqx", template)
    assert len(la) == len(lb) > 5
    for x, y in zip(la, lb):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    assert any(not np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(la, l0))


def test_pruned_run_keeps_the_newest_checkpoint_and_the_same_result(data, tmp_path, monkeypatch):
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = data
    full, pruned = tmp_path / "full", tmp_path / "pruned"
    trainer.main(_args(root, full, 3))
    trainer.main(_args(root, pruned, 3, "--keep-checkpoints", "2"))
    names = [f"epoch_{i:04d}.eqx" for i in range(3)]
    assert sorted(p.name for p in full.glob("epoch_*.eqx")) == names
    assert sorted(p.name for p in pruned.glob("epoch_*.eqx")) == names[1:]
    assert (full / names[2]).read_bytes() == (pruned / names[2]).read_bytes()
    assert len((pruned / "metrics.jsonl").read_text().splitlines()) == 3
    # pruning is not part of the run's identity: a resume may change it
    (pruned / names[2]).unlink()
    trainer.main(_args(root, pruned, 3, "--resume", "--keep-checkpoints", "1"))
    assert [p.name for p in pruned.glob("epoch_*.eqx")] == names[2:]
    assert (full / names[2]).read_bytes() == (pruned / names[2]).read_bytes()
    with pytest.raises(SystemExit):
        trainer.main(_args(root, tmp_path / "neg", 1, "--keep-checkpoints", "-1"))


def test_grad_clip_norm_caps_logs_and_is_part_of_the_run(data, tmp_path, capsys, monkeypatch):
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, grid = data
    import jax.numpy as jnp
    plain, loose, tight, again = (tmp_path / k for k in ("plain", "loose", "tight", "again"))
    trainer.main(_args(root, plain, 2))
    assert "grad_clip_norm" not in json.loads((plain / "run.json").read_text())
    assert "[CAP]" not in capsys.readouterr().out
    trainer.main(_args(root, loose, 2, "--grad-clip-norm", "1.0"))      # the optimizer's default
    log = capsys.readouterr().out
    norms = [float(line.split("largest ")[1].split(",")[0]) for line in log.splitlines()
             if line.startswith("[NORM]")]
    assert len(norms) == 2 and min(norms) > 0.0
    trainer.main(_args(root, tight, 2, "--grad-clip-norm", "1e-6"))
    log = capsys.readouterr().out
    assert min(norms) > 1e-6 and log.count("[CAP]") == 4                # 2 epochs x 2 batches, all capped
    assert "grad_clip_norm=1e-06" in log
    run = json.loads((tight / "run.json").read_text())
    assert run["grad_clip_norm"] == 1e-6

    def model_of(out):
        r = json.loads((out / "run.json").read_text())
        model, opt = trainer.build(r, N_STATE, N_PLEV, W, grid)
        full = (model, opt.init(eqx.filter(model, eqx.is_array)), jnp.asarray(0))
        got = eqx.tree_deserialise_leaves(str(out / "epoch_0001.eqx"), full)
        return [np.asarray(a) for a in jax.tree.leaves(eqx.filter(got[0], eqx.is_array))], got[1]

    a, b, c = (model_of(out) for out in (plain, loose, tight))
    for x, y in zip(a[0], b[0]):                                        # recording the norm changes nothing
        np.testing.assert_array_equal(x, y)
    assert any(not np.array_equal(x, y) for x, y in zip(a[0], c[0]))
    # Adam's first moment saw the capped gradients: far below the uncapped run's
    mu = [float(sum(np.sum(np.abs(np.asarray(v)) ** 2) for v in jax.tree.leaves(
        s[1][1][0].mu)) ** 0.5) for s in (b[1], c[1])]
    assert 0.0 < mu[1] <= 1e-6 * (1 + 1e-6) < mu[0]
    # resume: exact, and refused with another cap or none
    trainer.main(_args(root, again, 2, "--grad-clip-norm", "1e-6"))
    (again / "epoch_0001.eqx").unlink()
    for other in ((), ("--grad-clip-norm", "1e-5")):
        with pytest.raises(SystemExit, match="differ"):
            trainer.main(_args(root, again, 2, "--resume", *other))
    trainer.main(_args(root, again, 2, "--resume", "--grad-clip-norm", "1e-6"))
    assert (again / "epoch_0001.eqx").read_bytes() == (tight / "epoch_0001.eqx").read_bytes()
    for bad in ("0", "-1", "inf", "nan"):
        with pytest.raises(SystemExit):
            trainer.main(_args(root, tmp_path / "bad", 1, "--grad-clip-norm", bad))


def test_an_inert_leaf_stops_the_run_before_any_step(data, tmp_path, monkeypatch):
    root, _ = data
    import legoesm.training.inert_params as ip

    def refuse(grads):
        assert len(grads) > 5 and all(np.all(np.isfinite(v)) for v in grads.values())
        raise RuntimeError("inert leaf")

    monkeypatch.setattr(ip, "assert_no_inert", refuse)
    with pytest.raises(RuntimeError, match="inert leaf"):
        trainer.main(_args(root, tmp_path / "c", 1))
    assert not list((tmp_path / "c").glob("epoch_*.eqx"))


def test_degenerate_statistics_and_partly_bad_leaves_are_refused(data):
    root, grid = data
    stats = trainer.compute_stats(trainer.split_stores(root)["train"], grid.weights)
    static = dict(np.load(root / "grid_static.npz"))
    flat = {**stats, "change_std": np.where(np.arange(N_STATE) == 4, 0.0, stats["change_std"])}
    with pytest.raises(ValueError, match=r"change_std .* \[4\]"):
        trainer.make_features(flat, static, N_PLEV)
    with pytest.raises(ValueError, match="surface height"):
        trainer.make_features(stats, {**static, "surface_height_m": np.ones((3, 3))}, N_PLEV)
    import jax.numpy as jnp
    trainer.require_finite({"a": jnp.ones(3)}, "x")
    with pytest.raises(SystemExit, match="non-finite x"):       # one bad element is enough
        trainer.require_finite({"a": jnp.array([1.0, jnp.nan, 2.0])}, "x")


def test_single_precision_run_is_single_throughout_and_close_to_double(data, tmp_path, capsys,
                                                                       monkeypatch):
    root, grid = data
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    trainer.main(_args(root, tmp_path / "d", 2))
    trainer.main(_args(root, tmp_path / "s", 2, "--precision", "single"))
    assert "[GRADCHECK]" in capsys.readouterr().out          # gradient + finiteness gate ran
    run = json.loads((tmp_path / "s" / "run.json").read_text())
    assert run["precision"] == "single"
    import jax.numpy as jnp
    static = np.load(root / "grid_static.npz")
    model, opt = trainer.build(run, N_STATE, N_PLEV, W, trainer.make_grid(static, "single"))
    template = (model, opt.init(eqx.filter(model, eqx.is_array)), jnp.asarray(0))
    leaves = _leaves(tmp_path / "s" / "epoch_0001.eqx", template)
    assert all(v.dtype != jnp.float64 for v in leaves)
    rows = [[json.loads(line) for line in (tmp_path / k / "metrics.jsonl").read_text().splitlines()]
            for k in ("d", "s")]
    for d, s in zip(*rows):                                  # same seed, same data order
        np.testing.assert_allclose(s["train_loss"], d["train_loss"], rtol=2e-3)
        np.testing.assert_allclose(s["validation_loss"], d["validation_loss"], rtol=2e-3)
    losses = [[(r["train_loss"], r["validation_loss"]) for r in k] for k in rows]
    assert losses[0] != losses[1]                            # the precision reached the numbers
    # a double run cannot be resumed as single
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(root, tmp_path / "d", 2, "--precision", "single", "--resume"))


@pytest.mark.parametrize("partial", [False, True])
def test_resume_never_holds_a_second_copy_of_the_state(data, tmp_path, monkeypatch, partial):
    """The load gets shapes, not arrays: a freed second copy fragmented the GPU
    memory and the resumed width-512 step ran out of it."""
    import legoesm.ml.training as training
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = data
    extra = ("--checkpoint-every-steps", "1") if partial else ()
    trainer.main(_args(root, tmp_path, 2, *extra))
    want = (tmp_path / "epoch_0001.eqx").read_bytes()
    (tmp_path / "epoch_0001.eqx").unlink()
    original, seen = training.load_checkpoint, []

    def spy(template, path):
        seen.append(path.name)
        leaves = jax.tree.leaves(template[:2], is_leaf=lambda v: isinstance(v, jax.ShapeDtypeStruct))
        assert sum(isinstance(v, jax.ShapeDtypeStruct) for v in leaves) > 5
        assert not any(isinstance(v, jax.Array) for v in leaves)
        return original(template, path)

    monkeypatch.setattr(training, "load_checkpoint", spy)
    trainer.main(_args(root, tmp_path, 2, *extra, "--resume"))
    assert seen == ["partial.eqx" if partial else "epoch_0000.eqx"]    # one load only
    assert (tmp_path / "epoch_0001.eqx").read_bytes() == want


def test_stats_data_normalises_a_subset_with_the_full_set(data, tmp_path, monkeypatch):
    import shutil
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, grid = data
    subset = tmp_path / "subset"                     # links, as the sample-count runs use
    subset.mkdir()
    shutil.copy(root / "grid_static.npz", subset)
    train = sorted(root / f"{t}.zarr" for t in TAGS if t[:4] in ("1957", "1960"))
    for store in (train[0], root / "1958-01-01T00.zarr"):
        (subset / store.name).symlink_to(store)
    own, common = tmp_path / "own", tmp_path / "common"
    flag = ("--stats-data", str(root))
    trainer.main(_args(subset, own, 1))
    trainer.main(_args(subset, common, 1, *flag))
    run = json.loads((common / "run.json").read_text())
    assert run["stats_data"] == str(root.resolve()) and len(run["train"]) == 1
    assert "stats_data" not in json.loads((own / "run.json").read_text())
    got, want = dict(np.load(common / "stats.npz")), trainer.compute_stats(train, grid.weights)
    for k in want:
        np.testing.assert_array_equal(got[k], want[k])
    assert not np.array_equal(np.load(own / "stats.npz")["std"], got["std"])
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(subset, common, 1, "--resume"))
    trainer.main(_args(subset, common, 1, *flag, "--resume"))
    st = dict(np.load(subset / "grid_static.npz"))
    moved = tmp_path / "moved"
    moved.mkdir()
    np.savez(moved / "grid_static.npz", **{**st, "lat_deg": st["lat_deg"] + 1})
    with pytest.raises(SystemExit, match="not on the grid"):
        trainer.main(_args(subset, tmp_path / "x", 1, "--stats-data", str(moved)))
    np.savez(moved / "grid_static.npz", **st)
    with pytest.raises(SystemExit, match="no training samples"):
        trainer.main(_args(subset, tmp_path / "y", 1, "--stats-data", str(moved)))


def test_extra_directories_train_and_validate_but_not_normalise(data, tmp_path, capsys,
                                                                 monkeypatch):
    import shutil
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = data
    shifted = tmp_path / "shifted"
    shutil.copytree(root, shifted)
    for store in sorted(shifted.glob("*.zarr")):      # far from the main samples
        x, y = (v + 100.0 for v in trainer.load_pair(store))
        x[..., W] -= 100.0                            # still no vertical velocity at the start
        shutil.rmtree(store)
        xr.Dataset({"x": (("lat", "lon", "channel"), x), "y": (("lat", "lon", "channel"), y)}
                   ).to_zarr(str(store), mode="w")
    plain, both = tmp_path / "plain", tmp_path / "both"
    trainer.main(_args(root, plain, 1))
    trainer.main(_args(root, both, 1, "--extra-data", str(shifted)))
    log = capsys.readouterr().out
    assert f"[SPLIT] {shifted}: train 3 validation 1 test 1 (not read)" in log
    run = json.loads((both / "run.json").read_text())
    assert run["data"] == str(root.resolve()) and run["extra_data"] == [str(shifted.resolve())]
    want = {d: sorted(str((d / f"{t}.zarr").resolve()) for t in TAGS if t[:4] in ("1957", "1960"))
            for d in (root, shifted)}
    assert sorted(run["train"]) == sorted(want[root] + want[shifted])
    assert sorted(run["validation"]) == sorted(
        str((d / "1958-01-01T00.zarr").resolve()) for d in (root, shifted))
    for k, v in np.load(plain / "stats.npz").items():       # statistics: --data only
        np.testing.assert_array_equal(np.load(both / "stats.npz")[k], v)
    row = json.loads((both / "metrics.jsonl").read_text().splitlines()[0])
    per = row["validation_loss_by_dir"]
    assert sorted(per) == sorted([str(root), str(shifted)])
    np.testing.assert_allclose(row["validation_loss"], np.mean(list(per.values())), rtol=1e-12)
    assert per[str(shifted)] > 10 * per[str(root)]           # it really scored the shifted copy
    for extra in ([str(root)], [str(shifted), str(shifted)]):
        with pytest.raises(SystemExit, match="twice"):
            trainer.main(_args(root, tmp_path / "x", 1, "--extra-data", *extra))
    moving = tmp_path / "moving"                     # a dropped input channel that varies
    shutil.copytree(shifted, moving)
    store = moving / "1957-01-01T00.zarr"
    x, y = trainer.load_pair(store)
    x[..., W] += 1.0
    shutil.rmtree(store)
    xr.Dataset({"x": (("lat", "lon", "channel"), x), "y": (("lat", "lon", "channel"), y)}
               ).to_zarr(str(store), mode="w")
    with pytest.raises(ValueError, match="constant over the training statistics"):
        trainer.main(_args(root, tmp_path / "m", 1, "--extra-data", str(moving)))
    empty = tmp_path / "empty"
    empty.mkdir()
    shutil.copy(shifted / "grid_static.npz", empty)
    with pytest.raises(SystemExit, match="no training samples"):
        trainer.main(_args(root, tmp_path / "e", 1, "--extra-data", str(empty)))
    g = dict(np.load(shifted / "grid_static.npz"))
    np.savez(shifted / "grid_static.npz", **{**g, "lat_deg": g["lat_deg"] + 1.0})
    with pytest.raises(SystemExit, match="not on the grid"):
        trainer.main(_args(root, tmp_path / "y", 1, "--extra-data", str(shifted)))


@pytest.mark.parametrize('stop_step', [1, 2, 3])
def test_mid_epoch_resume_exact_x64(data, tmp_path, monkeypatch, stop_step):
    """Real SFNO, including a short final batch and a later-epoch interruption."""
    from legoesm.ml import training
    import jax.numpy as jnp
    import os
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, grid = data
    full, resumed = tmp_path / 'full', tmp_path / 'resumed'
    extra = ('--checkpoint-every-steps', '1')
    trainer.main(_args(root, full, 2, *extra))
    original = training.save_checkpoint

    def interrupted(tree, path, **kwargs):
        original(tree, path, **kwargs)
        if Path(path).name == 'partial.eqx' and int(tree[2]['global_step']) == stop_step:
            raise RuntimeError('planted walltime interruption')

    monkeypatch.setattr(training, 'save_checkpoint', interrupted)
    with pytest.raises(RuntimeError, match='planted walltime'):
        trainer.main(_args(root, resumed, 2, *extra))
    monkeypatch.setattr(training, 'save_checkpoint', original)
    run_b = json.loads((resumed / 'run.json').read_text())
    initial_model, initial_opt = trainer.build(run_b, N_STATE, N_PLEV, W, grid)
    initial_state = initial_opt.init(eqx.filter(initial_model, eqx.is_array))
    interrupted_state = training.load_checkpoint(
        (initial_model, initial_state, trainer.progress_template(run_b)), resumed / 'partial.eqx')
    trainer.main(_args(root, resumed, 2, *extra, '--resume'))
    run = json.loads((full / 'run.json').read_text())
    model, opt = trainer.build(run, N_STATE, N_PLEV, W, grid)
    template = (model, opt.init(eqx.filter(model, eqx.is_array)), jnp.asarray(0))
    a, b = [_leaves(p / 'epoch_0001.eqx', template) for p in (full, resumed)]
    diffs = []
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
        diffs.append(float(np.max(np.abs(np.asarray(x) - np.asarray(y)))))
    rows = [[json.loads(s) for s in (p / 'metrics.jsonl').read_text().splitlines()]
            for p in (full, resumed)]
    assert [r['epoch'] for r in rows[1]] == [0, 1]
    for x, y in zip(*rows):
        assert {k: v for k, v in x.items() if k != 'seconds'} == {
            k: v for k, v in y.items() if k != 'seconds'}
    floating = [x for x in a if np.issubdtype(x.dtype, np.floating)]
    assert floating and all(x.dtype == np.float64 for x in floating)
    # Reset Adam/schedule at resume: parity MUST fail on these nonzero updates.
    m, opt_b, p = training.load_checkpoint(
        (model, opt.init(eqx.filter(model, eqx.is_array)), trainer.progress_template(run_b)),
        resumed / 'partial.eqx')
    assert int(p['global_step']) == 4
    assert any(not np.array_equal(x, y) for x, y in zip(
        jax.tree.leaves(opt_b), jax.tree.leaves(opt.init(eqx.filter(m, eqx.is_array)))))
    artifact = os.environ.get('SFNO_R3_ROOT')
    if artifact:
        Path(artifact, f'parity_step{stop_step}.json').write_text(json.dumps({
            'stop_step': stop_step, 'n_model_optimizer_epoch_leaves': len(a),
            'leaf_max_abs_differences': diffs, 'losses_identical': True,
            'full_losses': [r['train_loss'] for r in rows[0]],
            'resumed_losses': [r['train_loss'] for r in rows[1]],
            'precision': 'double', 'n_training_starts': 3,
            'batch_size': 2, 'epochs': 2}, indent=2))
    if stop_step == 1:
        # A nonempty Adam state was saved at update one (LR=0, moments !=0).
        # Actually resume with reset moments AND schedule; exact parity fails.
        m_saved, opt_saved, p_saved = interrupted_state
        assert any(not np.array_equal(x, y) for x, y in zip(
            jax.tree.leaves(opt_saved), jax.tree.leaves(initial_state)))
        original((m_saved, initial_state, p_saved), resumed / 'partial.eqx')
        for path in resumed.glob('epoch_*.eqx'):
            path.unlink()  # only this test's own generated checkpoints
        trainer.main(_args(root, resumed, 2, *extra, '--resume'))
        corrupt = _leaves(resumed / 'epoch_0001.eqx', template)
        n_model = len(jax.tree.leaves(eqx.filter(model, eqx.is_array)))
        assert any(not np.array_equal(x, y) for x, y in zip(a[:n_model], corrupt[:n_model]))


def test_partial_controls_refuse_planted_changes():
    run = dict(train=list(range(7)), batch_size=3, seed=3, epochs=4)
    p = trainer.progress_template(run)
    order, state = trainer.epoch_order(3, 1, 7)
    p.update(epoch=np.asarray(1), next_sample=np.asarray(3), global_step=np.asarray(4),
             order=order, rng_state=state)
    p['losses'][0] = 0.125
    trainer.validate_progress(p, run)
    for field in ('version', 'next_sample', 'global_step', 'order', 'rng_state', 'run_hash', 'losses'):
        bad = {k: v.copy() for k, v in p.items()}
        if field == 'losses':
            bad[field][0] = np.nan
        else:
            bad[field].flat[0] += 1
        with pytest.raises(SystemExit, match='partial'):
            trainer.validate_progress(bad, run)


# --- model-level data ------------------------------------------------------

KM = 4


@pytest.fixture(scope="module")
def native_data(tmp_path_factory):
    root = tmp_path_factory.mktemp("native")
    grid = create_gaussian_grid(6, dealiasing="quadratic")
    rng = np.random.default_rng(1)
    ak, bk = np.linspace(3000.0, 0.0, KM + 1), np.linspace(0.0, 1.0, KM + 1)
    names = ["ps"] + [f"{v}_{k:02d}" for v in ("u", "v", "t", "delz", "w", "q") for k in range(KM)]
    np.savez(root / "grid_static.npz", lat_deg=np.rad2deg(np.asarray(grid.lat)),
             lon_deg=np.rad2deg(np.asarray(grid.lon)),
             surface_height_m=rng.uniform(0.0, 2000.0, (grid.n_lat, grid.n_lon)).astype(np.float32),
             channels=np.array(names), plev_pa=np.zeros(0), ak_pa=ak, bk=bk,
             n_max=6, dealiasing="quadratic")
    noise = lambda s: s * rng.normal(size=(grid.n_lat, grid.n_lon, KM))  # noqa: E731
    for tag in TAGS:
        fields = lambda d: np.concatenate([  # noqa: E731
            9.5e4 + 1e3 * rng.normal(size=(grid.n_lat, grid.n_lon, 1)), noise(10.0), noise(10.0),
            260.0 + noise(10.0), -3000.0 + noise(50.0), noise(d), np.abs(noise(5e-3))], axis=-1)
        x, y = fields(0.0), fields(0.1)
        xr.Dataset({"x": (("lat", "lon", "channel"), x.astype(np.float32)),
                    "y": (("lat", "lon", "channel"), y.astype(np.float32))}, attrs={"hours": 3.0}
                   ).to_zarr(str(root / f"{tag}.zarr"), mode="w")
    return root, grid


@pytest.mark.parametrize("precision", ["double", "single"])
def test_native_model_output_has_the_input_totals(native_data, precision):
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    from legoesm.grids.neural_conservation import native_totals
    root, grid = native_data
    stores = trainer.split_stores(root)["train"]
    stats, static = trainer.compute_stats(stores, grid.weights), np.load(root / "grid_static.npz")
    n_state = static["channels"].size
    pair = trainer.load_pair(stores[0])
    inp, _, _ = trainer.make_features(stats, static, 0)(*pair)
    run = dict(train=[0], batch_size=1, embed_dim=4, n_blocks=1, warmup_steps=1, epochs=1, seed=0,
               spectral_weights="per_degree_complex", precision=precision)
    const = np.flatnonzero(trainer.constant_inputs(stats))
    assert const.tolist() == list(range(1 + 4 * KM, 1 + 5 * KM))         # w
    mean, std = trainer.normalisation(stats)
    geometry = (FV3_GRAV * np.asarray(static["surface_height_m"], dtype=np.float64),
                static["ak_pa"], static["bk"], np.asarray(grid.grid_area))
    start = jax.numpy.asarray(pair[0], dtype=np.float64)          # the stored input itself
    run_grid = trainer.make_grid(static, precision)
    want = native_totals(trainer.unpack_native(start), *geometry)
    error = {}
    model, _ = trainer.build(run, n_state, 0, const, run_grid,
                             trainer.make_projection(static, stats, 1e-8))
    for delivered in (True, False):
        out = np.asarray(model(jax.numpy.asarray(inp), run_grid, start if delivered else None),
                         np.float64) * std + mean
        got = native_totals(trainer.unpack_native(out), *geometry)
        error[delivered] = {k: abs(float(got[k] / want[k]) - 1.0) for k in want}
    assert max(error[True].values()) < 1e-12, error
    assert min(error[False].values()) > 1e-6, error            # the raw output: not closed


def test_native_training_runs_resumes_and_needs_its_flag(native_data, data, tmp_path, monkeypatch):
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = native_data
    flag = ("--conserve-q-width", "1e-8", "--gradient-checkpoint")
    out = tmp_path / "run"
    trainer.main(_args(root, out, 2, *flag))
    run = json.loads((out / "run.json").read_text())
    assert run["conserve_q_width"] == 1e-8 and run["gradient_checkpoint"] is True
    whole = [json.loads(line)["train_loss"] for line in (out / "metrics.jsonl").read_text().splitlines()]
    (out / "epoch_0001.eqx").unlink()
    trainer.main(_args(root, out, 2, *flag, "--resume"))
    old = {k: v for k, v in run.items() if k != "loss_on"}      # trained through the step
    (out / "run.json").write_text(json.dumps(old))
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(root, out, 2, *flag, "--resume"))
    again = [json.loads(line)["train_loss"] for line in (out / "metrics.jsonl").read_text().splitlines()]
    assert np.all(np.isfinite(whole)) and whole == again
    with pytest.raises(SystemExit, match="model-level"):
        trainer.main(_args(root, tmp_path / "a", 1))
    with pytest.raises(SystemExit, match="model-level"):
        trainer.main(_args(data[0], tmp_path / "b", 1, *flag[:2]))
    for bad in ("0", "-1e-8", "nan", "inf"):
        with pytest.raises(SystemExit, match="positive and finite"):
            trainer.main(_args(root, tmp_path / "c", 1, f"--conserve-q-width={bad}"))


@pytest.mark.parametrize("precision,tol", [("double", 1e-12), ("single", 1e-5)])
def test_wind_scalars_of_known_winds_and_back(precision, tol):
    import jax.numpy as jnp
    from legoesm.grids.gaussian import sh_analysis_3d, uv_from_vordiv_3d
    dtype = {"double": jnp.float64, "single": jnp.float32}[precision]
    grid = create_gaussian_grid(20, dealiasing="linear", run_dtype=dtype)
    s, c = (np.asarray(a, np.float64)[:, None, None] for a in (grid.sin_lat, grid.cos_lat))
    shape = (grid.n_lat, grid.n_lon, 1)
    near = lambda a, b: np.testing.assert_allclose(  # noqa: E731
        np.asarray(a, np.float64), np.broadcast_to(b, np.shape(a)), atol=30 * tol)
    # solid-body rotation u = 10 cos(lat): vorticity 20 sin(lat) / a, one harmonic of
    # degree 1; times sin(lat): (20 / a) P2(sin(lat)), one harmonic of degree 2
    u = jnp.asarray(np.broadcast_to(10.0 * c, shape), dtype)
    got = trainer.wind_scalars(grid, u, 0.0 * u)
    assert got.dtype == dtype
    want = (20.0 * s / np.sqrt(2.0), 0.0, 10.0 * (3.0 * s ** 2 - 1.0) / np.sqrt(6.0), 0.0)
    for k, w in enumerate(want):
        near(got[..., k], np.broadcast_to(w, shape)[..., 0])
    # any band-limited wind: its two parts give it back, and in the right order
    rng = np.random.default_rng(0)
    hat = sh_analysis_3d(grid, jnp.asarray(rng.normal(size=(*shape[:2], 4)), dtype))
    hat = hat * (np.asarray(grid.ls)[:, None] > 0) * 1e-6
    vor, div = hat[:, :2], hat[:, 2:]
    u, v = (a / c for a in uv_from_vordiv_3d(grid, vor, div))
    scalars = trainer.wind_scalars(grid, u.astype(dtype), v.astype(dtype))
    size = float(np.abs(np.asarray(u)).max())
    for a, b in zip(trainer.wind_from_scalars(grid, scalars[..., :4]), (u, v)):
        assert np.abs(np.asarray(a) - np.asarray(b)).max() < 100 * tol * size
    turned, _ = (a / c for a in uv_from_vordiv_3d(grid, vor, 0.0 * div))
    rotational = scalars[..., :4].at[..., 2:].set(0.0)
    assert np.abs(np.asarray(trainer.wind_from_scalars(grid, rotational)[0])
                  - np.asarray(turned)).max() < 100 * tol * size


def _flow(grid, u=0.0, t=280.0, ps=1e5, q=0.0):
    column = lambda a: np.broadcast_to(  # noqa: E731
        np.asarray(a, np.float64)[..., None], (grid.n_lat, grid.n_lon, KM))
    fields = dict(u=column(u), v=column(0.0), t=column(t), q=column(q),
                  ps=np.broadcast_to(np.asarray(ps, np.float64), (grid.n_lat, grid.n_lon)))
    return {k: jax.numpy.asarray(a, grid.weights.dtype) for k, a in fields.items()}


@pytest.mark.parametrize("precision,tol", [("double", 1e-9), ("single", 2e-3)])
def test_start_rates_of_known_flows(precision, tol):
    from legoesm import constants
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV
    grid = create_gaussian_grid(20, dealiasing="linear", run_dtype={
        "double": jax.numpy.float64, "single": jax.numpy.float32}[precision])
    lat, lon = (np.asarray(a, np.float64) for a in (grid.lat, grid.lon))
    s, c, lon = np.sin(lat)[:, None], np.cos(lat)[:, None], lon[None, :]
    flat = dict(ak_pa=np.linspace(3000.0, 0.0, KM + 1), bk=np.linspace(0.0, 1.0, KM + 1),
                surface_height_m=0.0 * s * lon)

    def check(static, state, **want):          # per second; not named = 0
        got = np.asarray(trainer.start_rates(static, grid.weights.dtype)(grid, state), np.float64)
        assert got.shape == (grid.n_lat, grid.n_lon, 4 * KM + 1)
        size = dict(t=1e-4, q=1e-7, rotational=1e-3, divergent=1e-3, lnps=1e-5)
        for i, (name, scale) in enumerate(size.items()):
            x = got[..., i * KM:(i + 1) * KM]
            w = np.broadcast_to(want.get(name, 0.0), got.shape[:2])[..., None]
            assert np.abs(x - w).max() < tol * scale, (name, np.abs(x - w).max(), scale)

    # solid-body rotation carries T and q round; its Coriolis and centrifugal
    # force, -C sin(lat) cos(lat) northward, is a gradient: divergent part only
    wind, a = 20.0, constants.R_earth
    force = wind ** 2 / a + 2.0 * constants.Omega * wind
    push = force * (3.0 * s ** 2 - 1.0) / np.sqrt(6.0)
    q = 5e-3 * (1.0 + 0.5 * c ** 2 * np.sin(2.0 * lon))      # passive: no effect on the wind
    check(flat, _flow(grid, u=wind * c * np.ones_like(lon), q=q), divergent=push,
          q=-5e-3 * wind / a * c ** 2 * np.cos(2.0 * lon))
    got = np.asarray(trainer.start_rates(flat, grid.weights.dtype)(grid, _flow(
        grid, u=wind * c * np.ones_like(lon), t=280.0 + 3.0 * c ** 2 * np.cos(2.0 * lon), q=q)))
    want = (6.0 * wind / a * c ** 2 * np.sin(2.0 * lon), -5e-3 * wind / a * c ** 2 * np.cos(2.0 * lon))
    for i, w in enumerate(want):
        assert np.abs(got[..., i * KM:(i + 1) * KM] - w[..., None]).max() < tol * np.abs(w).max()
    # what is finer than the truncation has no effect, not through products either
    wavy, fine = wind * c + 5.0 * c ** 10 * np.cos(10.0 * lon), 1e-3 * c ** 18 * np.cos(18.0 * lon)
    got = [np.asarray(trainer.start_rates(flat, grid.weights.dtype)(
        grid, _flow(grid, u=wavy, q=q + z)))[..., KM:2 * KM]
           for z in (0.0, fine)]
    assert np.abs(got[1] - got[0]).max() < tol * np.abs(got[0]).max()
    # at rest: the force down a surface pressure wave of degree 2 ...
    wave = 1e-3 * c ** 2 * np.cos(2.0 * lon)
    check(flat, _flow(grid, ps=1e5 * np.exp(wave)),
          divergent=constants.R_d * 280.0 * np.sqrt(6.0) / a * wave)
    # ... and none where the pressure falls with the height of the ground
    hill = 500.0 * c ** 2 * np.cos(2.0 * lon)
    check({**flat, "surface_height_m": hill},
          _flow(grid, ps=1e5 * np.exp(-FV3_GRAV * hill / (constants.R_d * 280.0))))


def test_carried_fields_of_known_flows():
    from legoesm import constants
    grid = create_gaussian_grid(20, dealiasing="linear")
    lat, lon = (np.asarray(a, np.float64) for a in (grid.lat, grid.lon))
    s, c, lon = np.sin(lat)[:, None], np.cos(lat)[:, None], lon[None, :]
    static = dict(ak_pa=np.linspace(3000.0, 0.0, KM + 1), bk=np.linspace(0.0, 1.0, KM + 1),
                  surface_height_m=0.0 * s * lon)
    fields, wind = trainer.carried_fields(static, jax.numpy.float64, 3.0), 20.0
    part = lambda a, i: a[..., i * KM:(i + 1) * KM]                       # noqa: E731

    # solid-body rotation: every field turns by the same angle, the wind vector too
    turn = wind * 10800.0 / constants.R_earth
    humid = lambda lon: 5e-3 * (1.0 + 0.5 * c ** 2 * np.sin(2.0 * lon))   # noqa: E731
    got = np.asarray(fields(grid, _flow(grid, u=wind * c * np.ones_like(lon), q=humid(lon))))
    assert got.shape == (grid.n_lat, grid.n_lon, 6 * KM)
    for i, (want, tol) in enumerate((
            (0.0 * lon * c, 1e-3), (humid(lon - turn) - humid(lon), 1e-6),
            (wind * c * (np.cos(turn) - 1.0) * np.ones_like(lon), 1e-3),
            (-wind * s * c * np.sin(turn) * np.ones_like(lon), 1e-3))):
        assert np.abs(want).max() > 10.0 * tol or i == 0
        assert np.abs(part(got, i) - want[..., None]).max() < tol, i
    parts = trainer.wind_scalars(grid, *(jax.numpy.asarray(part(got, i)) for i in (2, 3)))
    np.testing.assert_allclose(got[..., 4 * KM:], np.asarray(parts)[..., :2 * KM], atol=1e-12)

    # a balanced flow is its own forecast: the step has nothing to correct ...
    state = _flow(grid, u=wind * c * np.ones_like(lon), q=5e-3 * c ** 2 * np.ones_like(lon),
                  ps=1e5 * np.exp(-(constants.R_earth * constants.Omega * wind + wind ** 2 / 2.0)
                                  * s ** 2 / (constants.R_d * 280.0)) * np.ones_like(lon))
    zero = {k: 0.0 * v for k, v in state.items()}
    got = np.asarray(fields(grid, state, zero))
    for i, tol in enumerate((0.01, 1e-6, 0.05, 0.05)):
        assert np.abs(part(got, i)).max() < tol, i
    # ... but it takes back a wrong humidity and most of a wrong wind
    got = np.asarray(fields(grid, state, {**zero, "q": zero["q"] + 1e-3, "v": zero["v"] + 1.0}))
    assert np.abs(part(got, 1) + 1e-3).max() < 1e-5
    wild = {k: -3.0 * v if k == "ps" else 100.0 * (v + 1.0) for k, v in state.items()}
    assert np.isfinite(np.asarray(fields(grid, state, wild))).all()
    middle = np.abs(lat) < 1.0
    assert -1.3 < part(got, 3)[middle].min() and part(got, 3)[middle].max() < -0.7


def test_start_rates_on_a_gpu(monkeypatch):
    """Products default to TF32 on an A100, too coarse for the pressure force; the
    grid's transform tables as constants would not fit beside the reserved memory."""
    monkeypatch.setenv("LEGOESM_SH_GEMM", "1")
    grid = create_gaussian_grid(20, dealiasing="linear", run_dtype=jax.numpy.float32)
    static = dict(ak_pa=np.linspace(3000.0, 0.0, KM + 1), bk=np.linspace(0.0, 1.0, KM + 1),
                  surface_height_m=np.zeros((grid.n_lat, grid.n_lon)))

    def products(jaxpr):
        for e in jaxpr.eqns:
            if e.primitive.name == "dot_general":
                yield e.params["precision"]
            for v in e.params.values():
                if hasattr(v, "jaxpr"):
                    yield from products(v.jaxpr)

    with jax.default_matmul_precision("tensorfloat32"):
        traced, _, _ = eqx.filter_make_jaxpr(trainer.start_rates(static, jax.numpy.float32))(
            grid, _flow(grid))
    assert max(np.size(c) for c in traced.consts) <= grid.n_lat * grid.n_lon < grid.n_lat * grid.ls.size
    found = list(products(traced.jaxpr))
    assert found and all(p is not None and set(p) == {jax.lax.Precision.HIGHEST} for p in found)


def test_rates_at_a_predicted_state(monkeypatch):
    """The rates of ``state + change``, of which only the large scales count, and
    their derivative (the second stage trains the first through them)."""
    from jax.test_util import check_grads
    grid = create_gaussian_grid(20, dealiasing="linear", run_dtype=jax.numpy.float64)
    static = dict(ak_pa=np.linspace(3000.0, 0.0, KM + 1), bk=np.linspace(0.0, 1.0, KM + 1),
                  surface_height_m=300.0 * np.cos(np.asarray(grid.lat))[:, None] ** 2
                  * np.cos(2.0 * np.asarray(grid.lon))[None, :])
    c, lon = np.cos(np.asarray(grid.lat))[:, None], np.asarray(grid.lon)[None, :]
    wave = lambda m, size: size * c ** m * np.cos(m * lon + size)  # noqa: E731  degree m
    state = _flow(grid, u=20.0 * c + wave(3, 5.0), t=280.0 + wave(2, 8.0), ps=1e5 + wave(4, 900.0),
                  q=5e-3 + wave(3, 1e-3))
    change = _flow(grid, u=wave(4, 2.0), t=wave(3, 1.0), ps=wave(2, 300.0), q=wave(5, 2e-4))
    change["v"] = change["u"][:, ::-1]
    rates = trainer.start_rates(static, jax.numpy.float64)
    size = np.abs(np.asarray(rates(grid, state))).max((0, 1))
    near = lambda a, b, tol: np.all(np.abs(np.asarray(a - b)).max((0, 1)) < tol * size)  # noqa: E731
    later, moved = rates(grid, state, change), rates(grid, {**{k: state[k] + change[k] for k in state},
                                                            "ps": state["ps"] * np.exp(change["ps"] / state["ps"])})
    assert near(later, moved, 1e-10) and not near(later, rates(grid, state), 1e-2)
    check_grads(lambda d: rates(grid, state, d) / size, (change,), order=1, modes=["rev"],
                atol=1e-4, rtol=1e-4, eps=1e-4)
    monkeypatch.setattr(trainer, "LATER_DEGREE", 6)
    fine = {k: v + jax.numpy.asarray(wave(9, 1.0))[..., None] * (k == "t") if k != "ps" else v
            for k, v in change.items()}
    assert near(rates(grid, state, fine), rates(grid, state, change), 1e-10)


@pytest.mark.parametrize("mode,rates,stages,carry,substeps", [
    ("inputs", False, 1, None, 1), ("both", False, 1, None, 1), ("both", True, 1, None, 1),
    (None, True, 1, None, 1), ("both", True, 2, None, 1), ("both", True, 1, 3.0, 1),
    (None, False, 1, 3.0, 1), ("both", True, 2, 3.0, 1), ("both", False, 2, 3.0, 1),
    ("both", True, 1, 1.5, 2), (None, False, 1, None, 3)])
def test_extra_input_runs_resume_and_are_recorded(native_data, data, tmp_path, monkeypatch, mode, rates,
                                                  stages, carry, substeps):
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = native_data
    flag = ("--conserve-q-width", "1e-8", "--spectral-weights", "per_degree_complex")
    more = (*(("--wind-scalars", mode) if mode else ()), *(("--start-rates",) if rates else ()),
            *(("--stages", "2", "--n-blocks", "2") if stages == 2 else ()),
            *(("--carry-hours", str(carry)) if carry else ()),
            *(("--substeps", str(substeps)) if substeps > 1 else ()))
    out = tmp_path / "run"
    trainer.main(_args(root, out, 2, *flag, *more))
    run, stats = json.loads((out / "run.json").read_text()), dict(np.load(out / "stats.npz"))
    assert run.get("wind_scalars") == mode and run.get("start_rates", False) is rates
    assert run.get("stages", 1) == stages and ("stages" in run) == (stages == 2)
    assert run.get("carry_hours") == carry and ("carry_hours" in run) == bool(carry)
    assert run.get("substeps", 1) == substeps and ("substeps" in run) == (substeps > 1)
    size = {"wind_scalar_std": 4 * KM if mode else None, "start_rate_std": 4 * KM + 1 if rates else None,
            "carried_std": 6 * KM if carry else None}
    for k, n in size.items():
        assert (k in stats) == (n is not None) and (n is None or (stats[k].shape == (n,) and stats[k].min() > 0))
    n = np.load(root / "grid_static.npz")["channels"].size
    model, _ = trainer.build(run, n, 0, np.flatnonzero(trainer.constant_inputs(stats)),
                             trainer.make_grid(np.load(root / "grid_static.npz"), "double"),
                             stats=stats, static=np.load(root / "grid_static.npz"))
    assert (model.second is None) == (stages == 1) and len(model.net.blocks) == 1
    assert model.steps == substeps
    if stages == 2:             # the first input, the guess, the rates there, the step towards it
        assert model.second.encoder.weight.shape[1] == (
            len(model.keep) + n + (4 * KM + 1) * rates + 6 * KM * bool(carry))
    assert len(model.keep) == n - KM + trainer.N_STATIC + sum(k or 0 for k in size.values())
    assert model.net.decoder.weight.shape[0] == n + (2 * KM if mode == "both" else 0)
    whole = (out / "metrics.jsonl").read_text()
    (out / "epoch_0001.eqx").unlink()
    trainer.main(_args(root, out, 2, *flag, *more, "--resume"))
    keep = lambda text: [{k: v for k, v in json.loads(q).items() if "loss" in k}  # noqa: E731
                         for q in text.splitlines()]
    assert np.isfinite([q[k] for q in keep(whole) for k in ("train_loss", "validation_loss")]).all()
    assert keep(whole) == keep((out / "metrics.jsonl").read_text())
    with pytest.raises(SystemExit, match="differ"):
        trainer.main(_args(root, out, 2, *flag, "--resume"))
    with pytest.raises(SystemExit, match="model-level"):
        trainer.main(_args(data[0], tmp_path / "b", 1, *more))
    with pytest.raises(SystemExit, match="needs --start-rates"):
        trainer.main(_args(root, tmp_path / "c", 1, *flag, "--stages", "2"))
    with pytest.raises(SystemExit, match="forecasts are"):
        trainer.main(_args(root, tmp_path / "d", 1, *flag, "--carry-hours", "6"))


def test_two_steps_are_the_network_applied_to_its_own_result(native_data, tmp_path, monkeypatch):
    """Two steps in one forecast against the one-step network, its result put through the
    trainer's own input pipeline, and the same network again."""
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = native_data
    out = tmp_path / "run"
    trainer.main(_args(root, out, 1, "--conserve-q-width", "1e-8", "--wind-scalars", "both",
                       "--start-rates", "--carry-hours", "1.5", "--substeps", "2"))
    run, stats = json.loads((out / "run.json").read_text()), dict(np.load(out / "stats.npz"))
    static = np.load(root / "grid_static.npz")
    grid, const = trainer.make_grid(static, "double"), np.flatnonzero(trainer.constant_inputs(stats))
    mean, std = trainer.normalisation(stats)
    two, _ = trainer.build(run, static["channels"].size, 0, const, grid, stats=stats, static=static)
    two = eqx.tree_at(lambda m: m.net.decoder.weight, two, replace_fn=lambda w: 30.0 * w)
    one = dataclasses.replace(two, steps=1)
    features = trainer.make_features(stats, static, 0, trainer.extra_inputs(
        run, static, grid.weights.dtype), grid)
    x = trainer.load_pair(run["train"][0])[0].astype(np.float64)
    first = features(x, x)[0].astype(np.float64)
    middle = np.asarray(one(first, grid)) * std + mean
    assert np.abs((middle - x) / std)[..., 0].max() > 1e-3          # not a trivial first step
    middle[..., const] = stats["mean"][const]
    by_hand = one(features(middle, middle)[0].astype(np.float64), grid)
    np.testing.assert_allclose(two(first, grid), by_hand, atol=1e-5)          # the inputs are fp32
    assert np.abs(np.asarray(two(first, grid)) - np.asarray(one(first, grid))).max() > 1e-3


def test_prefetch_keeps_the_order_and_raises_at_the_failing_item():
    assert list(trainer.prefetch(lambda i: i * i, range(7))) == [i * i for i in range(7)]
    got = []
    with pytest.raises(ZeroDivisionError):
        for v in trainer.prefetch(lambda i: 1 / (3 - i), range(6)):
            got.append(v)
    assert len(got) == 3


def with_vertical_wind(src, dst):
    """A copy whose starts have a vertical wind, as states the core has run."""
    import shutil
    w = slice(1 + 4 * KM, 1 + 5 * KM)
    shutil.copytree(src, dst)
    for k, store in enumerate(sorted(dst.glob("*.zarr"))):
        x, y = trainer.load_pair(store)
        x = x.copy()
        x[..., w] = np.random.default_rng(k).normal(size=x[..., w].shape)
        shutil.rmtree(store)
        xr.Dataset({"x": (("lat", "lon", "channel"), x), "y": (("lat", "lon", "channel"), y)},
                   attrs={"hours": 3.0}).to_zarr(str(store), mode="w")
    return dst


def test_starts_the_core_has_run_are_shown_without_their_vertical_wind(native_data, tmp_path,
                                                                       monkeypatch):
    for k in trainer.SH_ENV:
        monkeypatch.delenv(k, raising=False)
    root, _ = native_data
    run_on = with_vertical_wind(root, tmp_path / "run_on")
    common = ("--conserve-q-width", "1e-8", "--start-rates", "--stats-data", str(root))
    with pytest.raises(ValueError, match="varies here"):
        trainer.main(_args(run_on, tmp_path / "refused", 1, *common))
    trainer.main(_args(run_on, tmp_path / "a", 1, *common, "--hold-constant-inputs"))
    trainer.main(_args(root, tmp_path / "b", 1, *common))
    a, b = (json.loads((tmp_path / r / "run.json").read_text()) for r in "ab")
    assert a["hold_constant_inputs"] is True and "hold_constant_inputs" not in b
    # the vertical wind of the start changes nothing, neither the input nor the target
    la, lb = ([json.loads(q)["validation_loss"] for q in
               (tmp_path / r / "metrics.jsonl").read_text().splitlines()] for r in "ab")
    assert la == lb


TWO_STAGES = ("--conserve-q-width", "1e-8", "--wind-scalars", "both", "--start-rates",
              "--stages", "2", "--n-blocks", "2", "--batch-size", "1")


@pytest.fixture(scope="module")
def two_steps(native_data, tmp_path_factory):
    """``(pairs, their continuations, a trained run)``: two training starts, one validation."""
    import shutil
    top = tmp_path_factory.mktemp("two_steps")
    pairs, then = top / "pairs", top / "then"
    shutil.copytree(native_data[0], pairs)
    for tag in ("1957-06-01T06", "1959-01-01T00"):
        shutil.rmtree(pairs / f"{tag}.zarr")
    then.mkdir()
    shutil.copy(pairs / "grid_static.npz", then)
    rng = np.random.default_rng(5)
    for store in pairs.glob("*.zarr"):
        x, y = trainer.load_pair(store)
        y2 = y + (0.1 * (y - x) * rng.normal(size=x.shape)).astype(np.float32)
        xr.Dataset({"x": (("lat", "lon", "channel"), y), "y": (("lat", "lon", "channel"), y2)},
                   attrs={"hours": 3.0, "lead_hours": 3.0}).to_zarr(str(then / store.name))
    trainer.main(_args(pairs, top / "run", 1, *TWO_STAGES))
    return pairs, then, top / "run"


def _network(pairs, origin):
    """``(model, grid, static, stats, extra inputs)`` of the trained run ``origin``."""
    from legoesm.ml.training import load_checkpoint
    static, stats = np.load(pairs / "grid_static.npz"), dict(np.load(origin / "stats.npz"))
    run = json.loads((origin / "run.json").read_text())
    grid = trainer.make_grid(static, "double")
    const = np.flatnonzero(trainer.constant_inputs(stats))
    model, optimizer = trainer.build(run, static["channels"].size, 0, const, grid, stats=stats,
                                     static=static)
    model = load_checkpoint((model, optimizer.init(eqx.filter(model, eqx.is_array)),
                             jax.numpy.asarray(0)), origin / "epoch_0000.eqx")[0]
    return model, grid, static, stats, trainer.extra_inputs(run, static, np.float64)


@pytest.mark.parametrize("stages", [1, 2])
def test_two_step_gradient_in_parts_is_that_of_the_whole(two_steps, stages):
    pairs, then, origin = two_steps
    model, grid, static, stats, extra = _network(pairs, origin)
    mean, std = trainer.normalisation(stats)
    normalise = trainer.make_normalise(stats, static, 0, extra)
    x, y, y2 = trainer.load_two_steps(trainer.split_stores(pairs)["train"][0], then)
    x, y, w = (a[None] for a in trainer.make_features(stats, static, 0, extra, grid)(x, y))

    def onward(result, grid, x, y, w):
        return jax.vmap(lambda a, b: normalise(grid, a * std + mean, b))(result, y[1])

    def whole(m, through):
        loss, result = trainer.forecast_loss(m, grid, x, y, w, stages=stages)
        return loss + trainer.forecast_loss(
            m, grid, *onward(through(result), grid, x, (y, y2[None]), w), stages=stages)[0]
    parts = [*trainer.forecast_parts(lambda _, grid, x, y, w: (x, y[0], w), stages),
             *trainer.forecast_parts(onward, stages)]
    assert len(parts) == 2 * (1 + stages)
    gradient = trainer.gradient_in_parts(parts)
    got_loss, got = gradient(model, grid, x, (y, y2[None]), w)
    again = gradient(model, grid, x, (y, y2[None]), w)             # nothing of the caller's is donated
    assert again[0] == got_loss and all(np.array_equal(a, b) for a, b in zip(
        *(jax.tree.leaves(t) for t in (again[1], got)), strict=True))
    loss, want = eqx.filter_jit(eqx.filter_value_and_grad(whole))(model, lambda r: r)
    np.testing.assert_allclose(got_loss, loss, rtol=1e-6)
    cut = eqx.filter_jit(eqx.filter_grad(whole))(model, jax.lax.stop_gradient)
    off = [float(np.abs(a - b).max() / np.abs(b).max()) for tree in (got, cut) for a, b in
           zip(*(jax.tree.leaves(t) for t in (tree, want)), strict=True)]
    half = len(off) // 2
    assert max(off[:half]) < 1e-5 and max(off[half:]) > 1e-2       # without the way back: seen


def test_second_step_starts_from_the_networks_own_result(two_steps, tmp_path):
    from legoesm.ml.loss import area_weighted_mse
    pairs, then, origin = two_steps
    out = tmp_path / "out"
    # a learning rate of nothing: all losses are those of the start weights
    trainer.main(_args(pairs, out, 1, *TWO_STAGES, "--start-from", str(origin / "epoch_0000.eqx"),
                       "--second-step", str(then), "--learning-rate", "1e-14"))
    model, grid, static, stats, extra = _network(pairs, origin)
    const = np.flatnonzero(trainer.constant_inputs(stats))
    mean, std = trainer.normalisation(stats)
    features = trainer.make_features(stats, static, 0, extra, grid)
    want = []
    for store in trainer.split_stores(pairs)["train"]:
        x, _ = trainer.load_pair(store)
        total = 0.0
        for y in (trainer.load_pair(store)[1], trainer.load_pair(then / store.name)[1]):
            inp, target, w = features(x, y)
            ends = model(inp, grid, guess=True)
            total += sum(float(area_weighted_mse(e[None], target[None], grid.weights, w[None]))
                         for e in ends)
            x = np.asarray(ends[0], np.float64) * std + mean      # its result, not FV3's state
            x[..., const] = stats["mean"][const]
        want.append(total)
    got, before = (json.loads((r / "metrics.jsonl").read_text()) for r in (out, origin))
    np.testing.assert_allclose(got["train_loss"], np.mean(want), rtol=1e-6)
    np.testing.assert_allclose(got["validation_loss"], before["validation_loss"], rtol=1e-9)
    assert trainer.trained_on(json.loads((out / "run.json").read_text())) == [
        str(pairs), str(then), str(pairs)]


def test_two_step_run_resumes_exactly(two_steps, tmp_path):
    import shutil
    pairs, then, run = two_steps
    origin, a, full = (tmp_path / k for k in ("origin", "a", "full"))
    shutil.copytree(run, origin)
    args = [*TWO_STAGES, "--start-from", str(origin / "epoch_0000.eqx"), "--second-step", str(then)]
    trainer.main(_args(pairs, a, 2, *args))
    shutil.rmtree(origin)                       # not needed any more
    shutil.copytree(a, full)
    (a / "epoch_0001.eqx").unlink()             # as if stopped after the first epoch
    (a / "metrics.jsonl").write_text((full / "metrics.jsonl").read_text().splitlines()[0] + "\n")
    trainer.main(_args(pairs, a, 2, *args, "--resume"))
    assert (a / "epoch_0001.eqx").read_bytes() == (full / "epoch_0001.eqx").read_bytes()
    straight, resumed = ([json.loads(q)["validation_loss"] for q in
                          (r / "metrics.jsonl").read_text().splitlines()] for r in (full, a))
    assert straight == resumed and straight[0] != straight[1]        # the second epoch did train


def test_second_step_refuses_what_does_not_fit(two_steps, tmp_path):
    import shutil
    pairs, then, origin = two_steps
    start = ("--start-from", str(origin / "epoch_0000.eqx"))
    k = iter(range(9))

    def refused(error, match, *extra):
        with pytest.raises(error, match=match):
            trainer.main(_args(pairs, tmp_path / str(next(k)), 1, *TWO_STAGES, *extra))
    refused(SystemExit, "2", "--second-step", str(then))                     # no trained network
    refused(SystemExit, "2", *start, "--stats-data", str(pairs))
    refused(SystemExit, "embed_dim", *start, "--embed-dim", "6")
    refused(ValueError, "not continued", *start, "--second-step", str(pairs))
    with pytest.raises(ValueError, match="not continued"):           # 3 to 6 h and then the same
        trainer.main(_args(then, tmp_path / "again", 1, *TWO_STAGES, *start,
                           "--second-step", str(then)))
    longer = tmp_path / "longer"
    shutil.copytree(then, longer)
    for store in longer.glob("*.zarr"):
        meta = json.loads((store / "zarr.json").read_text())
        meta["attributes"]["hours"] = 6.0
        (store / "zarr.json").write_text(json.dumps(meta))
    refused(ValueError, "not continued", *start, "--second-step", str(longer))
    other = tmp_path / "other"                               # the same sizes, another meaning
    shutil.copytree(origin, other)
    shutil.copytree(pairs, tmp_path / "swapped")
    static = dict(np.load(pairs / "grid_static.npz"))
    np.savez(tmp_path / "swapped/grid_static.npz", **{**static, "channels": static["channels"][::-1]})
    record = json.loads((origin / "run.json").read_text())
    (other / "run.json").write_text(json.dumps({**record, "data": str(tmp_path / "swapped")}))
    refused(SystemExit, "channels", "--start-from", str(other / "epoch_0000.eqx"))
    fewer = tmp_path / "fewer"
    shutil.copytree(then, fewer)
    shutil.rmtree(fewer / "1957-01-01T00.zarr")
    refused(SystemExit, "1 pairs lack one", *start, "--second-step", str(fewer))


def test_start_from_takes_the_weights_and_nothing_else(two_steps, tmp_path):
    """Another optimizer (the cap adds the gradient's norm to its state), the same network."""
    pairs, _, origin = two_steps
    trainer.main(_args(pairs, tmp_path / "a", 1, *TWO_STAGES, "--start-from", str(origin / "epoch_0000.eqx"),
                       "--learning-rate", "1e-14", "--grad-clip-norm", "5"))
    got, want = (json.loads((r / "metrics.jsonl").read_text())["validation_loss"]
                 for r in (tmp_path / "a", origin))
    np.testing.assert_allclose(got, want, rtol=1e-9)


def _forecast(model, grid, static, stats, features, x, n):
    """The state after ``n`` steps on the network's own output, as the scorer makes them."""
    mean, std = trainer.normalisation(stats)
    model = dataclasses.replace(model, project=trainer.make_projection(static, stats, 1e-8))
    x = x.astype(np.float64)
    for _ in range(n):
        x = np.asarray(model(features(x, x)[0], grid, start=jax.numpy.asarray(x))) * std + mean
    return x.astype(np.float32)


def test_own_starts_are_the_networks_own_forecasts(two_steps, tmp_path):
    from legoesm.ml.loss import area_weighted_mse
    pairs, then, origin = two_steps
    out, later = tmp_path / "out", tmp_path / "later"       # later: 6 to 9 h
    later.mkdir()
    (later / "grid_static.npz").write_bytes((then / "grid_static.npz").read_bytes())
    for store in then.glob("*.zarr"):
        x, y = trainer.load_pair(store)
        xr.Dataset({k: (("lat", "lon", "channel"), v) for k, v in (("x", y), ("y", 2 * y - x))},
                   attrs={"hours": 3.0, "lead_hours": 6.0}).to_zarr(str(later / store.name))
    # a learning rate of nothing: all losses are those of the start weights.  The pairs of
    # --extra-data (3 to 6 h) are trained as they are.
    trainer.main(_args(pairs, out, 5, *TWO_STAGES, "--start-from", str(origin / "epoch_0000.eqx"),
                       "--own-starts", str(then), str(later), "--learning-rate", "1e-14",
                       "--extra-data", str(then)))
    model, grid, static, stats, extra = _network(pairs, origin)
    features = trainer.make_features(stats, static, 0, extra, grid, True)

    def loss(x, y):
        inp, target, w = features(x, y)
        return sum(float(area_weighted_mse(e[None], target[None], grid.weights, w[None]))
                   for e in model(inp, grid, guess=True))
    names = [p.name for p in trainer.split_stores(pairs)["train"]]
    got = [json.loads(q)["train_loss"] for q in (out / "metrics.jsonl").read_text().splitlines()]
    seen = set()
    for epoch, mean_loss in enumerate(got):
        n = trainer.own_lengths(3, epoch, 2, 4, 2)
        seen |= set(n[:2])
        want = [loss(_forecast(model, grid, static, stats, features,
                               trainer.load_pair(pairs / name)[0], k),
                     trainer.load_pair((pairs, then, later)[k] / name)[1])
                for name, k in zip(names, n)]
        want += [loss(*trainer.load_pair(then / name)) for name in names]
        np.testing.assert_allclose(mean_loss, np.mean(want), rtol=1e-6)
    assert seen == {0, 1, 2} and not n[2:].any()
    run = json.loads((out / "run.json").read_text())
    assert trainer.trained_on(run) == [str(pairs), str(then), str(then), str(later), str(pairs)]
    assert run["hold_constant_inputs"] is True          # the scorer reads it


def test_own_starts_resume_exactly(two_steps, tmp_path):
    import shutil
    pairs, then, origin = two_steps
    a, full = tmp_path / "a", tmp_path / "full"
    args = [*TWO_STAGES, "--start-from", str(origin / "epoch_0000.eqx"), "--own-starts", str(then)]
    trainer.main(_args(pairs, a, 3, *args))
    shutil.copytree(a, full)
    for k in (1, 2):
        (a / f"epoch_000{k}.eqx").unlink()      # as if stopped after the first epoch
    (a / "metrics.jsonl").write_text((full / "metrics.jsonl").read_text().splitlines()[0] + "\n")
    trainer.main(_args(pairs, a, 3, *args, "--resume"))
    assert (a / "epoch_0002.eqx").read_bytes() == (full / "epoch_0002.eqx").read_bytes()


def test_own_lengths_are_drawn_anew_and_only_for_the_first_pairs():
    n = np.stack([trainer.own_lengths(0, e, 300, 400, 7) for e in range(2)])
    assert not n[:, 300:].any() and (n[0] != n[1]).any() and set(n[0, :300]) == set(range(8))
    np.testing.assert_array_equal(n[1], trainer.own_lengths(0, 1, 300, 400, 7))


def test_own_starts_refuse_what_does_not_fit(two_steps, tmp_path):
    import shutil
    pairs, then, origin = two_steps
    start = ("--start-from", str(origin / "epoch_0000.eqx"))
    k = iter(range(9))

    def refused(error, match, *extra):
        with pytest.raises(error, match=match):
            trainer.main(_args(pairs, tmp_path / str(next(k)), 8, *TWO_STAGES, *extra))
    refused(SystemExit, "2", "--own-starts", str(then))                      # no trained network
    refused(SystemExit, "2", *start, "--own-starts", str(then), "--second-step", str(then))
    refused(ValueError, "not continued", *start, "--own-starts", str(pairs))
    fewer = tmp_path / "fewer"
    shutil.copytree(then, fewer)
    shutil.rmtree(fewer / "1957-01-01T00.zarr")
    refused(SystemExit, "1 pairs are missing", *start, "--own-starts", str(fewer))
    # three pieces in a row: read at the right place, in the right order only
    later, name = tmp_path / "later", "1957-01-01T00.zarr"
    reached = trainer.load_pair(then / name)[1]
    xr.Dataset({k: (("lat", "lon", "channel"), v) for k, v in (("x", reached), ("y", 2 * reached))},
               attrs={"hours": 3.0, "lead_hours": 6.0}).to_zarr(str(later / name))
    x, y = trainer.load_ahead(pairs / name, [then, later])
    np.testing.assert_array_equal(x, trainer.load_pair(pairs / name)[0])
    np.testing.assert_array_equal(y, 2 * reached)
    for wrong in ([later], [then, then], [later, then]):
        with pytest.raises(ValueError, match="not continued"):
            trainer.load_ahead(pairs / name, wrong)
