"""The linear fits for the dycore emulator: a linear change is found, exactly and at once."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import equinox as eqx
import jax
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.grids.gaussian import sh_analysis_3d, sh_synthesis_3d  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "fit_sfno_linear_guess",
    Path(__file__).resolve().parents[2] / "scripts/run/fit_sfno_linear_guess.py")
fitter = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fitter)
trainer = fitter._trainer()
KM = 2


def _true_change(grid, state):
    """Linear in the start: temperature falls with its own anomaly, less so at small scales,
    and more so in the north; the wind's rotational part turns into a divergent one."""
    damp = lambda f: sh_synthesis_3d(                                          # noqa: E731
        grid, sh_analysis_3d(grid, f) * (-0.3 / (1.0 + grid.ls))[:, None])
    warm = state["t"] - 260.0
    parts = trainer.wind_scalars(grid, state["u"], state["v"])
    u, v = trainer.wind_from_scalars(grid, jnp.concatenate(
        [0.0 * parts[..., :KM], 0.2 * parts[..., :KM]], -1))
    return {"ps": damp(state["ps"][..., None] - 9.5e4)[..., 0], "t": damp(warm) + damp(grid.sin_lat[:, None, None] * warm),
            "u": u, "v": v, "delz": 0.01 * damp(state["delz"]), "w": 0.01 * damp(warm), "q": damp(state["q"])}


@pytest.fixture(scope="module")
def pairs(tmp_path_factory):
    root, rng = tmp_path_factory.mktemp("linear"), np.random.default_rng(0)
    from legoesm.grids.gaussian import create_gaussian_grid
    plain = create_gaussian_grid(6, dealiasing="quadratic")
    shape = (plain.n_lat, plain.n_lon, KM)
    names = ["ps"] + [f"{v}_{k:02d}" for v in ("u", "v", "t", "delz", "w", "q") for k in range(KM)]
    np.savez(root / "grid_static.npz", lat_deg=np.rad2deg(np.asarray(plain.lat)),
             lon_deg=np.rad2deg(np.asarray(plain.lon)), n_max=6, dealiasing="quadratic",
             surface_height_m=rng.uniform(0.0, 2000.0, shape[:2]).astype(np.float32),
             channels=np.array(names), plev_pa=np.zeros(0), ak_pa=np.linspace(3000.0, 0.0, KM + 1),
             bk=np.linspace(0.0, 1.0, KM + 1), source_settings=np.array("{}"))
    static = np.load(root / "grid_static.npz")
    grid = trainer.make_grid(static, "double", True)
    noise = lambda s: s * rng.normal(size=shape)                               # noqa: E731
    for i in range(80):
        x = np.concatenate([9.5e4 + 1e3 * rng.normal(size=(*shape[:2], 1)), noise(10.0), noise(10.0),
                            260.0 + noise(10.0), -3000.0 + noise(50.0), noise(0.0),
                            5e-3 + noise(1e-3)], -1).astype(np.float32)
        d = _true_change(grid, trainer.unpack_native(x.astype(np.float64)))
        y = x + np.concatenate([d["ps"][..., None], *(d[k] for k in ("u", "v", "t", "delz", "w", "q"))], -1)
        year = 1958 if i == 79 else 1940 + i % 15           # 1958: a validation year
        xr.Dataset({k: (("lat", "lon", "channel"), a.astype(np.float32)) for k, a in (("x", x), ("y", y))},
                   attrs={"hours": 3.0}).to_zarr(str(root / f"{year}-01-{i % 28 + 1:02d}T0{i % 3}.zarr"))
    return root, static, grid


def test_a_linear_change_is_found_and_fits_are_added_to_a_file(pairs, tmp_path, capsys):
    root, static, grid = pairs
    out = tmp_path / "fits.npz"
    common = ["--data", str(root), "--carry-hours", "3", "--held-out", "12", "--out", str(out)]
    fitter.main([*common, "--fits", "1"])
    store, = trainer.split_stores(root)["validation"]
    x, y = (trainer.unpack_native(a.astype(np.float64)) for a in trainer.load_pair(store))

    def missed(n_fits):
        guess = trainer.read_linear_guess(out, static, np.float64, 3.0)
        assert len(guess.fits) == n_fits
        got = guess(grid, x)
        assert got.shape[-1] == 1 + 11 * KM
        u, v = trainer.wind_from_scalars(grid, got[..., 1 + 3 * KM:1 + 5 * KM])
        got = {"t": got[..., 1:1 + KM], "q": got[..., 1 + 2 * KM:1 + 3 * KM], "u": u, "v": v}
        return {k: float(jnp.sqrt(((g - (y[k] - x[k])) ** 2).mean() / ((y[k] - x[k]) ** 2).mean()))
                for k, g in got.items()}

    first = missed(1)
    assert max(first.values()) < 0.03, first
    with np.load(out) as f:
        before = f["fit_1"]
    fitter.main([*common, "--fits", "2"])                   # goes on from the file
    with np.load(out) as f:
        assert (f["fit_1"] == before).all() and f["fit_2"].shape[2] == before.shape[2] + 2 + 10 * KM
    second = missed(2)
    assert max(second.values()) < 0.03, second
    assert "fit 1," not in capsys.readouterr().out.split("[FIT] 1 fits in")[1]
    with pytest.raises(SystemExit, match="other settings"):
        fitter.main([*common, "--fits", "3", "--held-out", "11"])


def test_own_starts_begin_at_a_forecast_and_end_at_the_core(pairs, tmp_path, monkeypatch):
    """The starts are the forecast (its error so many times), without a vertical wind; the
    ends are the core's state one step later; the pairs of the core itself stay in."""
    root, static, _ = pairs
    grid, stores = trainer.make_grid(static, "single", True), trainer.split_stores(root)["train"]
    on = tmp_path / "on"
    on.mkdir()
    (on / "grid_static.npz").write_bytes((root / "grid_static.npz").read_bytes())
    for p in stores[:3]:                    # goes on from the end of the pair of the same name
        y = trainer.load_pair(p)[1]
        xr.Dataset({k: (("lat", "lon", "channel"), a) for k, a in (("x", y), ("y", 1.01 * y))},
                   attrs={"hours": 3.0}).to_zarr(str(on / p.name))
    first, out = tmp_path / "first.npz", tmp_path / "fits.npz"
    common = ["--data", str(root), "--carry-hours", "3", "--held-out", "12", "--fits", "1"]
    fitter.main([*common, "--out", str(first)])
    seen, real = [], fitter.coefficients
    monkeypatch.setattr(fitter, "coefficients", lambda grid, guess, x, y: (
        jax.debug.callback(lambda *a: seen.append(a), x, y), real(grid, guess, x, y))[1])
    fitter.main([*common, "--out", str(out), "--own-starts", str(on), "--forecasts-by", str(first),
                 "--own-spread", "2"])
    jax.effects_barrier()
    guess = trainer.read_linear_guess(first, static, np.float32, 3.0)
    for p in stores[:3]:
        x, y = trainer.load_pair(p)
        ahead = np.asarray(trainer.guess_forecast(grid, guess, jnp.asarray(x)))
        assert not ahead[..., 1 + 4 * KM:1 + 5 * KM].any()
        start = y + 2.0 * (ahead - y)
        found = [b for a, b in seen if np.allclose(a, start, rtol=1e-5, atol=1e-5)]
        assert len(found) == 1 and np.allclose(found[0], 1.01 * y, rtol=1e-6)
    assert len(seen) >= len(stores) + 3
    with pytest.raises(SystemExit, match="need --forecasts-by"):
        fitter.main([*common, "--out", str(out), "--own-starts", str(on)])


def test_what_begins_at_one_date_is_on_one_side(pairs, tmp_path, monkeypatch):
    """A pair, its continuation and the own start between them share states."""
    root, static, _ = pairs
    on, stores = tmp_path / "on", trainer.split_stores(root)["train"]
    on.mkdir()
    (on / "grid_static.npz").write_bytes((root / "grid_static.npz").read_bytes())
    for p in stores[:30]:
        (on / p.name).symlink_to(p)
    _errors(tmp_path / "first.npz", static)
    parts, real = [], fitter.normal_equations
    monkeypatch.setattr(fitter, "normal_equations", lambda grid, guess, samples, *a, **k: (
        parts.append((samples, k["seed"])), real(grid, guess, samples, *a, **k))[1])
    fitter.main(["--data", str(root), str(on), "--carry-hours", "3", "--held-out", "12", "--fits", "1", "--out",
                 str(tmp_path / "fits.npz"), "--own-starts", str(on), "--forecasts-by", str(tmp_path / "first.npz")])
    (held, a), (used, b) = parts
    assert a != b and len(held) + len(used) == len(stores) + 60     # pairs, continuations, own starts
    names = [{store.name for store, _ in part} for part in (held, used)]
    assert len(names[0]) == 12 and not names[0] & names[1]
    wrong = dict(static, surface_height_m=static["surface_height_m"] + 1.0)
    np.savez(on / "grid_static.npz", **wrong)
    with pytest.raises(SystemExit, match="one grid"):
        fitter.main(["--data", str(root), "--carry-hours", "3", "--held-out", "12", "--out", str(tmp_path / "b.npz"),
                     "--own-starts", str(on), "--forecasts-by", str(tmp_path / "first.npz")])


def test_noise_has_the_variance_asked_for():
    from legoesm.grids.gaussian import create_gaussian_grid
    grid = create_gaussian_grid(6, dealiasing="quadratic")
    size = int(grid.ls.max()) + 1
    want = np.random.default_rng(2).uniform(1.0, 3.0, (size, 1 + 5 * KM)) ** 2
    rows = np.where(np.asarray(grid.ms) > 0, 2.0, 1.0)[:, None]
    zero = jnp.zeros((grid.n_lat, grid.n_lon, 1 + 6 * KM))
    draw = jax.jit(lambda k: jnp.abs(trainer.change_coefficients(
        grid, zero, trainer.random_state(grid, k, jnp.sqrt(want)))) ** 2 * rows)
    power = sum(jax.ops.segment_sum(draw(k), grid.ls, size) for k in jax.random.split(jax.random.PRNGKey(0), 400))
    got = power / (400 * (2.0 * np.arange(size) + 1.0))[:, None]
    np.testing.assert_allclose(got[1:], want[1:], rtol=0.25)
    np.testing.assert_allclose(got[0, :1 + 3 * KM], want[0, :1 + 3 * KM], rtol=0.35)
    assert not got[0, 1 + 3 * KM:].any()                    # a wind has no mean part


def _errors(path, static):
    """Fits by hand: small random weights, so that every forecast is a little wrong."""
    size, n = int(trainer.make_grid(static, "single", True).ls.max()) + 1, 5 + 11 * KM
    fields = lambda ps, t, delz, q, rest: np.r_[ps, np.repeat([t, delz, q], KM), np.full(3 + 8 * KM, rest)]  # noqa: E731
    np.savez(path, settings=json.dumps({"carry_hours": 3.0}), mean=fields(9.5e4, 260.0, -3000.0, 0.0, 0.0),
             scale=fields(1e3, 10.0, 50.0, 1.0, 10.0),
             fit_1=1e-4 * np.random.default_rng(4).normal(size=(size, 1 + 5 * KM, 2 * n)).astype(np.float32))


def test_a_fit_with_noise_removes_what_real_starts_never_show(pairs, tmp_path):
    """All pairs are dry.  Humidity from a forecast's error is met by no real start: only
    the noise teaches the fit to take it out."""
    root, static, _ = pairs
    even = tmp_path / "even"
    even.mkdir()
    (even / "grid_static.npz").write_bytes((root / "grid_static.npz").read_bytes())
    for p in trainer.split_stores(root)["train"][:40]:
        with xr.open_zarr(p) as d:
            x, y = (d[k].values.copy() for k in ("x", "y"))
        x[..., -KM:] = y[..., -KM:] = 0.0
        xr.Dataset({k: (("lat", "lon", "channel"), a) for k, a in (("x", x), ("y", y))},
                   attrs={"hours": 3.0}).to_zarr(str(even / p.name))
    _errors(tmp_path / "first.npz", static)
    grid = trainer.make_grid(static, "single", True)
    wrong = x.copy()
    wrong[..., -KM:] += 1e-3 * np.random.default_rng(3).normal(size=(*x.shape[:2], KM)).astype(np.float32)
    kept = {}
    for noise in ("0", "1"):
        out = tmp_path / f"fits_{noise}.npz"
        fitter.main(["--data", str(even), "--carry-hours", "3", "--held-out", "8", "--fits", "1", "--out", str(out),
                     "--forecasts-by", str(tmp_path / "first.npz"), "--noise", noise])
        guess = trainer.read_linear_guess(out, static, np.float32, 3.0)
        left, there = (sh_analysis_3d(grid, jnp.asarray(a[..., -KM:])) for a in (
            trainer.guess_forecast(grid, guess, jnp.asarray(wrong)), wrong))
        kept[noise] = float(jnp.linalg.norm(left) / jnp.linalg.norm(there))
    assert kept["0"] > 0.9 and kept["1"] < 0.1, kept


def test_further_draws_are_the_pairs_again_with_other_noise(pairs, tmp_path):
    root, static, _ = pairs
    _errors(tmp_path / "first.npz", static)
    grid = trainer.make_grid(static, "single", True)
    guess = trainer.read_linear_guess(tmp_path / "first.npz", static, np.float32, 3.0)
    some = [(p, None) for p in trainer.split_stores(root)["train"][:3]]
    noise = jnp.full((int(grid.ls.max()) + 1, 1 + 5 * KM), 1e-2, jnp.float32)
    once, twice, again = (fitter.normal_equations(grid, guess, s, deviation=noise, draws=n)
                          for s, n in ((some, 1), (some, 2), (2 * some, 1)))
    for a, b, c in zip(once, twice, again):
        for i in range(3):
            np.testing.assert_allclose(b[i], c[i], rtol=1e-12, atol=1e-12 * float(jnp.abs(c[i]).max()))
        assert float(jnp.abs(b[0] - 2.0 * a[0]).max()) > 1e-6 * float(jnp.abs(a[0]).max())


def dict_file(static, **changed):
    """The grid file with other values, as numpy would hand it over."""
    class File(dict):
        files = property(lambda self: list(self))
    return File({k: static[k] for k in static.files} | changed)


def test_the_fits_can_use_what_a_trained_network_has_learned(pairs, tmp_path):
    root, static, _ = pairs
    common = ["--data", str(root), "--extra-data", "--embed-dim", "4", "--n-blocks", "1", "--warmup-steps", "1",
              "--spectral-weights", "per_degree_complex", "--epochs", "1", "--batch-size", "1", "--seed", "0",
              "--precision", "single", "--conserve-q-width", "1e-8", "--full-truncation"]
    trainer.main([*common, "--out-dir", str(tmp_path / "run"), "--wind-scalars", "both", "--carry-hours", "3"])
    epoch, grid = tmp_path / "run/epoch_0000.eqx", trainer.make_grid(static, "single", True)
    # the last hidden fields: the network's own last layer makes its output of them
    run, stats = json.loads((tmp_path / "run/run.json").read_text()), dict(np.load(tmp_path / "run/stats.npz"))
    const = np.flatnonzero(trainer.constant_inputs(stats))
    model = eqx.tree_deserialise_leaves(
        epoch, trainer.build(run, 1 + 6 * KM, 0, const, grid, stats=stats, static=static)[0])
    x = jnp.asarray(trainer.load_pair(trainer.split_stores(root)["validation"][0])[0])
    seen = trainer.make_features(stats, static, 0, trainer.extra_inputs(run, static, np.float32), grid)(x, x)[0]
    hidden = trainer.TrainedHidden(epoch, static, np.float32)(grid, trainer.unpack_native(x))
    np.testing.assert_allclose(jax.vmap(jax.vmap(model.net.decoder))(hidden),
                               model.net(seen[..., jnp.asarray(model.keep)], grid), atol=1e-5)

    out = tmp_path / "fits.npz"
    fit = ["--data", str(root), "--carry-hours", "3", "--held-out", "12", "--out", str(out), "--network", str(epoch)]
    fitter.main([*fit, "--fits", "1"])
    fitter.main([*fit, "--fits", "2"])
    guess = trainer.read_linear_guess(out, static, np.float32, 3.0)
    n = 2 * (6 + 17 * KM)
    assert [f.shape[2] for f in guess.fits] == [n + 4, n + 4 + 2 + 10 * KM]
    assert np.abs(guess.fits[0][..., n:]).max() > 0.0
    without = eqx.tree_at(lambda g: g.hidden, guess, lambda grid, state: 0.0 * hidden)
    ahead = [np.asarray(trainer.guess_forecast(grid, g, x)) for g in (guess, without)]
    assert np.isfinite(ahead).all() and not np.allclose(*ahead)

    # the same grid, whatever made the samples
    trainer.TrainedHidden(epoch, dict_file(static, source_settings=np.array("other")), np.float32)
    changed = dict(stats, std=2.0 * stats["std"])
    np.savez(tmp_path / "run/stats.npz", **changed)
    with pytest.raises(SystemExit, match="not the network"):
        trainer.read_linear_guess(out, static, np.float32, 3.0)
    with pytest.raises(SystemExit, match="another grid"):
        trainer.TrainedHidden(epoch, dict_file(static, bk=static["bk"] + 0.01), np.float32)
    (tmp_path / "run/run.json").write_text(json.dumps(run | {"full_truncation": False}))
    with pytest.raises(SystemExit, match="--full-truncation"):
        trainer.TrainedHidden(epoch, static, np.float32)


def test_what_does_not_fit_is_refused(pairs, tmp_path):
    root, *_ = pairs
    with pytest.raises(SystemExit, match="carry-hours"):
        fitter.main(["--data", str(root), "--carry-hours", "6", "--held-out", "2", "--out", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="too few"):
        fitter.main(["--data", str(root), "--carry-hours", "3", "--held-out", "200", "--out", str(tmp_path / "a")])
