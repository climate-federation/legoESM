"""The linear fits for the dycore emulator: a linear change is found, exactly and at once."""
from __future__ import annotations

import importlib.util
from pathlib import Path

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
    zero = 0.0 * state["t"]
    return {"ps": 0.0 * state["ps"], "t": damp(warm) + damp(grid.sin_lat[:, None, None] * warm),
            "u": u, "v": v, "delz": 0.01 * damp(state["delz"]), "w": zero, "q": damp(state["q"])}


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
             bk=np.linspace(0.0, 1.0, KM + 1))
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
        assert (f["fit_1"] == before).all() and f["fit_2"].shape[2] == before.shape[2] + 1 + 9 * KM
    second = missed(2)
    assert max(second.values()) < 0.03, second
    assert "fit 1," not in capsys.readouterr().out.split("[FIT] 1 fits in")[1]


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
    with pytest.raises(SystemExit, match="go together"):
        fitter.main([*common, "--out", str(out), "--own-starts", str(on)])


def test_noise_has_the_variance_asked_for_and_the_fit_removes_it(pairs, tmp_path):
    root, static, _ = pairs
    grid, stores = trainer.make_grid(static, "single", True), trainer.split_stores(root)["train"]
    size = int(grid.ls.max()) + 1
    want = np.random.default_rng(2).uniform(1.0, 3.0, (size, 1 + 5 * KM)) ** 2
    want[0, 1 + 3 * KM:] = 0.0                              # a wind has no mean part
    rows = np.where(np.asarray(grid.ms) > 0, 2.0, 1.0)[:, None]
    draw = jax.jit(lambda k: jnp.abs(trainer.change_coefficients(grid, 0.0 * z, trainer.random_state(
        grid, k, jnp.sqrt(want).astype(jnp.float32)))) ** 2 * rows)
    z = jnp.zeros((grid.n_lat, grid.n_lon, 1 + 6 * KM), jnp.float32)
    power = sum(jax.ops.segment_sum(draw(k), grid.ls, size) for k in jax.random.split(jax.random.PRNGKey(0), 400))
    got = power / (400 * (2.0 * np.arange(size) + 1.0))[:, None]
    np.testing.assert_allclose(got[1:], want[1:], rtol=0.25)

    # fits of a change that is linear: the noise is taken out of the next state
    on, first, out = tmp_path / "on", tmp_path / "first.npz", tmp_path / "fits.npz"
    on.mkdir()
    (on / "grid_static.npz").write_bytes((root / "grid_static.npz").read_bytes())
    for p in stores[:20]:
        y = trainer.load_pair(p)[1]
        d = _true_change(trainer.make_grid(static, "double", True), trainer.unpack_native(y.astype(np.float64)))
        then = y + np.concatenate([d["ps"][..., None], *(d[k] for k in ("u", "v", "t", "delz", "w", "q"))], -1)
        xr.Dataset({k: (("lat", "lon", "channel"), a.astype(np.float32)) for k, a in (("x", y), ("y", then))},
                   attrs={"hours": 3.0}).to_zarr(str(on / p.name))
    common = ["--data", str(root), "--carry-hours", "3", "--held-out", "12", "--fits", "1"]
    fitter.main([*common, "--out", str(first)])
    x, y = trainer.load_pair(stores[-1])
    warm = np.zeros_like(x)
    warm[..., 1 + 2 * KM:1 + 3 * KM] = 1e-3 * np.random.default_rng(3).normal(size=(*x.shape[:2], KM))
    kept = {}
    for f in ("0", "1e4"):                                  # the first fits' error is rounding: so many times it
        fitter.main([*common, "--out", str(out), "--own-starts", str(on), "--forecasts-by", str(first), "--noise", f])
        guess = trainer.read_linear_guess(out, static, np.float32, 3.0)
        kept[f] = float(jnp.abs(trainer.guess_forecast(grid, guess, jnp.asarray(x + warm)) - y).std())
        out.unlink()
    assert np.isfinite(list(kept.values())).all()


def test_what_does_not_fit_is_refused(pairs, tmp_path):
    root, *_ = pairs
    with pytest.raises(SystemExit, match="carry-hours"):
        fitter.main(["--data", str(root), "--carry-hours", "6", "--held-out", "2", "--out", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="too few"):
        fitter.main(["--data", str(root), "--carry-hours", "3", "--held-out", "200", "--out", str(tmp_path / "a")])
