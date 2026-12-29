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


def test_what_does_not_fit_is_refused(pairs, tmp_path):
    root, *_ = pairs
    with pytest.raises(SystemExit, match="carry-hours"):
        fitter.main(["--data", str(root), "--carry-hours", "6", "--held-out", "2", "--out", str(tmp_path / "a")])
    with pytest.raises(SystemExit, match="too few"):
        fitter.main(["--data", str(root), "--carry-hours", "3", "--held-out", "200", "--out", str(tmp_path / "a")])
