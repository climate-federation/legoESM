"""The emulator scorer: reductions, the energy proxy, and one end-to-end run."""
from __future__ import annotations

import importlib.util
import json
import os
import warnings
from pathlib import Path

import jax
import numpy as np
import pytest
import xarray as xr

from tests.unit.test_train_sfno_dycore_emulator import (  # noqa: F401
    _args,
    _fit_file,
    _forecast,
    _network,
    continued,
    data,
    native_data,
    trainer,
    with_vertical_wind,
)

_spec = importlib.util.spec_from_file_location(
    "evaluate_sfno_dycore_emulator",
    Path(__file__).resolve().parents[2] / "scripts/validate/evaluate_sfno_dycore_emulator.py")
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def test_area_mean_ignores_missing_cells():
    w = np.array([1.0, 3.0])
    f = np.array([[2.0, np.nan], [4.0, 4.0]])
    np.testing.assert_allclose(ev.area_mean(f, w), (2.0 + 3 * 4 + 3 * 4) / 7.0)


def test_column_energy_is_the_trapezoid_over_valid_levels():
    from legoesm import constants
    plev = np.array([1e4, 5e4, 1e5])
    state = np.zeros((1, 1, 1 + 6 * 3))
    state[..., 4:7] = 250.0                              # t
    state[..., 7:10] = 10.0                              # u
    valid = np.ones((1, 1, 3), dtype=bool)
    per_kg = float(constants.c_pd) * 250.0 + 50.0
    np.testing.assert_allclose(ev.column_energy(state, plev, valid),
                               per_kg * 9e4 / float(constants.g), rtol=1e-12)
    valid[..., 2] = False                                # lowest level below ground
    state[..., 6] = np.nan
    np.testing.assert_allclose(ev.column_energy(state, plev, valid),
                               per_kg * 4e4 / float(constants.g), rtol=1e-12)


def test_scores_a_run_and_persistence_is_the_input(data, tmp_path):  # noqa: F811
    root, grid = data
    # a copy whose validation input misses values its target has
    import shutil
    import xarray as xr
    held = tmp_path / "data"
    shutil.copytree(root, held)
    x, y = (a.astype(np.float64) for a in trainer.load_pair(root / "1958-01-01T00.zarr"))
    x[5:7, :, 3] = np.nan
    shutil.rmtree(held / "1958-01-01T00.zarr")
    xr.Dataset({"x": (("lat", "lon", "channel"), x.astype(np.float32)),
                "y": (("lat", "lon", "channel"), y.astype(np.float32))}
               ).to_zarr(str(held / "1958-01-01T00.zarr"), mode="w")
    x, y = (a.astype(np.float64) for a in trainer.load_pair(held / "1958-01-01T00.zarr"))
    run = tmp_path / "run"
    trainer.main(_args(held, run, 1))
    out = tmp_path / "eval"
    common = ["--run", str(run), "--split", "validation", "--hours", "3", "--timing-calls", "2"]
    ev.main(common + ["--out-dir", str(out), "--precision", "double"])
    s = json.loads((out / "scores.json").read_text())
    assert s["n_samples"] == 1 and s["epoch"] == 0 and s["grid"] == [grid.n_lat, grid.n_lon]
    ok = np.isfinite(y) & np.isfinite(x)                 # common support
    w = np.asarray(grid.weights)[:, None, None] * ok
    want = np.sqrt((np.where(ok, x - y, 0.0) ** 2 * w).sum((0, 1)) / w.sum((0, 1)))
    np.testing.assert_allclose(list(s["rmse_persistence"].values()), want, rtol=1e-10)
    cover = np.array(list(s["scored_area_fraction"].values()))
    assert abs(cover[0] - 1.0) < 1e-12 and cover[3] < cover[1] - 0.01
    assert all(np.isfinite(v) and v > 0 for v in s["rmse"].values())
    assert np.isfinite(s["energy_proxy_error_w_m2"]["mean"]) and s["seconds_per_step"]["median"] > 0
    assert all((out / f).stat().st_size > 0 for f in ("loss.png", "skill.png", "maps.png"))
    # the same weights with single-precision transforms: close, not identical
    ev.main(common + ["--out-dir", str(tmp_path / "eval32"), "--precision", "single"])
    s32 = json.loads((tmp_path / "eval32" / "scores.json").read_text())
    assert s32["precision"] == "single" and s["precision"] == "double"
    a, b = np.array(list(s["rmse"].values())), np.array(list(s32["rmse"].values()))
    np.testing.assert_allclose(b, a, rtol=1e-3)
    assert not np.array_equal(a, b)


def test_scores_another_directory_on_the_same_grid_only(data, tmp_path):  # noqa: F811
    import shutil
    root = tmp_path / "own"                     # a copy: the fixture is shared
    shutil.copytree(data[0], root)
    run = tmp_path / "run"
    trainer.main(_args(root, run, 1))
    other = tmp_path / "shifted"
    shutil.copytree(root, other)
    import xarray as xr
    num = den = 0.0                         # persistence RMSE^2 of the altered copy
    w_lat = None
    for store in sorted(other.glob("*.zarr")):
        x, y = (v.astype(np.float64) for v in trainer.load_pair(store))
        y = y + 1.0                         # differs from the run's own samples
        shutil.rmtree(store)
        xr.Dataset({"x": (("lat", "lon", "channel"), x.astype(np.float32)),
                    "y": (("lat", "lon", "channel"), y.astype(np.float32))}
                   ).to_zarr(str(store), mode="w")
        x, y = (v.astype(np.float64) for v in trainer.load_pair(store))
        if w_lat is None:
            w_lat = np.asarray(trainer.make_grid(np.load(root / "grid_static.npz"),
                                                 "double").weights)
        ok = np.isfinite(x) & np.isfinite(y)
        w = w_lat[:, None, None] * ok
        num = num + (np.where(ok, x - y, 0.0) ** 2 * w).sum((0, 1))
        den = den + w.sum((0, 1))
    common = ["--run", str(run), "--hours", "3", "--timing-calls", "1", "--precision", "double"]
    ev.main(common + ["--split", "all", "--data", str(other), "--out-dir", str(tmp_path / "e")])
    s = json.loads((tmp_path / "e" / "scores.json").read_text())
    one = np.load(tmp_path / "e" / "per_sample.npz")          # the scores, sample by sample
    assert len(one["start"]) == s["n_samples"] > 1
    assert list(one["channel"]) == list(s["rmse"])
    for k, name in (("sq_err", "rmse"), ("sq_err_persistence", "rmse_persistence")):
        np.testing.assert_allclose(np.sqrt(one[k].sum(0) / one["weight"].sum(0)),
                                   list(s[name].values()), rtol=1e-12)
    assert not np.array_equal(one["sq_err"][0], one["sq_err"][1])
    assert s["data"] == str(other.resolve()) and s["n_samples"] == len(list(other.glob("*.zarr")))
    np.testing.assert_allclose(list(s["rmse_persistence"].values()), np.sqrt(num / den),
                               rtol=1e-10)
    for bad in (["--split", "all"], ["--split", "validation", "--data", str(other)],
                ["--split", "all", "--data", str(root)]):
        with pytest.raises(SystemExit):
            ev.main(common + bad + ["--out-dir", str(tmp_path / "x")])
    trained = tmp_path / "run_extra"            # a directory the run trained on is refused
    cwd = os.getcwd()
    (tmp_path / "a").mkdir()
    (tmp_path / "b" / "c").mkdir(parents=True)
    try:
        os.chdir(tmp_path / "a")                # trained with a relative path ("../shifted")
        trainer.main(_args(root, trained, 1, "--extra-data", os.path.relpath(other)))
        os.chdir(tmp_path / "b" / "c")          # scored from elsewhere, by its absolute path
        with pytest.raises(SystemExit, match="own directories"):
            ev.main(["--run", str(trained)] + common[2:] + ["--split", "all", "--data",
                                                            str(other), "--out-dir", "z"])
    finally:
        os.chdir(cwd)
    g = dict(np.load(other / "grid_static.npz"))
    g["source_settings"] = np.array('{"delta_t_k": 2.0}')     # generation may differ
    np.savez(other / "grid_static.npz", **g)
    st = dict(np.load(root / "grid_static.npz"))
    st["source_settings"] = np.array("{}")
    np.savez(root / "grid_static.npz", **st)
    ev.main(common + ["--split", "all", "--data", str(other), "--out-dir", str(tmp_path / "f")])
    g["lat_deg"] = g["lat_deg"] + 1.0
    np.savez(other / "grid_static.npz", **g)
    with pytest.raises(SystemExit, match="not on the grid"):
        ev.main(common + ["--split", "all", "--data", str(other), "--out-dir", str(tmp_path / "y")])


@pytest.mark.parametrize("extra", [(), ("--carry-hours", "3"), ("--wind-scalars", "both", "--carry-hours", "3"), (
    "--wind-scalars", "both", "--carry-hours", "3", "--stages", "2", "--n-blocks", "2")])
def test_scores_model_level_data_with_the_conservation_step(native_data, tmp_path, extra):  # noqa: F811
    root, grid = native_data
    run = tmp_path / "run"
    trainer.main(_args(root, run, 1, "--conserve-q-width", "1e-8", "--full-truncation", *extra))
    static = np.load(root / "grid_static.npz")
    fine, data_grid = (trainer.make_grid(static, "double", f) for f in (True, False))
    assert fine.n_max == fine.n_lat - 1 > data_grid.n_max == int(static["n_max"])
    np.testing.assert_array_equal(fine.lat, data_grid.lat)
    np.testing.assert_array_equal(fine.lon, data_grid.lon)
    _, y = trainer.load_pair(root / "1958-01-01T00.zarr")
    w = np.broadcast_to(np.asarray(grid.weights)[:, None], y.shape[:2])
    spread = np.sqrt(np.cov(y.reshape(-1, y.shape[-1]).T.astype(np.float64), ddof=0,
                            aweights=w.ravel()).diagonal())
    for precision in ("double", "single"):
        out = tmp_path / precision
        ev.main(["--run", str(run), "--split", "validation", "--hours", "3", "--timing-calls",
                 "1", "--out-dir", str(out), "--precision", precision])
        s = json.loads((out / "scores.json").read_text())
        b = s["budget_max_abs"]
        assert max(b[k] for k in ("air_rel", "vapour_rel", "momentum_rel")) < 1e-12, b
        assert b["energy_w_m2"] < 1e-8, b
        np.testing.assert_allclose(list(s["target_spread"].values()), spread, rtol=1e-6)
        np.testing.assert_allclose(list(s["scored_area_fraction"].values()), 1.0, rtol=1e-12)
        assert "energy_proxy_error_w_m2" not in s and (out / "skill.png").stat().st_size > 0
        t = s["seconds_per_step"]                       # the extra inputs count
        assert t["median"] > t["extra_inputs"] and (t["extra_inputs"] > 0.0) == bool(extra)


def test_scores_the_fits_alone_without_compiling_them_in(native_data, tmp_path):  # noqa: F811
    """As constants of a compiled function the real fits, 19 GB, run out of memory."""
    root, _ = native_data
    fits, run = tmp_path / "fits.npz", tmp_path / "run"
    _fit_file(fits, trainer.make_grid(np.load(root / "grid_static.npz"), "double"), 2)
    trainer.main(_args(root, run, 1, "--conserve-q-width", "1e-8", "--spectral-weights", "per_degree_complex",
                       "--wind-scalars", "both", "--carry-hours", "3", "--n-blocks", "0", "--linear-guess", str(fits)))
    before = jax.config.jax_captured_constants_warn_bytes
    jax.config.update("jax_captured_constants_warn_bytes", np.load(fits)["fit_1"].nbytes)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ev.main(["--run", str(run), "--split", "validation", "--hours", "3", "--timing-calls", "1",
                     "--out-dir", str(tmp_path / "e"), "--precision", "double"])
    finally:
        jax.config.update("jax_captured_constants_warn_bytes", before)
    assert not [w for w in caught if "constants were captured" in str(w.message)]
    s = json.loads((tmp_path / "e" / "scores.json").read_text())
    assert s["budget_max_abs"]["air_rel"] < 1e-12 and s["seconds_per_step"]["extra_inputs"] > 0.0


def test_scores_starts_the_core_has_already_run(native_data, tmp_path):  # noqa: F811
    root, _ = native_data
    run = tmp_path / "run"
    trainer.main(_args(root, run, 1, "--conserve-q-width", "1e-8"))
    run_on = with_vertical_wind(root, tmp_path / "run_on")
    args = ["--run", str(run), "--split", "all", "--data", str(run_on), "--hours", "3",
            "--timing-calls", "1", "--precision", "double", "--out-dir", str(tmp_path / "e")]
    with pytest.raises(ValueError, match="varies here"):
        ev.main(args)
    ev.main([*args, "--hold-constant-inputs"])
    b = json.loads((tmp_path / "e" / "scores.json").read_text())["budget_max_abs"]
    assert b["energy_w_m2"] < 1e-8, b                  # of the start with its vertical wind
    last = sorted(run_on.glob("*.zarr"))[-1]            # not only the first forecast's length counts
    xr.open_zarr(str(last)).load().assign_attrs(hours=6.0).to_zarr(str(last), mode="w")
    with pytest.raises(ValueError, match="different lengths"):
        ev.main([*args, "--hold-constant-inputs"])


def test_scores_the_end_of_a_forecast_of_two_steps(continued, data, tmp_path):  # noqa: F811
    pairs, then, run = continued
    args = ["--run", str(run), "--split", "validation", "--hours", "3", "--timing-calls", "1",
            "--precision", "double"]
    ev.main([*args, "--then", str(then), "--out-dir", str(tmp_path / "two")])
    s = json.loads((tmp_path / "two" / "scores.json").read_text())
    model, grid, static, stats, extra = _network(pairs, run)
    features = trainer.make_features(stats, static, 0, extra, grid, True)
    name = "1958-01-01T00.zarr"
    x, end = trainer.load_pair(pairs / name)[0], trainer.load_pair(then / name)[1].astype(np.float64)
    rms = lambda d: np.sqrt((d ** 2 * np.asarray(grid.weights)[:, None, None]).sum((0, 1))  # noqa: E731
                            / (np.asarray(grid.weights).sum() * grid.n_lon))
    got = _forecast(model, grid, static, stats, features, x, 2)
    np.testing.assert_allclose(list(s["rmse"].values()), rms(got - end), rtol=1e-4)
    np.testing.assert_allclose(list(s["rmse_persistence"].values()), rms(x - end), rtol=1e-6)
    b = s["budget_max_abs"]
    assert max(b[k] for k in ("air_rel", "vapour_rel", "momentum_rel")) < 1e-12, b
    assert s["steps"] == 2 and b["energy_w_m2"] < 1e-8
    with pytest.raises(SystemExit, match="forecasts are 3.0 h"):
        ev.main([*args, "--hours", "6", "--out-dir", str(tmp_path / "z")])
    with pytest.raises(ValueError, match="not continued"):
        ev.main([*args, "--then", str(then), str(then), "--out-dir", str(tmp_path / "x")])
    with pytest.raises(SystemExit, match="grid"):
        ev.main([*args, "--then", str(data[0]), "--out-dir", str(tmp_path / "y")])
