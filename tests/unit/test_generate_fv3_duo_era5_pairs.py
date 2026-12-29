"""The dycore-only pair generator: start-time schedule and one sample."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
import xarray as xr

from tests.atmosphere.nonhydrostatic.unit.test_fv3_duo_era5_nh_ic import DT, _build

_spec = importlib.util.spec_from_file_location(
    "generate_fv3_duo_era5_pairs",
    Path(__file__).resolve().parents[2] / "scripts/data/generate_fv3_duo_era5_pairs.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)


def test_start_times_rotate_the_hour_and_shards_partition_them():
    t = gen.start_times("1940-01-01T00", "1941-01-01T00", 78)
    assert t[0] == np.datetime64("1940-01-01T00") and t[-1] < np.datetime64("1941-01-01T00")
    assert np.all(np.diff(t) == np.timedelta64(78, "h"))
    hours = (t - t.astype("datetime64[D]")).astype(int)
    assert sorted(set(hours.tolist())) == [0, 6, 12, 18]
    parts = np.sort(np.concatenate([t[i::3] for i in range(3)]))
    assert np.array_equal(parts, t)


def test_at_pressure_is_np_interp_with_nan_outside():
    rng = np.random.default_rng(0)
    lnp = np.cumsum(rng.uniform(0.05, 0.3, (7, 9)), axis=1) + 5.0
    x = rng.normal(size=(7, 9))
    lnp[3] = np.log(np.linspace(200.0, 4000.0, 9))         # nodes hit exactly
    targets = np.concatenate([np.exp([4.0, 99.0]), [200.0, 2100.0, 4000.0],
                              np.exp(rng.uniform(5.0, 7.5, 6))])
    want = np.array([np.interp(np.log(targets), lnp[i], x[i], left=np.nan, right=np.nan)
                     for i in range(7)])
    got = gen.probe.at_pressure(x, lnp, targets)
    assert np.isnan(want).any() and np.isfinite(want).any()
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-13, equal_nan=True)
    assert got[3, 2] == x[3, 0] and got[3, 4] == x[3, -1]       # exact end points
    # codex: lo + 1 * (hi - lo) is not hi in floating point
    tiny = gen.probe.at_pressure(np.array([[1.0, 1e-20]]), np.log([[100.0, 1000.0]]), [1000.0])
    assert tiny[0, 0] == 1e-20
    with pytest.raises(ValueError, match="ascending"):
        gen.probe.at_pressure(x, lnp[:, ::-1], targets)


def test_one_sample_holds_the_advanced_state_and_its_budgets(tmp_path):
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, ic = _build(u_solid=20.0)
    view = gen.probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    ps = float(np.asarray(gen.probe.pressure_levels(dyn, ic, view, [5.0e4])["ps"]).mean())
    plevs = [0.9 * ps, 2.0 * ps]                     # one inside, one below ground
    ds, attrs = gen.make_sample(dyn, view, ic, DT, 2, plevs)
    ref = dyn.step(dyn.step(ic, DT), DT)
    for k, v in ref["state"].items():
        assert ds[f"state_{k}"].dtype == np.float32
        assert np.array_equal(ds[f"state_{k}"].values, np.asarray(v, dtype=np.float32))
    assert np.array_equal(ds["state_q"].values, np.asarray(ref["q"][0], dtype=np.float32))
    for k, v in {**ic["state"], "q": ic["q"][0]}.items():
        assert ds[f"in_state_{k}"].dtype == np.float32
        assert np.array_equal(ds[f"in_state_{k}"].values, np.asarray(v, dtype=np.float32))
    assert not np.array_equal(ds["in_state_u"].values, ds["state_u"].values)
    want = gen.probe.pressure_levels(dyn, ref, view, plevs)
    for k in ("z", "t", "u", "v", "w", "q"):
        assert ds[f"out_{k}"].shape == (6 * dyn.grid.n ** 2, 2)
        assert np.isfinite(ds[f"out_{k}"].values[:, 0]).any()
        assert np.isnan(ds[f"out_{k}"].values[:, 1]).all()
        assert np.array_equal(ds[f"out_{k}"].values, want[k].astype(np.float32),
                              equal_nan=True)
    assert not np.array_equal(ds["in_u"].values, ds["out_u"].values, equal_nan=True)
    assert attrs["budgets_end"]["energy"] == gen.probe.budgets(dyn, ref, view)["energy"]
    assert attrs["budgets_start"]["dry_mass"] == gen.probe.budgets(dyn, ic, view)["dry_mass"]
    assert len(attrs["input_state_sha256_fp64"]) == 64
    ds.attrs["sample"] = json.dumps(attrs)
    ds.to_zarr(str(tmp_path / "s.zarr"))
    back = xr.open_zarr(str(tmp_path / "s.zarr"))
    assert json.loads(back.attrs["sample"])["budgets_end"] == attrs["budgets_end"]
    assert np.array_equal(back["out_t"].values, ds["out_t"].values, equal_nan=True)


def test_a_nonfinite_run_gives_no_sample():
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, ic = _build()
    view = gen.probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    bad = {**ic, "state": {**ic["state"],
                           "pt": jax.numpy.asarray(ic["state"]["pt"]) * np.nan}}
    assert gen.make_sample(dyn, view, bad, DT, 1, [5.0e4]) is None


def test_years_keep_only_those_start_times_and_the_1482_h_grid_is_the_old_shards():
    old = gen.start_times("1940-01-01T00", "2024-01-01T00", 78)
    old = np.sort(np.concatenate([old[i::152] for i in range(0, 152, 19)]))
    new = gen.start_times("1940-01-01T00", "2024-01-01T00", 1482)
    assert new.size == 497 and np.array_equal(new, old)
    val = gen.start_times("1940-01-01T00", "2024-01-01T00", 1482, [1958, 1978, 1998, 2018])
    years = val.astype("datetime64[Y]").astype(int) + 1970
    assert val.size == 23 and set(years.tolist()) == {1958, 1978, 1998, 2018}
    assert np.array_equal(val, new[np.isin(new.astype("datetime64[Y]").astype(int) + 1970,
                                           [1958, 1978, 1998, 2018])])


def test_a_date_list_gives_its_training_starts_of_the_shift(tmp_path):
    f = tmp_path / "dates.json"
    row = lambda start, split="train", shift=0: dict(start=start, split=split, shift_k=shift)  # noqa: E731
    rows = [row("1961-02-03T05"), row("1960-01-01T00"), row("1958-01-01T00", "validation"),
            row("1960-01-01T00", shift=2)]
    f.write_text(json.dumps({"rows": rows}))
    t, sha = gen.manifest_times(f, 0.0)
    assert t.astype(str).tolist() == ["1960-01-01T00", "1961-02-03T05"] and len(sha) == 64
    assert gen.manifest_times(f, 2.0)[0].astype(str).tolist() == ["1960-01-01T00"]
    for bad in (rows + [row("1960-01-01T00")], rows + [row("1962-01-01")], []):
        f.write_text(json.dumps({"rows": bad}))
        with pytest.raises(ValueError, match="distinct training starts"):
            gen.manifest_times(f, 0.0)


CORE = dict(d_con=1.0, d_con_nh_closure="energy", consv_te=1.0, consv_te_adiabatic=True,
            consv_te_include_lid=True, w_limiter_heat_return=True,
            conserve_energy=False, conserve_momentum=False)      # beside the global fixer


def _stored(bundle):
    """The end state as the generator stores it, but in fp64."""
    fields = {**bundle["state"], "q": bundle["q"][0]}
    return xr.Dataset({f"state_{k}": ([f"{k}_dim{i}" for i in range(np.ndim(v))], np.asarray(v))
                       for k, v in fields.items()})


def _difference(dyn, a, b):
    """Largest difference of each prognostic field on the cells, in units of its largest value."""
    c = slice(dyn.grid.ng, dyn.grid.ng + dyn.grid.n)
    cut = lambda k, v: np.asarray(v) if k == "delz" else np.asarray(v)[:, c, c]  # noqa: E731
    a, b = ({**x["state"], "q": x["q"][0]} for x in (a, b))
    return {k: np.abs(cut(k, a[k]) - cut(k, b[k])).max() / np.abs(cut(k, b[k])).max() for k in b}


def test_a_continued_forecast_is_the_uninterrupted_one():
    dyn, ic = _build(u_solid=20.0, **CORE)
    middle = dyn.step(dyn.step(ic, DT), DT)
    whole = dyn.step(dyn.step(middle, DT), DT)
    again = gen.restart(dyn, _stored(middle))
    got = _difference(dyn, dyn.step(dyn.step(again, DT), DT), whole)
    # without the stored vertical wind it is another forecast
    still = {**again, "state": {**again["state"], "w": 0.0 * again["state"]["w"]}}
    lost = _difference(dyn, dyn.step(dyn.step(still, DT), DT), whole)
    print(f"continued {got}\nwithout w {lost}")
    assert max(got.values()) < 1e-11
    assert lost["w"] > 1e-8


def test_a_sample_stepped_in_single_precision_is_measured_in_double():
    from legoesm.atmosphere.dynamics.gcm.fv3_duo_dynamics import FV3DuoDynamicsModel
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    dyn, ic = _build(u_solid=20.0, **CORE)
    single = FV3DuoDynamicsModel(dyn.grid, dyn.config._replace(storage_dtype="float32"))
    view = gen.probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    (a, m), (b, n) = (gen.make_sample(dyn, view, ic, DT, 2, [6.0e4], advance=model)
                      for model in (None, single))
    for k in ("u", "pt", "delp", "delz", "q"):
        x, y = a[f"state_{k}"].values, b[f"state_{k}"].values
        print(k, np.abs(x - y).max() / np.abs(x).max())
        assert 0.0 < np.abs(x - y).max() < 1e-3 * np.abs(x).max(), k
    assert m["budgets_start"] == n["budgets_start"]                     # before any step
    assert 0.0 < abs(n["budgets_end"]["dry_mass"] / m["budgets_end"]["dry_mass"] - 1.0) < 1e-6


def test_a_sample_records_the_heat_its_limiter_withheld(monkeypatch):
    import legoesm.core.fv3_acoustic_3d as acoustic
    from legoesm.core.fv3_native_physics_coupling import stack_held_suarez_metrics
    from legoesm.grids.fv3_native_gridstruct import FV3_GRAV, FV3_RADIUS_M
    monkeypatch.setattr(acoustic, "FV3_DELT_MAX", 1e-30)             # nothing is returned
    dyn, ic = _build(u_solid=20.0, **CORE)
    view = gen.probe.make_view(dyn, stack_held_suarez_metrics(dyn.grid.ctx_np)[0])
    _, attrs = gen.make_sample(dyn, view, ic, DT, 2, [6.0e4])
    b, want = ic, np.zeros(2)
    for _ in range(2):
        b = dyn.step(b, DT)
        want += gen._column_sum(dyn.grid, dyn.last_heat_withheld)
    assert want[0] > 0.0
    np.testing.assert_allclose(attrs["heat_withheld_j"], want, rtol=1e-12)
    n = dyn.grid.n                                                   # 1 Pa m2/s2 everywhere
    np.testing.assert_allclose(gen._column_sum(dyn.grid, np.ones((6, n, n, 1))),
                               4.0 * np.pi * FV3_RADIUS_M ** 2 / FV3_GRAV, rtol=1e-10)


def _args(**given):
    return SimpleNamespace(**{**dict(continue_from=None, date_manifest=None, first=None, last=None,
                                     gap_hours=None, years=None, delta_t_k=0.0), **given})


def test_continued_starts_are_the_stored_forecasts(tmp_path):
    for name in ("1958-02-02T06", "1940-01-09T02", "2018-10-13T12"):
        (tmp_path / f"{name}.zarr").mkdir()
    (tmp_path / "grid_static.npz").touch()
    (tmp_path / "tmp_shard0").mkdir()
    times, identity = gen.select_times(_args(continue_from=str(tmp_path)))
    assert times.astype(str).tolist() == ["1940-01-09T02", "1958-02-02T06", "2018-10-13T12"]
    assert identity == {}
    times, _ = gen.select_times(_args(continue_from=str(tmp_path), years=[1958, 2018]))
    assert times.astype(str).tolist() == ["1958-02-02T06", "2018-10-13T12"]
    with pytest.raises(ValueError, match="takes its starts"):
        gen.select_times(_args(continue_from=str(tmp_path), gap_hours=78))
    with pytest.raises(ValueError, match="no forecasts"):
        gen.select_times(_args(continue_from=str(tmp_path / "tmp_shard0")))


def test_only_forecasts_of_the_same_core_and_grid_are_continued(tmp_path):
    ours = {"dt": 150.0, "km": 64, "continue_from": str(tmp_path), "storage_dtype": "float32",
            "n_shards": 4, "plevs_hpa": [500.0]}
    grid = {"surface_height_m": np.arange(6.0), "ptop_pa": np.float64(20.0)}
    np.savez(tmp_path / "ours.npz", **grid)

    def source(settings, **other):
        (tmp_path / "settings.json").write_text(json.dumps(settings))
        np.savez(tmp_path / "grid_static.npz", **{**grid, **other})
        gen.check_source(tmp_path, json.dumps(ours), tmp_path / "ours.npz")

    same = {"dt": 150.0, "km": 64, "n_shards": 8, "first": "1940-01-01T00", "plevs_hpa": [850.0]}
    source(same)
    with pytest.raises(SystemExit, match=r"other settings: \['dt'\]"):
        source({**same, "dt": 75.0})
    with pytest.raises(SystemExit, match=r"other settings: \['d_con'\]"):
        source({**same, "d_con": 1.0})
    with pytest.raises(SystemExit, match=r"another grid: \['surface_height_m'\]"):
        source(same, surface_height_m=np.arange(6.0) + 1e-9)


def test_a_directory_keeps_one_grid(tmp_path):
    dyn, _ = _build()
    tmp, out = tmp_path / "tmp", tmp_path / "out"
    tmp.mkdir()
    out.mkdir()
    gen._write_static(dyn.grid, dyn, tmp, out)
    published = (out / "grid_static.npz").read_bytes()
    assert np.load(out / "grid_static.npz")["area_m2"].sum() == pytest.approx(5.1e14, rel=1e-2)
    gen._write_static(dyn.grid, dyn, tmp, out)                       # the same shard, resumed
    other = SimpleNamespace(ak=dyn.ak, bk=dyn.bk, ptop=0.0)
    with pytest.raises(SystemExit, match=r"another grid: \['ptop_pa'\]"):
        gen._write_static(dyn.grid, other, tmp, out)
    assert (out / "grid_static.npz").read_bytes() == published
