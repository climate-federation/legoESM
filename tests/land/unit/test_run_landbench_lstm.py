"""LandBench LSTM baseline on small stores: what it may read, how windows line up, and that it learns."""
import json
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
import xarray as xr

_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_ROOT))
from scripts.run import run_landbench_lstm as ls  # noqa: E402

SITES = [f"S{i}" for i in range(12)]
HELD = ["S10", "S11"]
T = pd.date_range("2000-01-01", "2002-12-31 23:30", freq="30min")
POISON = 1e6


@pytest.fixture
def world(tmp_path, monkeypatch):
    """12 towers, 2000-2002 (test year 2002).  LE = half the sunlight + 50 x yesterday's mean wind; held-out towers and the test year hold POISON."""
    rng, n = np.random.default_rng(0), len(T)
    hour = T.hour.values + T.minute.values / 60 + 0.25
    sun = np.maximum(np.cos((hour - 12) / 12 * np.pi), 0)
    wind = rng.uniform(1, 5, (12, n // 48))
    x = {"SW_IN": 600 * sun * rng.uniform(0.3, 1, (12, n // 48)).repeat(48, 1), "WS": wind.repeat(48, 1)}
    x |= {v: x["SW_IN"] / 100 + 5 for v in ls.WEATHER if v not in x}  # no noise to learn by heart
    le = 0.5 * x["SW_IN"] + 50 * np.roll(wind, 1, 1).repeat(48, 1)
    y = {v: k + 0.01 * x["SW_IN"] for k, v in enumerate(ls.TARGETS)} | {"LE_F_MDS": le.copy()}
    y["LE_F_MDS"][rng.random((12, n)) < 0.3] = np.nan
    for v in ls.TARGETS:
        y[v][3, ::2] = (y[v][3, ::2] + y[v][3, 1::2]) / 2  # an hourly tower
        y[v][3, 1::2] = np.nan
        y[v][10:] = POISON
        y[v][:, T.year == 2002] = POISON
    co = {"site": SITES, "time": T}
    enc = {"time": {"units": "minutes since 2000-01-01 00:00:00", "dtype": "int64"}}
    xr.Dataset({k: (("site", "time"), v.astype("f4")) for k, v in x.items()}, coords=co).to_zarr(tmp_path / "met.zarr", encoding=enc)
    xr.Dataset({k: (("site", "time"), v.astype("f4")) for k, v in y.items()} | {"igbp": ("site", ["GRA", "ENF", "", "CSHs"] * 3), "dt_native_year": (("site", "year"), np.where(np.arange(12)[:, None] == 3, 60, 30) * np.ones((1, 3), int))},
               coords=co | {"year": [2000, 2001, 2002]}).to_zarr(tmp_path / "towers.zarr", encoding=enc)
    pd.DataFrame({"site": SITES, "lat": np.linspace(-40, 60, 12), "lon": 10.0}).to_csv(tmp_path / "sites.csv", index=False)
    (tmp_path / "split.json").write_text(json.dumps({"train": SITES[:10], "test_space": HELD, "test_years": [2002], "clusters": [["S0", "S1", "S2"], ["S10", "S11"]]}))
    lat, lon = np.linspace(-85, 85, 18), np.arange(0, 360, 20.0)
    f = lambda *d: np.ones((*d, 18, 18))
    xr.Dataset({"pft_frac": (("year", "npft", "lat", "lon"), f(1, 17)), "monthly_lai": (("month", "npft", "lat", "lon"), f(12, 17)), "soil_color": (("lat", "lon"), f()),
                **{k: (("layer", "lat", "lon"), f(2) * lat[None, :, None]) for k in ("sand_pct", "clay_pct", "organic")}}, coords={"lat": lat, "lon": lon}).to_netcdf(tmp_path / "surf.nc")
    for m, k, v in ((ls.st, "SPLITS", tmp_path / "split.json"), (ls.st, "SITES", tmp_path / "sites.csv"), (ls, "LAST_DAY", "2002-12-31"), (ls, "SURFDATA", tmp_path / "surf.nc"), (ls, "VAL_YEARS", (2001,)), (ls, "VAL_SHARE", 0.2),
                    (ls, "HISTORY", 6), (ls, "WINDOW", 5), (ls, "HIDDEN", 32), (ls, "BATCH", 32), (ls, "EVERY", 100), (ls, "LEARNING_RATE", 5e-3)):
        monkeypatch.setattr(m, k, v)
    return tmp_path, le


def test_a_day_sees_completed_days_and_its_own_half_hour(monkeypatch):
    monkeypatch.setattr(ls, "HISTORY", 6)
    net = ls.Net(3, jax.random.PRNGKey(0))
    daily, now, site = (jax.random.normal(jax.random.PRNGKey(k), s, jnp.float32) for k, s in ((1, (6 + 4 - 1, 7)), (2, (4, 48, 9)), (3, (3,))))
    y = np.asarray(net(daily, now, site))
    assert y.shape == (4, 48, 9)
    # the last completed day before predicted day 2 is row HISTORY + 1 of daily
    changed = np.abs(np.asarray(net(daily.at[7].add(1), now, site)) - y).max((1, 2)) > 0
    assert changed.tolist() == [False, False, True, True]
    d = np.abs(np.asarray(net(daily, now.at[1, 5].add(1), site)) - y).max(2) > 0
    assert np.argwhere(d).tolist() == [[1, 5]]
    assert (np.abs(np.asarray(net(daily, now, site + 1)) - y).max((1, 2)) > 0).all()
    with pytest.raises(ValueError, match="days of history"):
        net(daily[1:], now, site)


@pytest.mark.parametrize("x64", [False, True])
def test_a_trained_net_loads_whatever_the_precision_of_the_process(tmp_path, x64):
    ls.eqx.tree_serialise_leaves(tmp_path / "n.eqx", ls.Net(3, jax.random.PRNGKey(0)))
    before = jax.config.jax_enable_x64
    try:
        jax.config.update("jax_enable_x64", x64)
        net = ls.eqx.tree_deserialise_leaves(tmp_path / "n.eqx", ls.Net(3, jax.random.PRNGKey(1)))
        out = net(jnp.ones((ls.HISTORY, 7), "f4"), jnp.ones((1, 48, 9), "f4"), jnp.ones(3, "f4"))
    finally:
        jax.config.update("jax_enable_x64", before)
    assert {a.dtype.name for a in jax.tree.leaves(ls.eqx.filter(net, ls.eqx.is_array))} == {"float32"} and out.dtype == jnp.float32


def test_past_days(monkeypatch):
    monkeypatch.setattr(ls, "HISTORY", 3)
    monkeypatch.setattr(ls, "WINDOW", 2)
    assert ls.past([10]).tolist() == [[7, 8, 9, 10]]
    assert ls.past([1]).tolist() == [[364, 365, 0, 1]]  # 30 and 31 December 2000 stand in for 1999


def test_1999_is_2000_without_its_leap_day(monkeypatch):
    monkeypatch.setattr(ls, "HISTORY", 365)
    monkeypatch.setattr(ls, "WINDOW", 1)
    dates = pd.date_range("2000-01-01", "2000-12-31")[ls.past([0])[0]]
    assert dates.strftime("%m-%d").tolist() == pd.date_range("1999-01-01", "1999-12-31").strftime("%m-%d").tolist()


def test_loss_counts_measured_variables_once():
    y = np.full((2, 1, 48, 9), np.nan)
    y[0, 0, :4, 0], y[0, 0, 7, 1], y[1, 0, :, 0] = 2.0, 3.0, 1.0
    zero = lambda daily, now, site: jnp.zeros((1, 48, 9))
    x = jnp.zeros((2, 1))
    no = jnp.zeros((2, 1), bool)
    assert float(ls.loss(zero, x, x, x, jnp.asarray(y), no)) == pytest.approx((4 + 9 + 1) / 3)
    assert float(ls.loss(zero, x, x, x, jnp.full((2, 1, 48, 9), jnp.nan), no)) == 0


def test_loss_of_an_hourly_tower_takes_both_halves():
    saw = lambda daily, now, site: jnp.broadcast_to(jnp.tile(jnp.array([1.0, 3.0]), 24)[None, :, None], (2, 48, 9))
    y = np.full((1, 2, 48, 9), np.nan)
    y[0, 0, ::2, 0] = 2.0  # hourly day: the mean of 1 and 3
    y[0, 1, :, 1] = np.tile([1.0, 3.0], 24)  # half-hourly day
    x = jnp.zeros((1, 1))
    assert float(ls.loss(saw, x, x, x, jnp.asarray(y), jnp.array([[True, False]]))) == 0
    assert float(ls.loss(saw, x, x, x, jnp.asarray(y), jnp.array([[False, False]]))) == pytest.approx(0.5)


def test_windows(monkeypatch):
    monkeypatch.setattr(ls, "WINDOW", 3)
    measured, allowed = np.zeros((2, 6), bool), np.ones((2, 6), bool)
    measured[0, 2], measured[1, 5] = True, True
    allowed[0, 4] = False
    assert ls.windows(measured, allowed).tolist() == [[0, 0], [0, 1], [1, 3]]


def test_validation_towers_come_in_whole_clusters(monkeypatch):
    names, clusters = np.array([f"T{i}" for i in range(50)]), [[f"T{i}" for i in range(k, k + 5)] for k in range(0, 25, 5)] + [["X", "T30"]]
    for seed in range(20):
        v = ls.validation_towers(names, clusters, np.random.default_rng(seed))
        assert 5 <= v.sum() <= 9 and all(v[k:k + 5].sum() in (0, 5) for k in range(0, 25, 5))


def test_static_inputs(world, monkeypatch):
    _, train, daily, now, fixed, _ = ls.inputs(world[0] / "towers.zarr", world[0] / "met.zarr")
    assert train.tolist() == [True] * 10 + [False] * 2 and daily.shape == (12, 1096, 7) and now.shape == (12, 1096, 48, 9)
    classes = fixed[:, -3:]  # CSH, ENF, GRA; "" has none
    assert classes[:4].tolist() == [[0, 0, 1], [0, 1, 0], [0, 0, 0], [1, 0, 0]] and np.allclose(fixed[train, :-3].mean(0), 0, atol=1e-5) and np.allclose(fixed[train, :-3].std(0), 1, atol=1e-4)
    early = ls.days_of("2000-01-01", "2002-12-31").year < 2002
    assert np.allclose(now[train][:, early, :, :7].mean((0, 1, 2)), 0, atol=1e-2) and np.allclose(daily[train][:, early].std((0, 1)), 1, atol=1e-2)
    assert now[0, 0, 24, 8] < -0.99 and now[0, 0, 12, 7] > 0.99  # noon and 06:00
    table, igbp = pd.read_csv(world[0] / "sites.csv"), ["GRA", "ENF", "", "CSHs"] * 3
    later = daily.copy()
    later[5, ~early] += 9  # the weather of the test year is not part of a tower's mean weather
    np.testing.assert_array_equal(ls.static(table, igbp, later, train)[0], ls.static(table, igbp, daily, train)[0])
    with xr.open_dataset(world[0] / "surf.nc") as d:
        d.assign(organic=0 * d.organic).to_netcdf(world[0] / "none.nc")
    monkeypatch.setattr(ls, "SURFDATA", world[0] / "none.nc")
    with pytest.raises(ValueError, match="same at all training towers"):
        ls.static(table, igbp, daily, train)


def test_it_learns_without_reading_held_out_values(world):
    path, le = world
    metas = [ls.train(path / f"{k}.eqx", k, 1500, path / "towers.zarr", path / "met.zarr") for k in (0, 1)]
    for m in metas:
        assert np.abs(m["mean"] + m["std"]).max() < 1000  # no POISON in the scaling
        assert m["new_towers"] < 0.05 and m["new_years"] < 0.05 
        assert sorted(m["validation_towers"] + m["fitted_towers"]) == SITES[:10]  # each training tower on one side, no held-out one
    assert metas[0]["validation_towers"] == metas[1]["validation_towers"]
    for out, runs in (("0", [0]), ("1", [1]), ("p", [0, 1])):
        ls.predict(path / f"{out}.zarr", [path / f"{k}.eqx" for k in runs], path / "towers.zarr", path / "met.zarr")
    d, one, two = (xr.open_zarr(path / f"{k}.zarr") for k in ("p", "0", "1"))
    assert d.attrs["fitted_on"] == ls.st.fitted_on(path / "towers.zarr", ls.st.load_split(ls.st.SPLITS, ls.st.SITES)[0])  # or the scorer refuses it
    other = json.loads((path / "1.eqx.json").read_text())
    other["fitted_on"]["train"] = [2000, 2002]
    (path / "2.eqx.json").write_text(json.dumps(other))
    (path / "2.eqx").write_bytes((path / "1.eqx").read_bytes())
    with pytest.raises(ValueError, match="different tower stores or splits"):
        ls.predict(path / "q.zarr", [path / "0.eqx", path / "2.eqx"], path / "towers.zarr", path / "met.zarr")
    del other["fitted_on"]
    (path / "2.eqx.json").write_text(json.dumps(other))
    with pytest.raises(ValueError, match="do not say what they were fitted on"):
        ls.predict(path / "q.zarr", [path / "2.eqx"], path / "towers.zarr", path / "met.zarr")
    met = xr.open_zarr(path / "met.zarr").load()
    met["WS"][:, met.time.dt.year.values == 2000] += 0.1  # corrected weather would reach the net through another scaling
    met.to_zarr(path / "new.zarr")
    with pytest.raises(ValueError, match="not those that the runs were trained on"):
        ls.predict(path / "q.zarr", [path / "0.eqx"], path / "towers.zarr", path / "new.zarr")
    with xr.open_dataset(path / "surf.nc") as s:
        s.assign(clay_pct=s.clay_pct * 1.1).to_netcdf(path / "soil.nc")
    with pytest.MonkeyPatch.context() as mp, pytest.raises(ValueError, match="not those that the runs were trained on"):
        mp.setattr(ls, "SURFDATA", path / "soil.nc")
        ls.predict(path / "q.zarr", [path / "0.eqx"], path / "towers.zarr", path / "met.zarr")
    towers = xr.open_zarr(path / "towers.zarr").load()
    towers.assign_attrs(run_start_utc="rebuilt").to_zarr(path / "rebuilt.zarr")  # its vegetation classes may be others
    with pytest.raises(ValueError, match="different tower stores or splits"):
        ls.predict(path / "q.zarr", [path / "0.eqx"], path / "rebuilt.zarr", path / "met.zarr")
    np.testing.assert_allclose(d.LE_F_MDS.values, (one.LE_F_MDS.values + two.LE_F_MDS.values) / 2, atol=1e-3)
    assert np.abs(one.LE_F_MDS.values - two.LE_F_MDS.values).max() > 1
    assert d.sizes == {"site": 12, "time": len(T)} and set(d.data_vars) == set(ls.TARGETS) and all(np.isfinite(d[v].values).all() for v in ls.TARGETS)
    assert len(T) // 48 % 5 == 1  # so the last window overlaps four days of the one before
    test = T.year == 2002
    for i in (0, 10, 11):  # sunlight of the same half-hour and wind of the day before, at a known and at the held-out towers
        assert np.sqrt(np.mean((d.LE_F_MDS.values[i, test] - le[i, test]) ** 2)) < 0.25 * le[i, test].std()
        assert np.sqrt(np.mean((d.LE_F_MDS.values[i, -96:] - le[i, -96:]) ** 2)) < 0.4 * le[i, test].std()  # the last two days too


def test_stores_that_are_refused(world):
    path, _ = world
    met, towers = (xr.open_zarr(path / k).load() for k in ("met.zarr", "towers.zarr"))
    twice = np.arange(len(T))
    twice[100] = 99  # one half-hour twice, the next one missing: the right number of steps
    met.isel(time=twice).to_zarr(path / "twice.zarr")
    with pytest.raises(ValueError, match="once and in order"):
        ls.inputs(path / "towers.zarr", path / "twice.zarr")
    towers["GPP_NT_VUT_REF"][:] = 0
    towers.to_zarr(path / "flat.zarr")
    (path / "k.eqx.json").write_text("{}")
    with pytest.raises(ValueError, match="always the same"):
        ls.train(path / "k.eqx", 0, 10, path / "flat.zarr", path / "met.zarr")
    assert not (path / "k.eqx.json").exists()  # a run that dies leaves no description of an older one
