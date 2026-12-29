"""Analytic slow-pool reset script: fixed point, untouched pools, restart payload."""

import importlib.util
import json
import sys
from pathlib import Path

import jax
import numpy as np
import pytest

from legoesm.land.carbon.config import CarbonConfig, CarbonState
from legoesm.grids.latlon import create_latlon_grid

jax.config.update("jax_enable_x64", True)
xr = pytest.importorskip("xarray")

_SCRIPT = Path(__file__).resolve().parents[3] / "scripts/data/spinup_slow_pool_reset.py"


def _mod():
    spec = importlib.util.spec_from_file_location("sspr", _SCRIPT)
    m = importlib.util.module_from_spec(spec)
    sys.modules["sspr"] = m
    spec.loader.exec_module(m)
    return m


def _case(ncol, rng):
    pools = {f: rng.uniform(50.0, 500.0, ncol) for f in CarbonState._fields}
    means = {f: rng.uniform(100.0, 1000.0, ncol) for f in ("C_wood", "C_som_active",
                                                          "C_som_slow", "C_som_passive")}
    means.update({f: rng.uniform(0.1, 2.0, ncol) for f in (
        "a_wood", "wood_litter", "lit_to_som", "som_active_loss", "som_slow_loss",
        "som_passive_loss", "wood_deficit_draw", "wood_fire", "som_active_fire")})
    means["wood_harvest"] = means["a_wood"] * rng.uniform(0.0, 0.8, ncol)
    means["som_active_fire"] *= means["wood_fire"] / 2.          # the killed part of the wood that fire takes
    return pools, means


def test_reset_is_the_cycle_mean_fixed_point():
    m, cfg = _mod(), CarbonConfig()
    pools, means = _case(5, np.random.default_rng(0))
    new = m.reset_slow_pools(pools, means, cfg)
    wood_loss = means["wood_litter"] + means["wood_deficit_draw"] + means["wood_fire"]
    k = {p: l / means[p] for p, l in (("C_wood", wood_loss),
                                      ("C_som_active", means["som_active_loss"]),
                                      ("C_som_slow", means["som_slow_loss"]),
                                      ("C_som_passive", means["som_passive_loss"]))}
    # wood that is littered humifies in part, wood that fire kills enters the soil whole, harvest is in the litter already
    stays = means["a_wood"] - means["wood_harvest"]
    i_act = means["lit_to_som"] + stays / wood_loss * (
        cfg.cwd_humification_eff * means["wood_litter"] + means["som_active_fire"])
    np.testing.assert_allclose(k["C_wood"] * new["C_wood"], stays, rtol=1e-12)
    np.testing.assert_allclose(k["C_som_active"] * new["C_som_active"], i_act, rtol=1e-12)
    np.testing.assert_allclose(k["C_som_slow"] * new["C_som_slow"],
                               cfg.f_active_to_slow * i_act, rtol=1e-12)
    np.testing.assert_allclose(k["C_som_passive"] * new["C_som_passive"],
                               cfg.f_slow_to_passive * cfg.f_active_to_slow * i_act, rtol=1e-12)


def test_no_wood_stands_at_rest_where_people_take_all_that_grows():
    m = _mod()
    pools, means = _case(3, np.random.default_rng(2))
    means["wood_harvest"] = means["a_wood"] * np.array([0.0, 1.0, 1.7])
    new = m.reset_slow_pools(pools, means, CarbonConfig())
    assert new["C_wood"][0] > 0 and np.all(new["C_wood"][1:] == 0) and np.all(new["C_som_active"] > 0)


def test_zero_loss_and_nonfinite_columns_keep_restart_pools():
    m = _mod()
    pools, means = _case(3, np.random.default_rng(1))
    for f in ("wood_litter", "wood_deficit_draw", "wood_fire", "som_active_fire"):
        means[f][0] = 0.0
    means["som_passive_loss"][1] = np.nan
    means["som_active_loss"][2] = np.nan               # upstream NaN: whole cascade kept
    new = m.reset_slow_pools(pools, means, CarbonConfig())
    assert new["C_wood"][0] == pools["C_wood"][0]
    assert new["C_som_passive"][1] == pools["C_som_passive"][1]
    for f in m.SLOW_POOLS:
        assert new[f][2] == pools[f][2], f


def test_fire_that_kills_litter_or_burns_soil_is_refused(monkeypatch):
    """Those parts of som_active_fire do not scale with wood."""
    from legoesm.land.carbon import fire
    m, values = _mod(), fire.clm5_fire_params
    pools, means = _case(2, np.random.default_rng(3))
    for name in ("killed_lit", "burnt_som_active"):
        monkeypatch.setattr(fire, "clm5_fire_params", lambda *plants, name=name: values(*plants)._replace(**{name: 0.1}))
        with pytest.raises(ValueError, match="more than killed wood"):
            m.reset_slow_pools(pools, means, CarbonConfig())


def test_reset_runs_in_float64_without_x64_env():
    import os
    import subprocess
    env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
    code = (
        "import importlib.util, sys, numpy as np\n"
        f"spec = importlib.util.spec_from_file_location('s', {str(_SCRIPT)!r})\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "from legoesm.land.carbon.config import CarbonConfig, CarbonState\n"
        "pools = {f: np.full(1, 123.456789012345) for f in CarbonState._fields}\n"
        "means = {f: np.full(1, 1.0 + 1e-10) for f in m.FLUXES + m.SLOW_POOLS}\n"
        "means['C_wood'][:] = 1.0 / 3.0\n"
        "means['wood_deficit_draw'][:] = means['wood_fire'][:] = means['som_active_fire'][:] = means['wood_harvest'][:] = 0.0\n"
        "out = m.reset_slow_pools(pools, means, CarbonConfig())\n"
        "assert out['C_wood'].dtype == np.float64, out['C_wood'].dtype\n"
        "assert abs(out['C_wood'][0] - 1.0 / 3.0) < 1e-15, repr(out['C_wood'][0])\n"
        "print('X64_OK')\n")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert "X64_OK" in r.stdout, r.stdout + r.stderr


def test_main_writes_restart_and_reports_added_carbon(tmp_path, capsys):
    m = _mod()
    g = create_latlon_grid(4)
    lat, lon = np.rad2deg(np.asarray(g.lat2d)[:, 0]), np.rad2deg(np.asarray(g.lon2d)[0])
    ncol = lat.size * lon.size
    rng = np.random.default_rng(2)
    pools, means = _case(ncol, rng)
    tapes = []
    for k in range(2):                                        # two segments, 2 annual slots each
        ds = xr.Dataset({f: (("time", "lat", "lon"),
                             np.broadcast_to(means[f].reshape(1, lat.size, lon.size),
                                             (2, lat.size, lon.size)).copy())
                         for f in m.FLUXES + m.SLOW_POOLS},
                        coords={"lat": lat, "lon": lon, "time": [0.0, 1.0]})
        lf = np.full((lat.size, lon.size), 0.5)
        lf[0, 0] = 0.0                                        # one non-land column
        ds["land_fraction"] = (("lat", "lon"), lf)
        tapes.append(tmp_path / f"seg{k}.nc")
        ds.to_netcdf(tapes[-1])
    restart = tmp_path / "restart.npz"
    np.savez(restart, metadata_json=np.asarray(json.dumps({"year": 1901})),
             T_soil=np.ones((ncol, 3)), **{f"carbon_{f}": v for f, v in pools.items()})
    out = tmp_path / "reset.npz"
    assert m.main(["--restart", str(restart), "--tapes", *map(str, tapes),
                   "--output", str(out)]) == 0
    z = np.load(out)
    new = m.reset_slow_pools(pools, means, CarbonConfig())
    for f in m.SLOW_POOLS:
        np.testing.assert_allclose(z[f"carbon_{f}"][1:], new[f][1:], rtol=1e-12)
        assert z[f"carbon_{f}"][0] == pools[f][0]               # non-land keeps restart
        new[f][0] = pools[f][0]
    for f in ("C_lab", "C_fol", "C_root", "C_lit"):
        np.testing.assert_array_equal(z[f"carbon_{f}"], pools[f])
    np.testing.assert_array_equal(z["T_soil"], np.ones((ncol, 3)))
    meta = json.loads(str(z["metadata_json"]))
    assert meta["year"] == 1901 and meta["carbon_slow_pool_reset"]["n_annual_slots"] == 4
    w = (np.asarray(g.area) * 0.5).reshape(-1) / 1e15
    w[0] = 0.0
    added = sum(float(np.sum((new[f] - pools[f]) * w)) for f in m.SLOW_POOLS)
    assert sum(meta["carbon_slow_pool_reset"]["added_PgC"].values()) == pytest.approx(added)
    assert meta["carbon_slow_pool_reset"]["ledger"]["analytic_reset_PgC"] == pytest.approx(added)
    assert "ledger term analytic_reset" in capsys.readouterr().out

    # One land column with a NaN cycle-mean loss refuses the whole reset.
    bad = tmp_path / "bad.nc"
    with xr.open_dataset(tapes[0]) as ds:
        ds = ds.load()
    ds["som_slow_loss"][:, 1, 2] = np.nan
    ds.to_netcdf(bad)
    out2 = tmp_path / "reset2.npz"
    assert m.main(["--restart", str(restart), "--tapes", str(bad), str(tapes[1]),
                   "--output", str(out2)]) == 2
    assert not out2.exists()
    msg = capsys.readouterr().out
    assert f"REFUSED column {1 * lon.size + 2}" in msg and "mean som_slow_loss" in msg


def test_refusal_reads_raw_equilibrium_and_tolerates_draw_roundoff():
    m = _mod()
    pools, means = _case(3, np.random.default_rng(5))
    land = np.array([True, True, False])
    raw = {f: np.ones(3) for f in m.SLOW_POOLS}
    means["wood_deficit_draw"][0] = -1e-13                    # roundoff: accepted
    assert m.refused_columns(pools, means, raw, land) == {}
    raw["C_som_slow"][1] = np.nan                             # non-finite equilibrium
    means["wood_deficit_draw"][2] = np.nan                    # non-land: ignored
    assert m.refused_columns(pools, means, raw, land) == {1: ["reset C_som_slow"]}
    means["wood_deficit_draw"][0] = -10.0                     # draw beyond the litter
    assert "mean wood loss" in m.refused_columns(pools, means, raw, land)[0]
