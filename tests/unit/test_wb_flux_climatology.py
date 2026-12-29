"""The CAM6 arm's ERA5 flux climatology: calendar, smoothing, frames, the
five-year build, and the loader hand-off (replaces the held-at-init flux
no-leak test for that arm)."""
from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest
import xarray as xr

from legoesm.training import wb_flux_climatology as wfc


def test_noleap_day_maps_feb29_to_feb28():
    assert wfc.noleap_day("2015-02-28") == 58
    assert wfc.noleap_day("2016-02-28") == 58
    assert wfc.noleap_day("2016-02-29") == 58          # owner 2026-11-03
    assert wfc.noleap_day("2016-03-01") == wfc.noleap_day("2015-03-01") == 59
    assert wfc.noleap_day("2016-12-31") == wfc.noleap_day("2015-12-31") == 364


def test_climatology_hours_are_five_years_without_feb29():
    for day in (0, 58, 59, 364):
        hrs = wfc.climatology_hours(day)
        assert len(hrs) == 24 and all(len(h) == 5 for h in hrs)
        flat = [t for h in hrs for t in h]
        assert {int(str(t)[:4]) for t in flat} == set(range(2015, 2020))
        assert not any(str(t)[5:10] == "02-29" for t in flat)
        assert all(wfc.noleap_day(t) == day for t in flat)
        assert [int(str(h[0])[11:13]) for h in hrs] == list(range(24))


def test_smooth_days_is_a_wrapping_centred_mean():
    raw = np.random.default_rng(0).normal(size=(365, 2, 3))
    got = wfc.smooth_days(raw, 61)
    for d in (0, 30, 200, 364):
        idx = [(d + k) % 365 for k in range(-30, 31)]
        np.testing.assert_allclose(got[d], raw[idx].mean(axis=0), rtol=1e-12)
    with pytest.raises(ValueError):
        wfc.smooth_days(raw, 60)


def _clim():
    """clim[d, h] = 1000 d + h on every plane and column."""
    c = (1000.0 * np.arange(365)[:, None] + np.arange(24)[None, :])
    return np.broadcast_to(c[:, :, None, None], (365, 24, 7, 5)).copy()


def test_window_frames_cross_feb29_and_new_year():
    f = wfc.window_frames(_clim(), "2016-02-28T22", 4)
    assert f[:, 0, 0].tolist() == [58022, 58023, 58000, 58001, 58002]  # 29 Feb = 28 Feb
    g = wfc.window_frames(_clim(), "2019-12-31T23", 2)
    assert g[:, 0, 0].tolist() == [364023, 0, 1]
    with pytest.raises(ValueError, match="whole hour"):
        wfc.window_frames(_clim(), "2019-12-31T23:30", 2)


def test_frames_at_puts_an_hourly_mean_in_the_middle_of_its_hour():
    fr = jnp.asarray(np.arange(3.0)[:, None, None] * np.ones((3, 4, 5)) * 10.0)
    for t, want in ((0.0, 5.0), (1800.0, 10.0), (3600.0, 15.0), (5400.0, 20.0),
                    (7200.0, 20.0)):    # after the last middle: clamped
        np.testing.assert_allclose(wfc.frames_at(fr, t)[0, 0], want)


def test_frames_at_follows_a_daily_cycle_without_delay():
    """Exact means over the hours ending at 0, 1, 2 ... h of a daily cycle: read
    back within 1.2 % of its amplitude at every step (13 % when each mean is taken
    as the value at the end of its hour); over the full cycle the sum is the
    cycle's own (zero)."""
    w = 2 * np.pi / 24.0
    end = np.arange(26.0)
    means = (np.cos(w * (end - 1.0)) - np.cos(w * end)) / w     # of sin(w t)
    fr = jnp.asarray(means[:, None, None] * np.ones((26, 7, 2)))
    t = np.arange(0.0, 24.0, 0.25)
    got = np.array([float(wfc.frames_at(fr, 3600.0 * x)[0, 0]) for x in t])
    assert np.abs(got - np.sin(w * t)).max() < 0.012
    np.testing.assert_allclose(got.sum(), 0.0, atol=1e-9)


def _builder():
    p = Path(__file__).resolve().parents[2] / "scripts/data/build_wb_flux_climatology.py"
    spec = importlib.util.spec_from_file_location("build_wb_flux_climatology", p)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_day_means_use_2015_to_2019_only_with_the_loader_signs():
    """A store spanning 2014-2020 whose sensible flux is (year - 2000)^2: the
    day-0 hour-6 mean is minus its 2015-2019 mean (291; 2014-2020 would give
    293); the other planes carry the loader's signs."""
    from legoesm.grids.gaussian import create_gaussian_grid

    grid = create_gaussian_grid(n_max=10)
    times = np.concatenate([np.arange(np.datetime64(f"{y}-01-01T00"),
                                      np.datetime64(f"{y}-01-02T00"),
                                      np.timedelta64(1, "h"))
                            for y in range(2014, 2021)]).astype("datetime64[ns]")
    year = np.array([int(str(t)[:4]) for t in times], float)
    lat, lon = np.linspace(90, -90, 19), np.arange(0, 360, 10.0)
    shape = (len(times), len(lat), len(lon))
    val = {"mean_surface_sensible_heat_flux": (year - 2000.0) ** 2,
           "mean_surface_latent_heat_flux": np.full(len(times), 1.0),
           "mean_eastward_turbulent_surface_stress": np.full(len(times), 2.0),
           "mean_northward_turbulent_surface_stress": np.full(len(times), 3.0),
           "mean_surface_downward_short_wave_radiation_flux": np.full(len(times), 300.0),
           "mean_surface_net_short_wave_radiation_flux": np.full(len(times), 270.0),
           "mean_surface_downward_long_wave_radiation_flux": np.full(len(times), 350.0),
           "mean_surface_net_long_wave_radiation_flux": np.full(len(times), -50.0)}
    data = {v: (("time", "lat", "lon"), np.broadcast_to(x[:, None, None], shape).copy())
            for v, x in val.items()}
    fds = xr.Dataset(data, coords={"time": times, "lat": lat, "lon": lon})
    m = _builder()
    out = m.day_means(fds, 0, grid, 1.0)
    assert out.shape == (24, 7, int(grid.n_lat) * int(grid.n_lon))
    np.testing.assert_allclose(out[6, 0], -291.0, rtol=1e-6)    # 2014/2020 excluded
    want = np.array([-1.0, -2.0, -3.0, 30.0, 300.0, 400.0])[:, None]
    np.testing.assert_allclose(out[6, 1:7], np.broadcast_to(want, out[6, 1:7].shape),
                               rtol=1e-6)


def test_cached_sample_reads_the_climatology_not_its_own_fluxes(tmp_path, monkeypatch):
    """CAM6 with era5_flux_climatology: the sample's own flux planes are
    dropped and the frames are the climatology at its valid times, the same
    whatever the sample's own ERA5 flux record holds."""
    from legoesm.training import scale_build as sb
    from legoesm.training import wb_state_cache as wsc
    from tests.ml.test_wb_state_cache import _rec, _times

    class _Clim:
        drag_cd = np.arange(5.0, dtype=np.float32)
        interactive_sea = False

        def frames(self, t0, n_hours):
            return wfc.window_frames(_clim(), t0, n_hours)

    monkeypatch.setattr(sb, "wb_state_cache_configs", lambda cfg, yml: (None, None, "none"))
    monkeypatch.setattr(sb, "validate_carry_holds_scheme", lambda *a, **k: 3)
    outs = []
    for shift in (0.0, 1e4):
        def rec(i, *a, _s=shift):
            c, s, f = _rec(i)
            return c, s, {**f, "sfc_shf": f["sfc_shf"] + _s}
        monkeypatch.setattr(sb, "wb_state_record", rec)
        d = tmp_path / str(int(shift))
        d.mkdir()
        p = d / "s.zarr"
        arrays, structure = wsc.record_arrays(*rec(0))
        wsc.create_store(p, [0, 1, 2, 3, 4], arrays, structure, {})
        for i in range(5):
            wsc.write_time(p, i, wsc.record_arrays(*rec(i))[0])
        monkeypatch.setattr(sb, "wb_state_cache_path", lambda *a, _p=p: _p)
        s = sb._state_cached_samples(SimpleNamespace(mode="physics"), {}, None, None,
                                     [(2015, 2, 4)], (6, 12), (1, 2), _times(),
                                     None, None, None, "none", None, clim=_Clim())
        outs.append(s[0][2])
    t = _times()
    hours = int((t[4] - t[2]) / np.timedelta64(1, "h"))
    want = wfc.window_frames(_clim(), t[2], hours + 1)
    for f in outs:
        assert not any(k in f for k in sb._ERA5_FLUX_PLANE_KEYS)
        np.testing.assert_array_equal(np.asarray(f["sfc_flux_frames"]), want)
        np.testing.assert_array_equal(np.asarray(f["sfc_drag_coeff"]), _Clim.drag_cd)
    without = sb.with_flux_climatology({}, SimpleNamespace(
        frames=_Clim().frames, drag_cd=None, interactive_sea=False), t[2], 1)
    assert set(without) == {"sfc_flux_frames"}
    # open sea: warmer than 272 K at the start, less than half land, finite
    sea = sb.with_flux_climatology(
        {"T_sfc": np.array([300.0, 271.4, 290.0, np.nan, 272.5, np.inf]),
         "land_frac": np.array([0.0, 0.0, 0.7, 0.0, 0.4, 0.0])}, SimpleNamespace(
        frames=_Clim().frames, drag_cd=None, interactive_sea=True), t[2], 1)
    assert np.asarray(sea["sfc_open_sea"]).tolist() == [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]


def test_climatology_is_physics_only_and_needs_a_cache_dir():
    from legoesm.training import scale_build as sb

    assert sb.wb_flux_climatology(SimpleNamespace(mode="physics"), {}, None) is None
    with pytest.raises(ValueError, match="CAM6"):
        sb.wb_flux_climatology(SimpleNamespace(mode="neural_gcm"),
                               {"era5_flux_climatology": True}, None)
    with pytest.raises(ValueError, match="needs era5_surface_fluxes"):
        sb.wb_flux_climatology(SimpleNamespace(mode="physics"),
                               {"era5_flux_climatology": True}, None)
    with pytest.raises(ValueError, match="state_cache_dir"):
        sb.wb_flux_climatology(SimpleNamespace(mode="physics"),
                               {"era5_flux_climatology": True,
                                "era5_surface_fluxes": True}, None)


def test_the_cam6_deck_must_choose_its_surface_stress(tmp_path):
    from legoesm.training import scale_build as sb

    physics = SimpleNamespace(mode="physics")
    y = {"era5_flux_climatology": True, "era5_surface_fluxes": True,
         "state_cache_dir": str(tmp_path)}
    for bad in ({}, {"era5_drag_map": None}, {"era5_drag_map": "yes"}):
        with pytest.raises(ValueError, match="needs era5_drag_map"):
            sb.wb_flux_climatology(physics, {**y, **bad}, None)
    with pytest.raises(ValueError, match="does not read it"):
        sb.wb_flux_climatology(SimpleNamespace(mode="sfno_full"),
                               {**y, "era5_drag_map": True}, None)
    with pytest.raises(ValueError, match="needs era5_flux_climatology"):
        sb.wb_flux_climatology(physics, {"era5_drag_map": True}, None)


def test_interactive_sea_fluxes_belong_to_the_cam6_climatology(tmp_path):
    from legoesm.training import scale_build as sb

    physics = SimpleNamespace(mode="physics")
    y = {"era5_flux_climatology": True, "era5_surface_fluxes": True,
         "state_cache_dir": str(tmp_path), "interactive_sea_fluxes": True}
    with pytest.raises(ValueError, match="true or false"):
        sb.wb_flux_climatology(physics, {**y, "interactive_sea_fluxes": "yes"}, None)
    with pytest.raises(ValueError, match="sea part of the CAM6"):
        sb.wb_flux_climatology(SimpleNamespace(mode="sfno_full"), y, None)
    with pytest.raises(ValueError, match="sea part of the CAM6"):
        sb.wb_flux_climatology(physics, {"interactive_sea_fluxes": True}, None)


@pytest.mark.parametrize("deck, follows", [
    ("v9", False), ("v9_speedy", False), ("v10_thin_proposal", False),
    ("v11", True), ("v11_speedy", True), ("v12_speedy", True), ("v13_speedy", True),
    ("v14_speedy", True), ("v15_speedy", True)])
def test_committed_cam6_decks_state_their_surface_stress(deck, follows):
    import yaml
    from legoesm.training import scale_build as sb

    p = Path(__file__).resolve().parents[2] / "config/wb/campaign"
    read = lambda n: yaml.safe_load((p / f"spectral_t63_cam6_tier3_{n}.yaml").read_text())
    y = read(deck)
    sb.validate_wb_campaign_yaml(y)
    assert y["era5_drag_map"] is follows
    if follows:     # against v9: the drag map, from v12 on no exponential filter,
        # from v13 on sea fluxes that follow the air, from v14 on a cut
        # per part, in v15 two droplet settings held
        want = {**read("v9" + deck[3:]), "era5_drag_map": True}
        if deck.startswith(("v12", "v13", "v14", "v15")):
            want["spectral"]["spectral_filter_strength"] = 0.0
        if deck.startswith(("v13", "v14", "v15")):
            want["interactive_sea_fluxes"] = True
        if deck.startswith(("v14", "v15")):
            want |= {"grad_clip_per_part": True, "grad_clip_norm": 0.7}
        if deck.startswith("v15"):
            want["classical"]["param_fixed"]["atm.clouds.CloudConfig"] |= {
                "martin_pgam_slope": 0.00046448587,
                "martin_pgam_intercept": 0.23583681}
        assert want == y


def test_drag_map_is_era5s_own_coefficient_and_belongs_to_one_level(tmp_path):
    """Winds and a bulk stress with a known coefficient per column give it
    back; values outside the limits are limited; the store is read only for
    its own grid and lowest level."""
    from legoesm.grids.gaussian import create_gaussian_grid

    assert {d[:4] for d in wfc.DRAG_DAYS} == {"2017"} and len(wfc.DRAG_DAYS) == 24
    rng = np.random.default_rng(0)
    u, v = rng.normal(3.0, 6.0, (2, 12, 4, 5))
    rho, cd = rng.uniform(0.9, 1.3, u.shape), np.geomspace(1e-4, 1e-1, 20).reshape(4, 5)
    drag = -rho * cd * np.hypot(u, v)
    got = wfc.drag_coefficient(u, v, rho, drag * u, drag * v)
    np.testing.assert_allclose(got, np.clip(cd, *wfc.DRAG_CD_LIMITS), rtol=1e-12)

    grid = create_gaussian_grid(n_max=10)
    n = int(grid.n_lat) * int(grid.n_lon)
    from legoesm.grids.vertical import create_sigma_coordinate
    lowest = lambda nlev: float(create_sigma_coordinate(nlev).sigma_full[-1])
    p = wfc.drag_map_path(tmp_path, grid, lowest(32))
    assert p != wfc.drag_map_path(tmp_path, create_gaussian_grid(n_max=21), lowest(32))
    for nlev in (26, 64):
        with pytest.raises(ValueError, match="32-level arm"):
            wfc.drag_map_path(tmp_path, grid, lowest(nlev))
    with pytest.raises(FileNotFoundError, match="build_wb_drag_map"):
        wfc.read_drag_map(p, n)
    np.savez(p, cd=np.full(n, 2e-3, np.float32))
    assert wfc.read_drag_map(p, n).shape == (n,)
    np.savez(p, cd=np.full(n, 0.2, np.float32))
    with pytest.raises(ValueError, match="expected"):
        wfc.read_drag_map(p, n)


def test_drag_map_builder_reads_the_grid_and_the_signs(tmp_path):
    """One synthetic day, latitudes stored in the other order: the builder
    returns the model's order, a stress on the atmosphere and [Pa]."""
    from legoesm import constants

    spec = importlib.util.spec_from_file_location(
        "build_wb_drag_map", Path(__file__).resolve().parents[2]
        / "scripts/data/build_wb_drag_map.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    lat, lon = np.array([60.0, 0.0, -60.0]), np.arange(0.0, 360.0, 90.0)
    val = {131: 5.0, 132: -2.0, 130: 280.0, 134: 1.0e5, 180: 360.0, 181: -720.0}
    for code, x in val.items():
        f = np.full((4, 3, 4), x) + lat[:, None]
        xr.Dataset({"x": (("time", "lat", "lon"), f[:, ::-1])},
                   coords={"lat": lat[::-1], "lon": lon}).to_netcdf(tmp_path / f"{code}_d.nc")
    u, v, rho, tx, ty = m.day_fields(tmp_path, "d", 0.98, lat, lon)
    np.testing.assert_allclose(u[0, :, 0], 5.0 + lat)
    np.testing.assert_allclose(tx[0, :, 0], -(360.0 + lat) / 3600.0)
    np.testing.assert_allclose(ty[0, :, 0], (720.0 - lat) / 3600.0)
    np.testing.assert_allclose(rho[0, 1, 0], 0.98e5 / (constants.R_d * 280.0))
    with pytest.raises(ValueError, match="does not match the model grid"):
        m.day_fields(tmp_path, "d", 0.98, lat + 1.0, lon)


def test_store_built_from_another_flux_source_is_refused(tmp_path):
    import zarr

    p = tmp_path / "clim.zarr"
    g = zarr.open_group(str(p), mode="w")
    g.create_array("clim", data=np.zeros((wfc.N_DAYS, 1, 1, 1), np.float32))
    g.attrs.update({"complete": True, "flux_zarr": "gs://a"})
    wfc.FluxClimatology(p, "gs://a")
    with pytest.raises(RuntimeError, match="built from 'gs://a'"):
        wfc.FluxClimatology(p, "gs://b")


@pytest.mark.parametrize("core", ["latlon", "mpas"])
@pytest.mark.parametrize("key", [
    "era5_flux_climatology", "era5_drag_map", "interactive_sea_fluxes"])
def test_other_cores_refuse_the_climatology_keys(core, key):
    """Their loaders never read these keys: on, each would be ignored unsaid."""
    from legoesm.training import scale_build as sb

    cfg = SimpleNamespace(mode="physics", training_core=core)
    with pytest.raises(ValueError, match=f"{key}.*only on the spectral"):
        sb.build_mode_components(cfg, {"interactive_sea_fluxes": False, key: True})
