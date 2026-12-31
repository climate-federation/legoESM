"""TRENDY CRU-JRA v4.10 raw-file reader + its precipitation timing (votes V2/N3)."""

import gzip
import os

import jax
import numpy as np
import pytest

from legoesm.land.forcing import cru_jra

jax.config.update("jax_enable_x64", True)
xr = pytest.importorskip("xarray")

_NT, _NLAT, _NLON = 1460, 2, 3
_UNITS = {"tmp": "Degrees Kelvin", "spfh": "kg/kg", "pres": "Pa", "pre": "mm/6h",
          "dlwrf": "W/m^2", "ugrd": "m/s", "vgrd": "m/s"}


def _write_gz(ds, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = path.with_suffix("")
    ds.to_netcdf(raw)
    path.write_bytes(gzip.compress(raw.read_bytes()))
    raw.unlink()


def _write_v4(root, year=1902, units=None, value=None, lat=(-0.25, 0.25), lon=(-179.75, 0.25, 179.75)):
    """Tiny v4.10-layout year: met on 'days since 1901', tswrf on 'hours since 1850'."""
    lat, lon = np.array(lat), np.array(lon)
    shape = (_NT, lat.size, lon.size)
    rng = np.random.default_rng(1)
    days = (year - 1901) * 365 + np.arange(_NT) * 0.25
    for v, u in {**_UNITS, **(units or {})}.items():
        vals = rng.uniform(1.0, 5.0, shape) if value is None else value[v]
        ds = xr.Dataset({v: (("time", "lat", "lon"), vals, {"units": u})},
                        coords={"time": ("time", days, {"units": "days since 1901-01-01 00:00:00",
                                                        "calendar": "365_day"}),
                                "lat": lat, "lon": lon})
        _write_gz(ds, root / f"crujra3/crujra.v4.10.5d.{v}.{year}.365d.noc.nc.gz")
    hours = (year - 1850) * 8760 + np.arange(_NT) * 6.0
    sw = xr.Dataset({"tswrf": (("time", "lat", "lon"), rng.uniform(0, 300, shape),
                               {"units": "W m-2"})},
                    coords={"time": ("time", hours, {"units": "hours since 1850-01-01",
                                                     "calendar": "365_day"}),
                            "lat": lat, "lon": lon})
    _write_gz(sw, root / f"Radiation/Processed/tswrf_v15_{year}.nc.gz")
    return year


def test_reader_maps_variables_units_and_clocks(tmp_path):
    year = _write_v4(tmp_path / "f")
    f = cru_jra.load_cru_jra(year, data_dir=tmp_path / "f", source="crujra_v4_trendy",
                             cache_dir=tmp_path / "c", time_indices=[0, 1, 2])
    raw = {v: xr.open_dataset(tmp_path / "c" / f"crujra.v4.10.5d.{v}.{year}.365d.noc.nc")[v]
           .values[:3] for v in ("pre", "ugrd", "vgrd", "tmp")}
    np.testing.assert_array_equal(f.time_s, [0.0, 21600.0, 43200.0])
    np.testing.assert_array_equal(f.time_s_solar, f.time_s)
    assert f.interval_start_means
    np.testing.assert_allclose(f.prectmms, raw["pre"] / 21600.0, rtol=1e-6)
    np.testing.assert_allclose(f.wind, np.hypot(raw["ugrd"], raw["vgrd"]), rtol=1e-6)
    np.testing.assert_allclose(f.tbot, raw["tmp"], rtol=1e-6)
    assert f.fsds.shape == (3, _NLAT, _NLON)


def test_reader_refuses_wrong_units_and_missing_files(tmp_path):
    year = _write_v4(tmp_path / "f", units={"pre": "mm/day"})
    with pytest.raises(ValueError, match="units"):
        cru_jra.read_crujra_v4_year(tmp_path / "f", year, cache_dir=tmp_path / "c")
    with pytest.raises(FileNotFoundError):
        cru_jra.read_crujra_v4_year(tmp_path / "f", year + 1, cache_dir=tmp_path / "c")


def test_a_decompressed_copy_is_reused_until_its_source_is_newer(tmp_path):
    src, cache = tmp_path / "a.nc.gz", tmp_path / "cache"
    src.write_bytes(gzip.compress(b"first"))
    written = cru_jra._gunzip_cached(src, cache).stat().st_mtime
    src.write_bytes(gzip.compress(b"second"))
    os.utime(src, (written - 10, written - 10))
    assert cru_jra._gunzip_cached(src, cache).read_bytes() == b"first"
    os.utime(src, (written + 10, written + 10))
    assert cru_jra._gunzip_cached(src, cache).read_bytes() == b"second"


def test_kept_columns_give_the_same_weather(tmp_path, monkeypatch):
    """The file of a year's 6-hourly weather on all columns: the same numbers without reading the globe, another name after any change."""
    from legoesm.grids.latlon import create_latlon_grid
    year = _write_v4(tmp_path / "f", lat=np.arange(-85.0, 90.0, 10.0), lon=np.arange(-175.0, 180.0, 10.0))
    g = create_latlon_grid(6)
    lat, lon = np.asarray(g.lat2d).ravel(), np.asarray(g.lon2d).ravel()
    how = dict(year=year, data_dir=tmp_path / "f", cache_dir=tmp_path / "c", k_neighbors=4)
    stage = lambda hours, columns: cru_jra.stage_forcing(lat, lon, np.arange(*hours) * 3600.0, columns=columns, source="crujra_v4_trendy", **how)
    wanted = [((0, 30), np.array([7, 3, 3])), ((8730, 8760), np.array([0, 71])), ((100, 103), None)]
    plain = [stage(*w) for w in wanted]
    kept = cru_jra.keep_forcing_columns(lat, lon, **how)
    before = kept.stat().st_mtime_ns
    hole = {k: np.full((_NT, 2, 3), 300.0) for k in _UNITS}
    hole["tmp"][:100, 0, 0] = np.nan
    _write_v4(tmp_path / "hole", value=hole)
    with pytest.raises(ValueError, match="a part of the year only"):            # a window of this year would get other weights
        cru_jra.keep_forcing_columns(lat, lon, **{**how, "data_dir": tmp_path / "hole"})

    def refuse(*a, **k):
        raise AssertionError("the globe was read again")
    monkeypatch.setattr(cru_jra, "read_crujra_v4_year", refuse)
    for a, b in zip(plain, [stage(*w) for w in wanted], strict=True):
        jax.tree.map(np.testing.assert_array_equal, a, b)
    assert cru_jra.keep_forcing_columns(lat, lon, **how) == kept and kept.stat().st_mtime_ns == before
    assert [f.name for f in (tmp_path / "c").glob("columns_*")] == [kept.name]           # no unfinished file
    jax.config.update("jax_enable_x64", False)
    single = cru_jra._kept_columns_file(lat, lon, **how)
    jax.config.update("jax_enable_x64", True)
    assert single != kept
    source = next((tmp_path / "f" / "crujra3").glob("*.tmp.*"))
    os.utime(source, (1, 1))
    assert cru_jra._kept_columns_file(lat, lon, **how) != kept


def test_unknown_source_and_missing_cache_raise(tmp_path):
    with pytest.raises(ValueError, match="unknown CRU-JRA source"):
        cru_jra.load_cru_jra(1901, data_dir=tmp_path, source="crujra_v9")
    with pytest.raises(ValueError, match="cache_dir"):
        cru_jra.load_cru_jra(1901, data_dir=tmp_path, source="crujra_v4_trendy")


def _cols(interval_start_means):
    t = np.arange(4) * 21600.0
    one = np.ones((4, 1))
    return cru_jra.LandForcingColumns(
        time_s=t, time_s_solar=t, fsds=one * 100.0, flds=one * 300.0,
        prectmms=np.arange(4.0)[:, None] * 1e-5, tbot=one * 290.0, psrf=one * 1e5,
        qbot=one * 5e-3, wind=one * 2.0, interval_start_means=interval_start_means)


def test_interval_start_precip_holds_over_stamp_to_stamp_plus_6h():
    tq = np.arange(0.0, 24 * 3600.0, 3600.0)          # hourly over the 4 intervals
    atm = cru_jra.disaggregate_forcing(_cols(True), np.zeros(1), np.zeros(1), tq)
    np.testing.assert_allclose(np.asarray(atm.precip_total)[:, 0],
                               np.repeat(np.arange(4.0), 6) * 1e-5)
    # CLM midpoint rule on the same arrays shifts hours 3-5 into the next interval.
    mid = cru_jra.disaggregate_forcing(_cols(False), np.zeros(1), np.zeros(1), tq)
    assert float(np.asarray(mid.precip_total)[4, 0]) == pytest.approx(1e-5)
    # mass: the 24 hourly values integrate to the four 6-h interval totals
    np.testing.assert_allclose(np.asarray(atm.precip_total)[:, 0].sum() * 3600.0,
                               np.arange(4.0).sum() * 1e-5 * 21600.0)


def test_interval_start_lw_keeps_each_interval_energy():
    """v4.10 dlwrf is an interval mean: every 6-h interval's hourly LW must average
    to its own value (linear interpolation would leak 5/12 of the next difference)."""
    tq = np.arange(0.0, 24 * 3600.0, 3600.0)
    cols = _cols(True)._replace(flds=np.array([[300.0], [340.0], [310.0], [280.0]]))
    lw = np.asarray(cru_jra.disaggregate_forcing(cols, np.zeros(1), np.zeros(1), tq).lw_down)[:, 0]
    np.testing.assert_allclose(lw.reshape(4, 6).mean(axis=1), [300.0, 340.0, 310.0, 280.0],
                               rtol=0, atol=1e-12)


def test_reader_precip_conversion_is_float64(tmp_path):
    vals = {v: np.full((_NT, _NLAT, _NLON), 2.0, np.float32) for v in _UNITS}
    vals["pre"] = np.full((_NT, _NLAT, _NLON), np.float32(1.1), np.float32)
    year = _write_v4(tmp_path / "f", value=vals)
    f = cru_jra.read_crujra_v4_year(tmp_path / "f", year, cache_dir=tmp_path / "c",
                                    time_indices=[0])
    assert f.prectmms.dtype == np.float64
    # back to the stored 6-h amount exactly (float32 division drifts ~2^-24)
    assert float(f.prectmms[0, 0, 0]) * 21600.0 == pytest.approx(float(np.float32(1.1)),
                                                                  rel=1e-14)


def test_conservative_regrid_keeps_land_integral_and_covers_coast():
    """v4 regrid: each column = land-area mean of the 0.5 deg cells it overlaps,
    so the land-area integral is kept; a column overlapping no land source cell
    falls back to the nearest land (no NaN)."""
    from legoesm.grids.latlon import create_latlon_grid
    f = cru_jra.synthetic_land_forcing(2000, n_time=3)
    f = f._replace(lat=np.arange(-89.75, 90.0, 0.5), lon=np.arange(0.25, 360.0, 0.5))
    slat, slon = np.asarray(f.lat, float), np.asarray(f.lon, float)
    lat2, lon2 = np.meshgrid(slat, slon, indexing="ij")
    rng = np.random.default_rng(0)
    land = (np.abs(lat2) < 50) & (lon2 < 200)
    land[(np.abs(lat2 - 10) < 2.0) & (np.abs(lon2 - 199.0) < 1.0)] = False
    pr = np.where(land, rng.uniform(0, 1e-4, (3,) + land.shape), np.nan)
    f = f._replace(prectmms=pr, tbot=np.where(land, f.tbot, np.nan))
    g = create_latlon_grid(18)                                  # 10 deg columns
    lat_r, lon_r = np.asarray(g.lat2d).ravel(), np.asarray(g.lon2d).ravel()
    w = cru_jra.build_forcing_weights(f, lat_r, lon_r, conservative=True)
    out = cru_jra._regrid_series(pr, w)                          # (3, ncol)
    # source land integral vs columns weighted by the SOURCE land they overlap (not the model's own land fraction)
    e = np.deg2rad(np.clip(np.r_[slat - 0.25, slat[-1] + 0.25], -90, 90))
    a_src = np.diff(np.sin(e))[:, None] * np.ones(slon.size)
    src = np.nansum(np.where(land, pr, 0.0) * a_src, axis=(1, 2))
    cols_land = np.asarray(w.weights).sum(1) > 0
    from legoesm.grids.regridding import conservative_latlon_regrid_weights
    tl = np.arange(-85.0, 90.0, 10.0)                            # exact 10-deg centres
    cw = conservative_latlon_regrid_weights(slat, slon, tl, np.arange(0.0, 360.0, 10.0))
    et = np.deg2rad(np.clip(np.r_[tl - 5.0, tl[-1] + 5.0], -90, 90))
    a_col = (np.diff(np.sin(et))[:, None] * np.full(18 * 2, 20.0)).ravel()  # 0.5-deg units
    a_land = a_col * (np.asarray(cw.weights) * land.ravel()[np.asarray(cw.src_indices)]).sum(1)
    got = np.nansum(np.where(a_land > 0, out, 0.0) * a_land, axis=1)
    np.testing.assert_allclose(got, src, rtol=1e-10)
    assert cols_land.all() and np.isfinite(out).all()
    assert np.asarray(w.src_indices).shape[1] == 20 * 20          # no float32 slivers


def test_a_grid_that_begins_on_the_cells_of_the_forcing_takes_each_as_it_is():
    """``grid.lon_start``: half a cell of the forcing further west every column would mix two of them."""
    from legoesm.grids.latlon import create_latlon_grid
    f = cru_jra.synthetic_land_forcing(2000, n_time=2)
    lat, lon = np.arange(-85.0, 90.0, 10.0), np.arange(-175.0, 180.0, 10.0)            # from the date line on, as CRU-JRA
    rain = np.random.default_rng(1).uniform(0, 1e-4, (2, lat.size, lon.size))
    f = f._replace(lat=lat, lon=lon, prectmms=rain, tbot=np.full(rain.shape, 280.0))
    g = create_latlon_grid(18)
    columns = lambda start: (np.asarray(g.lat2d).ravel(), np.asarray(g.lon2d).ravel() + np.float32(np.deg2rad(start)))
    own, between = (cru_jra._regrid_series(rain, cru_jra.build_forcing_weights(f, *columns(s), conservative=True)) for s in (5.0, 0.0))
    of_cells = np.roll(rain, 18, axis=2)                                                 # from 5 degrees east on
    np.testing.assert_allclose(own, of_cells.reshape(2, -1), rtol=1e-10)
    np.testing.assert_allclose(between, 0.5 * (of_cells + np.roll(of_cells, 1, axis=2)).reshape(2, -1), rtol=1e-10)


def test_regrid_series_keeps_a_one_slice_tail_chunk():
    f = cru_jra.synthetic_land_forcing(2000, n_time=1)
    lat, lon = np.radians([0.0, 30.0]), np.radians([10.0, 200.0])
    w = cru_jra.build_forcing_weights(f, lat, lon)
    x = np.repeat(np.asarray(f.tbot, float), cru_jra._REGRID_TIME_CHUNK + 1, axis=0)
    out = cru_jra._regrid_series(x, w)
    assert out.shape == (cru_jra._REGRID_TIME_CHUNK + 1, 2)
    np.testing.assert_array_equal(out[-1], out[0])


@pytest.mark.parametrize("dt_h, start_h, tiles", [(1, 0, True), (6, 0, True), (3, 3, True), (4, 0, False), (3, 1, False), (7, 0, False)])
def test_model_steps_must_tile_the_six_hour_means(dt_h, start_h, tiles):
    """Rain 0 in the first six hours, 2 mm/h in the next: steps that straddle the change would lose part of it."""
    one = np.ones((4, 1))
    cols = cru_jra.LandForcingColumns(time_s=np.arange(4) * 21600.0, time_s_solar=np.arange(4) * 21600.0, fsds=one, flds=300.0 * one,
                                      prectmms=np.array([[0.0], [2.0], [0.0], [0.0]]) / 3600.0, tbot=290.0 * one, psrf=1e5 * one,
                                      qbot=0.01 * one, wind=one, interval_start_means=True)
    run = lambda: cru_jra.disaggregate_forcing(cols, np.zeros(1), np.zeros(1), np.arange(start_h, 24, dt_h) * 3600.0)
    if tiles:
        np.testing.assert_allclose(np.asarray(run().precip_total).sum() * dt_h * 3600.0, 12.0, rtol=1e-12)
    else:
        with pytest.raises(ValueError, match="do not tile"):
            run()
