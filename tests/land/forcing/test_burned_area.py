"""Burned area on the model grid: conserving from native cells, and refused where the run cannot use it."""
import importlib.util
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from legoesm.land.forcing import burned_share_of_land, load_burned_area

NATIVE_LAT, NATIVE_LON = 90 - .5 - np.arange(180.), .5 + np.arange(360.)           # 1 degree, north to south
LAT, LON = -85 + 10. * np.arange(18), 5 + 10. * np.arange(36)                       # 10 degrees, south to north


def _area(lat, width):
    return np.sin(np.deg2rad(lat + width / 2)) - np.sin(np.deg2rad(lat - width / 2))


def test_the_burned_area_is_conserved_and_belongs_to_the_land():
    rng = np.random.default_rng(3)
    land = np.where(rng.random((180, 360)) < .5, 0., rng.random((180, 360)))
    land[:20], land[90:100, :10] = 0., 0.                                          # open ocean, one whole model cell of it
    burned = land * rng.random((2, 180, 360)) * .5                                  # share of the whole native cell
    share = burned_share_of_land(burned, land, NATIVE_LAT, NATIVE_LON, LAT, LON)
    model_land = burned_share_of_land(land, np.ones_like(land), NATIVE_LAT, NATIVE_LON, LAT, LON)
    for k in range(2):
        np.testing.assert_allclose((share[k] * model_land * _area(LAT, 10.)[:, None]).sum() * 10,
                                   (burned[k] * _area(NATIVE_LAT, 1.)[:, None]).sum(), rtol=1e-12)
    assert share.shape == (2, 18, 36) and share.max() <= .5 and share[0, 8, 0] == 0 and np.all(share[:, -2:] == 0)
    np.testing.assert_allclose(burned_share_of_land(.3 * land, land, NATIVE_LAT, NATIVE_LON, LAT, LON)[model_land > 0], .3, rtol=1e-12)
    for wrong in (np.where(burned > .4, np.nan, burned), burned - 1e-3):
        with pytest.raises(ValueError, match="finite and not negative"):
            burned_share_of_land(wrong, land, NATIVE_LAT, NATIVE_LON, LAT, LON)


def _write(path, share, years=(2001, 2002), lon=LON):
    with netCDF4.Dataset(path, "w") as ds:
        for name, values in (("year", np.array(years)), ("month", np.arange(1, 13)), ("lat", LAT), ("lon", lon)):
            ds.createDimension(name, len(values)); ds.createVariable(name, values.dtype, (name,))[:] = values
        ds.createVariable("burned_area", "f8", ("year", "month", "lat", "lon"))[:] = share


def test_the_reader_gives_the_columns_of_the_run_or_refuses(tmp_path):
    share = np.random.default_rng(4).random((2, 12, 18, 36))
    lat, lon = (g.ravel() for g in np.meshgrid(LAT, LON, indexing="ij"))
    _write(tmp_path / "ba.nc", share)
    table = load_burned_area(tmp_path / "ba.nc", [2002], lat, lon)
    np.testing.assert_array_equal(table, share[1:].reshape(1, 12, -1))
    np.testing.assert_array_equal(load_burned_area(tmp_path / "ba.nc", range(2001, 2003), lat, np.where(lon > 180, lon - 360, lon)), share.reshape(2, 12, -1))
    with pytest.raises(ValueError, match=r"no burned area for years \[2003\]"):
        load_burned_area(tmp_path / "ba.nc", [2002, 2003], lat, lon)
    with pytest.raises(ValueError, match="not on the grid"):
        load_burned_area(tmp_path / "ba.nc", [2002], lat, lon + 5)
    with pytest.raises(ValueError, match="not on the grid"):
        load_burned_area(tmp_path / "ba.nc", [2002], lat[:-1], lon[:-1])
    for bad in (1., -1e-9, np.nan):
        spoiled = share.copy(); spoiled[1, 5, 3, 7] = bad
        _write(tmp_path / "bad.nc", spoiled)
        with pytest.raises(ValueError, match="must lie in"):
            load_burned_area(tmp_path / "bad.nc", [2001, 2002], lat, lon)


def test_the_builder_writes_what_the_reader_takes(tmp_path):
    """Two years on a 10 degree native grid, water in percent and missing over the ocean, onto the 22.5 degree grid of a run."""
    path = Path(__file__).resolve().parents[3] / "scripts/data/build_burned_area.py"
    spec = importlib.util.spec_from_file_location("build_burned_area", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    rng = np.random.default_rng(5)
    water = np.where(rng.random((18, 36)) < .4, np.nan, 60 * rng.random((18, 36)))
    burned = np.where(np.isfinite(water), rng.random((24, 18, 36)) * (1 - np.nan_to_num(water) / 100) * .9, np.nan)
    with netCDF4.Dataset(tmp_path / "native.nc", "w") as ds:
        for name, n in (("time", 24), ("lat", 18), ("lon", 36)):
            ds.createDimension(name, n)
        ds.createVariable("lat", "f8", ("lat",))[:], ds.createVariable("lon", "f8", ("lon",))[:] = LAT[::-1], LON
        ds.createVariable("WATER", "f8", ("lat", "lon"))[:] = water
        ds.createVariable("BURNED_AREA", "f8", ("time", "lat", "lon"))[:] = burned
    builder.build(tmp_path / "native.nc", tmp_path / "out.nc", 8)
    lat, lon = (np.rad2deg(np.asarray(a)) for a in builder.grid_latlon_rad(builder.make_grid("latlon", 8)))
    table = load_burned_area(tmp_path / "out.nc", [2002], lat, lon)
    land = np.where(np.isfinite(water), 1 - np.nan_to_num(water) / 100, 0.)
    model_land = burned_share_of_land(land, np.ones_like(land), LAT[::-1], LON, lat.reshape(8, 16)[:, 0], lon[:16])
    native = (np.nan_to_num(burned[12:]) * _area(LAT[::-1], 10.)[:, None]).sum((1, 2)) * 10 / 22.5
    np.testing.assert_allclose((table[0].reshape(12, 8, 16) * model_land * _area(lat.reshape(8, 16)[:, 0], 22.5)[:, None]).sum((1, 2)), native, rtol=1e-6)
