"""Burned area on the model grid: conserving from native cells, and refused where the run cannot use it."""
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
