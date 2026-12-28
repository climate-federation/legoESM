"""Burned area on the model grid: conserving from native cells, and refused where the run cannot use it."""
import importlib.util
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from legoesm.land.carbon.fire import tree_mortality
from legoesm.land.forcing import burned_share_of_land, load_burned_area, load_dead_trees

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


def _write(path, share, years=(2001, 2002), lon=LON, trees=None):
    with netCDF4.Dataset(path, "w") as ds:
        for name, values in (("year", np.array(years)), ("month", np.arange(1, 13)), ("lat", LAT), ("lon", lon)):
            ds.createDimension(name, len(values)); ds.createVariable(name, values.dtype, (name,))[:] = values
        ds.createVariable("burned_area", "f8", ("year", "month", "lat", "lon"))[:] = share
        if trees is not None:
            ds.createVariable("dead_trees", "f8", ("lat", "lon"))[:] = trees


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
    with pytest.raises(ValueError, match="no dead_trees; write the file again"):
        load_dead_trees(tmp_path / "ba.nc", lat, lon)
    _write(tmp_path / "trees.nc", share, trees=share[0, 0])
    np.testing.assert_array_equal(load_dead_trees(tmp_path / "trees.nc", lat, lon), share[0, 0].ravel())
    with pytest.raises(ValueError, match="not on the grid"):
        load_dead_trees(tmp_path / "trees.nc", lat, lon + 5)


def test_the_builder_joins_observations_and_emissions(tmp_path):
    """A world whose fires are known: 1700-2025 comes back as written, without deforestation and per area of land."""
    path = Path(__file__).resolve().parents[3] / "scripts/data/build_burned_area.py"
    spec = importlib.util.spec_from_file_location("build_burned_area", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    # Native cells of 10 degrees; every source has its own order of latitudes and start of longitudes, as the real ones.
    rng = np.random.default_rng(5)
    land = np.where(rng.random((18, 36)) < .4, 0., .4 + .6 * rng.random((18, 36)))                    # south to north, 5 ... 355
    land[9, 4] = land[4:6, 9:11] = land[10:12, 19:21] = 1.
    years = np.arange(1750, 2024)
    fires = land * .3 * rng.random((len(years), 12, 18, 36))                                         # share of the whole cell, no deforestation
    fires[:, :, 10:12, 19:21] = 0.                                                                    # a forest that never burns
    fuel = np.full((18, 36), .2)                                                                      # kg CO2 per burned m2
    fuel[4:6, 9:11] = 1e-6                                                                            # emissions that tell nothing
    cleared = np.broadcast_to(.25 * np.repeat(np.arange(9) % 2, 2)[:, None], (18, 36))                 # deforestation, share of all fires; one value per cell of the run
    west = lambda x: np.roll(x, 18, -1)                                                                # -175 ... 175
    CROP, PEAT = 20, 21
    kinds = rng.choice([1, 2, 8, 9, 10, 17, CROP, PEAT], (18, 36))                                     # what burns in a native cell: GFED5's class, cropland or peat
    trees = np.where(land > 0, rng.random((20, 18, 36)), np.nan)                                       # tree cover of 2001-2020
    fires[251:261, :, trees[:10].mean(0) > .6] *= .1                                                   # that goes with what burns
    (tmp_path / "BA").mkdir()
    def dims(ds, **sizes):
        for name, n in sizes.items():
            ds.createDimension(name, n)
    for y in range(2001, 2021):
        for m in range(12):
            with netCDF4.Dataset(tmp_path / f"BA/BA{y}{m + 1:02d}.nc", "w") as ds:
                dims(ds, time=1, lat=18, lon=36, iLCT=20)
                ds.createVariable("lat", "f8", ("lat",))[:], ds.createVariable("lon", "f8", ("lon",))[:] = LAT, LON - 180
                km2 = west(fires[y - 1750, m] / (1 - cleared)) * builder.cell_area(LAT, 36)
                ds.createVariable("Total", "f8", ("time", "lat", "lon"))[0] = km2
                ds.createVariable("Defo", "f8", ("time", "lat", "lon"))[0] = km2 * west(cleared)
                each = km2 * west(1 - cleared) * (west(kinds) == np.arange(22)[:, None, None])
                ds.createVariable("Norm", "f8", ("time", "iLCT", "lat", "lon"))[0] = each[:20]
                ds.createVariable("Crop", "f8", ("time", "lat", "lon"))[0], ds.createVariable("Peat", "f8", ("time", "lat", "lon"))[0] = each[CROP], each[PEAT]
        with netCDF4.Dataset(tmp_path / f"MODIS__MOD44B__{y}0306__x.nc", "w") as ds:
            dims(ds, time=1, lat=18, lon=36)
            ds.createVariable("lat", "f8", ("lat",))[:], ds.createVariable("lon", "f8", ("lon",))[:] = LAT[::-1], LON - 180
            ds.createVariable("forestcoverfraction", "f8", ("time", "lat", "lon"))[0] = 100 * west(trees[y - 2001])[::-1]
    with netCDF4.Dataset(tmp_path / "driver.nc", "w") as ds:
        dims(ds, time=276, lat=18, lon=36)
        ds.createVariable("lat", "f8", ("lat",))[:], ds.createVariable("lon", "f8", ("lon",))[:] = LAT[::-1], LON - 180
        ds.createVariable("WATER", "f8", ("lat", "lon"))[:] = west(np.where(land > 0, 100 * (1 - land), np.nan))[::-1]
        ds.createVariable("BURNED_AREA", "f8", ("time", "lat", "lon"))[:] = west((fires[251:] / (1 - cleared)).reshape(276, 18, 36))[:, ::-1]
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])[:, None, None] * 86400.             # no leap days in these files
    for name, first, last in (("CO2", 1750, 1899), ("CO2", 1900, 2023), ("CO2percentageDEFO", 1750, 2023)):
        x = np.full(fires.shape, 30.) if "DEFO" in name else fires * fuel / days / .7
        if first == 1750 and name == "CO2":
            x[50, 0, 9, 4] *= 1e3                                                                      # more than its land can burn
        with netCDF4.Dataset(tmp_path / f"{name}_input4MIPs_x_gn_{first}01-{last}12.nc", "w") as ds:
            dims(ds, time=12 * (last - first + 1), latitude=18, longitude=36)
            ds.createVariable("time", "f8", ("time",)).calendar = "noleap"
            ds.createVariable("latitude", "f8", ("latitude",))[:], ds.createVariable("longitude", "f8", ("longitude",))[:] = LAT[::-1], LON
            ds.createVariable(name, "f8", ("time", "latitude", "longitude"))[:] = x[first - 1750:last - 1749].reshape(-1, 18, 36)[:, ::-1]

    builder.build(tmp_path / "BA", tmp_path, tmp_path / "driver.nc", tmp_path, tmp_path / "out.nc", 9)
    lat, lon = (np.rad2deg(np.asarray(a)) for a in builder.grid_latlon_rad(builder.make_grid("latlon", 9)))
    got = load_burned_area(tmp_path / "out.nc", [1700, 1749, 1750, 1800, 1899, 1900, 2000, 2001, 2020, 2021, 2023, 2025], lat, lon)
    share = lambda x: burned_share_of_land(x, land, LAT, LON, lat.reshape(9, 18)[:, 0], lon[:18])
    for k, y in enumerate((1750, 1750, 1750, 1800, 1899, 1900, 2000, 2001, 2020, 2021, 2023, 2023)):
        want = share(fires[y - 1750])
        if y < 2001:
            want[:, 2, 5] = share(fires[251:271].mean(0))[:, 2, 5]
        if y == 1800:
            want[0, 4, 2] = builder.MOST
        np.testing.assert_allclose(got[k], want.reshape(12, -1), rtol=2e-6, atol=1e-7, err_msg=str(y))
    # Trees: 60 % die in the forests of the north, elsewhere what the tree cover says, up to the largest one of what burns.
    largest = {1: 1., 17: 1., 8: .6, 9: .3, 10: .1, CROP: .1}
    died = np.vectorize(lambda kind, cover: .6 if kind in (1, 17) else tree_mortality(min(cover, largest.get(kind, 1.))))(kinds, np.nan_to_num(trees))
    burnt, of_cell = fires[251:271].mean(1), lambda x: burned_share_of_land(x, np.ones_like(land), LAT, LON, lat.reshape(9, 18)[:, 0], lon[:18])
    all_of, dying, living = of_cell(burnt.mean(0)), of_cell((burnt * died).mean(0)), of_cell(np.nan_to_num(trees).mean(0))
    fire = all_of > 1e-9                                                                               # not 0: round-off of the overlaps
    want = np.where(fire, dying / np.where(fire, all_of, 1.), tree_mortality(living))
    np.testing.assert_allclose(load_dead_trees(tmp_path / "out.nc", lat, lon), want.ravel(), rtol=1e-4)
    assert want.min() < .02 and want.max() > .5 and (living[~fire] == 0).any() and living[5, 10] > .3 and not fire[5, 10]
    first = of_cell((burnt * died[0]).mean(0)) / np.where(fire, all_of, 1.)
    assert np.abs(first - want)[fire].max() > .1, "a single year of tree cover gives another map"
