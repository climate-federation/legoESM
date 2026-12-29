"""Yearly wood harvest: LUH2's amounts reach the model grid whole, by use, and the driver gets them per area of land or is refused."""
import importlib.util
from pathlib import Path

import netCDF4
import numpy as np
import pytest

from legoesm.land.forcing.wood_harvest import NAMES, load_wood_harvest

ROOT = Path(__file__).resolve().parents[3]
LAT, LON = 90 - 5. - 10. * np.arange(18), 5 + 10. * np.arange(36)                         # 10 degrees, north to south


def _module():
    spec = importlib.util.spec_from_file_location("build_land_use_harvest", ROOT / "scripts/data/build_land_use_harvest.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write(path, fields, times=None, units="years since 850-01-01"):
    """Fields (year, lat, lon) at ``times``, or (lat, lon) without."""
    with netCDF4.Dataset(path, "w") as ds:
        for name, values in (("lat", LAT), ("lon", LON), *(() if times is None else (("time", np.array(times, float)),))):
            ds.createDimension(name, len(values)); ds.createVariable(name, "f8", (name,))[:] = values
        if times is not None:
            ds["time"].units, ds["time"].calendar = units, "noleap"
        for name, v in fields.items():
            ds.createVariable(name, "f8", (() if times is None else ("time",)) + ("lat", "lon"), fill_value=1e20)[:] = v
    return str(path)


def test_the_harvest_is_conserved_and_the_last_year_repeated(tmp_path, monkeypatch, capsys):
    m, rng = _module(), np.random.default_rng(0)
    monkeypatch.setattr(m, "FIRST", 2000); monkeypatch.setattr(m, "LAST", 2003)
    band = np.sin(np.deg2rad(LAT + 5)) - np.sin(np.deg2rad(LAT - 5))
    km2 = np.repeat((band * 6371.22 ** 2 * np.deg2rad(10))[:, None], 36, 1)
    land = rng.random((18, 36)) < .6
    some = lambda n, top: np.where(land, rng.random((n, 18, 36)) * top, np.nan)
    cut, wild = some(2, 1e9), some(2, 1e8)                                                 # kg of carbon per cell
    clear, back, old = some(2, .02), some(2, .02), some(2, .005)
    changes = {"primf_bioh": cut, "secnf_bioh": wild, "secdf_to_c3ann": clear, "c3ann_to_secdf": back, "primf_to_pastr": old,
               "secdn_to_c3ann": some(2, .5), "primf_harv": some(2, 1.)}                    # the last two do not count
    fuel, biofuel = some(3, .5), some(3, .2)
    density, potential = some(3, 5.), np.where(land, 18., np.nan)
    files = dict(transitions=_write(tmp_path / "t.nc", changes, [1150, 1151]),
                 management=_write(tmp_path / "m.nc", {"fulwd": fuel, "combf": biofuel, "rndwd": 1 - fuel - biofuel}, [1150, 1151, 1152]),
                 states=_write(tmp_path / "s.nc", {"secmb": density}, [365 * (1150 + k) for k in range(3)], "days since 0850-01-01"),
                 static=_write(tmp_path / "x.nc", {"carea": km2, "ptbio": potential}))
    out = tmp_path / "wood.nc"
    m.build(files, out, 8)
    kg = lambda x: np.nansum(x * km2 * 1e6, axis=(-2, -1))
    young = np.minimum(np.minimum(clear + old, back), clear)
    want = {"fuelwood": np.nansum((cut + wild) * (fuel + biofuel)[:2], axis=(1, 2)), "timber": np.nansum((cut + wild) * (1 - fuel - biofuel)[:2], axis=(1, 2)),
            "regrown": kg(young * density[:2] + (np.minimum(clear + old, back) - young) * potential)}
    from legoesm.grids.latlon import create_latlon_grid
    g = create_latlon_grid(8)
    area = np.asarray(g.area, float) * (6371.22e3 ** 2 * 4 * np.pi / np.asarray(g.area, float).sum())
    with netCDF4.Dataset(out) as ds:
        assert ds["year"][:].tolist() == [2000, 2001, 2002, 2003]
        for n in NAMES:
            got = np.ma.filled(ds[n][:].astype(float), np.nan)
            np.testing.assert_allclose((got[:2] * area).sum((1, 2)) / 1e3, want[n], rtol=2e-3)         # the files' cells are 10 degrees, the run's 22.5
            np.testing.assert_array_equal(got[2], got[1]); np.testing.assert_array_equal(got[3], got[1])
    assert "2001 PgC a year: fuelwood" in capsys.readouterr().out
    monkeypatch.setattr(m, "FIRST", 1999)
    with pytest.raises(ValueError, match=r"lack the years \[1999\]"):
        m.build(files, out, 8)
    monkeypatch.setattr(m, "FIRST", 2000)
    files["management"] = _write(tmp_path / "m2.nc", {"fulwd": fuel, "combf": biofuel, "rndwd": 0 * fuel}, [1150, 1151, 1152])
    with pytest.raises(ValueError, match="do not add up"):
        m.build(files, out, 8)


def test_the_reader_gives_the_harvest_per_land_of_the_run_or_refuses(tmp_path):
    lat, lon = (x.ravel() for x in np.meshgrid(LAT, LON, indexing="ij"))
    values = {n: np.random.default_rng(k).random((2, 18, 36)) for k, n in enumerate(NAMES)}
    def write(name, fields):
        path = _write(tmp_path / name, fields, [2001, 2002])
        with netCDF4.Dataset(path, "a") as ds:
            ds.createVariable("year", "i8", ("time",))[:] = [2001, 2002]
        return path
    path, land = write("w.nc", values), np.linspace(0, 1, lat.size)
    table = load_wood_harvest(path, [2002, 2001, 2001], lat, lon, land)
    for n in NAMES:
        for row, year in enumerate((1, 0, 0)):
            np.testing.assert_allclose(table[n][row] * land, np.where(land > 0, values[n][year].ravel(), 0), rtol=1e-14)
        assert np.all(table[n][:, 0] == 0)                                                  # no land, no harvest
    with pytest.raises(ValueError, match=r"no harvest for years \[2003\]"):
        load_wood_harvest(path, [2002, 2003], lat, lon, land)
    with pytest.raises(ValueError, match="not on the grid"):
        load_wood_harvest(path, [2002], lat, lon + 5, land)
    for bad in (-1e-9, np.nan):
        spoiled = {**values, "timber": values["timber"].copy()}; spoiled["timber"][1, 3, 7] = bad
        with pytest.raises(ValueError, match="known and not negative"):
            load_wood_harvest(write("bad.nc", spoiled), [2002], lat, lon, land)
