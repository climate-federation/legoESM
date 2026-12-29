"""Plants of an original CAM6/CLM5 run in the two-leaf land's surface file, on a made-up 2 x 3 grid."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pytest
import xarray as xr

_SPEC = importlib.util.spec_from_file_location(
    "build_cam6_plants_surfdata", Path(__file__).parents[2] / "scripts/data/build_cam6_plants_surfdata.py")
builder = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(builder)

_LAT, _LON = np.array([10.0, 11.0]), np.array([0.0, 1.25, 2.5])
_C3, _C4, _LAKE = 17, 19, 5
# row, column (from 1), CLM type, land unit, area share, active
_PATCHES = [(1, 1, 4, 1, 0.3, 1), (1, 1, 0, 1, 0.2, 1),            # tropical trees and bare ground
            (1, 2, _C3, 2, 0.1, 1), (1, 2, _C3 + 1, 2, 0.3, 1),    # two C3 crops
            (1, 2, _C4, 2, 0.2, 1), (1, 2, 4, 1, 0.4, 0),          # a C4 crop, an unused patch
            (2, 3, 0, _LAKE, 1.0, 1), (1, 1, 0, _LAKE, 0.5, 1)]    # a lake, and one beside the trees


def _restart(path, month):
    """Leaf area = CLM type + month, stem 1, top 10 x type, bottom 0.  From month 3 on the trees have a
    third of their area, from month 10 on the C4 crop is gone."""
    row, col, kind, unit, area, active = (np.array(x, float) for x in zip(*_PATCHES))
    area[0] /= 3 if month >= 3 else 1
    active[4] = month < 10
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("pft", len(_PATCHES))
        for name, x in dict(pfts1d_jxy=row, pfts1d_ixy=col, pfts1d_itypveg=kind, pfts1d_ityplun=unit,
                            pfts1d_wtxy=area, pfts1d_active=active, pfts1d_lat=_LAT[row.astype(int) - 1],
                            pfts1d_lon=_LON[col.astype(int) - 1], tlai=kind + month, tsai=0 * kind + 1,
                            htop=10 * kind, hbot=0 * kind).items():
            ds.createVariable(name, "f8", ("pft",))[:] = x


@pytest.fixture
def files(tmp_path):
    base = xr.Dataset({"pft_frac": (("year", "pft", "lat", "lon"), np.full((1, 17, 2, 3), 2.0)),
                       "f_land": (("year", "lat", "lon"), np.full((1, 2, 3), 80.0)),
                       "organic": (("soil_layer", "lat", "lon"), np.full((1, 2, 3), 1.9), {"units": "kg m-3"})}
                      | {k: (("month", "pft", "lat", "lon"), np.full((12, 17, 2, 3), 7.0)) for k in builder.FIELDS},
                      coords={"lat": _LAT, "lon": _LON})
    base.to_netcdf(tmp_path / "base.nc")
    with nc.Dataset(tmp_path / "param.nc", "w") as ds:
        ds.createDimension("pft", 79)
        c3 = np.ones(79)
        c3[_C4] = 0.0
        ds.createVariable("c3psn", "f8", ("pft",))[:] = c3
    restarts = [str(tmp_path / f"r{m:02d}.nc") for m in range(14)]
    for m, r in enumerate(restarts):
        _restart(r, m)
    return ["--base", str(tmp_path / "base.nc"), "--param", str(tmp_path / "param.nc"),
            "--out", str(tmp_path / "out.nc"), "--restarts", *restarts], tmp_path


def test_plants_come_from_the_restarts(files):
    argv, tmp = files
    builder.main(argv)
    out = xr.load_dataset(tmp / "out.nc")
    cover, leaf = out["pft_frac"].values[0], out["monthly_lai"].values
    assert "organic" not in out and out["organic_carbon_pct"].attrs["units"] == "percent"  # the old label of a base file
    np.testing.assert_array_equal(out["organic_carbon_pct"], 1.9)
    np.testing.assert_allclose(cover[[0, 4], 0, 0], [80 * 2 / 3, 80 / 3])                  # 0.2 and 0.1; the lake is not cover
    np.testing.assert_allclose(cover[[4, 15, 16], 0, 1], [0.0, 80 * 0.4 / 0.6, 80 * 0.2 / 0.6])
    np.testing.assert_allclose(cover.sum(0)[0, :2], 80.0)
    # means weighted with the area at both ends; January: months 0, 1, 12, 13
    np.testing.assert_allclose(leaf[:, 4, 0, 0], 4 + np.r_[3.5, 1.5, 2.25, np.arange(3, 12) + 0.5])
    np.testing.assert_allclose(leaf[6, 15, 0, 1], (0.1 * _C3 + 0.3 * (_C3 + 1)) / 0.4 + 6.5)
    np.testing.assert_allclose(leaf[[0, 8, 9, 10, 11], 16, 0, 1], _C4 + np.array([0.5, 8.5, 9.0, np.nan, np.nan]))
    np.testing.assert_allclose(out["monthly_height_top"].values[:10, 16, 0, 1], 10 * _C4)
    assert np.isnan(leaf[:, 5, 0, 0]).all()                                                # a type the cell does not have
    np.testing.assert_array_equal(leaf[..., 1, :], 7.0)                                    # no plants in the original
    np.testing.assert_array_equal(cover[:, 1, :], 2.0)


def test_soot_dust_and_wet_ground_come_from_the_monthly_history(files):
    argv, tmp = files
    history = []
    for m in range(12):
        history.append(str(tmp / f"h{m:02d}.nc"))
        with nc.Dataset(history[-1], "w") as ds:
            for d, k in (("time", 1), ("lat", 2), ("lon", 3)):
                ds.createDimension(d, k)
            for name, d, x in (("lat", "lat", _LAT), ("lon", "lon", _LON),
                               ("mcdate", "time", 19790000 + 100 * (m + 2) + 1 if m < 11 else 19800101)):
                ds.createVariable(name, "f8", (d,))[:] = x
            ds.createVariable("landfrac", "f4", ("lat", "lon"), fill_value=1e36)[:] = np.ma.masked_array(np.ones((2, 3)), [[1, 0, 0], [0, 0, 0]])
            for name, scale in (("BCDEP", 1e-13), ("DSTDEP", 1e-11)):
                v = ds.createVariable(name, "f4", ("time", "lat", "lon"), fill_value=1e36)
                v.units = "kg/m^2/s"
                v[:] = np.ma.masked_array(scale * (m + 1) * np.array([[[9, 5, 5], [1, 5, 3]]]), [[[1, 0, 0], [0, 0, 0]]])
            ds.createVariable("FSAT", "f4", ("time", "lat", "lon"), fill_value=1e36)[:] = np.ma.masked_array(
                0.01 * (m + 1) * np.array([[[9, 1, 2], [3, 4, 9]]]), [[[1, 0, 0], [0, 0, 1]]])      # the last cell is ice
    with nc.Dataset(tmp / "clm.nc", "w") as ds:
        for d, k in (("lsmlat", 2), ("lsmlon", 3)):
            ds.createDimension(d, k)
        for name, x in (("LATIXY", np.tile(_LAT[:, None], 3)), ("LONGXY", np.tile(_LON, (2, 1))),
                        ("SLOPE", np.array([[0.0, 1.0, 2.0], [3.0, 4.0, 99.0]]))):
            ds.createVariable(name, "f8", ("lsmlat", "lsmlon"))[:] = x
        ds["SLOPE"].units = "degrees"
    builder.main([*argv, "--deposition", *history])
    assert "saturated_area" not in xr.load_dataset(tmp / "out.nc")
    builder.main([*argv, "--deposition", *history, "--slope", str(tmp / "clm.nc")])
    out = xr.load_dataset(tmp / "out.nc")
    # sea and ice take the nearest soil's: at 10-11 N a row (1 degree) is nearer than a column (1.25)
    np.testing.assert_allclose(out["saturated_area"].values[4], 0.05 * np.array([[3, 1, 2], [3, 4, 2]]), rtol=1e-6)
    np.testing.assert_allclose(out["topographic_slope"].values, [[3, 1, 2], [3, 4, 2]])
    with pytest.raises(SystemExit, match="needs the monthly history"):
        builder.main([*argv, "--slope", str(tmp / "clm.nc")])
    with nc.Dataset(tmp / "clm.nc", "a") as ds:
        ds["LONGXY"][:] += 1.0
    with pytest.raises(ValueError, match="clm.nc: lon is not that of --base"):
        builder.main([*argv, "--deposition", *history, "--slope", str(tmp / "clm.nc")])
    for name, scale in (("soot_deposition", 1e-13), ("dust_deposition", 1e-11)):
        want = scale * np.arange(1, 13)
        np.testing.assert_allclose(out[name].values[:, 1, 2], 3 * want, rtol=1e-6)
        np.testing.assert_allclose(out[name].values[:, 0, 0], want, rtol=1e-6)            # the sea: its nearest land
    with nc.Dataset(history[3], "a") as ds:
        ds["DSTDEP"].units = "g/m2/s"
    with pytest.raises(ValueError, match="DSTDEP in 'g/m2/s'"):
        builder.main([*argv, "--deposition", *history])
    with pytest.raises(ValueError, match="ends on 19790301, expected month 1"):
        builder.main([*argv, "--deposition", history[1], history[0], *history[2:]])
    with nc.Dataset(history[5], "a") as ds:
        ds["BCDEP"][0, 1, 1] = np.ma.masked
    with pytest.raises(ValueError, match="h05.nc: BCDEP is missing over land"):
        builder.main([*argv, "--deposition", *history])
    with nc.Dataset(history[0], "a") as ds:
        ds["lat"][:] = _LAT[::-1]
    with pytest.raises(ValueError, match="lat is not that of --base"):
        builder.main([*argv, "--deposition", *history])


def test_cover_comes_from_the_runs_own_files(files):
    """Trees beside a lake, an ice shelf and a coast the base file has no land for, a cell without plants."""
    argv, tmp = files
    base = xr.load_dataset(tmp / "base.nc")
    base["f_land"].values[0, 1, :2] = base["pft_frac"].values[0, :, 1, :2] = 0.0
    base["f_lake"] = base["f_glacier"] = 0.0 * base["f_land"]
    base.to_netcdf(tmp / "base2.nc")
    share = np.array([[0.5, 1.0, 0.0], [0.9, 0.2, 1.0]])
    lake, ice = np.array([[40.0, 0, 0], [0, 0, 50.0]]), np.array([[0.0, 0, 0], [100.0, 0, 0]])
    lat, lon = np.meshgrid(_LAT, _LON, indexing="ij")
    for name, x in (("surf", dict(LATIXY=lat, LONGXY=lon, PCT_LAKE=lake, PCT_GLACIER=ice)), ("domain", dict(yc=lat, xc=lon, frac=share))):
        with nc.Dataset(tmp / f"{name}.nc", "w") as ds:
            ds.createDimension("y", 2)
            ds.createDimension("x", 3)
            for k, v in x.items():
                ds.createVariable(k, "f8", ("y", "x"))[:] = v
    argv = [str(tmp / "base2.nc") if x.endswith("base.nc") else x for x in argv]
    builder.main([*argv, "--cover", str(tmp / "surf.nc"), str(tmp / "domain.nc")])
    out = xr.load_dataset(tmp / "out.nc")
    np.testing.assert_allclose(out["f_lake"].values[0], share * lake)
    np.testing.assert_allclose(out["f_glacier"].values[0], share * ice)
    np.testing.assert_allclose(out["f_land"].values[0], share * (100.0 - lake - ice))
    cover = out["pft_frac"].values[0]
    np.testing.assert_allclose(cover.sum(0)[[0, 0, 1, 1], [0, 1, 0, 1]], [30.0, 100.0, 0.0, 20.0])
    np.testing.assert_allclose(cover[[0, 4], 0, 0], [20.0, 10.0])      # 0.2 and 0.1 of the restart
    np.testing.assert_allclose(cover[:, 1, 2], [50.0] + 16 * [0.0])     # the base file's plants are not the run's
    with nc.Dataset(tmp / "surf.nc", "a") as ds:
        ds["PCT_LAKE"][1, 0] = 1.0
    with pytest.raises(ValueError, match="more than the whole land"):
        builder.main([*argv, "--cover", str(tmp / "surf.nc"), str(tmp / "domain.nc")])
    with nc.Dataset(tmp / "domain.nc", "a") as ds:
        ds["yc"][1, 2] += 1.0
    with pytest.raises(ValueError, match="not on the grid"):
        builder.main([*argv, "--cover", str(tmp / "surf.nc"), str(tmp / "domain.nc")])


def test_another_grid_is_refused(files):
    argv, tmp = files
    xr.load_dataset(tmp / "base.nc").assign_coords(lon=_LON + 0.5).to_netcdf(tmp / "shifted.nc")
    with pytest.raises(SystemExit, match="another grid"):
        builder.main(["--base", str(tmp / "shifted.nc"), *argv[2:]])
