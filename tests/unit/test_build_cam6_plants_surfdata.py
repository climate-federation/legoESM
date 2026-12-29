"""Plants of an original CAM6/CLM5 run in the two-leaf land's surface file, on a made-up 2 x 3 grid."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import jax
import jax.numpy as jnp
import netCDF4 as nc
import numpy as np
import pytest
import xarray as xr

from legoesm.land.global_surface_data import interp_monthly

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


def _patches(month):
    """The patches on the first of a month: leaf area = CLM type + month, stem 1.  From month 3 on the
    trees have a third of their area, from month 10 on the C4 crop is gone."""
    row, col, kind, unit, area, active = (np.array(x, float) for x in zip(*_PATCHES))
    area[0] /= 3 if month >= 3 else 1
    active[4] = month < 10
    return row, col, kind, unit, area, active, kind + month


def _restart(path, month):
    """Top 10 x type, bottom 0."""
    row, col, kind, unit, area, active, leaf = _patches(month)
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("pft", len(_PATCHES))
        for name, x in dict(pfts1d_jxy=row, pfts1d_ixy=col, pfts1d_itypveg=kind, pfts1d_ityplun=unit,
                            pfts1d_wtxy=area, pfts1d_active=active, pfts1d_lat=_LAT[row.astype(int) - 1],
                            pfts1d_lon=_LON[col.astype(int) - 1], tlai=leaf, tsai=0 * kind + 1,
                            htop=10 * kind, hbot=0 * kind).items():
            ds.createVariable(name, "f8", ("pft",))[:] = x


def _cell_sum(month, what):
    """Of the plants of a cell (no lake, no unused patch), per area of the cell."""
    row, col, _, unit, area, active, leaf = _patches(month)
    out = np.zeros((2, 3))
    for i in np.flatnonzero((active == 1) & (unit <= 2)):
        out[int(row[i]) - 1, int(col[i]) - 1] += area[i] * (leaf[i] if what == "TLAI" else 1.0)
    return out


def _history(path, month):
    """A month in which a quarter of the way from its start to its end is the mean."""
    with nc.Dataset(path, "w") as ds:
        for d, k in (("time", 1), ("lat", 2), ("lon", 3)):
            ds.createDimension(d, k)
        for name, d, x in (("lat", "lat", _LAT), ("lon", "lon", _LON),
                           ("mcdate", "time", 19790000 + 10000 * ((month + 1) // 12) + 100 * ((month + 1) % 12 + 1) + 1)):
            ds.createVariable(name, "f8", (d,))[:] = x
        for name in ("TLAI", "TSAI"):
            ds.createVariable(name, "f8", ("time", "lat", "lon"), fill_value=1e36)[:] = np.ma.masked_equal(
                0.75 * _cell_sum(month, name) + 0.25 * _cell_sum(month + 1, name), 0.0)[None]


def _monthly_means(nodes):
    """Of what the land model makes of the twelve values of the file."""
    daily = np.asarray(jax.vmap(lambda d: interp_monthly(jnp.asarray(nodes), d))(jnp.arange(365) + 0.5))
    return np.stack([x.mean(0) for x in np.split(daily, np.cumsum([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30]))])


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
    history = [str(tmp_path / f"h{m:02d}.nc") for m in range(13)]
    for m, h in enumerate(history):
        _history(h, m)
    return ["--base", str(tmp_path / "base.nc"), "--param", str(tmp_path / "param.nc"),
            "--out", str(tmp_path / "out.nc"), "--history", *history, "--restarts", *restarts], tmp_path


def test_plants_come_from_the_restarts_and_the_monthly_means(files):
    argv, tmp = files
    builder.main(argv)
    out = xr.load_dataset(tmp / "out.nc")
    cover, leaf, stem = out["pft_frac"].values[0], out["monthly_lai"].values, out["monthly_sai"].values
    assert "organic" not in out and out["organic_carbon_pct"].attrs["units"] == "percent"  # the old label of a base file
    np.testing.assert_array_equal(out["organic_carbon_pct"], 1.9)
    np.testing.assert_allclose(cover[[0, 4], 0, 0], [80 * 2 / 3, 80 / 3])                  # 0.2 and 0.1; the lake is not cover
    np.testing.assert_allclose(cover[[4, 15, 16], 0, 1], [0.0, 80 * 0.4 / 0.6, 80 * 0.2 / 0.6])
    np.testing.assert_allclose(cover.sum(0)[0, :2], 80.0)
    # the model's lines between the file's values have the run's means: a quarter of the way from the
    # start of a month to its end.  Not where the C4 crop beside goes, whose leaves are part of the
    # cell's mean: month 9, and January, the mean of months 0 and 12
    way = np.r_[6.25, np.arange(1, 12) + 0.25]
    whole = [m for m in range(12) if m not in (0, 9)]
    crops = (0.1 * _C3 + 0.3 * (_C3 + 1)) / 0.4 + way
    np.testing.assert_allclose(_monthly_means(leaf[:, 15, 0, 1])[whole], crops[whole], rtol=1e-6)
    assert np.abs(leaf[4:7, 15, 0, 1] - crops[4:7]).max() < 0.05 < np.abs(leaf[[1, 11], 15, 0, 1] - crops[[1, 11]]).min()
    np.testing.assert_allclose(_monthly_means(stem[:, 15, 0, 1])[whole], 1.0, rtol=1e-6)
    np.testing.assert_allclose(out["monthly_height_top"].values[:10, 16, 0, 1], 10 * _C4)
    assert np.isnan(leaf[:, 5, 0, 0]).all()                                                # a type the cell does not have
    assert np.isfinite(leaf[:9, 16, 0, 1]).all() and np.isnan(leaf[10:, 16, 0, 1]).all()   # one it loses
    np.testing.assert_array_equal(leaf[..., 1, :], 7.0)                                    # no plants in the original
    np.testing.assert_array_equal(cover[:, 1, :], 2.0)
    with pytest.raises(ValueError, match="got 14 and 12"):
        builder.replace_plants(xr.load_dataset(tmp / "base.nc"), 14 * [None], 12 * [None])


def test_the_cells_leaves_have_the_runs_means_with_the_cover_of_the_file():
    """Two types whose cover was another one in the first January (as in the original), and a month whose
    mean lies above both of its ends: every month's mean of the cell and of each type."""
    base = xr.Dataset({"pft_frac": (("year", "pft", "lat", "lon"), np.zeros((1, 17, 1, 1))),
                       "f_land": (("year", "lat", "lon"), np.full((1, 1, 1), 60.0))}
                      | {k: (("month", "pft", "lat", "lon"), np.zeros((12, 17, 1, 1))) for k in builder.FIELDS})
    leaves = np.array([1.0, 1.0, 1.1, 1.3, 1.8, 2.6, 3.4, 3.8, 3.6, 2.8, 1.9, 1.3, 1.0, 1.0])  # type 4; type 13 has half

    def restart(m):
        area = np.zeros((1, 1, 17))
        area[..., [4, 13]] = [0.6, 0.1] if m == 0 else [0.3, 0.5]
        value = np.zeros((1, 1, 17))
        value[..., [4, 13]] = leaves[m] * np.array([1.0, 0.5])
        return area, {k: area * (value if k != "monthly_sai" else 0.4) for k in builder.FIELDS}

    def cell(x):
        return x * (0.3 + 0.5 * 0.5)

    def months(m):
        x = 0.6 * leaves[m] + 0.4 * leaves[m + 1]
        return {"monthly_lai": np.full((1, 1), cell(4.2 if m == 7 else x)), "monthly_sai": np.full((1, 1), 0.4 * 0.8)}

    out = builder.replace_plants(base, [restart(m) for m in range(14)], [months(m) for m in range(13)])
    cover = out["pft_frac"].values[0, [4, 13], 0, 0]
    np.testing.assert_allclose(cover, [22.5, 37.5])                    # 60 % of the cell in the file, 80 % in the run
    want = np.array([(months(0)["monthly_lai"] + months(12)["monthly_lai"]).item() / 2]
                    + [months(m)["monthly_lai"].item() for m in range(1, 12)])
    got = _monthly_means(out["monthly_lai"].values[:, [4, 13], 0, 0])
    np.testing.assert_allclose(got @ cover / 60.0, want / 0.8, rtol=1e-9)                      # per area of the plants
    np.testing.assert_allclose(got[1:], want[1:, None] / cell(1.0) * [1.0, 0.5], rtol=1e-9)
    np.testing.assert_allclose(got[0], want[0] / cell(1.0) * np.array([1.0, 0.5]), rtol=1e-9)
    np.testing.assert_allclose(out["monthly_sai"].values[:, [4, 13], 0, 0], 0.4, rtol=1e-9)
    with pytest.raises(ValueError, match="monthly_lai: a month's mean where neither"):         # out and gone within the month
        bare = [(a, v | {"monthly_lai": 0 * a}) for a, v in map(restart, range(14))]
        builder.replace_plants(base, bare, [months(m) for m in range(13)])


def test_a_month_is_as_far_as_the_cells_leaves():
    """Two types, bare in the start: 1 and 3 at the end, of which a tenth is the month's mean."""
    area, zero = np.array([0.5, 0.5]), np.zeros(2)
    start = (area, {"monthly_lai": zero, "monthly_sai": area, "monthly_height_top": area, "monthly_height_bot": zero})
    end = (area, start[1] | {"monthly_lai": area * [1.0, 3.0], "monthly_height_top": 3 * area})
    got = builder._month(start, end, {"monthly_lai": np.array(0.2), "monthly_sai": np.array(1.0)})
    np.testing.assert_allclose(got[0], area)
    np.testing.assert_allclose(got[1]["monthly_lai"] / area, [0.1, 0.3])
    np.testing.assert_allclose(got[1]["monthly_height_top"] / area, 1.2)                   # as far as the leaves
    np.testing.assert_allclose(got[1]["monthly_sai"] / area, 1.0)
    # a mean above both ends: the end's leaves
    got = builder._month(start, end, {"monthly_lai": np.array(2.2), "monthly_sai": np.array(0.9)})
    np.testing.assert_allclose(got[1]["monthly_lai"] / area, [1.0, 3.0])


def test_a_gap_in_the_history_over_plants_is_refused(files):
    argv, tmp = files
    with nc.Dataset(tmp / "h12.nc", "a") as ds:
        assert np.ma.getmaskarray(ds["TLAI"][0])[1].all()                                  # no plants there: no matter
        ds["TSAI"][0, 0, 1] = np.ma.masked
    with pytest.raises(ValueError, match="TSAI is missing over plants in month 1"):
        builder.main(argv)


def test_mid_month_values_keep_the_means_and_stay_above_zero():
    even = np.full(12, 2.0)
    late = np.array([0.0, 0.0, 0.0, 0.05, 1.0, 3.0, 3.2, 3.0, 2.0, 0.6, 0.0, 0.0])
    lost = np.where(np.arange(12) < 9, 1.0, np.nan)
    got = builder.mid_month_values(np.stack([even, late, lost], axis=1))
    np.testing.assert_allclose(got[:, 0], even, rtol=1e-6)
    np.testing.assert_array_equal(got[:, 2], lost)
    assert (got[:, 1] >= 0.0).all()
    means, held = _monthly_means(got[:, 1]), got[:, 1] > 0.0
    np.testing.assert_allclose(means[held], late[held], atol=1e-6)
    assert held[4:10].all() and (means[~held] >= late[~held]).all() and got[3, 1] == 0.0
    # as mid-month values the means themselves would give April a leaf area of 0.17 instead of 0.05
    assert _monthly_means(late)[3] > 3 * late[3]


def test_soot_dust_and_wet_ground_come_from_the_monthly_history(files):
    argv, tmp = files
    history = [str(tmp / f"h{m:02d}.nc") for m in range(12)]
    for m, h in enumerate(history):
        with nc.Dataset(h, "a") as ds:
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
    builder.main([*argv, "--deposition"])
    assert "saturated_area" not in xr.load_dataset(tmp / "out.nc")
    builder.main([*argv, "--deposition", "--slope", str(tmp / "clm.nc")])
    out = xr.load_dataset(tmp / "out.nc")
    # sea and ice take the nearest soil's: at 10-11 N a row (1 degree) is nearer than a column (1.25)
    np.testing.assert_allclose(out["saturated_area"].values[4], 0.05 * np.array([[3, 1, 2], [3, 4, 2]]), rtol=1e-6)
    np.testing.assert_allclose(out["topographic_slope"].values, [[3, 1, 2], [3, 4, 2]])
    with pytest.raises(SystemExit, match="needs --deposition"):
        builder.main([*argv, "--slope", str(tmp / "clm.nc")])
    with nc.Dataset(tmp / "clm.nc", "a") as ds:
        ds["LONGXY"][:] += 1.0
    with pytest.raises(ValueError, match="clm.nc: lon is not that of --base"):
        builder.main([*argv, "--deposition", "--slope", str(tmp / "clm.nc")])
    for name, scale in (("soot_deposition", 1e-13), ("dust_deposition", 1e-11)):
        want = scale * np.arange(1, 13)
        np.testing.assert_allclose(out[name].values[:, 1, 2], 3 * want, rtol=1e-6)
        np.testing.assert_allclose(out[name].values[:, 0, 0], want, rtol=1e-6)            # the sea: its nearest land
    with nc.Dataset(history[3], "a") as ds:
        ds["DSTDEP"].units = "g/m2/s"
    with pytest.raises(ValueError, match="DSTDEP in 'g/m2/s'"):
        builder.main([*argv, "--deposition"])
    with pytest.raises(ValueError, match="ends on 19790301, expected month 1"):
        at = argv.index(history[0])
        builder.main([*argv[:at], history[1], history[0], *argv[at + 2:]])
    with nc.Dataset(history[5], "a") as ds:
        ds["BCDEP"][0, 1, 1] = np.ma.masked
    with pytest.raises(ValueError, match="h05.nc: BCDEP is missing over land"):
        builder.main([*argv, "--deposition"])
    with nc.Dataset(history[0], "a") as ds:
        ds["lat"][:] = _LAT[::-1]
    with pytest.raises(ValueError, match="lat is not that of --base"):
        builder.main([*argv, "--deposition"])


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
