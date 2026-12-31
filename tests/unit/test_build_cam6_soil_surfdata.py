"""scripts/data/build_cam6_soil_surfdata.py: soil of the run's own surface file, plants of the 17-type file."""
import numpy as np
import pytest
import xarray as xr

from scripts.data.build_cam6_soil_surfdata import main, with_plants

LAT, LON = np.array([10.0, 20.0]), np.array([0.0, 1.25, 2.5])


def _inputs():
    rng = np.random.default_rng(0)
    g = ("lsmlat", "lsmlon")
    lon, lat = np.meshgrid(LON, LAT)
    surf = xr.Dataset({
        "LATIXY": (g, lat), "LONGXY": (g, lon), "SOIL_COLOR": (g, rng.integers(1, 20, (2, 3))),
        "PCT_NATVEG": (g, [[60.0, 80.0, 0.0], [100.0, 50.0, 30.0]]), "PCT_CROP": (g, [[20.0, 0.0, 0.0], [0.0, 50.0, 60.0]]),
        "PCT_GLACIER": (g, [[15.0, 20.0, 100.0], [0.0, 0.0, 0.0]]), "PCT_LAKE": (g, [[5.0, 0.0, 0.0], [0.0, 0.0, 10.0]]),
        "STD_ELEV": (g, rng.uniform(0, 100, (2, 3))), "zbedrock": (g, rng.uniform(0, 50, (2, 3))),
        **{k: (("nlevsoi", *g), rng.uniform(0, 45, (10, 2, 3))) for k in ("PCT_SAND", "PCT_CLAY", "ORGANIC")},
        "PCT_CFT": (("cft64", *g), np.ones((64, 2, 3)))})
    cover = rng.uniform(0, 5, (1, 17, 2, 3))
    cover[0, :, 1, 0] = np.nan                                            # a cell without known plants
    plants = xr.Dataset(
        {"pft_frac": (("year", "npft", "lat", "lon"), cover),
         "monthly_lai": (("month", "npft", "lat", "lon"), rng.uniform(0, 6, (12, 17, 2, 3)))},
        coords={"lat": LAT, "lon": LON, "year": [1979.0]})
    return surf, plants


def test_soil_is_kept_and_cover_fills_the_soil_part():
    surf, plants = _inputs()
    out = with_plants(surf, plants)
    for name in ("PCT_SAND", "PCT_CLAY", "ORGANIC", "SOIL_COLOR", "PCT_GLACIER", "STD_ELEV", "zbedrock"):
        np.testing.assert_array_equal(out[name], surf[name])
    np.testing.assert_allclose(out["PCT_NATVEG"] + out["PCT_CROP"], surf["PCT_NATVEG"] + surf["PCT_CROP"], rtol=1e-12)
    np.testing.assert_allclose(out["PCT_NAT_PFT"].sum("natpft"), 100.0, rtol=1e-12)
    np.testing.assert_allclose(out["PCT_CFT"].sum("cft"), 100.0, rtol=1e-12)
    cover = plants["pft_frac"].values[0, :, 0, 0]
    np.testing.assert_allclose(out["PCT_NATVEG"].values[0, 0] * out["PCT_NAT_PFT"].values[3, 0, 0] / 100.0,
                               80.0 * cover[3] / cover.sum(), rtol=1e-12)
    assert out["PCT_NAT_PFT"].values[0, 1, 0] == 100.0                   # unknown plants: bare
    with pytest.raises(ValueError, match="not on the grid"):
        with_plants(surf, plants.assign_coords(lat=LAT + 1.0))
    with pytest.raises(ValueError, match="one year of cover"):
        with_plants(surf, xr.concat([plants, plants.assign_coords(year=[1980.0])], "year"))


def test_the_land_model_reads_the_file(tmp_path):
    """The run's 78-type file itself is refused by the loader; the built one gives its soil per level."""
    from legoesm.land.clm_surface_map import load_clm_surface
    surf, plants = _inputs()
    paths = [str(tmp_path / n) for n in ("surf.nc", "plants.nc", "out.nc")]
    surf.to_netcdf(paths[0])
    plants.to_netcdf(paths[1])
    assert main(["--surfdata", paths[0], "--plants", paths[1], "--out", paths[2]]) == 0
    got = load_clm_surface(paths[2], np.array([10.0, 20.0]), np.array([0.0, 2.5]), vg_air_entry_m=0.0)
    np.testing.assert_allclose(got["organic"][1], surf["ORGANIC"].values[:, 1, 2], rtol=1e-6)
    np.testing.assert_allclose(got["pct_sand_levels"][0], surf["PCT_SAND"].values[:, 0, 0], rtol=1e-6)
    np.testing.assert_allclose(got["glacier_frac"], [0.15, 0.0], rtol=1e-6)
    cover = plants["pft_frac"].values[0, :, 1, 2]
    np.testing.assert_allclose(got["pft_fractions"][1][1:], 0.9 * cover[1:] / cover.sum(), rtol=1e-6)
