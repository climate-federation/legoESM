"""End-to-end test for the transient LUH2 surfdata producer (assemble side)."""

from __future__ import annotations

import numpy as np
import pytest

from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5
from legoesm.grids.surfdata_schema import write_surfdata
from legoesm.land.surface_data.sources.luh2 import LUH2_STATE_NAMES

_IDX = {name: i for i, name in enumerate(CLM5_PFT_NAMES)}

pytest.importorskip("xarray")
pytest.importorskip("netCDF4")


def _write_base_surfdata(path, lat, lon):
    """A minimal static base harmonized surfdata (percent cover), for reuse as PNV."""
    ny, nx = lat.size, lon.size
    pft = np.zeros((1, N_PFT_CLM5, ny, nx))
    pft[0, _IDX["broadleaf_evergreen_tropical"]] = 30.0   # PNV natural shape (percent)
    pft[0, _IDX["c3_grass"]] = 10.0
    pft[0, _IDX["c4_grass"]] = 10.0                       # C4 grass fraction 0.5
    write_surfdata(
        path,
        lat=lat, lon=lon, soil_dz=np.array([1.0]),
        sand_pct=np.full((1, ny, nx), 40.0), clay_pct=np.full((1, ny, nx), 20.0),
        organic_carbon_pct=np.full((1, ny, nx), 5.0), bulk_density=np.full((1, ny, nx), 1300.0),
        organic_matter_kg_m3=np.full((1, ny, nx), 70.0),
        soil_color=np.full((ny, nx), 4.0), cell_area=np.full((ny, nx), 1.0e10),
        year=np.array([2000.0]),
        f_land=np.full((1, ny, nx), 50.0),
        f_lake=np.full((1, ny, nx), 3.0), f_glacier=np.full((1, ny, nx), 1.0),
        pft_frac=pft,
        monthly_lai=np.full((12, N_PFT_CLM5, ny, nx), 2.0),
        monthly_sai=np.full((12, N_PFT_CLM5, ny, nx), 0.5),
        monthly_height_top=np.full((12, N_PFT_CLM5, ny, nx), 10.0),
        monthly_height_bot=np.full((12, N_PFT_CLM5, ny, nx), 0.1),
    )


def _write_luh2(states_path, static_path, lat, lon):
    """Three years of land use on the grid of the base (regrid = identity), all on potential forest land:
    forest, then the forest and cleared grassland of the base map's year, then more of the latter."""
    import xarray as xr
    years = {"primf": [0.9, 0.3, 0.1], "pastr": [0.0, 0.2, 0.4], "range": [0.0, 0.4, 0.4], "urban": [0.1, 0.1, 0.1]}
    ones = np.ones((3, lat.size, lon.size))
    data = {s: (("time", "lat", "lon"), ones * np.reshape(years.get(s, [0.0] * 3), (3, 1, 1))) for s in LUH2_STATE_NAMES}
    coords = {"lat": lat, "lon": lon}
    xr.Dataset(data, coords={"time": np.arange(3.0), **coords}).to_netcdf(states_path)
    xr.Dataset({"fstnf": (("lat", "lon"), ones[0])}, coords=coords).to_netcdf(static_path)


@pytest.mark.parametrize("old_label", [False, True])
def test_build_luh2_transient_surfdata(tmp_path, old_label):
    """The base map in its own year, and land use in the others; everything else is copied."""
    import xarray as xr
    from legoesm.land.surface_data.assemble import build_luh2_transient_surfdata

    lat = np.linspace(-30.0, 30.0, 3)
    lon = np.linspace(0.0, 240.0, 4)
    base_nc, luh2_nc, static_nc, out_nc = (str(tmp_path / f"{n}.nc") for n in ("base", "luh2", "static", "transient"))
    _write_base_surfdata(base_nc, lat, lon)
    if old_label:                                              # the name of the carbon percent until 2026-12-28
        with xr.open_dataset(base_nc) as ds:
            ds = ds.load().rename(organic_carbon_pct="organic")
        ds.to_netcdf(base_nc)
    _write_luh2(luh2_nc, static_nc, lat, lon)

    build_luh2_transient_surfdata(base_nc, luh2_nc, static_nc, out_nc, anchor_year=851)

    ds = xr.open_dataset(out_nc, decode_times=False)
    try:
        assert ds["pft_frac"].dims == ("year", "npft", "lat", "lon")
        assert ds["year"].values.tolist() == [850, 851, 852]   # default year_base
        pft = ds["pft_frac"].values          # percent
        np.testing.assert_allclose(pft.sum(axis=1), 50.0, rtol=1e-6)            # the base's land
        np.testing.assert_allclose(ds["f_land"].values, 50.0, rtol=1e-6)
        rain, c3, c4 = (pft[:, _IDX[n], 1, 2] for n in ("broadleaf_evergreen_tropical", "c3_grass", "c4_grass"))
        cleared = 50.0 * 0.2 / 0.9                               # 0.2 of the 0.9 that is not urban
        np.testing.assert_allclose(rain, [50.0, 30.0, 30.0 - cleared], atol=1e-5)
        np.testing.assert_allclose([c3, c4], [[0.0, 10.0, 10.0 + cleared / 2]] * 2, atol=1e-5)

        # Static groups carried through from the base.
        np.testing.assert_allclose(ds["f_lake"].values, 3.0)
        np.testing.assert_allclose(ds["f_glacier"].values, 1.0)
        assert ds["f_lake"].dims == ("year", "lat", "lon")     # broadcast over years
        np.testing.assert_allclose(ds["sand_pct"].values, 40.0)
        np.testing.assert_allclose(ds["organic_carbon_pct"].values, 5.0)
        np.testing.assert_allclose(ds["organic_matter_kg_m3"].values, 70.0)
        assert ds.sizes.get("month", 12) == 12
    finally:
        ds.close()
    with pytest.raises(ValueError, match="anchor year 2000"):
        build_luh2_transient_surfdata(base_nc, luh2_nc, static_nc, out_nc, anchor_year=2000)


def test_luh2_producer_cli_parser():
    from scripts.data.build_luh2_surfdata import build_arg_parser

    ap = build_arg_parser()
    args = ap.parse_args(
        ["--base-surfdata", "b.nc", "--luh2-states", "l.nc", "--luh2-static", "s.nc", "--anchor-year", "2000", "--out", "o.nc",
         "--year-start", "1850", "--year-end", "2014"])
    assert args.base_surfdata == "b.nc" and args.luh2_states == "l.nc" and args.luh2_static == "s.nc" and args.anchor_year == 2000
    assert args.year_start == 1850 and args.year_end == 2014
    with pytest.raises(SystemExit):
        ap.parse_args(["--luh2-states", "l.nc"])   # missing required --base-surfdata/--out


def _write_hyde_states(path, lat, lon, nyear=3):
    """A synthetic HYDE states NetCDF on the same grid (regrid = identity)."""
    import xarray as xr
    ny, nx = lat.size, lon.size
    data = {
        "cropland": (("time", "lat", "lon"), np.full((nyear, ny, nx), 20.0)),   # km²
        "pasture": (("time", "lat", "lon"), np.full((nyear, ny, nx), 10.0)),
        "rangeland": (("time", "lat", "lon"), np.full((nyear, ny, nx), 5.0)),
        "built_up": (("time", "lat", "lon"), np.full((nyear, ny, nx), 2.0)),
        "garea": (("lat", "lon"), np.full((ny, nx), 100.0)),                    # km²/cell
    }
    xr.Dataset(
        data,
        coords={"time": np.array([1900.0, 1950.0, 2000.0]), "lat": lat, "lon": lon},
    ).to_netcdf(path)


def test_build_anthropogenic_transient_surfdata_hyde(tmp_path):
    import xarray as xr
    from legoesm.land.surface_data.assemble import build_anthropogenic_transient_surfdata

    lat = np.linspace(-30.0, 30.0, 3)
    lon = np.linspace(0.0, 240.0, 4)
    base_nc = tmp_path / "base.nc"
    hyde_nc = tmp_path / "hyde.nc"
    out_nc = tmp_path / "transient_hyde.nc"
    _write_base_surfdata(base_nc, lat, lon)
    _write_hyde_states(hyde_nc, lat, lon, nyear=3)

    build_anthropogenic_transient_surfdata(
        str(base_nc), str(hyde_nc), str(out_nc), dataset="hyde")

    ds = xr.open_dataset(out_nc, decode_times=False)
    try:
        assert ds["pft_frac"].dims == ("year", "npft", "lat", "lon")
        assert ds.sizes["year"] == 3 and ds.sizes["npft"] == N_PFT_CLM5
        assert ds["year"].values.tolist() == [1900, 1950, 2000]
        pft = ds["pft_frac"].values                    # percent
        f_land = ds["f_land"].values                   # percent
        # Area conservation WITHIN the base land fraction: base f_land is 50%, so
        # every cell/year cover sums to 50% (the ocean/lake/glacier mask is
        # preserved, not overwritten to 100%), and f_land == the PFT sum.
        np.testing.assert_allclose(pft.sum(axis=1), 50.0, atol=1e-6)
        np.testing.assert_allclose(f_land, 50.0, atol=1e-6)
        # Grid-cell anthropogenic fractions are preserved through the overlay:
        # crop 20 km²/100 = 0.2 -> crop_c3 (base C4-crop frac 0); PNV puts nothing
        # on crop rows, so crop_c3 is exactly the crop fraction (20%).
        np.testing.assert_allclose(pft[:, _IDX["crop_c3"]], 20.0, atol=1e-6)
        np.testing.assert_allclose(pft[:, _IDX["crop_c4"]], 0.0, atol=1e-6)
        # bare_soil: PNV shape has no bare weight, so bare == urban (built_up 2%).
        np.testing.assert_allclose(pft[:, _IDX["bare_soil"]], 2.0, atol=1e-6)
        # Grass rows carry BOTH the pasture overlay AND the natural residual routed
        # by the PNV shape (base grass is part of PNV): natural budget
        # 0.5-0.2-0.15-0.02=0.13, PNV c3/c4-grass weight 10/50=0.2 -> 0.026, plus
        # pasture 0.15 split 0.5 -> 0.075; total 0.101 each (base C4 ratio 0.5).
        np.testing.assert_allclose(pft[:, _IDX["c3_grass"]], 10.1, atol=1e-6)
        np.testing.assert_allclose(pft[:, _IDX["c4_grass"]], 10.1, atol=1e-6)
    finally:
        ds.close()


def test_build_anthropogenic_transient_surfdata_unknown_dataset(tmp_path):
    from legoesm.land.surface_data.assemble import build_anthropogenic_transient_surfdata

    lat = np.linspace(-30.0, 30.0, 3)
    lon = np.linspace(0.0, 240.0, 4)
    base_nc = tmp_path / "base.nc"
    _write_base_surfdata(base_nc, lat, lon)
    with pytest.raises(ValueError, match="unknown dataset"):
        build_anthropogenic_transient_surfdata(
            str(base_nc), "x.nc", str(tmp_path / "o.nc"), dataset="bogus")


def test_anthropogenic_producer_cli_parser():
    from scripts.data.build_anthropogenic_surfdata import build_arg_parser

    ap = build_arg_parser()
    args = ap.parse_args(
        ["--base-surfdata", "b.nc", "--anthro", "a.nc", "--dataset", "hyde",
         "--out", "o.nc", "--year-start", "1850", "--year-end", "2016",
         "--crop-share", "0.6"])
    assert args.dataset == "hyde" and args.anthro == "a.nc"
    assert args.year_start == 1850 and args.crop_share == 0.6
    with pytest.raises(SystemExit):
        ap.parse_args(["--dataset", "nope", "--base-surfdata", "b.nc",
                       "--anthro", "a.nc", "--out", "o.nc"])   # bad dataset choice
