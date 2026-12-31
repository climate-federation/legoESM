"""Integration test for v1 surfdata assembly (CLM cover/PFT/LAI + HWSD soil).

Writes tiny synthetic CLM + HWSD-soil NetCDFs, runs build_v1_surfdata, and loads
the result through the runtime loader to confirm the full producer->consumer
chain works on the v1 (CLM + HWSD) composition.
"""

import numpy as np
import jax.numpy as jnp
import pytest

xr = pytest.importorskip("xarray")

from legoesm.land.boundary_data import surface_params_at_point
from legoesm.land.surface_data.assemble import add_organic_matter, build_v1_surfdata
from legoesm.grids.surfdata_schema import write_surfdata
from legoesm.land.surface_params import CLM5_PFT_NAMES, N_PFT_CLM5
from legoesm.land.global_surface_data import (
    get_surfdata_preset, load_global_surface_data, organic_matter_of_surfdata)
from legoesm.land.soil_grid import make_soil_grid, SoilGridConfig


def _write_clm(path, nlat=4, nlon=8):
    pct_nat_pft = np.zeros((15, nlat, nlon))
    be = CLM5_PFT_NAMES.index("broadleaf_evergreen_tropical")
    pct_nat_pft[be] = 100.0                         # all natural veg is BE-tropical
    natveg = np.full((nlat, nlon), 100.0)           # all land natural veg
    lai = np.zeros((12, 17, nlat, nlon)); lai[:, be] = 4.0
    latixy = np.broadcast_to(np.linspace(-80, 80, nlat)[:, None], (nlat, nlon)).copy()
    longxy = np.broadcast_to(np.linspace(0, 315, nlon)[None, :], (nlat, nlon)).copy()
    z = lambda: np.zeros((12, 17, nlat, nlon))
    zz = lambda: np.zeros((nlat, nlon))
    xr.Dataset({
        "PCT_NAT_PFT": (("natpft", "lsmlat", "lsmlon"), pct_nat_pft),
        "PCT_CFT": (("cft", "lsmlat", "lsmlon"), np.zeros((2, nlat, nlon))),
        "PCT_NATVEG": (("lsmlat", "lsmlon"), natveg),
        "PCT_CROP": (("lsmlat", "lsmlon"), zz()),
        "PCT_LAKE": (("lsmlat", "lsmlon"), zz()),
        "PCT_GLACIER": (("lsmlat", "lsmlon"), zz()),
        "LANDFRAC_PFT": (("lsmlat", "lsmlon"), np.ones((nlat, nlon))),  # all land
        "SOIL_COLOR": (("lsmlat", "lsmlon"), np.ones((nlat, nlon))),
        "MONTHLY_LAI": (("time", "lsmpft", "lsmlat", "lsmlon"), lai),
        "MONTHLY_SAI": (("time", "lsmpft", "lsmlat", "lsmlon"), z()),
        "MONTHLY_HEIGHT_TOP": (("time", "lsmpft", "lsmlat", "lsmlon"), z()),
        "MONTHLY_HEIGHT_BOT": (("time", "lsmpft", "lsmlat", "lsmlon"), z()),
        "LATIXY": (("lsmlat", "lsmlon"), latixy),
        "LONGXY": (("lsmlat", "lsmlon"), longxy),
    }).to_netcdf(path)


def _write_hwsd_soil(path, nlev=7, nlat=8, nlon=16, bulk=1300.0):
    lat = np.linspace(-85, 85, nlat); lon = np.linspace(0, 337.5, nlon)
    write_surfdata(
        path, lat=lat, lon=lon, soil_dz=np.full(nlev, 0.2),
        sand_pct=np.full((nlev, nlat, nlon), 40.0),
        clay_pct=np.full((nlev, nlat, nlon), 20.0),
        organic_carbon_pct=np.full((nlev, nlat, nlon), 5.0),
        organic_matter_kg_m3=np.full((nlev, nlat, nlon), 70.0),
        bulk_density=np.full((nlev, nlat, nlon), bulk),
    )


class _ToyGrid:
    def __init__(self, nlat=6, nlon=12):
        latc = np.linspace(-80, 80, nlat); lonc = np.linspace(0, 330, nlon)
        self.lat2d, self.lon2d = np.meshgrid(np.deg2rad(latc), np.deg2rad(lonc), indexing="ij")
        self.grid_area = jnp.asarray(np.full(nlat * nlon, 1e9), jnp.float32)
        self.ncol = nlat * nlon


def test_build_v1_and_load(tmp_path):
    clm = str(tmp_path / "clm.nc"); soil = str(tmp_path / "soil.nc")
    out = str(tmp_path / "v1.nc")
    _write_clm(clm)
    _write_hwsd_soil(soil, bulk=1300.0)
    build_v1_surfdata(clm, soil, out)

    grid = _ToyGrid()
    cfg = get_surfdata_preset("legoesm_surfdata")._replace(surf_path=out)
    gsd = load_global_surface_data(cfg, grid, soil_grid=make_soil_grid(SoilGridConfig()))

    assert gsd.pft_frac.shape == (1, grid.ncol, N_PFT_CLM5)        # CLM5 17-PFT axis
    assert gsd.lai_monthly.shape == (12, grid.ncol, N_PFT_CLM5)
    # HWSD soil came through (CLM had no bulk density): ~1300 kg/m3 everywhere
    assert jnp.allclose(gsd.bulk_density, 1300.0, rtol=1e-2)
    assert jnp.allclose(gsd.sand_frac, 0.40, atol=1e-2)            # 40% -> fraction
    # the density the soil file holds, not carbon times bulk density (112 kg/m3)
    np.testing.assert_allclose(gsd.organic, 70.0, rtol=1e-5)
    # land cells: PFT composition sums to 1 and BE-tropical dominates
    psum = jnp.sum(gsd.pft_frac[0], axis=-1)
    land = psum > 0.5
    assert jnp.allclose(psum[land], 1.0, atol=1e-4)
    be = CLM5_PFT_NAMES.index("broadleaf_evergreen_tropical")
    assert jnp.all(jnp.argmax(gsd.pft_frac[0][land], axis=-1) == be)


def test_files_with_the_old_label_read_the_same(tmp_path):
    """Until 2026-12-28 our files called the percent of organic carbon "organic", labelled organic matter in kg m-3"""
    def old(path):
        with xr.open_dataset(path) as ds:
            ds = ds.load().rename(organic_carbon_pct="organic").drop_vars("organic_matter_kg_m3")
        ds["organic"].attrs.update(units="kg m-3", long_name="soil organic matter density per layer")
        ds.to_netcdf(path.replace(".nc", "_old.nc"))
        return path.replace(".nc", "_old.nc")

    clm, soil, new = (str(tmp_path / f"{n}.nc") for n in ("clm", "soil", "v1"))
    _write_clm(clm)
    _write_hwsd_soil(soil)
    with pytest.raises(KeyError, match="organic_matter_kg_m3"):
        build_v1_surfdata(clm, old(soil), new)
    build_v1_surfdata(clm, soil, new)
    with xr.open_dataset(new) as ds:
        assert "organic" not in ds and ds["organic_carbon_pct"].attrs["units"] == "percent"
        np.testing.assert_allclose(ds["organic_carbon_pct"], 5.0, rtol=1e-6)
    files = new, old(new)
    cfg = get_surfdata_preset("legoesm_surfdata")
    a, b = (load_global_surface_data(cfg._replace(surf_path=f), _ToyGrid()) for f in files)
    np.testing.assert_allclose(a.organic, 70.0, rtol=1e-5)
    assert np.isnan(b.organic).all()        # an old file has no density: none is made up from its means
    np.testing.assert_array_equal(a.sand_frac, b.sand_frac)
    # ... for the soil's heat: on the file's own layers, nothing below them; an old or a missing file is refused
    ours = organic_matter_of_surfdata(files[0], _ToyGrid())
    np.testing.assert_allclose(ours["organic"][:, :-1], 70.0, rtol=1e-5)
    assert not ours["organic"][:, -1].any() and ours["organic"].shape[1] == len(ours["organic_bottom_m"])
    with xr.open_dataset(new) as ds:
        np.testing.assert_allclose(ours["organic_bottom_m"][:-1], np.cumsum(ds["soil_dz"].values), rtol=1e-6)
    with pytest.raises(ValueError, match="holds no organic_matter_kg_m3"):
        organic_matter_of_surfdata(files[1], _ToyGrid())
    with pytest.raises(FileNotFoundError, match="no surfdata file"):
        organic_matter_of_surfdata(str(tmp_path / "none.nc"), _ToyGrid())
    # ... and one that knows the soil of a cell but not its organic matter
    gap = str(tmp_path / "gap.nc")
    with xr.open_dataset(new) as ds:
        ds = ds.load()
        ds["organic_matter_kg_m3"][0, 3, 3] = np.nan
        ds.to_netcdf(gap)
    with pytest.raises(ValueError, match="no organic matter in 1 cells"):
        organic_matter_of_surfdata(gap, _ToyGrid())
    # the density can be added to the old file from the soil it was made of, and only from that
    added, other = str(tmp_path / "added.nc"), str(tmp_path / "other.nc")
    add_organic_matter(files[1], soil, added)
    with xr.open_dataset(added) as ds, xr.open_dataset(new) as ref:
        xr.testing.assert_allclose(ds, ref)
        assert set(ds) == set(ref) and ds["organic_matter_kg_m3"].attrs["units"] == "kg m-3"
    with pytest.raises(FileExistsError):
        add_organic_matter(files[1], soil, added)
    with pytest.raises(ValueError, match="already"):
        add_organic_matter(added, soil, str(tmp_path / "no.nc"))
    for v in ("sand_pct", "clay_pct", "organic_carbon_pct", "bulk_density", "soil_dz"):
        with xr.open_dataset(soil) as ds:
            ds.load().assign({v: ds[v] * 1.01}).to_netcdf(other)
        with pytest.raises(ValueError, match=f"not the soil .*{v}"):
            add_organic_matter(files[1], other, str(tmp_path / "no.nc"))
    with pytest.raises(KeyError, match="No variable named 'organic'"):    # never the percent as a density
        load_global_surface_data(cfg._replace(surf_path=files[1], organic_var="organic"), _ToyGrid())
    with pytest.raises(ValueError, match="carbon in percent"):
        load_global_surface_data(cfg._replace(surf_path=files[0], organic_var="organic_carbon_pct"), _ToyGrid())
    assert [surface_params_at_point(f, 10.0, 20.0).organic_carbon_pct for f in files] == pytest.approx([5.0, 5.0])
