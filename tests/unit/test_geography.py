"""Generic geography file (legoesm.grids.geography) + its generator
(scripts/data/make_geography.py) on the MPAS level-3 mesh."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from legoesm.grids import geography as geo
from legoesm.grids.topography import (
    TopographyConfig,
    bin_latlon_to_cells,
    grid_ownership,
    load_real_topography,
)
from tests._code_at_commit import arrays_at, assert_same_bits

_GEN = Path(__file__).resolve().parents[2] / "scripts" / "data" / "make_geography.py"
_spec = importlib.util.spec_from_file_location("make_geography", _GEN)
mg = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mg)


@pytest.fixture(autouse=True)
def _restore_precision():
    """The drivers built here set the global precision policy; restore it so
    later tests in the same worker do not inherit it."""
    from legoesm.core import precision
    pol, ovr = precision.get_policy(), precision.get_module_overrides()
    yield
    precision.set_policy(pol)
    precision.clear_module_overrides()
    for mod, roles in ovr.items():
        precision.set_module_override(mod, **{r: d for r, d in roles.items() if d is not None})


@pytest.fixture(scope="module")
def mesh():
    from legoesm.grids.voronoi import create_voronoi_mesh
    return create_voronoi_mesh(3)


def _write(ds, tmp_path, name):
    p = str(tmp_path / name)
    ds.to_netcdf(p)
    return p


def _gen(tmp_path, shape, **kw):
    return _write(mg.idealized(shape, **kw), tmp_path, f"{shape}.nc")


def _terrain(mesh, path, mode="binned", width=1):
    phis, f = geo.geography_terrain(mesh, path, mode, smoothing_passes=4,
                                    barrier_width_cells=width)
    return np.asarray(phis).ravel(), np.asarray(f).ravel()


def _ridge_lines():
    return [mg._meridian(0.0, -90.0, 90.0)]



def test_present_day_legacy_is_bitwise_the_topography_plus_mask_path(mesh, tmp_path):
    import xarray as xr
    rng = np.random.default_rng(0)
    # elevation: lon -180..180, lat DESCENDING (both reordered by the loader)
    lat_e = np.arange(89.5, -90.0, -1.0)
    lon_e = np.arange(-179.5, 180.0, 1.0)
    z = rng.normal(0.0, 2000.0, (lat_e.size, lon_e.size))
    e = xr.Dataset({"z": (("latitude", "longitude"), z, {"units": "m"})},
                   coords={"latitude": lat_e, "longitude": lon_e})
    # sftlf in PERCENT on its own 2-degree grid with NaN cells
    lat_m, lon_m = np.arange(-89.0, 90.0, 2.0), np.arange(1.0, 360.0, 2.0)
    m = rng.uniform(0.0, 100.0, (lat_m.size, lon_m.size)).astype(np.float32)
    m[::7, ::5] = np.nan
    s = xr.Dataset({"sftlf": (("lat", "lon"), m)}, coords={"lat": lat_m, "lon": lon_m})
    pe, pm = _write(e, tmp_path, "etopo.nc"), _write(s, tmp_path, "sftlf.nc")
    ref = load_real_topography(mesh, config=TopographyConfig(
        source="file", path=pe, smoothing_passes=4, land_mask_path=pm))
    pg = _write(mg.present_day(pe, pm), tmp_path, "present.nc")
    got = geo.geography_terrain(mesh, pg, "legacy", smoothing_passes=4)
    assert np.array_equal(np.asarray(got[0]), np.asarray(ref[0]))
    assert np.array_equal(np.asarray(got[1]), np.asarray(ref[1]))
    assert 0.0 < float(np.mean(np.asarray(ref[1]))) < 1.0   # a real coastline


def test_aquaplanet_has_no_land_and_no_terrain(mesh, tmp_path):
    phis, f = _terrain(mesh, _gen(tmp_path, "aquaplanet"))
    assert np.all(f == 0.0) and np.all(phis == 0.0)


def test_ridge_is_closed_at_elevation_zero_and_unbroken(mesh, tmp_path):
    phis, f = _terrain(mesh, _gen(tmp_path, "ridge", barrier_lon=0.0))
    closed = f == 1.0
    assert closed.sum() >= 18                       # pole to pole at ~8 deg cells
    assert set(np.unique(f)) == {0.0, 1.0}
    assert np.all(phis == 0.0)                      # land does not protrude
    owners = geo.barrier_owners(mesh, _ridge_lines())
    assert geo.barrier_gaps(mesh, owners) == 0
    assert np.array_equal(closed, geo.closed_barrier_cells(mesh, owners, 1))


@pytest.mark.parametrize("mode", ["binned", "binned_max"])
def test_barrier_cells_keep_elevation_zero_next_to_mountains(mesh, tmp_path, mode):
    ds = mg.idealized("ridge", barrier_lon=0.0)
    lon = ds["lon"].values
    near = (np.abs(((lon + 180.0) % 360.0) - 180.0) < 20.0)[None, :]
    ds["elevation"] = ds["elevation"].where(~near, 3000.0)   # mountains around it
    phis, f = _terrain(mesh, _write(ds, tmp_path, "ridge_mtn.nc"), mode)
    closed = geo.closed_barrier_cells(mesh, geo.barrier_owners(mesh, _ridge_lines()), 1)
    assert np.all(phis[closed] == 0.0) and np.all(f[closed] == 1.0)
    assert phis[~closed].max() > 0.0


def _closed_lats(mesh, f):
    return np.degrees(np.asarray(mesh.grid_lat)).ravel()[f == 1.0]


def test_drake_is_open_only_south_of_40s(mesh, tmp_path):
    _, f = _terrain(mesh, _gen(tmp_path, "drake", barrier_lon=0.0))
    lats = _closed_lats(mesh, f)
    assert lats.min() > -50.0 and lats.max() > 80.0


def test_eqpas_gap_is_open(mesh, tmp_path):
    _, f = _terrain(mesh, _gen(tmp_path, "eqpas", barrier_lon=0.0))
    lats = _closed_lats(mesh, f)
    assert not np.any(np.abs(lats) < 12.0)
    assert lats.min() < -80.0 and lats.max() > 80.0


@pytest.mark.parametrize("shape,lines", [
    ("ridge", [(-90.0, 90.0)]), ("drake", [(-40.0, 90.0)]),
    ("eqpas", [(-90.0, -20.0), (20.0, 90.0)])])
def test_every_face_the_barrier_crosses_has_a_closed_cell(mesh, tmp_path, monkeypatch,
                                                          shape, lines):
    """Watertightness measured: trace the barrier ~1000x finer than the check
    does; each change of owner is a face crossing, and one of its two cells
    must be closed."""
    _, f = _terrain(mesh, _gen(tmp_path, shape, barrier_lon=0.0))
    polys = [mg._meridian(0.0, a, b) for a, b in lines]
    monkeypatch.setattr(geo, "_DENSIFY_MAX_DEG", 1e-4)
    monkeypatch.setattr(geo, "_DENSIFY_CELL_FRACTION", 1e-4)
    for o in geo.barrier_owners(mesh, polys):
        a, b = o[:-1], o[1:]
        cross = a != b
        assert np.all((f[a[cross]] == 1.0) | (f[b[cross]] == 1.0))
        assert geo.barrier_gaps(mesh, [o]) == 0


def test_a_barrier_that_jumps_cells_is_refused(mesh, tmp_path, monkeypatch):
    ds = mg.idealized("ridge", barrier_lon=0.0).isel(vertex=[0, 90, 180])  # -90, 0, 90
    p = _write(ds, tmp_path, "ridge3.nc")
    _terrain(mesh, p)                                # dense points: accepted
    monkeypatch.setattr(geo, "_DENSIFY_MAX_DEG", 30.0)
    monkeypatch.setattr(geo, "_DENSIFY_CELL_FRACTION", 10.0)
    with pytest.raises(ValueError, match="non-neighbour cells"):
        _terrain(mesh, p)


def test_width_is_total_cells_and_odd(mesh):
    owners = geo.barrier_owners(mesh, _ridge_lines())
    one = geo.closed_barrier_cells(mesh, owners, 1)
    three = geo.closed_barrier_cells(mesh, owners, 3)
    assert np.all(three[one]) and three.sum() > 2 * one.sum()
    with pytest.raises(ValueError, match="odd"):
        geo.closed_barrier_cells(mesh, owners, 2)


def test_binned_refuses_descending_longitude(mesh, tmp_path):
    ds = mg.idealized("box", box=(10.0, 50.0, 20.0, 80.0)).isel(lon=slice(None, None, -1))
    with pytest.raises(ValueError, match="ascending"):
        _terrain(mesh, _write(ds, tmp_path, "box_desc.nc"), "binned")


def test_binned_box_land_fraction_is_the_area_binned_source(x64, mesh, tmp_path):
    ds = mg.idealized("box", box=(10.0, 50.0, 20.0, 80.0))
    _, f = _terrain(mesh, _write(ds, tmp_path, "box.nc"), "binned")
    want = bin_latlon_to_cells(ds["lat"].values, ds["lon"].values,
                               [ds["land_fraction"].values],
                               np.asarray(mesh.grid_lat), np.asarray(mesh.grid_lon),
                               **grid_ownership(mesh))[0]
    assert np.array_equal(f, want) and f.max() == 1.0


def test_grassland_where_the_file_has_no_land_map(x64, tmp_path):
    from legoesm.land.clm_surface_map import load_clm_surface, soil_color_albedo
    src = geo.geography_clm_surface(_gen(tmp_path, "aquaplanet"))
    m = load_clm_surface(src, np.array([0.0, 45.0]), np.array([10.0, 200.0]),
                         vg_air_entry_m=0.0)
    pft = np.asarray(m["pft_fractions"])
    assert np.all(pft[:, 13] == 1.0) and pft.sum() == 2.0   # VOTED G1: C3 grass
    assert np.all(np.asarray(m["lai"]) == 2.0)              # VOTED G2
    assert np.all(np.asarray(m["pct_sand"]) == 43.0)        # VOTED V6/G3: loam
    assert np.all(np.asarray(m["pct_clay"]) == 18.0)
    assert np.all(np.asarray(m["soil_albedo"]) == soil_color_albedo(np.array([15]))[0])


@pytest.mark.parametrize("edit,msg", [
    (lambda d: d.attrs.pop("legoesm_geography_version"), "version"),
    (lambda d: d.__setitem__("ice_sheet_thickness", d["elevation"] * 0), "not supported"),
    (lambda d: d.__setitem__("land_fraction", d["elevation"] * 0 + 50.0), r"not %"),
    (lambda d: d["elevation"].attrs.update(units="km"), "units"),
    (lambda d: d["elevation"].values.__setitem__((3, 4), np.nan), "finite"),
    (lambda d: d.__setitem__("PCT_SAND", d["elevation"] * 0 + 40.0), "PCT_NAT_PFT"),
])
def test_open_geography_refuses(tmp_path, edit, msg):
    ds = mg.idealized("aquaplanet")
    edit(ds)
    with pytest.raises(ValueError, match=msg):
        geo.open_geography(_write(ds, tmp_path, "bad.nc"))


def test_generator_cli_writes_a_valid_file(tmp_path):
    out = str(tmp_path / "d.nc")
    assert mg.main(["drake", "--barrier-lon", "30", "-o", out]) == 0
    ds = geo.open_geography(out)
    assert len(geo.barrier_polylines(ds)) == 1
    ds.close()
    with pytest.raises(ValueError, match="barrier-lon"):
        mg.idealized("ridge")


def _mpas_cfg(path, **kw):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    return ExperimentConfig(
        grid=GridConfig(grid_type="mpas", resolution=3, nlev=8, vertical_coord="hybrid"),
        dycore=DycoreConfig(discretization="mpas", dt=300.0), days=1,
        dataset="analytical", radiation="gray",
        **{"topography": "flat", "geography": path, "geography_regrid": "binned", **kw})


def test_driver_terrain_is_the_geography_terrain(mesh, tmp_path):
    from legoesm.driver.model_driver import ModelDriver
    p = _gen(tmp_path, "ridge", barrier_lon=0.0)
    d = ModelDriver(_mpas_cfg(p), output_dir=str(tmp_path / "run"))
    got = np.asarray(d.static_land_fraction()).ravel()
    _, want = geo.geography_terrain(d.grid, p, "binned", smoothing_passes=4)
    assert np.array_equal(got, np.asarray(want).ravel())
    assert np.asarray(want).max() == 1.0


@pytest.mark.parametrize("shape,cc_kw", [
    ("ridge", dict(land_mode="slab")),
    ("aquaplanet", dict(land_mode="slab")),
    ("ridge", dict(land_mode="multilayer", land_param_source="clm")),
    ("ridge", dict(land_mode="slab", atm_owns_surface=True)),
    ("ridge", dict(land_mode="slab", use_pft=True, land_param_source="clm")),
])
def test_coupled_refuses_geography_with_its_own_land_tile(tmp_path, monkeypatch,
                                                          shape, cc_kw):
    """No coupler land tile on a geography (it would ignore the geography's
    land map, and on an all-ocean mask invent continents) -- refused before
    the coupler reads any reference land data."""
    import legoesm.land.clm_surface_map as csm
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver

    def no_reference_data(*a, **k):
        raise AssertionError("coupler read reference CLM data")

    monkeypatch.setattr(csm, "download_clm_surfdata", no_reference_data)
    cfg = _mpas_cfg(_gen(tmp_path, shape, barrier_lon=0.0 if shape == "ridge" else None))
    d = CoupledESMDriver(cfg, CoupledConfig(f_land_mode="analytical", **cc_kw),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="coupler's own land tile"):
        d.setup()


def test_geography_has_land(tmp_path):
    assert not geo.geography_has_land(_gen(tmp_path, "aquaplanet"))
    assert geo.geography_has_land(_gen(tmp_path, "ridge", barrier_lon=0.0))
    assert geo.geography_has_land(_gen(tmp_path, "box", box=(-30.0, 30.0, 60.0, 150.0)))
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    ds["land_fraction"] = ds["elevation"] * 0.0     # explicit: all ocean
    assert not geo.geography_has_land(_write(ds, tmp_path, "zero_lf.nc"))


def test_coupled_refuses_a_land_model_on_an_all_ocean_geography(tmp_path):
    """An all-ocean geography runs no land model (the handback needs none);
    one asked for would build no soil column -- refused at setup."""
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "aquaplanet"), use_multilayer_land=True),
                         CoupledConfig(f_land_mode="analytical", land_mode="none",
                                       atm_owns_surface=True),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="use_multilayer_land=False"):
        d.setup()


def test_coupled_refuses_atm_owned_geography_land_without_a_land_model(tmp_path):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    cfg = _mpas_cfg(_gen(tmp_path, "ridge", barrier_lon=0.0))
    d = CoupledESMDriver(cfg, CoupledConfig(f_land_mode="analytical", land_mode="none",
                                            atm_owns_surface=True),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="runs no land model"):
        d.setup()


def test_present_day_refuses_non_metre_elevation(tmp_path):
    import xarray as xr
    lat, lon = np.arange(-89.5, 90.0, 1.0), np.arange(0.5, 360.0, 1.0)
    z = xr.Dataset({"z": (("lat", "lon"), np.zeros((lat.size, lon.size)),
                          {"units": "m**2 s**-2"})}, coords={"lat": lat, "lon": lon})
    m = xr.Dataset({"sftlf": (("lat", "lon"), np.zeros((lat.size, lon.size)))},
                   coords={"lat": lat, "lon": lon})
    with pytest.raises(ValueError, match="not metres"):
        mg.present_day(_write(z, tmp_path, "z.nc"), _write(m, tmp_path, "m.nc"))


def test_duo_column_lane_rebuilds_terrain_from_a_geography():
    from types import SimpleNamespace

    from legoesm.driver.model_driver import ModelDriver
    called = []
    stub = SimpleNamespace(config=_mpas_cfg("g.nc")._replace(ic="era5", ic_path=""),
                           _fv3_duo_column_terrain=lambda: called.append(1))
    with pytest.raises(ValueError, match="needs ic_path"):
        ModelDriver._fv3_duo_column_init_state(stub)
    assert called == [1]


def test_duo_column_factory_refuses_geography_without_era5_ic():
    from types import SimpleNamespace

    from legoesm.driver.component_factory import _create_fv3_duo_column_model
    with pytest.raises(ValueError, match="geography='g.nc'"):
        _create_fv3_duo_column_model(_mpas_cfg("g.nc"), SimpleNamespace(nlev=10),
                                     "hydrostatic")


@pytest.mark.parametrize("kw,msg", [
    (dict(geography_regrid=""), "geography_regrid"),
    (dict(topography="etopo.nc"), "replaces topography"),
    (dict(land_mask_path="m.nc"), "replaces land_mask_path"),
    (dict(surfdata_path="s.nc"), "replaces surfdata_path"),
    (dict(clm_surfdata_path="c.nc"), "replaces clm_surfdata_path"),
    (dict(geography_barrier_width_cells=2), "odd"),
])
def test_validate_refuses_geography_clashes(kw, msg):
    with pytest.raises(ValueError, match=msg):
        _mpas_cfg("g.nc", **kw).validate_strict()


def test_validate_refuses_geography_knobs_without_geography():
    with pytest.raises(ValueError, match="need geography"):
        _mpas_cfg("g.nc")._replace(geography="").validate_strict()


def test_ocean_depth_is_the_binned_sea_depth_clipped(mesh, tmp_path):
    p = _gen(tmp_path, "box", box=(-30.0, 30.0, 60.0, 150.0))
    d = geo.geography_ocean_depth(mesh, p, H_min=10.0, H_max=5500.0)
    _, f = _terrain(mesh, p)
    def near(a, b):   # an area-weighted mean of a constant, to rounding
        return np.allclose(a, b, rtol=1e-12, atol=0.0)
    assert near(d[f == 0.0], 5200.0)              # all-sea cells: the file depth
    assert np.all(d[f == 1.0] == 10.0)            # no sea source point: H_min
    coast = (f > 0.0) & (f < 1.0)
    assert coast.any() and near(d[coast], 5200.0)  # mean over sea points only
    assert np.all(geo.geography_ocean_depth(mesh, p, H_min=10.0, H_max=4000.0)
                  == np.where(f == 1.0, 10.0, 4000.0))


def _basin_of(nb, wet, seed):
    seen = np.zeros(wet.size, dtype=bool)
    seen[seed] = True
    front = [seed]
    while front:
        c = np.asarray(front)
        n = nb[:, c].ravel()
        n = np.unique(n[n >= 0])
        n = n[wet[n] & ~seen[n]]
        seen[n] = True
        front = list(n)
    return seen


@pytest.mark.parametrize("grid_kind", ["latlon", "mpas"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_two_wiggly_pole_to_pole_barriers_split_the_ocean(mesh, grid_kind, seed):
    """No wet-to-wet face path crosses a closed barrier: two random wiggly
    pole-to-pole barriers (vertices 2.5 deg apart, so arcs cut cell corners
    between densified points) leave the two sides in different basins."""
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.topography import neighbour_table
    g = create_latlon_grid(45, 90) if grid_kind == "latlon" else mesh
    rng = np.random.default_rng(seed)
    lat = np.linspace(-90.0, 90.0, 73)
    lines = []
    for c in (0.0, 180.0):
        lon = c + np.cumsum(rng.normal(0.0, 1.5, lat.size))
        lon[0], lon[-1] = lon[1], lon[-2]   # a pole has no longitude of its own
        lines.append((lat, lon))
    owners = geo.barrier_owners(g, lines)
    if grid_kind == "mpas":
        assert geo.barrier_gaps(g, owners) == 0
    # on the 4-neighbour lat-lon grid an arc through a cell corner gives a
    # diagonal owner step, which barrier_gaps refuses (conservatively: a
    # corner-connected wall still blocks face fluxes); the split must hold
    wet = ~geo.closed_barrier_cells(g, owners, 1)
    nb = neighbour_table(g)[0]
    clat = np.asarray(g.grid_lat).ravel()
    clon = np.mod(np.asarray(g.grid_lon).ravel(), 2.0 * np.pi)
    def wet_cell(lon_deg):
        d = np.where(wet, np.abs(clat) + np.abs(clon - np.deg2rad(lon_deg)), np.inf)
        return int(np.argmin(d))
    east = _basin_of(nb, wet, wet_cell(90.0))
    assert not east[wet_cell(270.0)]


def test_land_tile_stamps_the_geography_file(tmp_path):
    """The soil-hydraulics stamp (land IC conversion) hashes the geography
    FILE; the in-memory land map it builds has no path to hash."""
    from legoesm.driver.config import ExperimentConfig
    from legoesm.driver.model_driver import build_multilayer_land_tile
    from legoesm.land.restart import HYDRAULICS_SOURCE_CLM_MAP, soil_hydraulics_stamp
    p = _gen(tmp_path, "aquaplanet")
    # simple_seb: the two-leaf canopy needs the harmonized surfdata, which a
    # geography does not carry in this PR
    tile = build_multilayer_land_tile(
        ExperimentConfig(geography=p, land_surface_scheme="simple_seb"),
        np.zeros(2), np.zeros(2), None)
    assert tile["surfdata_file"] == p
    st = soil_hydraulics_stamp(tile["cfg"].hydraulics.retention_curve,
                               HYDRAULICS_SOURCE_CLM_MAP, tile["surfdata_file"])
    assert st["parameter_file"] == "aquaplanet.nc"


def test_ocean_depth_skips_below_sea_level_land(mesh, tmp_path):
    """A land point below sea level (land_fraction 1) does not deepen the
    ocean: same depth as with that point at elevation 0."""
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    el = ds["elevation"].values
    rng = np.random.default_rng(0)
    pts = rng.choice(np.flatnonzero(el.ravel() < 0.0), 2000, replace=False)
    lf = (el > 0.0).astype(float)
    lf.ravel()[pts] = 1.0
    dep = ds.copy(deep=True)
    dep["elevation"].values.ravel()[pts] = -9000.0
    dep["land_fraction"] = (("lat", "lon"), lf)
    flat = ds.copy(deep=True)
    flat["elevation"].values.ravel()[pts] = 0.0
    kw = dict(H_min=10.0, H_max=1e5)
    d_dep = geo.geography_ocean_depth(mesh, _write(dep, tmp_path, "dep.nc"), **kw)
    d_flat = geo.geography_ocean_depth(mesh, _write(flat, tmp_path, "flat.nc"), **kw)
    assert np.array_equal(d_dep, d_flat)
    del dep["land_fraction"]     # control: without the mask the points do deepen it
    assert np.any(geo.geography_ocean_depth(mesh, _write(dep, tmp_path, "d2.nc"), **kw)
                  > d_flat)


def test_ocean_depth_refuses_land_fraction_off_the_elevation_grid(mesh, tmp_path):
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    ds["land_fraction"] = (("lat_lf", "lon_lf"), np.zeros((4, 8)))
    ds = ds.assign_coords(lat_lf=np.linspace(-67.5, 67.5, 4), lon_lf=np.arange(8) * 45.0)
    with pytest.raises(ValueError, match="on the elevation grid"):
        geo.geography_ocean_depth(mesh, _write(ds, tmp_path, "g.nc"), H_min=10.0, H_max=5500.0)


@pytest.mark.parametrize("axes", ["lon180", "lat_desc"])
def test_ocean_depth_refuses_axes_the_terrain_would_reorder(mesh, tmp_path, axes):
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    if axes == "lon180":
        ds = ds.assign_coords(lon=(ds["lon"] + 180.0) % 360.0 - 180.0).sortby("lon")
    else:
        ds = ds.isel(lat=slice(None, None, -1))
    with pytest.raises(ValueError, match="ocean depth needs ascending"):
        geo.geography_ocean_depth(mesh, _write(ds, tmp_path, "g.nc"),
                                  H_min=10.0, H_max=5500.0)


def test_snap_partial_cells_is_the_omip_inline_recipe():
    """The shared snap is the inline OMIP code it replaced, bitwise."""
    import jax.numpy as jnp
    from legoesm.ocean.bathymetry import snap_partial_cells
    from legoesm.ocean.vertical import create_ocean_z_star
    z = create_ocean_z_star(20, H_max=5500.0)
    H = jnp.asarray(np.random.default_rng(0).uniform(-100.0, 5500.0, 4000))
    abs_z_half = jnp.abs(z.z_half_ref)
    n_above = jnp.sum(abs_z_half[None, :] < H[:, None], axis=1)
    bl = jnp.clip(n_above - 1, 0, z.n_levels - 1)
    frac = (H - abs_z_half[bl]) / jnp.maximum(z.dz_ref[bl], 1e-10)
    up, lo = abs_z_half[bl], abs_z_half[jnp.minimum(bl + 1, z.n_levels)]
    want = jnp.where((frac < 0.30) & (frac > 0) & (H > 0),
                     jnp.where(H - up < lo - H, up, lo), H)
    want = jnp.where(want <= 0, 0.0, want)
    got = snap_partial_cells(H, z)
    assert np.array_equal(np.asarray(got), np.asarray(want))
    assert int(np.sum(np.asarray(got) != np.asarray(jnp.maximum(H, 0.0)))) > 100


def test_coupled_mpas_ocean_reads_the_geography(tmp_path):
    from legoesm.core import precision
    precision.set_policy(precision.PrecisionPolicy.fp64())  # reference levels match the driver's
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    from legoesm.ocean.vertical import OceanPartialCellCoordinate, create_ocean_z_star
    cc = CoupledConfig(f_land_mode="analytical", land_mode="none", ocean_mode="dynamic",
                       ocean_H_max_m=5500.0)
    z = create_ocean_z_star(cc.ocean_nlev, H_max=cc.ocean_H_max_m)
    top = float(np.abs(np.asarray(z.z_half_ref))[-2])        # an interface
    D = top + 0.1 * float(np.asarray(z.dz_ref)[-1])          # 10% into the last level
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    ds["elevation"] = ds["elevation"].where(ds["elevation"] >= 0.0, -D)
    d = CoupledESMDriver(_mpas_cfg(_write(ds, tmp_path, "box_snap.nc"),
                                  precision="fp64"), cc,
                         output_dir=str(tmp_path / "run"))
    d._atm.setup()     # atmosphere + ocean only: this box has land and no
    d._init_ocean()    # land model, which the coupler refuses
    f = np.asarray(d._atm._f_land).ravel()
    wet = np.asarray(d._ocean_land_mask)
    assert np.array_equal(wet, (f < 1.0).astype(wet.dtype)) and 0 < wet.sum() < wet.size
    H = np.asarray(d._ocean_state.H_bathy.data)
    assert np.allclose(H[wet > 0.5], top, rtol=1e-12, atol=0.0)   # snapped up to it
    assert np.all(H[wet < 0.5] == 0.0)
    assert isinstance(d._ocean_z_coord, OceanPartialCellCoordinate)
    assert d._ocean_model.z_coord is d._ocean_z_coord   # model rebuilt on it


@pytest.mark.parametrize("shape,kw", [("box", dict(box=(-30.0, 30.0, 60.0, 150.0))),
                                      ("aquaplanet", {})])
def test_partitioned_mpas_ocean_refuses_a_geography(tmp_path, monkeypatch, shape, kw):
    """Dry->wet flux routing and the wet-cell checks are rank-local; a
    multi-rank MPAS ocean (the atmosphere's Voronoi MPI layout) under any
    geography is refused."""
    from types import SimpleNamespace

    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    orig = CoupledESMDriver._init_ocean

    def partitioned(self):
        self._atm._voronoi_layout = SimpleNamespace()
        return orig(self)

    monkeypatch.setattr(CoupledESMDriver, "_init_ocean", partitioned)
    cc = CoupledConfig(f_land_mode="analytical", land_mode="none", ocean_mode="dynamic")
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, shape, **kw)),
                         cc, output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="partitioned"):
        d.setup()


def test_coupled_latlon_dynamic_ocean_refuses_a_geography(tmp_path):
    from legoesm.driver.config import DycoreConfig, ExperimentConfig, GridConfig
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    cfg = ExperimentConfig(
        grid=GridConfig(grid_type="latlon", resolution=16, nlev=8),
        dycore=DycoreConfig(discretization="latlon_cgrid", dt=300.0),
        days=1, dataset="analytical", radiation="gray", topography="flat",
        geography=_gen(tmp_path, "aquaplanet"), geography_regrid="binned")
    d = CoupledESMDriver(cfg, CoupledConfig(f_land_mode="analytical", land_mode="none",
                                            ocean_mode="dynamic"),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="lat-lon/tripole dynamic ocean"):
        d.setup()


def test_coupled_mpas_ocean_on_its_own_mesh_refuses_a_geography(tmp_path):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    from legoesm.grids.voronoi import create_voronoi_mesh
    p = _gen(tmp_path, "box", box=(-30.0, 30.0, 60.0, 150.0))
    d = CoupledESMDriver(_mpas_cfg(p), CoupledConfig(
        f_land_mode="analytical", land_mode="none", ocean_mode="dynamic"),
        output_dir=str(tmp_path / "run"), ocean_grid=create_voronoi_mesh(3))
    with pytest.raises(ValueError, match="on its own mesh"):
        d.setup()


def test_coupled_geography_land_without_a_land_model_is_refused(tmp_path):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "box", box=(-30.0, 30.0, 60.0, 150.0))),
                         CoupledConfig(f_land_mode="analytical", land_mode="none"),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="no land model runs on it"):
        d.setup()


@pytest.mark.parametrize("mode", ["zero", "from_ocean"])
def test_coupled_geography_needs_the_atmosphere_land_fraction(tmp_path, mode):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "box", box=(-30.0, 30.0, 60.0, 150.0))),
                         CoupledConfig(f_land_mode=mode, land_mode="none",
                                       ocean_mode="dynamic"),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="needs f_land_mode='analytical'"):
        d.setup()


def test_land_surfdata_is_uniform_grass_or_none(mesh, tmp_path):
    from legoesm.land.global_surface_data import (
        get_surfdata_preset, load_global_surface_data)
    sd = geo.geography_land_surfdata(_gen(tmp_path, "aquaplanet"))
    g = load_global_surface_data(get_surfdata_preset("legoesm_surfdata"), mesh,
                                 surf_ds=sd, landuse_ds=sd, veg_ds=sd)
    pft = np.asarray(g.pft_frac)
    assert np.allclose(pft[..., 13], 1.0) and np.allclose(pft.sum(-1), 1.0)
    assert np.allclose(np.asarray(g.lai_monthly)[..., 13], 2.0)
    assert np.allclose(np.asarray(g.htop_monthly)[..., 13], 0.5)
    own = _write(mg.idealized("aquaplanet").assign(
        PCT_NAT_PFT=(("natpft", "lsmlat", "lsmlon"), np.zeros((15, 1, 1)))),
        tmp_path, "own.nc")
    assert geo.geography_land_surfdata(own) is None


def test_atmosphere_canopy_land_tile_on_a_geography(mesh, tmp_path):
    from legoesm.driver.model_driver import build_multilayer_land_tile
    cfg = _mpas_cfg(_gen(tmp_path, "box", box=(-30.0, 30.0, 60.0, 150.0)),
                    use_multilayer_land=True, land_surface_scheme="two_leaf")
    lat = np.asarray(mesh.latCell); lon = np.asarray(mesh.lonCell)
    tile = build_multilayer_land_tile(cfg, lat, lon, mesh)
    assert np.allclose(np.asarray(tile["params"].hc), 0.5)
    assert tile["params_update_factory"] is not None


def test_qobs_profile_is_the_ape_formula():
    from legoesm.forcing.analytical import qobs_sst_C
    lat = np.array([-90.0, -60.0, -59.0, -30.0, 0.0, 30.0, 59.0, 60.0, 90.0])
    t = qobs_sst_C(lat)
    assert t[4] == 27.0 and np.all(t[[0, 1, 7, 8]] == 0.0)
    assert np.allclose(t, t[::-1], rtol=0, atol=1e-12)       # symmetric
    s2 = np.sin(np.radians(45.0)) ** 2                          # 3*30/2 = 45 deg
    assert np.isclose(t[3], 27.0 * (1.0 - 0.5 * (s2 + s2 * s2)), rtol=1e-14)
    assert 0.0 < t[2] < 0.05                                     # continuous at 60 (0.028 at 59)


def test_mpas_rest_state_takes_a_per_cell_surface_temperature(mesh):
    import jax.numpy as jnp
    from legoesm.ocean.init_mpas import _SCALE_DEPTH, rest_state_mpas_ocean
    from legoesm.ocean.vertical import create_ocean_z_star
    z = create_ocean_z_star(10, H_max=5500.0)
    scalar = rest_state_mpas_ocean(mesh, z, T_water_init_C=8.85)   # not fp32-exact
    want = 2.0 + (8.85 - 2.0) * jnp.exp(z.z_full_ref / _SCALE_DEPTH)  # the old formula
    assert np.array_equal(np.asarray(scalar.T.data),
                          np.broadcast_to(np.asarray(want), scalar.T.data.shape))
    ts = np.linspace(0.0, 27.0, mesh.nCells)
    col = rest_state_mpas_ocean(mesh, z, T_water_init_C=ts)
    T = np.asarray(col.T.data)
    assert np.allclose(T[:, 0], 2.0 + (ts - 2.0) * np.exp(float(z.z_full_ref[0]) / _SCALE_DEPTH),
                       rtol=1e-6, atol=0.0)   # float32 ocean storage
    assert T.shape == (mesh.nCells, 10)


def test_coupled_mpas_ocean_starts_from_qobs(tmp_path):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    from legoesm.forcing.analytical import qobs_sst_C
    from legoesm.ocean.init_mpas import _SCALE_DEPTH
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "aquaplanet")), CoupledConfig(
        f_land_mode="analytical", land_mode="none", ocean_mode="dynamic",
        ocean_ic="qobs"), output_dir=str(tmp_path / "run"))
    d.setup()
    lat = np.degrees(np.asarray(d._ocean_grid.latCell))
    z0 = float(d._ocean_z_coord.z_full_ref[0])
    sst = qobs_sst_C(lat)
    t_deep = np.minimum(2.0, sst)                 # polar columns start neutral
    want = t_deep + (sst - t_deep) * np.exp(z0 / _SCALE_DEPTH)
    T = np.asarray(d._ocean_state.T.data)
    polar = np.abs(lat) > 55.0
    assert polar.any() and np.all(np.diff(T[polar], axis=1) <= 1e-6)  # no warm water under cold
    assert np.allclose(np.asarray(d._ocean_state.T.data)[:, 0], want, rtol=1e-6, atol=1e-5)  # float32
    from legoesm import constants
    sst_atm = np.asarray(d._atm.get_sst_sic(0.0)[0]).ravel()     # what the atmosphere reads
    assert np.allclose(sst_atm, np.asarray(d._ocean_surface_KuvC()[0]).ravel(), rtol=0, atol=1e-5)
    assert np.allclose(sst_atm - constants.T_freeze, want, rtol=1e-6, atol=1e-4)


def test_coupled_mpas_ocean_refuses_an_unwired_start(tmp_path):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "aquaplanet")), CoupledConfig(
        f_land_mode="analytical", land_mode="none", ocean_mode="dynamic",
        ocean_ic="woa"), output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match="must be 'rest', 'qobs' or 'deepmip_eocene'"):
        d.setup()


def _mpas_ocean_driver(tmp_path, **cc):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    return CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "aquaplanet")), CoupledConfig(
        f_land_mode="analytical", land_mode="none", ocean_mode="dynamic",
        ocean_ic="qobs", **cc), output_dir=str(tmp_path / "run"))


def test_coupled_mpas_ocean_tke_is_the_omip_production_card(tmp_path):
    from scripts.run.run_omip_core2 import build_tripole_vmix_config
    d = _mpas_ocean_driver(tmp_path, ocean_vertical_mixing="tke")
    d.setup()
    # the OMIP MPAS production flags (--mpas-vmix tke --tke-surface-bc
    # nemo_dirichlet --tke-mxl-choice 3 --tke-prognostic
    # --tke-kappa-convention veros_sqrte), built through the OMIP path, no iwm
    want = build_tripole_vmix_config(
        "tke", tke_surface_bc="nemo_dirichlet", tke_mxl_choice=3,
        tke_prognostic=True, tke_kappa_convention="veros_sqrte")
    assert d._ocean_model.config.physics.vertical_mixing == want
    # nothing else of the recipe's vertical-mixing block is lost (the KPP block
    # it replaces carries only defaults)
    from legoesm.ocean.fidelity.nemo_match_recipe import nemo_match_mpas_model_config
    base = nemo_match_mpas_model_config().physics.vertical_mixing
    assert want._replace(scheme=base.scheme, tke=base.tke) == base
    # the closure environment the OMIP MPAS TKE build runs: molecular
    # backgrounds (the model ADDS A_v/K_v to the TKE profiles) and no preset
    # convective mixer (the recipe's K_conv=1 enhanced diffusion)
    from legoesm import constants
    mc = d._ocean_model.config
    assert mc.A_v == constants.nu_ocean_molecular and mc.K_v == 1.0e-10
    assert mc.physics.convection.scheme == "none"
    tke = d._ocean_state.tke
    assert tke is not None and tke.data.shape == (d._ocean_grid.nCells, 19)
    assert float(np.max(np.asarray(tke.data))) > 0.0


def test_coupled_mpas_ocean_default_closure_stays_kpp(tmp_path):
    from legoesm.ocean.fidelity.nemo_match_recipe import nemo_match_mpas_model_config
    d = _mpas_ocean_driver(tmp_path)
    d.setup()
    assert d._ocean_model.config.physics.vertical_mixing.scheme == "kpp"
    assert d._ocean_state.tke is None
    rec = nemo_match_mpas_model_config()     # KPP keeps the recipe environment
    mc = d._ocean_model.config
    assert (mc.A_v, mc.K_v, mc.physics.convection) == (
        rec.A_v, rec.K_v, rec.physics.convection)


def test_coupled_mpas_ocean_tke_carry_survives_a_checkpoint(tmp_path):
    import jax.numpy as jnp
    d = _mpas_ocean_driver(tmp_path, ocean_vertical_mixing="tke")
    d.setup()
    seed = np.asarray(d._ocean_state.tke.data)
    marked = (1.0e-6 * (1.0 + np.arange(seed.size))).reshape(seed.shape).astype(seed.dtype)
    d._ocean_state = d._ocean_state._replace(
        tke=d._ocean_state.tke.replace(data=jnp.asarray(marked)))
    np.savez(tmp_path / "coupled_day_0001.npz", **d.coupled_checkpoint_arrays())
    (tmp_path / "r").mkdir()
    r = _mpas_ocean_driver(tmp_path / "r", ocean_vertical_mixing="tke")
    r.setup()
    assert not np.allclose(np.asarray(r._ocean_state.tke.data), marked)
    r.load_coupled_checkpoint(1.0, checkpoint_dir=tmp_path)
    assert np.array_equal(np.asarray(r._ocean_state.tke.data), marked)
    # a KPP checkpoint (no TKE carry) does not restore into a TKE run
    (tmp_path / "k").mkdir()
    k = _mpas_ocean_driver(tmp_path / "k")
    k.setup()
    (tmp_path / "kc").mkdir()
    np.savez(tmp_path / "kc" / "coupled_day_0001.npz", **k.coupled_checkpoint_arrays())
    with pytest.raises(ValueError):
        r.load_coupled_checkpoint(1.0, checkpoint_dir=tmp_path / "kc")


@pytest.mark.parametrize("cc, match", [
    (dict(ocean_vertical_mixing="epbl"), "unknown ocean_vertical_mixing scheme"),
    (dict(ocean_vertical_mixing="tke", ocean_mode="slab", ocean_ic="rest"),
     "MPAS dynamic ocean only"),
])
def test_coupled_ocean_vertical_mixing_refusals(tmp_path, cc, match):
    from legoesm.driver.coupled_config import CoupledConfig
    from legoesm.driver.coupled_esm_driver import CoupledESMDriver
    base = dict(f_land_mode="analytical", land_mode="none", ocean_mode="dynamic",
                ocean_ic="qobs")
    d = CoupledESMDriver(_mpas_cfg(_gen(tmp_path, "aquaplanet")),
                         CoupledConfig(**{**base, **cc}),
                         output_dir=str(tmp_path / "run"))
    with pytest.raises(ValueError, match=match):
        d.setup()


def test_coupled_mpas_ocean_tke_steps_and_feels_the_wind(tmp_path):
    """The seeded carry is advanced by the step, the coupled stress reaches
    the TKE surface condition, and the forcing carries the ice field the
    card's eice=3 needs (the step fails fast without it)."""
    import jax.numpy as jnp
    from legoesm.ocean.state import OceanSurfaceForcing
    d = _mpas_ocean_driver(tmp_path, ocean_vertical_mixing="tke")
    d.setup()
    z = jnp.zeros(d._ocean_grid.nCells)
    ice = d._ocean_ice_concentration(z)
    assert ice.shape == z.shape and float(jnp.max(ice)) <= 1.0

    def top_tke(tau):
        sf = OceanSurfaceForcing(sw_down=z, q_net=z, tau_x=z + tau, tau_y=z,
                                 ice_concentration=ice)
        s = d._ocean_step(d._ocean_state, 300.0, surface_forcing=sf)
        return np.asarray(s.tke.data)[:, 0]

    seed = np.asarray(d._ocean_state.tke.data)[:, 0]
    calm, windy = top_tke(0.0), top_tke(0.1)
    assert not np.allclose(calm, seed)
    assert np.mean(windy) > np.mean(calm)
    with pytest.raises(ValueError, match="ice_concentration"):
        d._ocean_step(d._ocean_state, 300.0, surface_forcing=OceanSurfaceForcing(
            sw_down=z, q_net=z, tau_x=z + 0.1, tau_y=z))


def test_coupled_ocean_forcing_carries_the_ice_concentration(tmp_path):
    """Both coupled forcing assemblies hand the ocean the sea-ice fraction
    (the TKE card's eice=3 refuses to step without it)."""
    import jax.numpy as jnp
    from legoesm.coupler.coupler import OwnedOceanExchange
    d = _mpas_ocean_driver(tmp_path, ocean_vertical_mixing="tke")
    d.setup()
    z = jnp.zeros(d._ocean_grid.nCells)
    d._owned_to_ocean = OwnedOceanExchange(*([z] * 5))
    d._atm._carry_aux = {k: z for k in (
        "seg_evap_ow", "seg_lhflx_ow", "seg_ow_lw_net", "seg_ow_sw_net",
        "seg_precip_ice", "seg_precip_ow", "seg_runoff_land", "seg_shflx_ow",
        "seg_taux_ow", "seg_tauy_ow", "held_sw_net_sfc", "held_lw_net_sfc",
        "seg_precip", "seg_precip_frozen")}
    ice = d._sfc_state.ice
    shp = ice.concentration.data.shape
    ncat = shp[-1] if "category" in tuple(ice.concentration.dims) else 1
    conc = (0.5 * (1.0 + jnp.sin(jnp.arange(int(np.prod(shp)))))).reshape(shp) / ncat
    conc = conc.astype(ice.concentration.data.dtype)
    d._sfc_state = d._sfc_state._replace(
        ice=ice._replace(concentration=ice.concentration.replace(data=conc)))
    want = conc.sum(axis=-1) if ncat > 1 else conc
    for sf, _ in (d._assemble_owned_ocean_forcing(),
                  d._assemble_ocean_forcing(d._build_atm_forcing(0.0))):
        np.testing.assert_allclose(np.asarray(sf.ice_concentration).ravel(),
                                   np.asarray(want).ravel(), rtol=0, atol=1e-6)


@pytest.fixture
def x64():
    import jax
    orig = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", orig)


# The last commit whose terrain was checked to be the one before the geography
# file existed (acd8798d83), and the one before "binned_max".
_TERRAIN_BASE = "320a71ec53"


def _loader_terrain(tmp_path=None):
    """Terrain and land fraction of the topography loader and of the legacy
    geography mode, on two grids: fp32 policy with x64 on."""
    import tempfile

    import jax
    import xarray as xr
    from legoesm.grids.latlon import create_latlon_grid
    from legoesm.grids.voronoi import create_voronoi_mesh
    from legoesm.core import precision
    tmp_path = Path(tempfile.mkdtemp(dir=tmp_path))
    jax.config.update("jax_enable_x64", True)
    # other test modules change both at import; the autouse fixture restores them
    precision.set_policy(precision.PrecisionPolicy.fp32())
    precision.clear_module_overrides()
    mesh = create_voronoi_mesh(3)
    rng = np.random.default_rng(0)
    lat_e, lon_e = np.arange(89.5, -90.0, -1.0), np.arange(-179.5, 180.0, 1.0)
    z = rng.normal(0.0, 2000.0, (lat_e.size, lon_e.size))
    lat_m, lon_m = np.arange(-89.0, 90.0, 2.0), np.arange(1.0, 360.0, 2.0)
    f = (rng.uniform(0.0, 1.0, (lat_m.size, lon_m.size))
         * (rng.uniform(size=(lat_m.size, lon_m.size)) > 0.5))
    ep = _write(xr.Dataset({"z": (("latitude", "longitude"), z, {"units": "m"})},
                           coords={"latitude": lat_e, "longitude": lon_e}), tmp_path, "e.nc")
    mp = _write(xr.Dataset({"sftlf": (("lat", "lon"), f)},
                           coords={"lat": lat_m, "lon": lon_m}), tmp_path, "m.nc")
    g = xr.Dataset({"elevation": (("lat", "lon"), z, {"units": "m"}),
                    "land_fraction": (("lat_lf", "lon_lf"), f)},
                   coords={"lat": lat_e, "lon": lon_e, "lat_lf": lat_m, "lon_lf": lon_m})
    g.attrs["legoesm_geography_version"] = 1
    gp = _write(g, tmp_path, "g.nc")
    cfg = TopographyConfig(source="file", path=ep, elev_var="z", lat_var="latitude",
                           lon_var="longitude", smoothing_passes=4,
                           land_mask_path=mp, land_mask_var="sftlf")
    out = {}
    for name, grid in (("mpas3", mesh), ("latlon", create_latlon_grid(45, 90))):
        for lane, terrain in (("loader", load_real_topography(grid, config=cfg)),
                              ("legacy", geo.geography_terrain(grid, gp, "legacy",
                                                               smoothing_passes=4))):
            for field, x in zip(("phis", "f_land"), terrain, strict=True):
                out[f"{name}/{lane}/{field}"] = np.asarray(x)
    return out


def test_terrain_is_bitwise_the_pre_geography_loader(x64, tmp_path):
    got = _loader_terrain(tmp_path)
    assert_same_bits(got, arrays_at(_TERRAIN_BASE, __file__, "_loader_terrain", tmp_path,
                                    paths=("scripts/data",)))
    for key in got:
        np.testing.assert_array_equal(got[key], got[key.replace("legacy", "loader")])


_DEEPMIP = Path("/burg-archive/glab/users/pg2328/data/deepmip_eocene/"
                "deepmip2-eocene-paleogeography_20260624.nc")


def _src_elev(lat, lon):
    """Distinct per row and column: land where -90 <= lon < 0."""
    return np.where((lon[None, :] >= -90.0) & (lon[None, :] < 0.0), 500.0 + lat[:, None],
                    -1000.0 + lon[None, :] + 3.0 * lat[:, None])


def _fake_deepmip(tmp_path, seam_equal=True, listed=True):
    """A 1-deg node grid in the DeepMIP layout (-180..180, duplicated seam),
    latitudes DESCENDING so the row reorder is exercised."""
    import hashlib

    import xarray as xr
    lat = np.arange(90.0, -91.0, -1.0)
    lon = np.arange(-180.0, 181.0, 1.0)
    t = _src_elev(lat, lon).astype(np.float32)
    t[:, -1] = t[:, 0] if seam_equal else t[:, 0] + 1.0
    p = tmp_path / "topo.nc"
    xr.Dataset({"topo": (("lat", "lon"), t, {"units": "m"})},
               coords={"lat": lat, "lon": lon}).to_netcdf(p)
    h = hashlib.sha256(p.read_bytes()).hexdigest() if listed else "0" * 64
    (tmp_path / "MANIFEST.txt").write_text(f"Source: test\nsha256:\n{h}  topo.nc\n")
    return p


def _sha(p):
    import hashlib
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_deepmip_eocene_moves_the_seam_and_keeps_every_value(tmp_path):
    p = _fake_deepmip(tmp_path)
    ds = mg.deepmip_eocene(p, expected_sha256=_sha(p))
    lat, lon = ds["lat"].values, ds["lon"].values
    assert lon.size == 360 and lon[0] == 0.0 and lon[-1] == 359.0
    assert lat[0] == -90.0 and lat[-1] == 90.0
    el = ds["elevation"].values
    assert el.dtype == np.float64 and ds["elevation"].attrs["units"] == "m"
    src_lon = np.where(lon >= 180.0, lon - 360.0, lon)
    np.testing.assert_array_equal(el, _src_elev(lat, src_lon).astype(np.float32))
    assert "land_fraction" not in ds and ds.attrs["shape"] == "deepmip_eocene"
    out = _write(ds, tmp_path, "g.nc")
    geo.open_geography(out).close()
    assert geo.geography_has_land(out)


@pytest.mark.parametrize("kw, msg", [({"listed": False}, "sha256"),
                                     ({"seam_equal": False}, "identical")])
def test_deepmip_eocene_refuses(tmp_path, kw, msg):
    p = _fake_deepmip(tmp_path, **kw)
    with pytest.raises(ValueError, match=msg):
        mg.deepmip_eocene(p, expected_sha256=_sha(p))


def test_deepmip_eocene_refuses_another_listed_file(tmp_path):
    with pytest.raises(ValueError, match="51 Ma"):
        mg.deepmip_eocene(_fake_deepmip(tmp_path))      # listed, but not the pinned file


def test_deepmip_eocene_refuses_without_manifest(tmp_path):
    p = _fake_deepmip(tmp_path)
    (tmp_path / "MANIFEST.txt").unlink()
    with pytest.raises(ValueError, match="MANIFEST"):
        mg.deepmip_eocene(p, expected_sha256=_sha(p))


@pytest.mark.skipif(not _DEEPMIP.is_file(), reason="DeepMIP file not staged here")
def test_deepmip_eocene_real_file_on_the_mesh(mesh, tmp_path):
    out = str(tmp_path / "eocene.nc")
    assert mg.main(["deepmip_eocene", "--elevation-file", str(_DEEPMIP), "-o", out]) == 0
    _, f = _terrain(mesh, out)
    area = np.asarray(mesh.areaCell, dtype=np.float64).ravel()
    land = float(np.sum(f * area) / area.sum())
    assert 0.25 < land < 0.32           # source: 28.7 % of the sphere is elevation > 0
    d = geo.geography_ocean_depth(mesh, out, H_min=10.0, H_max=6100.0)
    assert d[f < 1.0].max() > 5200.0    # real bathymetry, deeper than the E&M flat floor


def _peaks_geography(tmp_path):
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    la, lo = ds["lat"].values[:, None], ds["lon"].values[None, :]
    z = 300.0 + 3000.0 * np.exp(-((la - 5.0) ** 2 + (lo - 100.0) ** 2) / 60.0)
    ds["elevation"] = ds["elevation"].where(ds["land_fraction"] == 0.0, z)
    return _write(ds, tmp_path, "peaks.nc"), float(np.max(np.where(ds["land_fraction"] > 0, z, 0.0)))


def _binned_terrain(tmp_path=None):
    """Mode "binned" on _peaks_geography: fp32 policy with x64 on."""
    import tempfile

    import jax
    from legoesm.core import precision
    from legoesm.grids.voronoi import create_voronoi_mesh
    jax.config.update("jax_enable_x64", True)
    precision.set_policy(precision.PrecisionPolicy.fp32())
    precision.clear_module_overrides()
    p, _ = _peaks_geography(Path(tempfile.mkdtemp(dir=tmp_path)))
    phis, f = geo.geography_terrain(create_voronoi_mesh(3), p, "binned", smoothing_passes=4)
    return {"phis": np.asarray(phis), "f_land": np.asarray(f)}


def test_binned_terrain_is_bitwise_unchanged(x64, tmp_path):
    assert_same_bits(_binned_terrain(tmp_path),
                     arrays_at(_TERRAIN_BASE, __file__, "_binned_terrain", tmp_path,
                               paths=("scripts/data",)))


def test_binned_max_keeps_the_source_peak(mesh, tmp_path):
    from legoesm import constants
    p, peak = _peaks_geography(tmp_path)
    z_mean, f_mean = (np.asarray(a).ravel() for a in
                      geo.geography_terrain(mesh, p, "binned", smoothing_passes=0))
    z_max, f_max = (np.asarray(a).ravel() for a in
                    geo.geography_terrain(mesh, p, "binned_max", smoothing_passes=0))
    np.testing.assert_array_equal(f_max, f_mean)        # land fraction stays the mean
    assert np.max(z_max) / constants.g == pytest.approx(peak, rel=1e-6)
    assert np.max(z_mean) / constants.g < 0.9 * peak
    land = f_mean > 0.0
    assert np.all(z_max[land] >= z_mean[land]) and np.all(z_max[~land] == 0.0)


def test_binned_max_is_the_cell_max_of_every_cell(mesh, tmp_path):
    from legoesm import constants
    from legoesm.grids import topography as T
    ds = mg.idealized("box", box=(-30.0, 30.0, 60.0, 150.0))
    la, lo = ds["lat"].values[:, None], ds["lon"].values[None, :]
    z = 300.0 + 3000.0 * np.exp(-((la - 5.0) ** 2 + (lo - 100.0) ** 2) / 60.0)
    z = np.where((la < -20.0) & (lo < 90.0), -500.0, z)          # land below sea level
    off = (la > 40.0) & (la < 50.0) & (lo > 200.0) & (lo < 220.0)  # high ground marked ocean
    ds["elevation"] = (("lat", "lon"), np.where(ds["land_fraction"].values > 0.0, z,
                                                np.where(off, 2000.0, -4000.0)), {"units": "m"})
    p = _write(ds, tmp_path, "cells.nc")
    phis, f = (np.asarray(a).ravel() for a in
               geo.geography_terrain(mesh, p, "binned_max", smoothing_passes=0))
    la2, lo2 = np.deg2rad(np.meshgrid(ds["lat"].values, ds["lon"].values, indexing="ij"))
    owner = T.point_owner(la2.ravel(), lo2.ravel(), np.asarray(mesh.grid_lat),
                          np.asarray(mesh.grid_lon), **T.grid_ownership(mesh))
    e = ds["elevation"].values.ravel()
    raw = np.array([e[owner == c].max() for c in range(f.size)])
    want = np.where(f > 0.0, np.maximum(raw, 0.0), 0.0)
    assert np.any((f > 0.0) & (raw < 0.0)) and np.any((f == 0.0) & (raw > 0.0))  # both edges hit
    np.testing.assert_allclose(phis / constants.g, want, rtol=1e-6, atol=1e-3)
