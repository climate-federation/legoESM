"""Prescribed land boundary (atmosphere-only AMIP): file reading, units and
sign checks, regridding onto an MPAS mesh, and the periodic mid-month time
interpolation of ``legoesm.forcing.prescribed_land``."""
from __future__ import annotations

import jax
import numpy as np
import pytest
import xarray as xr

jax.config.update("jax_enable_x64", True)

from legoesm.forcing.prescribed_land import (  # noqa: E402
    load_prescribed_land as _load_prescribed_land, prescribed_land_at_day,
)
from legoesm.forcing.time_utils import (  # noqa: E402
    NOLEAP_DAYS_PER_MONTH, NOLEAP_DAYS_PER_YEAR, NOLEAP_MONTH_STARTS,
)

# Mid-month days of the 365-day year, the builder's time axis.
_MID = np.asarray(NOLEAP_MONTH_STARTS[:12]) + 0.5 * np.asarray(NOLEAP_DAYS_PER_MONTH)
_LAT = np.arange(-89.5, 90.0, 1.0)
_LON = np.arange(0.5, 360.0, 1.0)


class _Grid:
    """Minimal grid: 4 columns with lat/lon in radians (what the regridder reads)."""
    grid_lat = np.deg2rad(np.array([-60.0, -10.0, 20.0, 70.0]))
    grid_lon = np.deg2rad(np.array([10.0, 100.0, 200.0, 300.0]))


    from legoesm import constants
    areaCell = np.full(4, np.pi * constants.R_earth ** 2)


def load_prescribed_land(path, grid, **kw):
    return _load_prescribed_land(path, grid, land_fraction=np.ones_like(grid.grid_lat), **kw)


def _fields(nt):
    month = np.arange(nt)[:, None, None]
    shape = (nt, _LAT.size, _LON.size)
    ts = np.broadcast_to(280.0 + 10.0 * np.cos(2 * np.pi * month / 12.0), shape)
    return {"ts": np.array(ts), "hfss": np.full(shape, 20.0),
            "hfls": np.full(shape, 60.0), "albedo": np.full(shape, 0.3)}


def _write(tmp_path, *, times=_MID, units=None, positive="up", drop=(),
           albedo=True, edit=None, lat=_LAT, name="presc.nc", lon=_LON):
    t = np.asarray(times, dtype=np.float64)
    f = _fields(t.size)
    if edit is not None:
        edit(f)
    u = {"ts": "K", "hfss": "W m-2", "hfls": "W m-2", "albedo": "1"}
    u.update(units or {})
    data = {}
    for v in ("ts", "hfss", "hfls") + (("albedo",) if albedo else ()):
        if v in drop:
            continue
        attrs = {"units": u[v]}
        if v in ("hfss", "hfls"):
            attrs["positive"] = positive
        arr = f[v] if lat[0] < lat[-1] else f[v][:, ::-1, :]
        data[v] = (("time", "lat", "lon"), arr, attrs)
    data["land_fraction"] = (("lat", "lon"), np.ones((_LAT.size, _LON.size)), {"units": "1"})
    ds = xr.Dataset(data, coords={"time": t, "lat": lat, "lon": lon})
    p = tmp_path / name
    ds.to_netcdf(p)
    return str(p)


# --------------------------------------------------------------------------
# reading
# --------------------------------------------------------------------------
def test_load_regrids_every_record_onto_the_columns(tmp_path):
    pl = load_prescribed_land(_write(tmp_path), _Grid())
    for a in (pl.ts, pl.hfss, pl.hfls, pl.albedo):
        assert a.shape == (12, 4)
    np.testing.assert_allclose(np.mean(pl.hfss, axis=1), 20.0)
    np.testing.assert_allclose(np.mean(pl.hfls, axis=1), 60.0)
    np.testing.assert_allclose(pl.albedo, 0.3)
    np.testing.assert_allclose(pl.ts[0], 290.0, rtol=1e-12)
    np.testing.assert_allclose(pl.times_doy, _MID)


def test_descending_latitude_is_flipped_not_mirrored(tmp_path):
    """A north-to-south file reads the same as the south-to-north one."""
    def tilt(f):
        f["ts"] = f["ts"] + _LAT[None, :, None]   # ts grows northward
    up = load_prescribed_land(_write(tmp_path, edit=tilt), _Grid())
    dn = load_prescribed_land(
        _write(tmp_path, edit=tilt, lat=_LAT[::-1], name="dn.nc"), _Grid())
    np.testing.assert_allclose(dn.ts, up.ts, rtol=1e-12)
    np.testing.assert_allclose(up.ts[0] - 290.0, [-60.0, -10.0, 20.0, 70.0],
                               atol=1e-9)


def test_albedo_is_optional(tmp_path):
    pl = load_prescribed_land(_write(tmp_path, albedo=False), _Grid())
    assert pl.albedo is None
    assert prescribed_land_at_day(pl, 100.0)[3] is None


@pytest.mark.parametrize("kw, err, match", [
    (dict(drop=("hfls",)), KeyError, "missing variables"),
    (dict(drop=("ts",)), KeyError, "missing variables"),
    (dict(positive="down"), ValueError, "positive='up'"),
    (dict(units={"ts": "degC"}), ValueError, "units='K'"),
    (dict(units={"hfss": "W/m2"}), ValueError, "units='W m-2'"),
    (dict(units={"albedo": "%"}), ValueError, "units='1'"),
    (dict(times=_MID + 400.0), ValueError, "climatological year"),
    (dict(times=np.arange(13) * 28.0), ValueError, "2..12"),
    (dict(times=_MID[::-1]), ValueError, "strictly"),
    pytest.param(dict(times=np.array([15.5,np.nan])),ValueError,"strictly",id="nonfinite-time"),
    (dict(lon=_LON - 180.0), ValueError, r"within \[0, 360\)"),
    pytest.param(dict(lat=np.where(np.arange(_LAT.size)==45,_LAT+.25,_LAT)),
                 ValueError,"regular lat/lon",id="nonuniform-lat"),
])
def test_refuses_a_malformed_file(tmp_path, kw, err, match):
    with pytest.raises(err, match=match):
        load_prescribed_land(_write(tmp_path, **kw), _Grid())


def test_refuses_non_finite_and_out_of_range_values(tmp_path):
    def nan(f):
        f["hfss"][3, 10, 10] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        load_prescribed_land(_write(tmp_path, edit=nan), _Grid())

    def bright(f):
        f["albedo"][0, 0, 0] = 1.2
    with pytest.raises(ValueError, match="albedo outside"):
        load_prescribed_land(_write(tmp_path, edit=bright, name="b.nc"), _Grid())
    def steep(f):
        f["albedo"][:,0,:] = 1.0
        f["albedo"][:,1,:] = 0.0
    pole = _Grid()
    pole.grid_lat = pole.grid_lat.copy()
    pole.grid_lat[0] = -np.pi/2
    with pytest.raises(ValueError, match="remapped albedo outside"):
        load_prescribed_land(_write(tmp_path, edit=steep, name="pole.nc"), pole)


def test_refuses_a_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        load_prescribed_land(str(tmp_path / "absent.nc"), _Grid())


# --------------------------------------------------------------------------
# time interpolation
# --------------------------------------------------------------------------
def test_interpolation_hits_anchors_mid_month_and_wraps_the_year(tmp_path):
    pl = load_prescribed_land(_write(tmp_path), _Grid())
    for i, d in enumerate(_MID):
        np.testing.assert_allclose(prescribed_land_at_day(pl, d)[0], pl.ts[i],
                                   rtol=1e-12)
    # Mid-month value between two anchors: linear (Jan 15.5 -> Feb 45.0).
    w = (30.0 - _MID[0]) / (_MID[1] - _MID[0])
    np.testing.assert_allclose(prescribed_land_at_day(pl, 30.0)[0],
                               (1 - w) * pl.ts[0] + w * pl.ts[1], rtol=1e-12)
    # December -> January across the year boundary, both sides of 1 January.
    gap = _MID[0] + NOLEAP_DAYS_PER_YEAR - _MID[11]
    for day in (362.0, 3.0):
        w = ((day - _MID[11]) % NOLEAP_DAYS_PER_YEAR) / gap
        np.testing.assert_allclose(prescribed_land_at_day(pl, day)[0],
                                   (1 - w) * pl.ts[11] + w * pl.ts[0], rtol=1e-12)
    # Periodic over years (day counts since 1 January of the start year).
    for day in (3.0, 200.0, 362.0):
        a = prescribed_land_at_day(pl, day)
        b = prescribed_land_at_day(pl, day + 3 * NOLEAP_DAYS_PER_YEAR)
        for x, y in zip(a, b):
            np.testing.assert_allclose(x, y, rtol=1e-12)


def test_interpolated_fluxes_keep_units_and_sign(tmp_path):
    """W m-2 positive up in, W m-2 positive up out: a constant field stays
    exactly that constant at every day (no scaling, no sign flip)."""
    pl = load_prescribed_land(_write(tmp_path), _Grid())
    for day in (0.0, 15.5, 100.25, 364.9):
        _, sh, lh, alb = prescribed_land_at_day(pl, day)
        np.testing.assert_allclose(np.mean(sh), 20.0, rtol=1e-12)
        np.testing.assert_allclose(np.mean(lh), 60.0, rtol=1e-12)
        np.testing.assert_allclose(alb, 0.3, rtol=1e-12)


# --------------------------------------------------------------------------
# regridding onto an MPAS mesh
# --------------------------------------------------------------------------
def test_regrid_to_mesh_keeps_the_land_mean_of_a_smooth_field(tmp_path):
    """Bilinear (the AMIP SST owner), not conservative: on a smooth field the
    area-weighted mean over a land-like mask of mesh cells matches the same
    mean of the exact field at the cell centres to 5e-3 K (and globally)."""
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=4, lloyd_iterations=2)

    def exact(lat, lon):
        return 280.0 + 20.0 * np.sin(lat) ** 2 + 5.0 * np.cos(lon) * np.cos(lat)

    phi = np.deg2rad(_LAT)[None, :, None]
    lam = np.deg2rad(_LON)[None, None, :]

    def smooth(f):
        f["ts"] = np.broadcast_to(exact(phi, lam), f["ts"].shape).copy()
    pl = load_prescribed_land(_write(tmp_path, edit=smooth), mesh)
    a = np.asarray(mesh.areaCell)
    lat, lon = np.asarray(mesh.latCell), np.asarray(mesh.lonCell)
    ts = pl.ts[0]
    assert ts.shape == lat.shape
    want_cells = exact(lat, lon)
    # a "continent": 30-70 N, 0-120 E (crosses the lon seam of the source)
    land = ((lat > np.deg2rad(30.0)) & (lat < np.deg2rad(70.0))
            & (np.mod(lon, 2 * np.pi) < np.deg2rad(120.0)))
    assert land.sum() > 50
    for sel in (land, np.ones_like(land)):
        got = (ts[sel] * a[sel]).sum() / a[sel].sum()
        want = (want_cells[sel] * a[sel]).sum() / a[sel].sum()
        assert abs(got - want) < 5e-3, (got, want)
    assert np.abs(ts - want_cells).max() < 2e-2


# --------------------------------------------------------------------------
# optional momentum roughness z0m (ERA5 fsr; land_prescribed_z0m_from_file)
# --------------------------------------------------------------------------
def _with_z0m(path, *, units="m", value=None):
    ds = xr.load_dataset(path, decode_times=False)
    nt = ds.sizes["time"]
    z = (np.broadcast_to(0.05 + 0.01 * np.arange(nt)[:, None, None],
                         (nt, _LAT.size, _LON.size)).copy()
         if value is None else np.full((nt, _LAT.size, _LON.size), value))
    ds["z0m"] = (("time", "lat", "lon"), z, {"units": units})
    out = path.replace(".nc", "_z0m.nc")
    ds.to_netcdf(out)
    return out


def test_z0m_is_optional_read_and_interpolated(tmp_path):
    from legoesm.forcing.prescribed_land import prescribed_land_z0m_at_day
    pl0 = load_prescribed_land(_write(tmp_path), _Grid())
    assert pl0.z0m is None
    with pytest.raises(ValueError, match="no z0m"):
        prescribed_land_z0m_at_day(pl0, 10.0)
    pl = load_prescribed_land(_with_z0m(_write(tmp_path, name="z.nc")), _Grid(),
                              load_z0m=True)
    assert pl.z0m.shape == (12, 4)
    np.testing.assert_allclose(prescribed_land_z0m_at_day(pl, _MID[3]),
                               0.05 + 0.03, rtol=1e-12)
    mid = 0.5 * (_MID[3] + _MID[4])
    np.testing.assert_allclose(prescribed_land_z0m_at_day(pl, mid),
                               0.05 + 0.035, rtol=1e-12)
    # the four other channels are read exactly as without z0m
    for k in ("ts", "hfss", "hfls", "albedo"):
        np.testing.assert_array_equal(getattr(pl, k), getattr(pl0, k))


@pytest.mark.parametrize("kw,match", [(dict(units="cm"), "units='m'"),
                                      (dict(value=0.0), "must be > 0")])
def test_z0m_refused_when_malformed(tmp_path, kw, match):
    with pytest.raises(ValueError, match=match):
        load_prescribed_land(_with_z0m(_write(tmp_path), **kw), _Grid(),
                             load_z0m=True)


@pytest.mark.parametrize("kw", [dict(units="cm"), dict(value=0.0), dict(value=np.nan)])
def test_unused_z0m_is_not_read_or_validated(tmp_path, kw):
    plain = _write(tmp_path)
    want = load_prescribed_land(plain, _Grid())
    pl = load_prescribed_land(_with_z0m(plain, **kw), _Grid())
    assert pl.z0m is None
    np.testing.assert_array_equal(pl.hfss, want.hfss)


def test_positive_source_z0m_can_extrapolate_negative_at_pole(tmp_path):
    path = _with_z0m(_write(tmp_path))
    ds = xr.load_dataset(path, decode_times=False)
    ds["z0m"].values[:] = 0.3
    ds["z0m"].values[:, -1, :] = 0.01
    out = tmp_path / "pole.nc"
    ds.to_netcdf(out)

    class Pole:
        grid_lat = np.deg2rad(np.array([90.0]))
        grid_lon = np.deg2rad(np.array([10.0]))
        areaCell = np.ones(1)

    with pytest.raises(ValueError, match="regridded z0m must be finite and > 0"):
        load_prescribed_land(str(out), Pole(), load_z0m=True)


def test_nonfinite_regridded_z0m_is_refused(tmp_path, monkeypatch):
    import legoesm.forcing.prescribed_land as reader
    original = reader.regrid_monthly_latlon_to_grid

    def corrupt_roughness(arr, lat, lon, grid):
        out = original(arr, lat, lon, grid)
        return np.full_like(out, np.nan) if np.max(arr) < 0.2 else out

    monkeypatch.setattr(reader, "regrid_monthly_latlon_to_grid", corrupt_roughness)
    with pytest.raises(ValueError, match="regridded z0m must be finite and > 0"):
        load_prescribed_land(_with_z0m(_write(tmp_path)), _Grid(), load_z0m=True)


def test_ocean_roughness_never_enters_the_land_value(tmp_path):
    path = _with_z0m(_write(tmp_path))
    ds = xr.load_dataset(path, decode_times=False)
    sea = np.zeros((_LAT.size, _LON.size), bool)
    sea[:, 100:] = True
    ds["land_fraction"].values[:] = np.where(sea, 0.0, 0.3)
    ds["z0m"].values[:] = np.where(sea, 1e-4, 0.5)
    out = str(tmp_path / "coast.nc")
    ds.to_netcdf(out)

    class Coast(_Grid):
        grid_lon = np.deg2rad(np.array([10.0, 100.0, 100.3, 300.0]))

    np.testing.assert_allclose(
        load_prescribed_land(out, Coast(), load_z0m=True).z0m, 0.5, rtol=1e-12)


def test_coastal_remap_masks_ocean_and_closes_signed_integrals(tmp_path):
    from legoesm import constants
    from legoesm.grids.conservative_regrid import cell_edges_1d
    path = _write(tmp_path)
    with xr.open_dataset(path, decode_times=False) as ds:
        ds = ds.load()
    mask = np.zeros((_LAT.size, _LON.size))
    mask[:, :180] = 0.3
    ds["land_fraction"].values[:] = mask
    ds["ts"].values[:] = np.where(mask > 0, 281.0, 900.0)
    ds["hfss"].values[:] = np.where(mask > 0, -17.0, 1.e8)
    ds["hfls"].values[:] = np.where(mask > 0, 45.0, -1.e8)
    ds.to_netcdf(path)
    f = np.array([0.0, 0.2, 0.7, 1.0])
    pl = _load_prescribed_land(path, _Grid(), land_fraction=f)
    np.testing.assert_allclose(pl.ts, 281.0, atol=1e-10)
    area_src = (constants.R_earth ** 2
                * np.diff(np.sin(cell_edges_1d(np.deg2rad(_LAT)))))[:, None]
    area_src = area_src * np.deg2rad(1.0) * mask
    for arr, flux in ((pl.hfss, -17.0), (pl.hfls, 45.0)):
        got = (arr * _Grid.areaCell * f).sum(axis=1)
        want = flux * area_src.sum()
        np.testing.assert_allclose(got / want, 1.0, rtol=1e-12)
        np.testing.assert_array_equal(arr[:, f == 0], 0)


def test_flux_remap_is_locally_uniform_when_spacings_match(tmp_path):
    """A uniform flux stays uniform when source and mesh spacing are alike
    (4.5 degrees here, the production ratio): depositing whole source cells
    leaves some land cells with zero flux and others with several times it."""
    from legoesm import constants
    from legoesm.grids.voronoi import create_voronoi_mesh
    mesh = create_voronoi_mesh(subdivision_level=4, lloyd_iterations=2)
    lat, lon = np.arange(-87.75, 90.0, 4.5), np.arange(2.25, 360.0, 4.5)
    shape = (12, lat.size, lon.size)
    up = {"units": "W m-2", "positive": "up"}
    dims = ("time", "lat", "lon")
    path = tmp_path / "coarse.nc"
    xr.Dataset({"land_fraction": (dims[1:], np.ones(shape[1:]), {"units": "1"}),
                "ts": (dims, np.full(shape, 280.0), {"units": "K"}),
                "hfss": (dims, np.full(shape, -20.0), up),
                "hfls": (dims, np.full(shape, 100.0), up)},
               coords={"time": _MID, "lat": lat, "lon": lon}).to_netcdf(path)
    area = np.asarray(mesh.areaCell)
    pl = _load_prescribed_land(str(path), mesh, land_fraction=np.ones(area.size))
    for got, flux in ((pl.hfss, -20.0), (pl.hfls, 100.0)):
        np.testing.assert_allclose(
            (got * area).sum(axis=1), flux * 4 * np.pi * constants.R_earth ** 2,
            rtol=1e-12)
        assert np.abs(got / flux - 1.0).max() < 0.15


def test_phase_heat_hard_limit_and_water_energy_closure():
    import jax.numpy as jnp
    from legoesm import constants
    from legoesm.thermo import (
        prescribed_land_latent_heat, latent_heat_sublimation, latent_heat_vaporization,
    )
    T = jnp.array([240.0, constants.T_freeze - 0.5, constants.T_freeze + 0.5, 300.0])
    hard = prescribed_land_latent_heat(T, 0.0)
    expected = jnp.where(T < constants.T_freeze,
                         latent_heat_sublimation(T), latent_heat_vaporization(T))
    np.testing.assert_allclose(hard, expected, rtol=1e-12)
    L = prescribed_land_latent_heat(T)
    E = 80.0 / L
    np.testing.assert_allclose(L * E - 80.0, 0, atol=1e-12)
    # Per-case relative WATER difference from the hard reference. Values must
    # be remeasured if the smooth phase convention or width changes.
    gap = np.asarray(hard / L - 1.0)
    print("PHASE_WATER_GAPS", gap.tolist())
    want_gap = np.array([0.0, 0.03258642995370353, -0.03476262006052144, 0.0])
    np.testing.assert_allclose(gap, want_gap, rtol=1e-6, atol=1e-12)


def test_phase_default_gradient_and_jit():
    import jax.numpy as jnp
    from jax.test_util import check_grads
    from legoesm import constants
    from legoesm.thermo import prescribed_land_latent_heat
    T = jnp.array([constants.T_freeze - 0.5, constants.T_freeze + 0.5])
    fn = lambda x: 80.0 / prescribed_land_latent_heat(x)
    check_grads(fn, (T,), order=1, modes=["fwd", "rev"], atol=1e-10, rtol=1e-5)
    assert np.all(np.abs(jax.jacfwd(fn)(T).diagonal()) > 0)
    np.testing.assert_allclose(jax.jit(fn)(T), fn(T), rtol=1e-12)


def test_external_reservoir_closes_water_and_energy_per_coastal_cell():
    import jax.numpy as jnp
    from legoesm.forcing.prescribed_land import prescribed_land_external_budget
    f = jnp.array([0.0, 0.2, 1.0])
    e, p = jnp.array([2., -1., 3.]) * 1e-5, jnp.array([1., 4., 1.]) * 1e-5
    sh, lh, sw, lw = (jnp.array(x) for x in (
        [20., -10., 50.], [60., -20., 100.], [100., 150., 300.], [-40., -20., -70.]))
    b = prescribed_land_external_budget(f, e, p, sh, lh, sw, lw, 600., tau_x=jnp.array([.1,-.2,.3]), tau_y=jnp.array([-.4,.5,.6]))
    air_water = f * (e - p) * 600.
    air_energy = f * (sh + lh - sw - lw) * 600.
    np.testing.assert_allclose(b[5] + air_water, 0, atol=1e-12)
    np.testing.assert_allclose(b[6] + air_energy, 0, atol=1e-10)
    np.testing.assert_allclose(b[:5], jnp.stack([f*x*600. for x in (e,p,sh,lh,sw+lw)]), atol=1e-10)
    np.testing.assert_allclose(b[7] + f*jnp.array([.1,-.2,.3])*600., 0, atol=1e-12)
    np.testing.assert_allclose(b[8] + f*jnp.array([-.4,.5,.6])*600., 0, atol=1e-12)
    print("EXTERNAL_BUDGET_RESIDUALS", float(jnp.max(jnp.abs(b[5] + air_water))),
          float(jnp.max(jnp.abs(b[6] + air_energy))))


def test_distributed_remap_uses_global_owned_mask_then_slices(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from legoesm.driver.model_driver import ModelDriver
    path = _with_z0m(_write(tmp_path))
    global_grid = _Grid()
    global_grid.nCells = 4
    f = np.array([0., .2, .7, 1.])
    reference = _load_prescribed_land(path, global_grid, land_fraction=f, load_z0m=True)
    pieces = [(np.array([0,1]), f[:2]), (np.array([2,3]), f[2:])]
    calls = []
    def gather(piece):
        calls.append(piece)
        return pieces
    monkeypatch.setitem(sys.modules, "mpi4py", SimpleNamespace(
        MPI=SimpleNamespace(COMM_WORLD=SimpleNamespace(allgather=gather))))
    # First rank has no OWNED land and still participates; halo carries land.
    for ids, owned in ((np.array([0,2]),1), (np.array([3,2,0]),2)):
        local_grid = SimpleNamespace(grid_lat=global_grid.grid_lat[ids],
            grid_lon=global_grid.grid_lon[ids], areaCell=global_grid.areaCell[ids], nCells=len(ids))
        driver = SimpleNamespace(_surface_data_grid=lambda: local_grid,
            _grid_global=global_grid, _voronoi_layout=SimpleNamespace(
                partition=SimpleNamespace(local_cells=ids, n_owned_cells=owned)))
        local = ModelDriver._load_prescribed_land(driver, path, f[ids], load_z0m=True)
        for name in ("ts", "hfss", "hfls", "albedo", "z0m"):
            np.testing.assert_array_equal(getattr(local,name), getattr(reference,name)[:,ids])
        np.testing.assert_array_equal(calls[-1][0], ids[:owned])
    assert len(calls) == 2


def test_distributed_glacier_mask_uses_global_geometry(monkeypatch):
    from types import SimpleNamespace
    from legoesm.driver.model_driver import ModelDriver
    from legoesm.land import boundary_data, global_surface_data
    global_grid = object()
    ids = np.array([3,0,2])
    driver = SimpleNamespace(_surface_data_grid=lambda: object(),
        _grid_global=global_grid, _voronoi_layout=SimpleNamespace(
            partition=SimpleNamespace(local_cells=ids)))
    def load(config, grid):
        assert grid is global_grid
        return None
    monkeypatch.setattr(global_surface_data, "load_global_surface_data", load)
    monkeypatch.setattr(boundary_data, "glacier_mask", lambda _: np.array([True,False,True,False]))
    got = ModelDriver._surfdata_glacier_mask(driver, "synthetic.nc")
    np.testing.assert_array_equal(got, [0.,1.,1.])


def test_validation_plot_counts_real_failures_errors_and_skips(tmp_path):
    from scripts.plot.plot_prescribed_land_validation import junit_counts
    path = tmp_path / "pytest.xml"
    path.write_text('<testsuites><testsuite><testcase/><testcase><failure/></testcase>'
                    '<testcase><error/></testcase><testcase><skipped/></testcase>'
                    '</testsuite></testsuites>')
    assert junit_counts(path) == (1, 2, 1)
