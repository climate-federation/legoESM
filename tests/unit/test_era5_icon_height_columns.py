"""ERA5 pressure levels -> the ICON-NH height levels (``era5_to_height_columns``
+ ``icon_nh_ic.state_from_columns``) and the ICON triangles' terrain filter.

An isothermal ERA5 atmosphere at rest is reproduced EXACTLY (round-off) on
ICON's heights over terrain: ln p is linear in z, the barometric p_s move and
the isothermal extension above the store's top level are exact, so the state
must equal ``rest_state`` with the analytic isothermal p(z)."""

from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm import icon_nh_ic as ic  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh_column import edge_normal_tendency  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.icon_nh_metrics import (  # noqa: E402
    ICONVerticalConfig, build_icon_metrics,
)
from legoesm.grids.icon_grid import create_icon_grid  # noqa: E402
from legoesm.training.era5_to_state import ERA5Slice, era5_to_height_columns  # noqa: E402

PLEV = 100.0 * np.array([50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000.0])
T0, P0, PHIS_RAW = 220.0, 1.0e5, 500.0 * constants.g
# measured level-4 max vn error 0.2601 m/s at 102f8f9e49 (tilted 45-degree rotation,
# 2-degree source: IDW regrid + ICON physics-wind map), x1.5 (vote V7); v dropped: 14.1
ERR_TOL = 1.5 * 0.2601


def _era5(T=T0, q=0.0, u=None, v=None, phis=PHIS_RAW, n_lat=91, n_lon=180):
    """``u(lat, lon, plev)``, ``v(...)`` broadcast to the slice (None = 0)."""
    lat = np.linspace(-np.pi / 2, np.pi / 2, n_lat)
    lon = np.linspace(0.0, 2 * np.pi * (1 - 1.0 / n_lon), n_lon)
    shp = (n_lat, n_lon, PLEV.size)

    def field(f):
        return np.zeros(shp) if f is None else np.broadcast_to(
            f(lat[:, None, None], lon[None, :, None], PLEV[None, None, :]), shp).copy()
    # isothermal: p_s on the raw (uniform) terrain is p0 exp(-phis / R T)
    p_s = np.full((n_lat, n_lon), P0 * np.exp(-phis / (constants.R_d * T)))
    return ERA5Slice(T=np.full(shp, T), u=field(u), v=field(v), q=np.full(shp, q),
                     p_s=p_s, sst=np.full((n_lat, n_lon), T),
                     phis=np.full((n_lat, n_lon), phis), lat=lat, lon=lon, plev_Pa=PLEV)


def _grid_metrics(level=3, nlev=12, h0=2000.0):
    grid = create_icon_grid(level)
    lat, lon = np.asarray(grid.cell_lat), np.asarray(grid.cell_lon)
    ang = np.arccos(np.clip(np.cos(lat) * np.cos(lon - 1.0), -1.0, 1.0))
    topo = h0 * np.exp(-(ang / 0.4) ** 2)
    return grid, build_icon_metrics(grid, ICONVerticalConfig(num_levels=nlev), topography=topo)


def _columns(era5, grid, m, moist=False):
    return era5_to_height_columns(era5, grid.cell_lat, grid.cell_lon, m.topography,
                                  m.z_mc, moist=moist)


def test_isothermal_rest_is_exact_over_terrain():
    grid, m = _grid_metrics()
    col = _columns(_era5(), grid, m)
    # the lane's top levels sit above the store's 50 hPa: the extension runs
    assert col["n_above_top"] > 0
    nat = ic.state_from_columns(grid, m, T_v=col["T"], p=col["p"],
                                vn=edge_normal_tendency(col["u"], col["v"], grid))
    ref = ic.rest_state(grid, m,
                        p_of_z=lambda z: P0 * np.exp(-constants.g * z / (constants.R_d * T0)),
                        T_of_z=lambda z: np.full_like(z, T0))
    for k in ("rho", "exner", "theta_v"):
        np.testing.assert_allclose(np.asarray(getattr(nat, k)), np.asarray(getattr(ref, k)),
                                   rtol=1e-12, err_msg=k)
    assert float(np.abs(np.asarray(nat.vn)).max()) == 0.0
    assert float(np.abs(np.asarray(nat.w)).max()) == 0.0


def test_moist_heights_use_the_virtual_temperature():
    """Uniform vapour: the hypsometric heights use T_v, so the pressures are
    those of an isothermal T_v atmosphere (the dry rule would miss by the
    virtual factor)."""
    from legoesm.thermo import virtual_temperature
    grid, m = _grid_metrics()
    q = 0.01
    Tv = float(virtual_temperature(T0, q))
    col = _columns(_era5(q=q), grid, m, moist=True)
    z = np.asarray(m.z_mc)
    # p_s is moved with the deepest level's T (the lanes' rule), then T_v aloft
    p_s = P0 * np.exp(-constants.g * np.asarray(m.topography) / (constants.R_d * T0))
    ref = p_s[:, None] * np.exp(-constants.g * (z - np.asarray(m.topography)[:, None])
                                / (constants.R_d * Tv))
    np.testing.assert_allclose(col["p"], ref, rtol=1e-12)
    np.testing.assert_allclose(col["q"], q, rtol=1e-12)


def test_levels_keep_their_order_and_the_top_is_held():
    """Isothermal, wind linear in ln p (so linear in z): the columns before
    the adjustment are exact -- every level in place, the surface between
    pressure levels, held at the store's top above it."""
    a, b = 10.0, 5.0
    grid, m = _grid_metrics()
    col = _columns(_era5(u=lambda lat, lon, p: a + b * np.log(p / P0)), grid, m)
    assert col["n_above_top"] > 0
    p_iso = P0 * np.exp(-constants.g * np.asarray(m.z_mc) / (constants.R_d * T0))
    np.testing.assert_allclose(col["p"], p_iso, rtol=1e-12)
    np.testing.assert_allclose(col["u"], a + b * np.log(np.maximum(p_iso, PLEV[0]) / P0),
                               rtol=0.0, atol=1e-10)


def _rotation(u0, alpha):
    """(u, v) of rigid rotation about an axis tilted ``alpha`` from the pole
    toward lon 0: both components nonzero for ``alpha`` off 0."""
    def u(lat, lon, p=0.0):
        return u0 * (np.cos(alpha) * np.cos(lat) - np.sin(alpha) * np.sin(lat) * np.cos(lon)) + 0.0 * p

    def v(lat, lon, p=0.0):
        return u0 * np.sin(alpha) * np.sin(lon) + 0.0 * lat + 0.0 * p
    return u, v


def test_solid_body_wind_lands_on_the_edge_normals():
    u, v = _rotation(20.0, np.pi / 4)
    grid, m = _grid_metrics(level=4)
    col = _columns(_era5(u=u, v=v), grid, m)
    vn = np.asarray(edge_normal_tendency(col["u"], col["v"], grid))
    el, eo = np.asarray(grid.edge_lat)[:, None], np.asarray(grid.edge_lon)[:, None]
    ones = np.ones((1, m.nlev))
    exact = ic.uv_to_normal(u(el, eo) * ones, v(el, eo) * ones, grid)
    err = float(np.abs(vn - exact).max())
    print(f"solid-body vn max error, level 4: {err:.4e} m/s")
    assert err < ERR_TOL


def test_target_below_the_terrain_is_refused():
    grid, m = _grid_metrics()
    z = np.asarray(m.z_mc).copy()
    z[0, -1] = float(m.topography[0]) - 1.0
    with pytest.raises(ValueError, match="below the model terrain"):
        era5_to_height_columns(_era5(), grid.cell_lat, grid.cell_lon, m.topography, z,
                               moist=False)


def test_zero_filled_geopotential_under_terrain_is_refused():
    grid, m = _grid_metrics()
    with pytest.raises(ValueError, match="all zero"):
        _columns(_era5(phis=0.0), grid, m)


def test_icon_triangles_filter_the_terrain():
    """The ICON column mesh carries its edge neighbours, so the terrain
    product's masked diffusion runs (it was skipped: no neighbour table):
    symmetric 3-neighbour relation, area integral kept, peak lowered."""
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import build_icon_column_mesh
    from legoesm.grids.topography import masked_diffusion, neighbour_table
    grid = create_icon_grid(3)
    mesh = build_icon_column_mesh(grid, constants.Omega)
    table = neighbour_table(mesh)
    assert table is not None
    nb, area = table
    n = int(mesh.nCells)
    assert nb.shape == (3, n)
    pairs = {(i, int(j)) for i in range(n) for j in nb[:, i]}
    assert len(pairs) == 3 * n and all((j, i) in pairs for i, j in pairs)
    lat, lon = np.asarray(mesh.latCell), np.asarray(mesh.lonCell)
    z = 3000.0 * np.exp(-((lat - 0.5) ** 2 + (lon - 1.0) ** 2) / 0.05)
    out = masked_diffusion(z, np.ones(n), nb, area, passes=4)
    np.testing.assert_allclose(np.sum(area * out), np.sum(area * z), rtol=1e-13)
    assert out.max() < z.max()


def test_file_terrain_bins_onto_the_triangles():
    """A terrain file binned onto the ICON triangles: the 4-slot corner
    ring repeats a vertex (no edge there) and a triangle has up to 12 corner
    neighbours (a ValueError before: 'a cell centre lies on one of its
    edges'); each centre owns itself and a uniform field stays uniform."""
    from legoesm.atmosphere.dynamics.gcm.icon_nh_column import build_icon_column_mesh
    from legoesm.grids.topography import grid_ownership, grid_terrain_product, point_owner
    mesh = build_icon_column_mesh(create_icon_grid(3), constants.Omega)
    own = grid_ownership(mesh)
    assert own["nb"].shape[0] == 12
    n = int(mesh.nCells)
    np.testing.assert_array_equal(
        point_owner(mesh.latCell, mesh.lonCell, mesh.latCell, mesh.lonCell, **own),
        np.arange(n))
    lat = np.arange(-89.75, 90.0, 0.5)
    lon = np.arange(0.25, 360.0, 0.5)
    z, f = grid_terrain_product(mesh, lat, lon, np.full((lat.size, lon.size), 1000.0))
    np.testing.assert_allclose(z, 1000.0, rtol=1e-12)
    np.testing.assert_allclose(f, 1.0, rtol=0.0, atol=1e-12)
