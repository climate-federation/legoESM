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
    slab = _era5(q=q)
    # Self-consistent moist source: the raw terrain uses T_v as well.
    slab = slab._replace(p_s=np.full_like(slab.p_s, P0 * np.exp(
        -PHIS_RAW / (constants.R_d * Tv))))
    col = _columns(slab, grid, m, moist=True)
    z = np.asarray(m.z_mc)
    p_s = P0 * np.exp(-constants.g * np.asarray(m.topography) / (constants.R_d * Tv))
    ref = p_s[:, None] * np.exp(-constants.g * (z - np.asarray(m.topography)[:, None])
                                / (constants.R_d * Tv))
    np.testing.assert_allclose(col["p"], ref, rtol=1e-12)
    np.testing.assert_allclose(col["q"], q, rtol=1e-12)


def test_varying_humidity_surface_pressure_and_inventory_audit():
    """B29 at the surface with varying q; independently report the full
    column's known mass/water residuals, not just pressure-level agreement.

    Synthetic constant T_v, q = 0.01 p/P0 on the supplied levels, held at
    the top as the converter specifies. The analytic pressure-coordinate
    water integral includes that held extension up to the finite model lid.
    """
    import json
    from legoesm.thermo import virtual_temperature
    grid, m = _grid_metrics()
    slab = _era5()
    q_source = np.broadcast_to(0.01 * PLEV / P0, slab.q.shape).copy()
    T_source = T0 / np.asarray(virtual_temperature(np.ones_like(q_source), q_source))
    slab = slab._replace(T=T_source, q=q_source)
    zs = np.asarray(m.topography)
    z = np.concatenate([np.asarray(m.z_mc), zs[:, None]], axis=1)
    col = era5_to_height_columns(slab, grid.cell_lat, grid.cell_lon, zs, z, moist=True)
    ps = P0 * np.exp(-constants.g * zs / (constants.R_d * T0))
    # This assertion is the B29 revert control; no conservation tolerance is
    # relaxed to accommodate the separate discrete-adjustment residual below.
    np.testing.assert_allclose(col["p"][:, -1], ps, rtol=1e-12)
    q = col["q"][:, :-1]
    native = ic.state_from_columns(
        grid, m, T_v=virtual_temperature(col["T"][:, :-1], q), p=col["p"][:, :-1],
        vn=edge_normal_tendency(col["u"][:, :-1], col["v"][:, :-1], grid),
        tracers=jax.numpy.asarray(q[:, :, None]))
    mass_layer = np.asarray(native.rho * m.ddqz_z_full)
    mass, water = mass_layer.sum(axis=1), (mass_layer * q).sum(axis=1)
    pt = P0 * np.exp(-constants.g * np.asarray(m.z_ifc)[:, 0] / (constants.R_d * T0))
    assert np.all(pt < PLEV[0]) and np.all(ps > PLEV[0])
    ref_mass = (ps - pt) / constants.g
    # Integral q dp/g: q is constant above the supplied top, linear in p below.
    ref_water = (0.01 * PLEV[0] / P0 * (PLEV[0] - pt)
                 + 0.01 / (2 * P0) * (ps ** 2 - PLEV[0] ** 2)) / constants.g
    area = np.asarray(grid.cell_area)
    audit = {"fixture": "constant-Tv-q-linear-pressure", "n_columns": int(ps.size)}
    for key, residual in (("total_mass_kg_m2", mass - ref_mass),
                           ("water_kg_m2", water - ref_water),
                           ("dry_mass_kg_m2", mass - water - (ref_mass - ref_water))):
        audit[key] = float(np.sum(area * residual) / area.sum())
        audit[key + "_max_abs"] = float(np.max(np.abs(residual)))
    print("\nVARYING_Q_IC_BUDGET " + json.dumps(audit, sort_keys=True))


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


def test_pressure_level_inventory_known_answer():
    """Independent q linear in pressure, boundaries on supplied levels."""
    from legoesm.training.era5_to_state import pressure_level_inventory
    ps = np.array([PLEV[-1], PLEV[-2]])
    area = np.array([2.0, 3.0])
    q = np.broadcast_to(0.01 * PLEV / P0, (2, PLEV.size))
    got = pressure_level_inventory(PLEV, q, ps, area, p_top=PLEV[0])
    water = np.sum(area * 0.01 * (ps ** 2 - PLEV[0] ** 2) / (2 * P0 * constants.g))
    air = np.sum(area * (ps - PLEV[0]) / constants.g)
    np.testing.assert_allclose(got["water_vapour_kg"], water, rtol=1e-12)
    np.testing.assert_allclose(got["dry_air_kg"], air-water, rtol=1e-12)


@pytest.mark.parametrize("reverse_lat,radius_factor", [(False, 1.0), (True, 1.0), (False, 2.0)])
def test_inventory_report_known_answer_and_planted_loss(reverse_lat, radius_factor):
    """A constant-q column with exact finite-lid mass; a 1% density loss
    must fail the same inventory equality and be reported quantitatively."""
    from legoesm.training.era5_to_state import era5_icon_inventory
    from legoesm.thermo import virtual_temperature
    grid, m = _grid_metrics(nlev=40, h0=0.0)
    grid = grid._replace(radius=grid.radius * radius_factor,
                         cell_area=grid.cell_area * radius_factor ** 2)
    q = 0.01
    Tv = float(virtual_temperature(T0, q))
    slab = _era5(q=q, phis=0.0)
    if reverse_lat:
        slab = slab._replace(lat=slab.lat[::-1], **{name: getattr(slab, name)[::-1]
                             for name in ("T", "u", "v", "q", "p_s", "sst", "phis")})
    col = _columns(slab, grid, m, moist=True)
    native = ic.state_from_columns(grid, m, T_v=np.full_like(col["T"], Tv),
                                    p=col["p"], vn=np.zeros((grid.n_edges, m.nlev)),
                                    tracers=jax.numpy.full(col["T"].shape+(1,), q))
    # Exact finite-lid integral, deliberately independent of the discrete
    # hydrostatic adjustment whose offset the diagnostic is meant to expose.
    air_column = P0 * (1-np.exp(-constants.g * np.asarray(m.z_ifc)[:, 0]
                               / (constants.R_d * Tv))) / constants.g
    rho = air_column[:, None] / (np.asarray(m.z_ifc)[:, 0, None]
                                * np.ones_like(col["T"]))
    native = native._replace(rho=jax.numpy.asarray(rho))
    before = [np.asarray(x).tobytes() for x in jax.tree.leaves(native)]
    report = era5_icon_inventory(slab, grid, m, native, ("q_v",), moist=True)
    np.testing.assert_allclose(sum(report["stages"]["source_full"].values()),
                               4*np.pi*grid.radius**2*P0/constants.g, rtol=1e-12)
    expected = {"dry_air_kg": float(np.sum(grid.cell_area * air_column) * (1-q)),
                "water_vapour_kg": float(np.sum(grid.cell_area * air_column) * q)}

    def assert_inventory(value):
        for key in expected:
            np.testing.assert_allclose(value["stages"]["model"][key], expected[key], rtol=1e-12)
    assert_inventory(report)
    for key in expected:
        np.testing.assert_allclose(report["stages"]["finite_lid"][key], expected[key], rtol=1e-12)
        np.testing.assert_allclose(report["stages"]["height_sampled"][key], expected[key], rtol=1e-12)
        increments = sum(stage[key] for stage in report["increments_kg"].values())
        np.testing.assert_allclose(increments, report["model_minus_source_kg"][key], rtol=1e-12)
    assert before == [np.asarray(x).tobytes() for x in jax.tree.leaves(native)]
    lost = era5_icon_inventory(slab, grid, m, native._replace(rho=0.99*native.rho),
                               ("q_v",), moist=True)
    with pytest.raises(AssertionError):
        assert_inventory(lost)
    for key in expected:
        np.testing.assert_allclose(report["stages"]["model"][key]-lost["stages"]["model"][key],
                                   0.01 * expected[key], rtol=1e-12)
    print("INVENTORY_CONTROL caught 1% nonzero dry-air and water loss; state bit-identical")
