"""Unit tests for the SCVT/Voronoi cell → lat-lon CMIP regrid (G9).

Covers ``compute_voronoi_to_latlon_weights`` + ``apply_voronoi_to_latlon``
/ ``apply_voronoi_to_latlon_3d`` in ``legoesm.grids.regridding`` and that
the ``DiagnosticCollector`` CMIP setup no longer rejects an MPAS grid.
"""
from __future__ import annotations

import numpy as np
import pytest

from legoesm.grids.regridding import (
    apply_voronoi_to_latlon,
    apply_voronoi_to_latlon_3d,
    compute_voronoi_to_latlon_weights,
    inverse_distance_weights,
    latlon_to_xyz,
)
from legoesm.grids.voronoi import create_voronoi_mesh


@pytest.fixture(scope="module")
def mesh():
    # Level-3 SCVT mesh = 642 cells; cheap and enough to exercise the regrid.
    return create_voronoi_mesh(3, lloyd_iterations=10)


def test_weights_shapes_and_normalization(mesh):
    w = compute_voronoi_to_latlon_weights(
        np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
        n_lon=72, n_lat=37,
    )
    assert w.idx.shape == w.w.shape and w.idx.shape[0] == 37 * 72
    # Shares of the box: non-negative, rows sum to 1.
    assert w.w.min() >= 0.0
    np.testing.assert_allclose(w.w.sum(axis=1), 1.0, atol=1e-12)
    # Indices are valid cell ids.
    assert w.idx.min() >= 0 and w.idx.max() < mesh.latCell.shape[0]


def test_constant_field_is_preserved(mesh):
    """A constant cell field must regrid to the same constant everywhere
    (partition of unity)."""
    w = compute_voronoi_to_latlon_weights(
        np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
        n_lon=72, n_lat=37,
    )
    field = np.full(mesh.latCell.shape[0], 287.5)
    out = apply_voronoi_to_latlon(field, w)
    assert out.shape == (37, 72)
    np.testing.assert_allclose(out, 287.5, atol=1e-10)


def test_smooth_field_gives_its_box_mean(mesh):
    """cos²lat on 15 degree boxes against its analytic box mean."""
    centres = -90.0 + 7.5 + 15.0 * np.arange(12)
    w = compute_voronoi_to_latlon_weights(
        np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
        n_lon=24, n_lat=12, lat_cent=centres,
    )
    out = apply_voronoi_to_latlon(np.cos(np.asarray(mesh.latCell)) ** 2, w)
    s = np.sin(np.deg2rad(-90.0 + 15.0 * np.arange(13)))
    expected = 1.0 - (s[1:] ** 3 - s[:-1] ** 3) / (3.0 * (s[1:] - s[:-1]))
    # Coarse 642-cell mesh → loose tolerance, but must track the structure.
    assert np.max(np.abs(out - expected[:, None])) < 0.05


def test_box_means_see_every_cell(mesh):
    """White noise per cell on 30 degree boxes (about 10 cells each): the output is the
    area mean of the box (brute force, 120 x 120 points per box) and keeps the global
    integral; the three cells nearest to the box centre give neither."""
    lat_c, lon_c = np.asarray(mesh.latCell), np.asarray(mesh.lonCell)
    centre, field = latlon_to_xyz(lat_c, lon_c), np.random.default_rng(3).standard_normal(lat_c.size)
    rows = -75.0 + 30.0 * np.arange(6)
    w = compute_voronoi_to_latlon_weights(lat_c, lon_c, n_lon=12, n_lat=6, lat_cent=rows)
    out = apply_voronoi_to_latlon(field, w)

    s, step = np.sin(np.deg2rad(-90.0 + 30.0 * np.arange(7))), (np.arange(120) + 0.5) / 120
    want = np.empty((6, 12))
    for j in range(6):
        la = np.arcsin(s[j] + step * (s[j + 1] - s[j]))
        for i in range(12):
            la2, lo2 = np.meshgrid(la, np.deg2rad(w.lon_cent[i] - 15.0 + 30.0 * step))
            want[j, i] = field[(latlon_to_xyz(la2, lo2) @ centre.T).argmax(-1)].mean()
    area = np.diff(s)[:, None] / 24.0
    true_mean = float((np.asarray(mesh.areaCell) * field).sum() / np.asarray(mesh.areaCell).sum())
    la2, lo2 = np.meshgrid(np.deg2rad(rows), np.deg2rad(w.lon_cent), indexing="ij")
    i3, w3 = inverse_distance_weights(centre, latlon_to_xyz(la2, lo2).reshape(-1, 3), 3)
    nearest = (field[i3] * w3).sum(1).reshape(6, 12)

    def error(x):
        return (float(np.sqrt((area * (x - want) ** 2).sum())),
                abs(float((area * x).sum()) - true_mean))

    assert error(out)[0] < 0.03 and error(out)[1] < 0.005, error(out)
    assert error(nearest)[0] > 0.3 and error(nearest)[1] > 0.005, error(nearest)


@pytest.mark.parametrize("n, n_lon, n_lat", [
    (20000, 4, 2), (20000, 8, 4), (20000, 72, 36), (500, 72, 36)])
def test_no_cell_is_lost_on_any_box_size(n, n_lon, n_lat):
    """Equal-area centres (Fibonacci lattice): from boxes of 90 degrees to boxes smaller
    than a cell, every cell reaches the output with about its 1/n of the sphere."""
    k = np.arange(n) + 0.5
    rows = -90.0 + 180.0 / n_lat * (np.arange(n_lat) + 0.5)
    w = compute_voronoi_to_latlon_weights(
        np.arcsin(1.0 - 2.0 * k / n), np.mod(np.pi * (1.0 + 5.0 ** 0.5) * k, 2.0 * np.pi),
        n_lon=n_lon, n_lat=n_lat, lat_cent=rows)
    s = np.sin(np.deg2rad(np.linspace(-90.0, 90.0, n_lat + 1)))
    box = np.repeat(np.diff(s) / (2.0 * n_lon), n_lon)
    share = n * np.bincount(w.idx.ravel(), weights=(box[:, None] * w.w).ravel(), minlength=n)
    np.testing.assert_allclose(share.mean(), 1.0, rtol=1e-12)
    assert share.min() > 0.5 and share.max() < 1.6, (share.min(), share.max())
    assert share.std() < 0.1, share.std()


def test_a_single_output_row_is_refused(mesh):
    """One row has no neighbour to place its edges by; the files' bounds would be wrong."""
    with pytest.raises(ValueError, match="at least 2 output rows"):
        compute_voronoi_to_latlon_weights(
            np.asarray(mesh.latCell), np.asarray(mesh.lonCell), n_lon=2, n_lat=1)


def test_3d_field(mesh):
    w = compute_voronoi_to_latlon_weights(
        np.asarray(mesh.latCell), np.asarray(mesh.lonCell),
        n_lon=72, n_lat=37,
    )
    nlev = 5
    field = np.ones((mesh.latCell.shape[0], nlev)) * np.arange(1, nlev + 1)
    out = apply_voronoi_to_latlon_3d(field, w)
    assert out.shape == (37, 72, nlev)
    for lvl in range(nlev):
        np.testing.assert_allclose(out[..., lvl], lvl + 1, atol=1e-10)


def test_diagnostics_cmip_setup_accepts_mpas(mesh):
    """set_cmip_grid_info no longer raises for an MPAS grid; it builds the
    Voronoi regrid weights."""
    from legoesm.driver.diagnostics import DiagnosticCollector

    dc = DiagnosticCollector(
        nlev=5, sigma_full=np.linspace(0.1, 0.9, 5),
        dsigma=np.full(5, 0.2), experiment_id="amip",
        monthly_means=True, cmip_output=True, n_days=1,
        output_dir=None,
    )
    dc.set_cmip_grid_info(grid_type="mpas", grid=mesh, start_year=1979)
    assert dc._voronoi_regrid_weights is not None
    # A constant cell field regrids through the collector's 2-D path.
    field = np.full(mesh.latCell.shape[0], 300.0)
    out = dc._regrid_to_latlon_2d(field)
    assert out is not None
    np.testing.assert_allclose(out, 300.0, atol=1e-9)
