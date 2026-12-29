"""Check the vector lift against solid-body relative vorticity at cell centres.

Scalar interpolation blends face-local wind components across panel seams
without rotating them. Its error should exceed the vector lift's by a wide
margin.

The cells at the cube corners are checked on their own (#2976): they are too
few to show up in an area RMS, and their error used not to shrink at all.
"""
from __future__ import annotations

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from legoesm.grids.cubed_sphere import (  # noqa: E402
    create_cubed_sphere,
    lonlat_to_cartesian,
    rotate_winds_geo_to_grid,
    unit_vect_latlon,
)
from legoesm.grids.cubed_sphere_cdgrid import (  # noqa: E402
    create_cubed_sphere_cdgrid,
)
from legoesm.grids.halo import pad_halo_vector  # noqa: E402
from legoesm.core.operators_cdgrid import (  # noqa: E402
    cgrid_divergence,
    interp_center_to_corner,
    center_to_dgrid_vector,
    dgrid_to_cgrid,
    dgrid_vorticity,
)


_EQUATORIAL_SPEED = 30.0  # m/s
_C36_RMS_LIMIT = 15e-9  # s^-1; main 11.45e-9, pre-#2483 48.94e-9 (vote 2026-12-18, 3-0)


def _balanced_jet_cc_winds(n: int, nlev: int):
    """Smooth zonal jet (u_geo ∝ cos lat, v_geo = 0) in the cube cell-centre
    face-local basis — the field whose face-local components are discontinuous
    across panel seams and so expose the scalar-vs-vector lift difference.
    """
    grid = create_cubed_sphere(n)
    cd = create_cubed_sphere_cdgrid(grid)
    lat = jnp.asarray(grid.lat)  # (6, n, n)
    u_geo = (_EQUATORIAL_SPEED * jnp.cos(lat))[..., None] * jnp.ones((1, 1, 1, nlev))
    v_geo = jnp.zeros_like(u_geo)
    # pad_halo_vector_4d rotates the inputs back with the base grid's
    # cell-centre angles. The four-edge mean is a D-grid output diagnostic
    # and would put a second rotation error into this input fixture.
    ca = grid.cos_angle[..., None]
    sa = grid.sin_angle[..., None]
    u_fl = ca * u_geo + sa * v_geo
    v_fl = -sa * u_geo + ca * v_geo
    return cd, u_fl, v_fl


def _vorticity_error(cd, u_d, v_d):
    """Area-weighted RMS error (s^-1) on the first of four identical levels."""
    grid = cd.base
    lat = np.asarray(grid.lat, dtype=float)
    exact = 2 * _EQUATORIAL_SPEED * np.sin(lat) / grid.radius
    actual = np.asarray(dgrid_vorticity(u_d, v_d, cd))[..., 0]
    return np.sqrt(np.average((actual - exact) ** 2, weights=np.asarray(grid.area)))


def test_vector_lift_solid_body_vorticity():
    n, nlev = 36, 4
    cd, u_fl, v_fl = _balanced_jet_cc_winds(n, nlev)
    vector = _vorticity_error(cd, *center_to_dgrid_vector(u_fl, v_fl, cd))

    # Negative control using the same face-local winds without halo rotation.
    uv = jnp.stack([u_fl, v_fl], axis=-1).reshape(6, n, n, nlev * 2)
    uvd = interp_center_to_corner(uv, cd).reshape(6, n + 1, n + 1, nlev, 2)
    scalar = _vorticity_error(cd, uvd[..., 0], uvd[..., 1])

    print(f"C36 RMS (s^-1) vector={vector:.6e} scalar={scalar:.6e}")
    assert vector < _C36_RMS_LIMIT
    assert scalar > _C36_RMS_LIMIT
    assert vector < scalar / 5.0


def test_vector_lift_vorticity_converges():
    def error(n):
        cd, u_fl, v_fl = _balanced_jet_cc_winds(n, 4)
        return _vorticity_error(cd, *center_to_dgrid_vector(u_fl, v_fl, cd))

    coarse, fine = error(24), error(48)
    print(f"RMS (s^-1) C24={coarse:.6e} C48={fine:.6e} C48/C24={fine/coarse:.6f}")
    assert fine < coarse


# ---- cube corners (#2976) ------------------------------------------------

# Harmonic polynomial psi of degree l: the wind P x grad(psi) on the unit
# sphere has the curl -l (l + 1) psi and no divergence.
_WINDS = {
    "rotation_x": (lambda p: -p[0], 1),
    "rotation_y": (lambda p: -p[1], 1),
    "rotation_z": (lambda p: -p[2], 1),
    "wave_2": (lambda p: p[0] * p[2], 2),
    "wave_4": (lambda p: p[0]**4 - 6 * p[0]**2 * p[1]**2 + p[1]**4, 4),
}


def _harmonic_wind(grid, name):
    """Face-local cell-centre wind [m/s] and its curl times the radius."""
    psi, degree = _WINDS[name]
    points = jnp.stack(lonlat_to_cartesian(grid.lon, grid.lat), -1)
    flat = points.reshape(-1, 3)
    wind = jnp.cross(flat, jax.vmap(jax.grad(psi))(flat)).reshape(points.shape)
    east, north = unit_vect_latlon(grid.lon, grid.lat)
    u, v = rotate_winds_geo_to_grid(
        jnp.sum(wind * east, -1), jnp.sum(wind * north, -1), grid.angle)
    curl = -degree * (degree + 1) * jax.vmap(psi)(flat).reshape(grid.lon.shape)
    return _EQUATORIAL_SPEED * u, _EQUATORIAL_SPEED * v, _EQUATORIAL_SPEED * curl


def _grids(gnomonic, n, duogrid=False):
    grid = create_cubed_sphere(
        n, gnomonic=gnomonic, dtype=jnp.float64, use_duogrid=duogrid)
    return grid, create_cubed_sphere_cdgrid(grid, metric_dtype=jnp.float64)


@pytest.mark.parametrize("gnomonic", ["ed", "equiangular"])
def test_vorticity_and_divergence_converge_in_the_cube_corner_cells(gnomonic):
    """RMS error over the 24 corner cells, C24 -> C48 -> C96, every wind.

    A corner wind error e gives a vorticity error e / dx, so this fails unless
    the winds at the vertex AND at the edge nodes next to it are better than
    first order.
    """
    errors = {}
    for n in (24, 48, 96):
        grid, cd = _grids(gnomonic, n)
        for name in _WINDS:
            u, v, curl = _harmonic_wind(grid, name)
            u_d, v_d = center_to_dgrid_vector(u, v, cd)
            for what, field in (
                    ("vorticity", dgrid_vorticity(u_d, v_d, cd) * grid.radius - curl),
                    ("divergence", cgrid_divergence(
                        *dgrid_to_cgrid(u_d, v_d, cd), cd) * grid.radius)):
                corner = np.asarray(field)[:, ::n - 1, ::n - 1]
                errors.setdefault((name, what), []).append(
                    np.sqrt(np.mean(corner**2)))
    for key, err in errors.items():
        print(gnomonic, key, ["%.4f" % e for e in err])
        # first order halves the error at each refinement
        assert err[1] < 0.7 * err[0] and err[2] < 0.7 * err[1], (key, err)


@pytest.mark.parametrize("gnomonic, duogrid, reach", [
    ("ed", False, 1), ("equiangular", False, 0), ("ed", True, -1)])
def test_only_nodes_at_a_cube_vertex_leave_the_four_point_mean(
        gnomonic, duogrid, reach):
    """Every other node is bit for bit the 4-point mean of the stored halo.
    The exceptions are the vertices and, on the ocean's grid, the edge nodes
    beside them; the Duo-Grid lift has none."""
    n = 12
    grid, cd = _grids(gnomonic, n, duogrid)
    rng = np.random.default_rng(12)
    u, v = (jnp.asarray(rng.standard_normal((6, n, n))) for _ in range(2))
    pads = pad_halo_vector(
        u, v, grid.cos_angle, grid.sin_angle, grid.cos_angle_padded,
        grid.sin_angle_padded, duogrid=grid.duogrid,
        interp_offsets=None if duogrid else grid.halo_interp_offsets)
    steps = np.minimum(np.arange(n + 1), n - np.arange(n + 1))
    near = np.broadcast_to(steps[:, None] + steps <= reach, (6, n + 1, n + 1))
    for got, pad in zip(center_to_dgrid_vector(u, v, cd), pads):
        mean = 0.25 * (pad[:, :-1, :-1] + pad[:, 1:, :-1]
                       + pad[:, :-1, 1:] + pad[:, 1:, 1:])
        got, mean = np.asarray(got), np.asarray(mean)
        assert np.array_equal(got[~near], mean[~near])
        assert np.all(got[near] != mean[near])


@pytest.mark.parametrize("gnomonic, n", [("ed", 8), ("equiangular", 1)])
def test_levels_of_the_lift_match_the_single_level_lift(gnomonic, n):
    """The branch with levels treats the vertices like the one without, down
    to one cell per face, where every node is a cube vertex."""
    _, cd = _grids(gnomonic, n)
    rng = np.random.default_rng(2976)
    u, v = (jnp.asarray(rng.standard_normal((6, n, n, 2))) for _ in range(2))
    for both, one in zip(center_to_dgrid_vector(u, v, cd),
                         center_to_dgrid_vector(u[..., 1], v[..., 1], cd)):
        np.testing.assert_allclose(both[..., 1], one, rtol=0, atol=1e-13)
