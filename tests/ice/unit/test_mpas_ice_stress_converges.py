"""MPAS sea-ice stress force and strain rates: curvature of the sphere, exact budgets (#3249).

East and north turn from cell to cell. The operators before took the gradients of the
components alone: errors of 100 % and more poleward of 60 degrees at any resolution.
Now the force is the exact adjoint of the strain rates and solid rotation has no
strain, so any stress and wind close torque and work to round-off.
"""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.test_util import check_grads

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids import horizontal_kinematics
from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_regional_voronoi_mesh, create_voronoi_mesh
from legoesm.ice import dynamics
from legoesm.parallel.voronoi_partition import (
    build_local_mesh,
    partition_voronoi_mesh,
    reorder_voronoi_for_sharding,
)

pytestmark = pytest.mark.skipif(
    not jax.config.jax_enable_x64, reason="needs JAX_ENABLE_X64=1")

C = np.array([[1.0, 0.4, -0.3], [0.4, -0.5, 0.7], [-0.3, 0.7, 0.2]])
A = np.array([0.3, -0.8, 0.5])
strain_rates = jax.jit(horizontal_kinematics.strain_rates)
stress_divergence = jax.jit(dynamics.stress_divergence)


def _holes():
    """The globe without a tenth of its cells, whose neighbours point to nothing (-1)."""
    mesh = create_voronoi_mesh(3)
    gone = np.random.default_rng(4).random(mesh.nCells) < 0.1
    left = lambda cells: np.where(gone[np.asarray(cells)], -1, np.asarray(cells))  # noqa: E731
    return mesh._replace(cellsOnVertex=jnp.asarray(left(mesh.cellsOnVertex)),
                         cellsOnCell=jnp.asarray(np.where(gone, -1, left(mesh.cellsOnCell))))


MESHES = {
    "globe": lambda: create_voronoi_mesh(3), "globe with holes": _holes,
    "globe with ghost cells": lambda: reorder_voronoi_for_sharding(create_voronoi_mesh(3), 5),
    "region with a rim": lambda: create_regional_voronoi_mesh((0.0, 40.0), (55.0, 80.0), 300.0)}


@pytest.fixture(autouse=True)
def fp64_policy():
    old = get_policy()
    set_policy(PrecisionPolicy.fp64())
    yield
    set_policy(old)


def _frame(mesh):
    """Position, east and north of every cell."""
    lat, lon = np.asarray(mesh.latCell, np.float64), np.asarray(mesh.lonCell, np.float64)
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    e = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    return r, e, np.cross(r, e)


def _dot(a, b):
    return np.sum(a * b, -1)


def _force(mesh, dtype):
    """S = tangent part of the constant tensor C; exactly div S = -3 P C r / R."""
    r, x, y = _frame(mesh)
    q = lambda p, t: jnp.asarray(np.einsum("...i,ij,...j", p, C, t), dtype)  # noqa: E731
    want = -3.0 * r @ C / float(mesh.radius)
    return stress_divergence(q(x, x), q(y, y), q(x, y), mesh), [_dot(want, b) for b in (x, y)]


def _strain(mesh, dtype):
    """u = (q.r) (A x r): exactly eps = sym(P q, A x r) / R, all three components."""
    r, x, y = _frame(mesh)
    q, w = np.array([0.2, 0.9, -0.4]), np.cross(A, r)
    u = (r @ q)[:, None] * w
    want = (x @ q * _dot(w, x), y @ q * _dot(w, y), 0.5 * (x @ q * _dot(w, y) + y @ q * _dot(w, x)))
    got = strain_rates(*(jnp.asarray(_dot(u, b), dtype) for b in (x, y)), mesh)
    return got, [k / float(mesh.radius) for k in want]


@functools.cache
def _error(what, level, dtype=jnp.float64):
    """RMS error over the rms of the exact field, by latitude and at the pentagons."""
    mesh = create_voronoi_mesh(level)
    got, want = what(mesh, dtype)
    lat, area = np.degrees(np.abs(np.asarray(mesh.latCell))), np.asarray(mesh.areaCell)
    kinds = {"0-60": lat < 60, "60-75": (lat >= 60) & (lat < 75), "75-90": lat >= 75,
             "pentagons": np.asarray(mesh.nEdgesOnCell) == 5}
    bad = sum((np.asarray(g) - w) ** 2 for g, w in zip(got, want))
    return {k: np.sqrt(np.average(bad[m], weights=area[m])
                       / np.average(sum(w**2 for w in want)[m], weights=area[m]))
            for k, m in kinds.items()}


# RMS errors measured at level 4 (2562 cells); the limits are 1.25 x these. Before:
# force 0.29, 0.97, 2.7, 0.47; strain 0.70, 1.9, 5.7, 0.76, the same at every level.
MEASURED = {_force: {"0-60": 2.45e-3, "60-75": 2.57e-3, "75-90": 2.30e-3, "pentagons": 1.26e-3},
            _strain: {"0-60": 2.34e-3, "60-75": 2.15e-3, "75-90": 1.94e-3, "pentagons": 1.52e-3}}


@pytest.mark.parametrize("what", MEASURED)
def test_error_converges_at_second_order_at_every_latitude(what):
    coarse, fine = _error(what, 3), _error(what, 4)
    for kind, measured in MEASURED[what].items():
        assert fine[kind] < 1.25 * measured, fine
        assert coarse[kind] / fine[kind] > 3.0, (kind, coarse, fine)


@pytest.mark.parametrize("what", MEASURED)
def test_float32_is_as_accurate(what):
    ref = _error(what, 4)
    set_policy(PrecisionPolicy.fp32())
    single = _error(what, 4, jnp.float32)
    assert all(abs(single[k] - ref[k]) < 0.02 * ref[k] for k in ref), (single, ref)


def _work_and_loss(mesh, wind, stress):
    """Work of the force and energy the strain rates take from the ice, per cell."""
    wind, stress = ([jnp.asarray(q) for q in fields] for fields in (wind, stress))
    fx, fy = stress_divergence(*stress, mesh)
    e11, e22, e12 = strain_rates(*wind, mesh)
    work = mesh.areaCell * (wind[0] * fx + wind[1] * fy)
    loss = horizontal_kinematics.ice_stencil(mesh)[2] * (
        e11 * stress[0] + e22 * stress[1] + 2 * e12 * stress[2])
    return np.asarray(work), np.asarray(loss)


@pytest.mark.parametrize("kind", MESHES)
def test_torque_and_work_close(kind):
    """Random stress, random land without. Budget of the ice cells: torque of the force
    + torque on the land cells (the coast) = 0. Work = loss for wind on ice only and for
    wind everywhere, which weighs the force on every land cell too."""
    mesh = MESHES[kind]()
    r, x, y = _frame(mesh)
    area, rng = np.asarray(mesh.areaCell), np.random.default_rng(0)
    ice = rng.random(area.shape) > 0.3
    stress, wind = rng.normal(size=(3, *area.shape)) * ice, rng.normal(size=(2, *area.shape))
    fx, fy = (np.asarray(f) for f in stress_divergence(*map(jnp.asarray, stress), mesh))
    force = (area * fx)[:, None] * x + (area * fy)[:, None] * y
    torque, size = np.cross(r, force), np.sum(np.linalg.norm(force, axis=-1))
    on_ice, on_coast = (torque[m].sum(0) for m in (ice, ~ice))
    assert np.linalg.norm(on_ice + on_coast) < 1e-13 * size
    assert np.linalg.norm(on_coast) > 1e-3 * size
    for wind in (wind * ice, wind):
        work, loss = _work_and_loss(mesh, wind, stress)
        assert abs(work.sum() + loss.sum()) < 1e-12 * np.abs(loss).sum()
    loss_area = np.asarray(horizontal_kinematics.ice_stencil(mesh)[2])
    assert np.all(loss_area >= 0)
    if kind == "globe":
        assert abs(loss_area.sum() / area.sum() - 1) < 0.005


@pytest.mark.parametrize("kind", MESHES)
def test_solid_rotation_has_no_strain(kind):
    mesh = MESHES[kind]()
    r, x, y = _frame(mesh)
    for axis in np.eye(3):
        wind = np.cross(axis, r)
        eps = strain_rates(*(jnp.asarray(_dot(wind, b)) for b in (x, y)), mesh)
        assert max(float(jnp.max(jnp.abs(e))) for e in eps) * float(mesh.radius) < 1e-12


def test_seam_of_a_periodic_channel_is_refused():
    """The cells on its two sides touch but lie 40 degrees apart: NaN, not a wrong strain."""
    mesh = create_regional_voronoi_mesh((0.0, 40.0), (55.0, 80.0), 300.0, periodic_x=True)
    near = np.asarray(mesh.cellsOnCell)
    lon = np.degrees(np.asarray(mesh.lonCell))
    seam = np.any((near >= 0) & (np.abs(lon[near] - lon) > 20.0), axis=0)
    ones = jnp.ones(lon.shape)
    for field in strain_rates(ones, ones, mesh) + stress_divergence(ones, ones, ones, mesh):
        lost = np.isnan(np.asarray(field))
        assert np.array_equal(lost, seam) and 0 < seam.sum() < 0.5 * seam.size


def test_cells_without_a_whole_triangle_carry_nothing():
    """Parts of the mesh without halo, down to a single cell: zero, not NaN, where no
    triangle has its three cells; the other cells work with the triangles they have."""
    mesh = create_voronoi_mesh(2)
    owner = np.where(np.random.default_rng(7).random(mesh.nCells) < 0.5, 1, 2)
    owner[0] = 0
    for rank in (0, 1):
        part = partition_voronoi_mesh(mesh, 3, rank, cell_owner=owner, halo_depth=0)
        local = build_local_mesh(mesh, part)
        whole = np.append(np.all(np.asarray(local.cellsOnVertex) >= 0, axis=0), False)
        alone = ~np.any(whole[np.asarray(local.verticesOnCell)], axis=0)
        assert alone.sum() == 1 if rank == 0 else 10 < alone.sum() < alone.size - 10
        rng = np.random.default_rng(8)
        u, v, *s = (jnp.asarray(q) for q in rng.normal(size=(5, alone.size)))
        for field in strain_rates(u, v, local) + stress_divergence(*s, local):
            assert np.all(np.isfinite(field))
            np.testing.assert_array_equal(np.asarray(field) == 0.0, alone)


def test_every_grid_gets_its_stencil():
    cube = create_cubed_sphere(4)
    for got, want in zip(horizontal_kinematics.ice_stencil(cube),
                         horizontal_kinematics.cubed_sphere_ice_stencil(cube), strict=True):
        np.testing.assert_array_equal(got, want)
    assert horizontal_kinematics.ice_stencil(create_latlon_grid(8, 16)) is None


def test_corner_beyond_the_circumcentre_keeps_its_force():
    """One triangle, 157 degrees wide at its first cell. The stress there has no share in
    the triangle, but the other two still pull on the cell: no net torque, work = loss."""
    mesh = create_voronoi_mesh(2)
    trio = np.asarray(mesh.cellsOnVertex)[:, 0]
    lat, lon = jnp.asarray([0.0, 0.02, 0.02]), jnp.asarray([0.0, 0.1, -0.1])
    mesh = mesh._replace(
        latCell=mesh.latCell.at[trio].set(lat), lonCell=mesh.lonCell.at[trio].set(lon),
        cellsOnVertex=mesh.cellsOnVertex.at[:, 1:].set(-1),
        areaTriangle=mesh.areaTriangle.at[0].set(0.002 * mesh.radius**2))
    r, x, y = _frame(mesh)
    rng = np.random.default_rng(6)
    s = rng.normal(size=(3, *mesh.latCell.shape))
    fx, fy = (np.asarray(mesh.areaCell * f) for f in stress_divergence(*map(jnp.asarray, s), mesh))
    force = fx[:, None] * x + fy[:, None] * y
    size = np.linalg.norm(force, axis=-1)
    share = np.asarray(horizontal_kinematics.ice_stencil(mesh)[2])[trio]
    assert share[0] == 0.0 and np.all(share[1:] > 0.0)
    assert size[trio[0]] > 0.1 * size.sum()
    assert np.linalg.norm(np.cross(r, force).sum(0)) < 1e-13 * size.sum()
    work, loss = _work_and_loss(mesh, rng.normal(size=(2, *size.shape)), s)
    assert np.all(loss[trio[1:]] != 0.0)
    assert abs(work.sum() + loss.sum()) < 1e-13 * np.abs(loss).sum()


@pytest.mark.parametrize("solver", [dynamics.evp_solver, dynamics.mevp_solver])
def test_solver_keeps_the_angular_momentum(solver, monkeypatch):
    """Ice of any thickness, no wind, no water drag, no rotation of the Earth:
    the internal stress must not change sum(area m r x u)."""
    mesh = create_voronoi_mesh(2)
    r, x, y = _frame(mesh)
    area, rng = np.asarray(mesh.areaCell), np.random.default_rng(1)
    h = 1.0 + rng.random(area.shape)
    u, v = 0.1 * rng.normal(size=(2, *area.shape))
    s = 1e4 * rng.normal(size=(3, *area.shape))
    z = jnp.zeros(area.shape)
    monkeypatch.setattr(dynamics, "_grid_coriolis", lambda grid: z)
    out = solver(*map(jnp.asarray, (u, v, *s, h)), z + 1.0, z, z, z, z, mesh, 3600.0, 60,
                 C_ai=0.0, C_oi=0.0)

    def momentum(u, v):
        wind = np.asarray(u)[:, None] * x + np.asarray(v)[:, None] * y
        return (area * h)[:, None] * np.cross(r, wind)
    before, after = momentum(u, v), momentum(*out[:2])
    size = np.sum(np.linalg.norm(before, axis=-1))
    assert np.sum(np.linalg.norm(after - before, axis=-1)) > 1e-3 * size       # the stress did act
    assert np.linalg.norm((after - before).sum(0)) < 1e-12 * size


def test_gradient():
    mesh = create_voronoi_mesh(2)
    r, x, y = _frame(mesh)

    def f(k):
        s = strain_rates(k * jnp.asarray(x @ A), jnp.asarray(y @ A), mesh)
        fx, fy = stress_divergence(*s, mesh)
        return 1e12 * jnp.sum(fx**2 + fy**2) * 1e12

    check_grads(f, (1.3,), order=2, modes=("fwd", "rev"))


@pytest.mark.parametrize("solver, options", [
    (dynamics.evp_solver, {}), (dynamics.mevp_solver, {"alpha_mevp": 20.0, "beta_mevp": 20.0})])
def test_gradient_through_the_solver(solver, options):
    """Drift speed against the thickness, with land in a fifth of the cells."""
    mesh = create_voronoi_mesh(2)
    z = jnp.zeros(mesh.latCell.shape)
    cover = jnp.asarray(np.where(np.random.default_rng(2).random(z.shape) > 0.2, 0.9, 0.0))

    def f(h):
        u, v, *_ = solver(z, z, z, z, z, h * (cover > 0), cover, z + 8.0, z - 3.0, z, z, mesh,
                          3600.0, 40, differentiable=True, **options)
        return jnp.sum(u**2 + v**2)

    h, way = z + 1.5, jnp.asarray(np.random.default_rng(3).normal(size=z.shape))
    slope = jax.grad(f)(h)
    step = 1e-5
    want = (f(h + step * way) - f(h - step * way)) / (2 * step)
    assert np.all(np.isfinite(slope)) and abs(want) > 0
    assert abs(jnp.sum(slope * way) - want) < 1e-5 * abs(want)
