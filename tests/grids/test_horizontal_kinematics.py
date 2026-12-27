"""Full-level diagnostics on manufactured spherical winds, in float64."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
from legoesm.grids.cubed_sphere import (
    CubedSphereGrid,
    create_cubed_sphere,
    rotate_winds_geo_to_grid,
)
from legoesm.grids.factory import FV3DuoGridBundle, create_fv3_duo_grid
from legoesm.grids.gaussian import create_gaussian_grid
from legoesm.grids.horizontal_kinematics import horizontal_deformation_divergence
from legoesm.grids.icon_grid import ICONGrid, create_icon_grid
from legoesm.grids.latlon import create_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh


# Compile the static cube geometry as one operation instead of compiling
# each geometry primitive individually for each resolution.
_create_cube = jax.jit(partial(create_cubed_sphere, dtype=jnp.float64), static_argnums=0)


_CASES = {
    # Centred finite differences on the structured grids, first-order
    # Green-Gauss on the unstructured grids. Gaussian spectral convergence
    # has no fixed power law. Fourth order is a lower bound on this ladder.
    "cubed_sphere": (_create_cube, (8, 16), 2),
    "fv3_duo": (create_fv3_duo_grid, (8, 16), 2),
    # The existing polar halo limits global RMS order to one for tilted
    # flows. Axisymmetric flows retain second order through the polar rows.
    "latlon": (create_latlon_grid, (12, 24), (2, 1)),
    "voronoi": (partial(create_voronoi_mesh, lloyd_iterations=0), (1, 2, 3), 1),
    "icon": (partial(create_icon_grid, lloyd_iterations=0), (1, 2, 3), 1),
    "gaussian": (create_gaussian_grid, (4, 8, 16), 4),
}


@pytest.fixture(scope="module", autouse=True)
def _x64():
    with jax.enable_x64(True):
        yield


@pytest.fixture(scope="module", params=_CASES)
def refinement(request):
    kind = request.param
    factory, resolutions, order = _CASES[kind]
    saved_policy = get_policy()
    set_policy(PrecisionPolicy.fp64())
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.setenv("LEGOESM_MESH_CACHE_DISABLE", "1")
            grids = [factory(n) for n in resolutions]
    finally:
        set_policy(saved_policy)
    return kind, resolutions, order, grids


def _geometry(grid):
    if isinstance(grid, ICONGrid):
        return grid.cell_lat, grid.cell_lon, grid.cell_area
    if isinstance(grid, FV3DuoGridBundle):
        ci = slice(grid.ng, grid.ng + grid.n)
        return tuple(jnp.stack([gs[key][ci, ci] for gs in grid.ctx_np["gs6"]])
                     for key in ("agrid_lat", "agrid_lon", "area"))
    return grid.grid_lat, grid.grid_lon, grid.grid_area


def _radius(grid):
    return grid.ctx_np["radius"] if isinstance(grid, FV3DuoGridBundle) else grid.radius


def _grid_wind(grid, u, v):
    if isinstance(grid, CubedSphereGrid):
        return rotate_winds_geo_to_grid(u, v, grid.angle[..., None])
    return u, v


def _rms(error, area):
    axes = tuple(range(area.ndim))
    return np.sqrt(np.sum(np.asarray(error) ** 2 * np.asarray(area)[..., None], axis=axes)
                   / np.sum(area))


def test_solid_body_rotation(refinement):
    kind, resolutions, order, grids = refinement
    for n, grid in zip(resolutions, grids):
        lat, lon, area = _geometry(grid)
        # Two levels rotate about the geographic z and x axes, respectively.
        u = jnp.stack((jnp.cos(lat), -jnp.sin(lat) * jnp.cos(lon)), axis=-1)
        v = jnp.stack((jnp.zeros_like(lat), jnp.sin(lon)), axis=-1)
        hdef2, hdiv = horizontal_deformation_divergence(*_grid_wind(grid, u, v), grid)
        assert hdef2.shape == hdiv.shape == u.shape
        mean_def2 = _rms(jnp.sqrt(hdef2) * _radius(grid), area) ** 2
        rms_div = _rms(hdiv * _radius(grid), area)
        print(kind, n, "rotation normalized mean hdef2", mean_def2, "RMS hdiv", rms_div)
        if kind == "gaussian":
            # Both rotations are in the resolved spectrum. The shrinking
            # bound allows float64 transform error even at the finest T.
            bound = 1e-8 / n**order
        else:
            angular_spacing = {
                "cubed_sphere": np.pi / (2 * n),
                "fv3_duo": np.pi / (2 * n),
                "latlon": np.pi / n,
                "voronoi": 2.0 ** -n,
                "icon": 2.0 ** -n,
            }[kind]
            bound = 0.5 * angular_spacing ** np.asarray(order)
        assert np.all(mean_def2 < bound**2)
        assert np.all(rms_div < bound)


def test_manufactured_convergence(refinement):
    kind, resolutions, order, grids = refinement
    errors = []
    for grid in grids:
        lat, lon, area = _geometry(grid)
        # V = exp(q) grad_unit(q), q = a · rhat. Levels use axes z and x.
        # On the unit sphere Hess(q) = -q I and |grad(q)|² = 1 - q².
        # Thus eps = exp(q) [grad(q)⊗grad(q) - q I] / R.
        q = jnp.stack((jnp.sin(lat), jnp.cos(lat) * jnp.cos(lon)), axis=-1)
        u = jnp.exp(q) * jnp.stack((jnp.zeros_like(lat), -jnp.sin(lon)), axis=-1)
        v = jnp.exp(q) * jnp.stack((jnp.cos(lat), -jnp.sin(lat) * jnp.cos(lon)), axis=-1)
        hdef2, hdiv = horizontal_deformation_divergence(*_grid_wind(grid, u, v), grid)
        exact_hdef2 = (jnp.exp(q) * (1 - q**2)) ** 2
        exact_hdiv = jnp.exp(q) * (1 - q**2 - 2 * q)
        errors.append([_rms(hdef2 * _radius(grid)**2 - exact_hdef2, area),
                       _rms(hdiv * _radius(grid) - exact_hdiv, area)])

    errors = np.asarray(errors)
    refinement_ratio = 2 ** np.diff(resolutions) if kind in ("voronoi", "icon") else (
        np.asarray(resolutions[1:]) / np.asarray(resolutions[:-1])
    )
    observed = np.log(errors[:-1] / errors[1:]) / np.log(refinement_ratio[:, None, None])
    print(kind, "normalized RMS errors", errors, "observed orders", observed)
    assert np.all(observed >= np.asarray(order) - 0.3), observed


@pytest.mark.parametrize("kind", ("icon", "gaussian"))
def test_jit_and_grad(kind, monkeypatch):
    if kind == "icon":
        monkeypatch.setenv("LEGOESM_MESH_CACHE_DISABLE", "1")
        grid = create_icon_grid(0, lloyd_iterations=0)
    else:
        grid = create_gaussian_grid(4)
    lat, lon, _ = _geometry(grid)
    u = jnp.sin(lat[..., None])
    v = jnp.cos(lon[..., None])
    eager = horizontal_deformation_divergence(u, v, grid)
    compiled = jax.jit(horizontal_deformation_divergence)(u, v, grid)
    for a, b, power in zip(eager, compiled, (2, 1)):
        np.testing.assert_allclose(a * grid.radius**power, b * grid.radius**power,
                                   rtol=1e-12, atol=1e-13)

    def loss(u, v):
        hdef2, hdiv = horizontal_deformation_divergence(u, v, grid)
        return jnp.sum(hdef2 * grid.radius**2 + (hdiv * grid.radius) ** 2)

    for derivative in jax.grad(loss, argnums=(0, 1))(u, v):
        assert np.all(np.isfinite(derivative))
        assert np.linalg.norm(derivative) > 0


def test_rejects_unknown_grid():
    wind = jnp.zeros((3, 2))
    with pytest.raises(ValueError, match="unsupported grid_type"):
        horizontal_deformation_divergence(wind, wind, object())


def test_gaussian_kinematics_rejects_incomplete_harmonic_packing():
    grid = create_gaussian_grid(4)
    wind = jnp.zeros(grid.lat2d.shape + (2,))
    with pytest.raises(ValueError, match="not triangular"):
        horizontal_deformation_divergence(wind, wind, grid._replace(ms=grid.ms[:-1]))
