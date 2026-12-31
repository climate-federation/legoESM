"""LES forcing on the FV3 duo column lane (issue #3403): analytic checks of the cube's
gradient and divergence, and of the extraction itself."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm import constants  # noqa: E402
from legoesm.atmosphere.dynamics.gcm.fv3_duo_column import build_duo_column_mesh  # noqa: E402
from legoesm.atmosphere.forcing.column_large_scale_extract import (  # noqa: E402
    extract_column_forcing,
)
from legoesm.atmosphere.physics._shared import exner_function  # noqa: E402
from legoesm.grids.factory import create_fv3_duo_grid  # noqa: E402
from legoesm.grids.horizontal_kinematics import (  # noqa: E402
    duo_scalar_gradient,
    horizontal_deformation_divergence,
)
from legoesm.grids.vertical import create_sigma_coordinate  # noqa: E402

U = 20.0                                              # m/s
AXIS = np.array([0.4, 0.3, 0.866]) / np.linalg.norm([0.4, 0.3, 0.866])
PEAK = np.array([0.5, -0.6, 0.6245]) / np.linalg.norm([0.5, -0.6, 0.6245])
NLEV = 4


def _world(n):
    """Tilted solid-body wind and the smooth field ``f = r . PEAK``, both exact."""
    bundle = create_fv3_duo_grid(n)
    mesh = build_duo_column_mesh(bundle.ctx_np, bundle.n, bundle.ng)
    lat, lon = (np.asarray(a).reshape(6, n, n) for a in (mesh.latCell, mesh.lonCell))
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), 0 * lon], -1)
    north = np.cross(r, east)
    wind = U * np.cross(AXIS, r)
    grad = (PEAK - (r @ PEAK)[..., None] * r) / mesh.radius
    return dict(bundle=bundle, mesh=mesh, f=r @ PEAK, u=np.sum(wind * east, -1),
                v=np.sum(wind * north, -1), fx=np.sum(grad * east, -1),
                fy=np.sum(grad * north, -1))


def _places(n):
    edge = np.zeros((n, n), bool)
    edge[[0, -1], :] = edge[:, [0, -1]] = True
    corner = np.zeros((n, n), bool)
    corner[np.ix_([0, -1], [0, -1])] = True
    return {"interior": ~edge, "edge": edge & ~corner, "corner": corner}


def _errors(n):
    """Largest error on each kind of cell: gradient relative to the largest
    gradient, divergence (zero for solid-body wind) relative to U / radius."""
    w = _world(n)
    gx, gy = duo_scalar_gradient(jnp.asarray(w["f"])[..., None], w["bundle"])
    grad = np.hypot(np.asarray(gx)[..., 0] - w["fx"], np.asarray(gy)[..., 0] - w["fy"])
    grad /= np.hypot(w["fx"], w["fy"]).max()
    _, div = horizontal_deformation_divergence(
        jnp.asarray(w["u"])[..., None], jnp.asarray(w["v"])[..., None], w["bundle"])
    div = np.abs(np.asarray(div))[..., 0] * w["mesh"].radius / U
    return {k: (grad[:, m].max(), div[:, m].max()) for k, m in _places(n).items()}


def test_gradient_and_divergence_converge_on_faces_edges_and_corners():
    coarse, fine = _errors(12), _errors(24)
    print("ERRORS C12", coarse, "\nERRORS C24", fine)
    for place in coarse:
        for i in (0, 1):
            assert fine[place][i] < 0.6 * coarse[place][i], (place, i, coarse, fine)
    assert max(e for pair in fine.values() for e in pair) < 0.05, fine


@pytest.mark.parametrize("place", ["interior", "edge", "corner"])
def test_extraction_gives_the_analytic_advection_and_geostrophic_wind(place):
    n = 12
    w = _world(n)
    lats = np.abs(np.asarray(w["mesh"].latCell)).reshape(6, n, n)
    # Geostrophy needs a cell away from the equator.
    cell = tuple(int(i) for i in np.argwhere(_places(n)[place] & (lats > np.radians(25.0)))[0])
    mesh, f = w["mesh"], jnp.asarray(w["f"])
    sigma = create_sigma_coordinate(NLEV)
    p_s = jnp.full((6, n, n), constants.p_ref)
    p = sigma.pressure_at_full(p_s)
    T = (300.0 + 10.0 * f[..., None]) * exner_function(p)
    q = 0.01 * (1.0 + 0.5 * f[..., None]) * jnp.ones(NLEV)
    u, v = (jnp.broadcast_to(jnp.asarray(w[k])[..., None], (6, n, n, NLEV)) for k in "uv")
    lat = float(np.asarray(mesh.latCell).reshape(6, n, n)[cell])
    kw = dict(grid=mesh, sigma_coord=sigma, lat_rad=lat)
    flat = lambda a: a.reshape((6 * n * n,) + a.shape[3:])  # noqa: E731
    out = extract_column_forcing(
        T=flat(T), q_v=flat(q), u=flat(u), v=flat(v), p_s=flat(p_s),
        col_index=(int(np.ravel_multi_index(cell, (6, n, n))),), **kw)
    adv = -(w["u"] * w["fx"] + w["v"] * w["fy"])
    scale = U / mesh.radius                          # advection of a field of size 1
    np.testing.assert_allclose(out.theta_adv, 10.0 * adv[cell], atol=0.1 * 10.0 * scale)
    np.testing.assert_allclose(out.qv_adv, 0.005 * adv[cell], atol=0.1 * 0.005 * scale)
    same = extract_column_forcing(T=T, q_v=q, u=u, v=v, p_s=p_s, col_index=cell, **kw)
    np.testing.assert_array_equal(out.theta_adv, same.theta_adv)
    np.testing.assert_array_equal(out.omega, same.omega)
    # Uniform air over sloping ground: the pressure gradient force is grad(phis).
    phis = 500.0 * f
    geo = extract_column_forcing(
        T=jnp.full((6, n, n, NLEV), 280.0), q_v=0 * q, u=u, v=v, p_s=p_s,
        col_index=cell, phis=phis, **kw)
    f_c = 2.0 * constants.Omega * math.sin(lat)
    size = 500.0 / (mesh.radius * abs(f_c))
    np.testing.assert_allclose(geo.u_geo, -500.0 * w["fy"][cell] / f_c, atol=0.1 * size)
    np.testing.assert_allclose(geo.v_geo, 500.0 * w["fx"][cell] / f_c, atol=0.1 * size)


def test_first_call_inside_jit_and_out_of_range_indices():
    w = _world(10)                                    # a size no other test cached
    mesh, sigma = w["mesh"], create_sigma_coordinate(NLEV)
    x = jnp.ones((mesh.nCells, NLEV))

    def run(T, col_index=(7,)):
        return extract_column_forcing(
            T=T, q_v=0.01 * x, u=x, v=x, p_s=constants.p_ref * x[:, 0], grid=mesh,
            sigma_coord=sigma, lat_rad=0.5, col_index=col_index).theta_adv

    np.testing.assert_allclose(jax.jit(run)(280.0 * x), run(280.0 * x), atol=1e-15)
    for bad in ((6, 0, 0), (0, 10, 0), (600,)):
        with pytest.raises(ValueError):
            run(280.0 * x, col_index=bad)


def test_other_column_meshes_are_refused():
    w = _world(12)
    mesh = w["mesh"]
    sigma = create_sigma_coordinate(NLEV)
    for other in (mesh._replace(latCell=mesh.latCell[::-1]),
                  mesh._replace(nCells=mesh.nCells - 1)):
        x = jnp.zeros((other.nCells, NLEV))
        with pytest.raises(ValueError, match="not the FV3 duo column lane"):
            extract_column_forcing(
                T=x, q_v=x, u=x, v=x, p_s=x[:, 0], grid=other, sigma_coord=sigma,
                lat_rad=0.5, col_index=(0,))
