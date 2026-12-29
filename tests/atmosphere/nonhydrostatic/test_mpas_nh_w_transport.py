"""MPAS NH core: the wind carries the vertical velocity, up and down too.

The core used to advect w along its levels only.  ``_w_transport`` moves it on
continuity's own mass flux, horizontally and vertically.  Budget: mass times w
and, with centred edge values, mass times w^2/2 are only exchanged between
interfaces; the lid and the ground, where w is prescribed, take the rest.
"""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.atmosphere.dynamics.gcm import compressible_euler_mpas as nh
from legoesm.core.operators_voronoi import MPASAdvectionCoefs, divergence_cell_3d
from tests.atmosphere.nonhydrostatic.test_mpas_nh_horizontal_acoustics import _tc2a


def _rough(level=3, nlev=12):
    """Random w, wind, flux through the levels, density and steep terrain."""
    model, _ = _tc2a(level, nlev)
    mesh, noise = model.mesh, np.random.default_rng(5).standard_normal
    dz = jnp.asarray(model._hc_dyn.dz, jnp.float64)
    J, rho = jnp.exp(0.2 * noise(mesh.nCells)), jnp.exp(0.2 * noise((mesh.nCells, nlev)))
    omega = jnp.pad(noise((mesh.nCells, nlev - 1)), ((0, 0), (1, 1)))
    return (model, jnp.asarray(noise((mesh.nCells, nlev + 1))),
            jnp.asarray(noise((mesh.nEdges, nlev))), omega, rho, dz, J)


def _budget(model, w, u, omega, rho, dz, J, coefs, coef_3rd):
    """``dw/dt`` and, at the inner interfaces: mass, its change by continuity,
    and the upward flux through the centres of the top and bottom layer."""
    mesh = model.mesh
    c1, c2 = mesh.cellsOnEdge
    rho_e = 0.5 * (rho[c1] + rho[c2])
    dw = nh._w_transport(w, u, omega, rho, rho_e, dz, J, mesh, coefs, coef_3rd, 1e-3)
    m = J[:, None] * rho * dz
    F = (0.5 * (J[c1] + J[c2])[:, None] * rho_e * dz) * u
    face = jnp.pad(0.5 * (rho[:, 1:] + rho[:, :-1]) * omega[:, 1:-1], ((0, 0), (1, 1)))
    dm = -divergence_cell_3d(F, mesh) - (face[:, :-1] - face[:, 1:])
    G = 0.5 * (face[:, :-1] + face[:, 1:])
    return dw, 0.5 * (m[:, 1:] + m[:, :-1]), 0.5 * (dm[:, 1:] + dm[:, :-1]), G[:, 0], G[:, -1]


def _two_point(mesh):
    """Centred 2-point edge values: the form whose kinetic energy is exact."""
    return MPASAdvectionCoefs(mesh.cellsOnEdge, jnp.full(mesh.cellsOnEdge.shape, 0.5),
                              jnp.zeros(mesh.cellsOnEdge.shape))


@pytest.mark.parametrize("power", [1, 2])
def test_momentum_and_energy_of_w_are_only_exchanged(power):
    model, w, u, omega, rho, dz, J = _rough()
    coefs, c3 = (model._theta_coefs, 0.25) if power == 1 else (_two_point(model.mesh), 0.0)
    dw, m, dm, top, bottom = _budget(model, w, u, omega, rho, dz, J, coefs, c3)
    assert float(jnp.max(jnp.abs(dw[:, 0]))) == float(jnp.max(jnp.abs(dw[:, -1]))) == 0.0
    x, area = w[:, 1:-1], jnp.asarray(model.mesh.areaCell, jnp.float64)
    # d(m w) or d(m w^2/2) of the inner interfaces, and what passes to the lid and the ground
    if power == 1:
        change, face = m * dw[:, 1:-1] + x * dm, lambda a, b: 0.5 * (a + b)
    else:
        change, face = m * x * dw[:, 1:-1] + 0.5 * x ** 2 * dm, lambda a, b: 0.5 * a * b
    left = change.sum(1) + top * face(w[:, 0], w[:, 1]) - bottom * face(w[:, -2], w[:, -1])
    assert abs(float(jnp.sum(area * left))) < 1e-13 * float(jnp.sum(area[:, None] * jnp.abs(change)))


def test_a_uniform_w_stays_uniform():
    model, w, *rest = _rough()
    dw = _budget(model, jnp.ones_like(w), *rest, model._theta_coefs, 0.25)[0]
    scale = _budget(model, w, *rest, model._theta_coefs, 0.25)[0]
    assert float(jnp.max(jnp.abs(dw))) < 1e-12 * float(jnp.max(jnp.abs(scale)))


def _error(direction, level, nlev):
    """rms error of the core's slow dw/dt against ``-v . grad w``, flat ground,
    relative; the inner half of the column (the lids are first order)."""
    model, state = _tc2a(level, nlev, chain_h0=0.0, u0=20.0 if direction == "horizontal" else 0.0,
                         rotating=False)
    mesh, zh = model.mesh, jnp.asarray(model._hc_dyn.z_half, jnp.float64)
    H = float(model._hc_dyn.H)
    if direction == "horizontal":            # solid-body wind over a wavenumber-2 pattern
        w = jnp.broadcast_to((jnp.cos(mesh.latCell) ** 2 * jnp.cos(2 * mesh.lonCell))[:, None],
                             state.w.data.shape)
        exact = 20.0 / mesh.radius * 2.0 * (jnp.cos(mesh.latCell) ** 2
                                            * jnp.sin(2 * mesh.lonCell))[:, None]
        w = w.at[:, 0].set(0.0).at[:, -1].set(0.0)
    else:                                    # w carries its own profile: -w dw/dz
        w = jnp.broadcast_to(jnp.sin(jnp.pi * zh / H), state.w.data.shape)
        exact = -w * jnp.pi / H * jnp.cos(jnp.pi * zh / H)
    dw = model.tendencies(state._replace(w=state.w.replace(data=w))).dw_dt.data
    k = slice(nlev // 4, 3 * nlev // 4)
    area = np.asarray(mesh.areaCell)[:, None]
    rms = lambda x: float(np.sqrt(np.sum(area * np.asarray(x) ** 2)))  # noqa: E731
    exact = jnp.broadcast_to(exact, dw.shape)
    return rms(dw[:, k] - exact[:, k]) / rms(exact[:, k])


@pytest.mark.parametrize("direction, coarse, fine, gain", [
    ("vertical", (2, 12), (2, 24), 3.0), ("horizontal", (3, 8), (4, 8), 2.0)])
def test_w_is_carried_along(direction, coarse, fine, gain):
    """Second order in the vertical (without that transport the error is 1);
    in the horizontal the mesh's flux divergence sets the order, 1 to 2."""
    e = _error(direction, *coarse), _error(direction, *fine)
    assert e[1] < 0.02 and e[0] > gain * e[1], e
