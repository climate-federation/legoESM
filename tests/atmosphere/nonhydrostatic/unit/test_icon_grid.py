"""ICON triangular C-grid geometry, coefficients and operators.

(a) operator accuracy against analytic fields with measured convergence orders;
(b) stencil-level identities against the icon4py coefficient definitions (the
explicit ICON coefficient arrays must equal the operator compositions they
encode).  fp64 throughout.
"""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from legoesm.core import operators_icon as op
from legoesm.grids.icon_grid import create_icon_grid
from legoesm.grids.operator_adapters import icon_edge_operators
from legoesm.grids.operator_protocol import validate_edge_operators

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="fp64 geometry test (JAX_ENABLE_X64=1)")

LEVELS = (2, 3, 4)
U0 = 20.0


@pytest.fixture(scope="module")
def grids():
    return {lvl: create_icon_grid(lvl) for lvl in LEVELS}


def _solid_body(g):
    """Edge-normal / tangential components of u = U0 cos(lat) (solid body)."""
    x = np.asarray(g.edge_xyz)
    v = U0 * np.cross(np.array([0.0, 0.0, 1.0]), x)
    return (v * np.asarray(g.primal_normal_xyz)).sum(1), (v * np.asarray(g.tangent_xyz)).sum(1)


def _order(errs):
    """Mean convergence order per bisection (h halves each level)."""
    e = np.asarray(errs)
    return float(np.mean(np.log2(e[:-1] / e[1:])))


def test_counts_and_areas(grids):
    for lvl, g in grids.items():
        assert g.n_cells == 20 * 4 ** lvl
        assert g.n_vertices == 10 * 4 ** lvl + 2
        assert g.n_edges == 30 * 4 ** lvl
        total = 4.0 * math.pi * g.radius ** 2
        assert abs(float(jnp.sum(g.cell_area)) / total - 1.0) < 1e-12
        assert abs(float(jnp.sum(g.dual_area)) / total - 1.0) < 1e-12


def test_orientation_conventions(grids):
    g = grids[3]
    n = np.asarray(g.primal_normal_xyz)
    t = np.asarray(g.tangent_xyz)
    em = np.asarray(g.edge_xyz)
    cc = np.asarray(g.cell_xyz)
    e2c = np.asarray(g.e2c)
    # n points from e2c[0] to e2c[1]; t = n x r (dvn/dt = -f vt)
    assert np.all((n * (cc[e2c[:, 1]] - cc[e2c[:, 0]])).sum(1) > 0)
    np.testing.assert_allclose(np.cross(n, em), t, atol=1e-14)
    # tangent_orientation: t parallel to tor * (v1 - v0)
    p = np.asarray(g.vert_xyz)
    e2v = np.asarray(g.e2v)
    tor = np.asarray(g.tangent_orientation)
    assert np.all((tor[:, None] * (p[e2v[:, 1]] - p[e2v[:, 0]]) * t).sum(1) > 0)
    # c2e2c[c, j] is the neighbour across c2e[c, j]
    c2e, c2e2c = np.asarray(g.c2e), np.asarray(g.c2e2c)
    other = np.where(e2c[c2e, 0] == np.arange(g.n_cells)[:, None], e2c[c2e, 1], e2c[c2e, 0])
    np.testing.assert_array_equal(other, c2e2c)


def test_divergence_antisymmetry(grids):
    """sum(area * div) == 0 for any edge field: the flux-form mass identity."""
    g = grids[4]
    r = jax.random.normal(jax.random.PRNGKey(0), (g.n_edges, 3))
    d = op.divergence(r, g)
    s = jnp.sum(g.cell_area[:, None] * d, axis=0)
    scale = jnp.sum(jnp.abs(g.cell_area[:, None] * d), axis=0)
    assert float(jnp.max(jnp.abs(s) / scale)) < 1e-14


def test_operator_convergence(grids):
    """Max-norm errors vs analytic fields; measured orders (bisection levels 2-4):
    curl 2.0, e_flx_avg 2.0, c_intp 2.0, vertex RBF 2.0, edge RBF (vt) 1.1,
    divergence 1.0, Green-Gauss gradient 0.9.  Asserted with margin."""
    errs = {k: [] for k in ("vt", "div", "curl", "rbf_v", "grg", "flx", "cintp", "n2s_l2")}
    for lvl in LEVELS:
        g = grids[lvl]
        R = g.radius
        vn, vt_true = _solid_body(g)
        vn = jnp.asarray(vn)
        errs["vt"].append(float(jnp.max(jnp.abs(op.tangential_wind(vn, g) - vt_true))) / U0)
        errs["div"].append(float(jnp.max(jnp.abs(op.divergence(vn, g)))) * R / U0)
        zeta = op.curl(vn, g)
        errs["curl"].append(float(jnp.max(jnp.abs(zeta - 2 * U0 / R * jnp.sin(g.vert_lat))))
                            / (2 * U0 / R))
        u, v = op.rbf_vertex(vn, g)
        errs["rbf_v"].append(float(jnp.max(jnp.abs(u - U0 * jnp.cos(g.vert_lat)))) / U0)
        f = g.cell_xyz[:, 2] * R                       # z = R sin(lat): grad = (0, cos lat)
        gx, gy = op.grad_green_gauss(f, g)
        errs["grg"].append(float(jnp.max(jnp.abs(gy - jnp.cos(g.cell_lat)))))
        errs["flx"].append(float(jnp.max(jnp.abs(op.flux_average(vn, g) - vn))) / U0)
        fv = g.vert_xyz[:, 2]
        errs["cintp"].append(float(jnp.max(jnp.abs(op.cell_to_vertex(g.cell_xyz[:, 2], g) - fv))))
        lap = op.nabla2_cell(f, g)
        exact = -2.0 / R ** 2 * f
        errs["n2s_l2"].append(float(jnp.sqrt(jnp.sum(g.cell_area * (lap - exact) ** 2)
                                             / jnp.sum(g.cell_area * exact ** 2))))
    orders = {k: _order(v) for k, v in errs.items()}
    assert orders["curl"] > 1.8
    assert orders["flx"] > 1.8
    assert orders["cintp"] > 1.8
    assert orders["rbf_v"] > 1.8
    assert orders["vt"] > 0.9
    assert orders["div"] > 0.9
    assert orders["grg"] > 0.8
    # the 4-point triangular Laplacian is not consistent pointwise on an
    # irregular triangulation (known for ICON's geofac_n2s); its L2 error is
    # recorded, not asserted to converge
    assert errs["n2s_l2"][-1] < 0.05


def test_stencil_coefficients_equal_compositions(grids):
    """(b) ICON coefficient arrays == the compositions they encode (icon4py
    compute_geofac_n2s / _grdiv / _grg, interpolation consistency)."""
    g = grids[3]
    key = jax.random.PRNGKey(1)
    vn = jax.random.normal(key, (g.n_edges,))
    psi = jax.random.normal(jax.random.PRNGKey(2), (g.n_cells,))
    div = op.divergence(vn, g)
    comp = g.inv_dual_edge_length * (div[g.e2c[:, 1]] - div[g.e2c[:, 0]])
    np.testing.assert_allclose(op.graddiv(vn, g), comp, rtol=0, atol=1e-13 * float(
        jnp.max(jnp.abs(comp))))
    lap = op.divergence(op.normal_gradient(psi, g), g)
    np.testing.assert_allclose(op.nabla2_cell(psi, g), lap, rtol=0,
                               atol=1e-13 * float(jnp.max(jnp.abs(lap))))
    # Green-Gauss: sum_e geofac_div * n_cell * (c_lin_e-interpolated psi)
    psi_e = op.cell_to_edge(psi, g)
    from legoesm.grids.icon_grid import inverse_neighbor_index
    inv = inverse_neighbor_index(np.asarray(g.e2c), np.asarray(g.c2e))
    nx = np.asarray(g.primal_normal_cell_x)[np.asarray(g.c2e), inv]
    gx_comp = np.sum(np.asarray(g.geofac_div) * nx * np.asarray(psi_e)[np.asarray(g.c2e)], axis=1)
    gx, _ = op.grad_green_gauss(psi, g)
    np.testing.assert_allclose(gx, gx_comp, rtol=0, atol=1e-13 * np.max(np.abs(gx_comp)))
    # partition-of-unity / consistency of interpolation weights
    np.testing.assert_allclose(jnp.sum(g.c_lin_e, axis=1), 1.0, atol=1e-15)
    np.testing.assert_allclose(jnp.sum(g.e_bln_c_s, axis=1), 1.0, atol=1e-14)
    # cells_aw_verts uses planar kite areas (0.5 l d) over the spherical dual
    # area, as ICON does: its row sum differs from 1 by the spherical excess
    # (6.5e-4 at level 3; second order in h)
    np.testing.assert_allclose(jnp.sum(g.c_intp, axis=1), 1.0, atol=1e-3)
    # c_bln_avg mass conservation (icon4py _force_mass_conservation_to_c_bln_avg)
    c2e2co = np.asarray(g.c2e2co)
    inv2 = inverse_neighbor_index(c2e2co, c2e2co)
    w = np.sum(np.asarray(g.c_bln_avg)[c2e2co, inv2] * np.asarray(g.cell_area)[c2e2co], axis=1)
    np.testing.assert_allclose(w / np.asarray(g.cell_area), 1.0, rtol=0, atol=1e-12)


def test_edge_operator_contract(grids):
    ops = icon_edge_operators(grids[2])
    validate_edge_operators(ops)
    vn, _ = _solid_body(grids[2])
    assert ops.divergence(jnp.asarray(vn)).shape == (grids[2].n_cells,)
    assert ops.vorticity(jnp.asarray(vn)).shape == (grids[2].n_vertices,)
