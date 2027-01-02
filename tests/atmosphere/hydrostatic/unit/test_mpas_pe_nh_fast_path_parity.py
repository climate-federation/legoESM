"""Exact-parity, conservation, and AD tests for MPAS PE & NH fast paths."""
from __future__ import annotations

import jax
import jax.numpy as jnp
from jax.test_util import check_grads
import numpy as np
import pytest

from legoesm import constants
from legoesm.atmosphere.dynamics.gcm.compressible_euler_mpas import (
    MPASCompressibleEulerConfig,
    MPASCompressibleEulerModel,
    mpas_acoustic_substeps,
    mpas_compressible_euler_slow_tendencies,
    mpas_nh_energy_terms,
    mpas_stage_energy_outflow,
)
from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
    MPASPrimitiveEquationConfig,
    MPASPrimitiveEquationModel,
    mpas_damping_with_heat,
    mpas_model_tendencies,
    mpas_momentum_dissipation,
)
from legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas import (
    _fct_in_out_sums_voronoi,
    _mpas_edge_reconstruction_scan,
    fct_cell_outflow,
    tracer_horizontal_flux_fct,
)
from legoesm.core.conservation import (
    dry_surface_pressure,
    planet_rotation,
    voronoi_angular_momentum,
    voronoi_mountain_push,
    voronoi_rotation_wind,
)
from legoesm.core.field import Field
from legoesm.core.flux_limiters import fct_in_out_sums, fct_pair_factor
from legoesm.core.operators_voronoi import (
    apply_edge_weights,
    curl_vertex,
    curl_vertex_3d,
    div_damp_del4_3d,
    divergence_cell,
    divergence_cell_3d,
    divergence_cell_pair_3d,
    edge_thickness_3d,
    kinetic_energy_cell,
    kinetic_energy_cell_3d,
    kinetic_energy_rate_cell_3d,
    mpas_advection_coefficients,
    mpas_edge_reconstruction,
    potential_vorticity_vertex_3d,
    pv_edge,
    pv_edge_3d,
    pv_flux_energy_conserving,
    pv_flux_energy_conserving_3d,
    tangential_velocity,
    tangential_velocity_3d,
    vector_laplacian_del2_3d,
    vector_laplacian_del2_with_grad_div_3d,
    vector_laplacian_del4_3d,
    vertex_thickness,
    vertex_thickness_3d,
)
from legoesm.core.smooth import min_rel, smooth_max, smooth_min, step_rel
from legoesm.core.state import MPASHydrostaticState, MPASNonHydrostaticState
from legoesm.grids.vertical import (
    _smooth_median_0_delta,
    compute_base_state_3d,
    compute_terrain_metric,
    create_height_coordinate,
    make_cam6_l32_levels,
    vertical_advection_tracer,
)
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.timestepping.split_explicit import SplitExplicitConfig
from legoesm.timestepping.ssp_rk54 import ssp_rk54_step, ssp_rk54_step_scan


@pytest.fixture(scope="module")
def mesh_ico2():
    return create_voronoi_mesh(2, lloyd_iterations=2)


@pytest.fixture(scope="module")
def adv_coefs_ico2(mesh_ico2):
    return mpas_advection_coefficients(mesh_ico2, partial=True)


# ---------------------------------------------------------------------------
# 1. Voronoi unrolled gather-reduce operators: primal + AD parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_voronoi_unrolled_operators_match_reference_and_ad(mesh_ico2, adv_coefs_ico2, dtype):
    mesh = mesh_ico2
    rng = np.random.default_rng(11)
    nC, nE, nlev = mesh.nCells, mesh.nEdges, 6
    tol = 5e-6 if dtype == jnp.float32 else 1e-13

    u2 = jnp.asarray(rng.standard_normal(nE), dtype)
    u3 = jnp.asarray(rng.standard_normal((nE, nlev)), dtype)
    u3_b = jnp.asarray(rng.standard_normal((nE, nlev)), dtype)
    h2 = jnp.asarray(1000.0 + 50.0 * rng.standard_normal(nC), dtype)
    h3 = jnp.asarray(1000.0 + 50.0 * rng.standard_normal((nC, nlev)), dtype)

    # divergence 2D & 3D + pair
    eoc = mesh.edgesOnCell
    eoc_s = jnp.maximum(eoc, 0)
    m_eoc = (eoc >= 0).astype(dtype)
    ref_div2 = jnp.sum(mesh.edgeSignOnCell * u2[eoc_s] * mesh.dvEdge[eoc_s] * m_eoc, axis=0) / mesh.areaCell
    ref_div3 = jnp.sum(
        mesh.edgeSignOnCell[:, :, None] * u3[eoc_s] * mesh.dvEdge[eoc_s][:, :, None] * m_eoc[:, :, None],
        axis=0,
    ) / mesh.areaCell[:, None]
    ref_div3_b = jnp.sum(
        mesh.edgeSignOnCell[:, :, None] * u3_b[eoc_s] * mesh.dvEdge[eoc_s][:, :, None] * m_eoc[:, :, None],
        axis=0,
    ) / mesh.areaCell[:, None]
    np.testing.assert_allclose(divergence_cell(u2, mesh), ref_div2, rtol=tol, atol=tol)
    np.testing.assert_allclose(divergence_cell_3d(u3, mesh), ref_div3, rtol=tol, atol=tol)
    d1, d2 = divergence_cell_pair_3d(u3, u3_b, mesh)
    np.testing.assert_allclose(d1, ref_div3, rtol=tol, atol=tol)
    np.testing.assert_allclose(d2, ref_div3_b, rtol=tol, atol=tol)

    # curl & vertex_thickness 2D & 3D
    eov = mesh.edgesOnVertex
    eov_s = jnp.maximum(eov, 0)
    m_eov = (eov >= 0).astype(dtype)
    ref_curl2 = jnp.sum(mesh.edgeSignOnVertex * u2[eov_s] * mesh.dcEdge[eov_s] * m_eov, axis=0) / mesh.areaTriangle
    ref_curl3 = jnp.sum(
        mesh.edgeSignOnVertex[:, :, None] * u3[eov_s] * mesh.dcEdge[eov_s][:, :, None] * m_eov[:, :, None],
        axis=0,
    ) / mesh.areaTriangle[:, None]
    np.testing.assert_allclose(curl_vertex(u2, mesh), ref_curl2, rtol=tol, atol=tol)
    np.testing.assert_allclose(curl_vertex_3d(u3, mesh), ref_curl3, rtol=tol, atol=tol)

    cov = mesh.cellsOnVertex
    cov_s = jnp.maximum(cov, 0)
    m_cov = (cov >= 0).astype(dtype)
    ref_hv2 = jnp.sum(mesh.kiteAreasOnVertex * h2[cov_s] * m_cov, axis=0) / mesh.areaTriangle
    ref_hv3 = jnp.sum(mesh.kiteAreasOnVertex[:, :, None] * h3[cov_s] * m_cov[:, :, None], axis=0) / mesh.areaTriangle[:, None]
    np.testing.assert_allclose(vertex_thickness(h2, mesh), ref_hv2, rtol=tol, atol=tol)
    np.testing.assert_allclose(vertex_thickness_3d(h3, mesh), ref_hv3, rtol=tol, atol=tol)

    # kinetic_energy + kinetic_energy_rate vs jax.jvp
    ref_ke2 = jnp.sum(0.25 * mesh.dcEdge[eoc_s] * mesh.dvEdge[eoc_s] * (u2[eoc_s] ** 2) * m_eoc, axis=0) / mesh.areaCell
    ref_ke3 = jnp.sum(
        0.25 * (mesh.dcEdge[eoc_s] * mesh.dvEdge[eoc_s])[:, :, None] * (u3[eoc_s] ** 2) * m_eoc[:, :, None],
        axis=0,
    ) / mesh.areaCell[:, None]
    np.testing.assert_allclose(kinetic_energy_cell(u2, mesh), ref_ke2, rtol=tol, atol=tol)
    np.testing.assert_allclose(kinetic_energy_cell_3d(u3, mesh), ref_ke3, rtol=tol, atol=tol)
    _, ref_ke_rate = jax.jvp(lambda u: kinetic_energy_cell_3d(u, mesh), (u3,), (u3_b,))
    np.testing.assert_allclose(kinetic_energy_rate_cell_3d(u3, u3_b, mesh), ref_ke_rate, rtol=tol, atol=tol)

    # tangential_velocity, apply_edge_weights, pv_flux_energy_conserving (2D & 3D)
    eoe = mesh.edgesOnEdge
    eoe_s = jnp.maximum(eoe, 0)
    m_eoe = (eoe >= 0).astype(dtype)
    ref_vt2 = jnp.sum(mesh.weightsOnEdge * u2[eoe_s] * m_eoe, axis=0)
    ref_vt3 = jnp.sum(mesh.weightsOnEdge[:, :, None] * u3[eoe_s] * m_eoe[:, :, None], axis=0)
    np.testing.assert_allclose(tangential_velocity(u2, mesh), ref_vt2, rtol=tol, atol=tol)
    np.testing.assert_allclose(tangential_velocity_3d(u3, mesh), ref_vt3, rtol=tol, atol=tol)
    w_aew = (mesh.weightsOnEdge * m_eoe)[:, :, None]
    np.testing.assert_allclose(apply_edge_weights(w_aew, u3, mesh), ref_vt3, rtol=tol, atol=tol)

    qv3 = potential_vorticity_vertex_3d(u3, h3, mesh.fVertex.astype(dtype), mesh)
    qe3 = pv_edge_3d(qv3, mesh)
    he3 = edge_thickness_3d(h3, mesh)
    ref_pv3 = jnp.sum(
        mesh.weightsOnEdge[:, :, None] * 0.5 * (qe3[None, :, :] + qe3[eoe_s])
        * he3[eoe_s] * u3[eoe_s] * m_eoe[:, :, None],
        axis=0,
    )
    np.testing.assert_allclose(
        pv_flux_energy_conserving_3d(u3, h3, qv3, mesh, h_edge_3d=he3),
        ref_pv3, rtol=tol, atol=tol,
    )
    qv2 = qv3[:, 0]
    qe2 = pv_edge(qv2, mesh)
    he2 = 0.5 * (h2[mesh.cellsOnEdge[0]] + h2[mesh.cellsOnEdge[1]])
    ref_pv2 = jnp.sum(
        mesh.weightsOnEdge * 0.5 * (qe2[None, :] + qe2[eoe_s]) * he2[eoe_s] * u2[eoe_s] * m_eoe,
        axis=0,
    )
    np.testing.assert_allclose(pv_flux_energy_conserving(u2, h2, qv2, mesh), ref_pv2, rtol=tol, atol=tol)

    # mpas_edge_reconstruction (unrolled & scan) vs naive gather-sum
    q_tr = jnp.asarray(rng.standard_normal((nC, nlev, 3)), dtype)
    g_ref = q_tr[adv_coefs_ico2.adv_cells]
    r4_ref = jnp.sum(adv_coefs_ico2.adv_coefs.astype(dtype)[:, :, None, None] * g_ref, axis=0)
    r3_ref = jnp.sum(adv_coefs_ico2.adv_coefs_3rd.astype(dtype)[:, :, None, None] * g_ref, axis=0)
    r4_u, r3_u = mpas_edge_reconstruction(q_tr, adv_coefs_ico2)
    r4_s, r3_s = _mpas_edge_reconstruction_scan(q_tr, adv_coefs_ico2)
    np.testing.assert_allclose(r4_u, r4_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(r3_u, r3_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(r4_s, r4_ref, rtol=tol, atol=tol)
    np.testing.assert_allclose(r3_s, r3_ref, rtol=tol, atol=tol)

    if dtype == jnp.float64:
        # Reverse-mode AD parity on algebraic PV flux and kinetic_energy_rate
        def _pv_ref_loss(u_):
            return jnp.sum((jnp.sum(
                mesh.weightsOnEdge[:, :, None] * 0.5 * (qe3[None, :, :] + qe3[eoe_s])
                * he3[eoe_s] * u_[eoe_s] * m_eoe[:, :, None], axis=0)) ** 2)

        def _pv_fast_loss(u_):
            return jnp.sum(pv_flux_energy_conserving_3d(u_, h3, qv3, mesh, h_edge_3d=he3) ** 2)

        np.testing.assert_allclose(
            jax.grad(_pv_fast_loss)(u3), jax.grad(_pv_ref_loss)(u3), rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            jax.grad(lambda u_: jnp.sum(kinetic_energy_rate_cell_3d(u_, u3_b, mesh) ** 2))(u3),
            jax.grad(lambda u_: jnp.sum(jax.jvp(lambda x: kinetic_energy_cell_3d(x, mesh), (u_,), (u3_b,))[1] ** 2))(u3),
            rtol=1e-12, atol=1e-12,
        )


def test_pv_flux_mixed_precision_promotes_and_cancels_ke_work(mesh_ico2):
    """Mixed precision (fp32 velocity/thickness with fp64 PV/weights) must match
    the original promoted 3-gather expression to fp64 roundoff and preserve
    exact Coriolis kinetic-energy neutrality."""
    mesh = mesh_ico2
    rng = np.random.default_rng(77)
    nC, nE, nlev = mesh.nCells, mesh.nEdges, 6
    u3 = jnp.asarray(5.0 * rng.standard_normal((nE, nlev)), jnp.float32)
    h3 = jnp.asarray(1000.0 + 50.0 * rng.standard_normal((nC, nlev)), jnp.float32)
    qv3 = jnp.asarray(1e-7 * rng.standard_normal((mesh.nVertices, nlev)), jnp.float64)
    he3 = edge_thickness_3d(h3, mesh)
    qe3 = pv_edge_3d(qv3, mesh)

    eoe = mesh.edgesOnEdge
    eoe_s = jnp.maximum(eoe, 0)
    m_eoe = (eoe >= 0).astype(jnp.float64)
    w64 = mesh.weightsOnEdge.astype(jnp.float64)
    ref3 = jnp.sum(
        w64[:, :, None] * 0.5 * (qe3[None, :, :] + qe3[eoe_s])
        * he3[eoe_s] * u3[eoe_s] * m_eoe[:, :, None],
        axis=0,
    )
    got3 = pv_flux_energy_conserving_3d(u3, h3, qv3, mesh, h_edge_3d=he3)
    assert got3.dtype == jnp.float64
    np.testing.assert_allclose(got3, ref3, rtol=1e-13, atol=1e-15)

    # Energy neutrality: sum_e dc_e dv_e h_e u_e F_q(e) == 0 to fp64 roundoff
    area_e = (mesh.dcEdge * mesh.dvEdge).astype(jnp.float64)[:, None]
    work = jnp.sum(area_e * he3.astype(jnp.float64) * u3.astype(jnp.float64) * got3)
    scale = jnp.sum(area_e * jnp.abs(he3.astype(jnp.float64) * u3.astype(jnp.float64) * got3))
    assert float(jnp.abs(work) / scale) < 1e-13

    # 2D mixed-precision parity
    u2, h2, qv2 = u3[:, 0], h3[:, 0], qv3[:, 0]
    he2 = 0.5 * (h2[mesh.cellsOnEdge[0]] + h2[mesh.cellsOnEdge[1]])
    qe2 = pv_edge(qv2, mesh)
    ref2 = jnp.sum(
        w64 * 0.5 * (qe2[None, :] + qe2[eoe_s]) * he2[eoe_s] * u2[eoe_s] * m_eoe,
        axis=0,
    )
    got2 = pv_flux_energy_conserving(u2, h2, qv2, mesh)
    assert got2.dtype == jnp.float64
    np.testing.assert_allclose(got2, ref2, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("nu2,nu4,nu_div4", [
    (1e5, 0.0, 1e14),
    (0.0, 1e14, 1e14),
    (1e5, 1e14, 1e14),
])
def test_mpas_dissipation_shared_grad_div_and_closed_form_heat(mesh_ico2, nu2, nu4, nu_div4):
    mesh = mesh_ico2
    rng = np.random.default_rng(19)
    u = jnp.asarray(rng.standard_normal((mesh.nEdges, 6)), jnp.float64)
    cfg = MPASPrimitiveEquationConfig(nu_del2=nu2, nu_del4=nu4, nu_div4=nu_div4)

    du, heat = mpas_damping_with_heat(u, mesh, cfg)
    du_ref = jnp.zeros_like(u)
    if nu2 > 0:
        du_ref = du_ref + nu2 * vector_laplacian_del2_3d(u, mesh)
    if nu4 > 0:
        du_ref = du_ref + nu4 * vector_laplacian_del4_3d(u, mesh)
    if nu_div4 > 0:
        du_ref = du_ref - nu_div4 * div_damp_del4_3d(u, mesh)
    _, jvp_heat = jax.jvp(lambda x: kinetic_energy_cell_3d(x, mesh), (u,), (du_ref,))

    np.testing.assert_allclose(du, du_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(heat, -jvp_heat, rtol=1e-13, atol=1e-13)
    # Check helper directly
    del2_u, grad_div = vector_laplacian_del2_with_grad_div_3d(u, mesh)
    np.testing.assert_allclose(del2_u, vector_laplacian_del2_3d(u, mesh), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(
        mpas_momentum_dissipation(jnp.zeros_like(u), u, mesh, cfg), du_ref, rtol=1e-13, atol=1e-13,
    )


# ---------------------------------------------------------------------------
# 2. _smooth_median_0_delta: primal, 1st & 2nd order AD including ties & s
# ---------------------------------------------------------------------------


def test_smooth_median_0_delta_matches_nested_lse_and_order2_ad():
    rng = np.random.default_rng(7)
    c = jnp.asarray([0.0, 0.0, 1e-10, -1e-10, 5e-11, 1e-4, -1e-4, 2e-11]
                    + list(rng.standard_normal(12) * 1e-10), jnp.float64)
    d = jnp.asarray([0.0, 1e-10, 1e-10, 0.0, 5e-11, 2e-4, 1e-4, -3e-11]
                    + list(rng.standard_normal(12) * 1e-10), jnp.float64)
    s = jnp.asarray(1.0e10, jnp.float64)

    def ref(c_, d_, s_):
        u = smooth_max(smooth_max(c_, 0.0, s_), d_, s_)
        l = smooth_min(smooth_min(c_, 0.0, s_), d_, s_)
        return c_ + d_ - (u + l)

    np.testing.assert_allclose(_smooth_median_0_delta(c, d, s), ref(c, d, s), rtol=1e-13, atol=1e-22)
    # 1st and 2nd order AD (fwd + rev) at ties/plateaus and interior points
    check_grads(lambda c_, d_: jnp.sum(_smooth_median_0_delta(c_, d_, s)), (c, d),
                order=2, modes=("fwd", "rev"), eps=1e-14, atol=1e-5, rtol=1e-4)
    # Gradient w.r.t. s too (when s is differentiated)
    s_small = jnp.asarray(20.0, jnp.float64)
    c_s = jnp.asarray([0.0, 0.05, -0.04, 0.2], jnp.float64)
    d_s = jnp.asarray([0.0, 0.08, 0.02, -0.1], jnp.float64)
    np.testing.assert_allclose(
        jax.grad(lambda s_: jnp.sum(_smooth_median_0_delta(c_s, d_s, s_)))(s_small),
        jax.grad(lambda s_: jnp.sum(ref(c_s, d_s, s_)))(s_small),
        rtol=1e-12, atol=1e-14,
    )


# ---------------------------------------------------------------------------
# 3. Single-ramp fct_pair_factor & Voronoi FCT3 (scan vs unroll + div_fm)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", [0.0, 1e-4, 0.1])
def test_fct_pair_factor_matches_two_step_reference_and_ad(width):
    rng = np.random.default_rng(31)
    anti = jnp.asarray([0.0, 1e-9, -1e-9, 1e-3, -1e-3] + list(rng.standard_normal(15) * 1e-3), jnp.float64)
    a = jnp.abs(anti) + 1e-4
    q1 = jnp.asarray(np.abs(rng.standard_normal(20)) + 1e-3, jnp.float64)
    q2 = jnp.asarray(np.abs(rng.standard_normal(20)) + 1e-3, jnp.float64)
    rp1 = jnp.asarray(rng.uniform(0.1, 1.0, 20), jnp.float64)
    rm1 = jnp.asarray(rng.uniform(0.1, 1.0, 20), jnp.float64)
    rp2 = jnp.asarray(rng.uniform(0.1, 1.0, 20), jnp.float64)
    rm2 = jnp.asarray(rng.uniform(0.1, 1.0, 20), jnp.float64)

    def ref(anti_, a_, q1_, q2_, rp1_, rm1_, rp2_, rm2_):
        fwd = min_rel(rm1_, rp2_, width)
        bwd = min_rel(rp1_, rm2_, width)
        if width == 0:
            return jnp.where(anti_ >= 0, fwd, bwd)
        se = 0.5 * a_ * (jnp.abs(q1_) + jnp.abs(q2_))
        both = min_rel(fwd, bwd, width)
        return both + step_rel(anti_, se, width) * (fwd - both) + step_rel(-anti_, se, width) * (bwd - both)

    got = fct_pair_factor(anti, a, q1, q2, rp1, rm1, rp2, rm2, width)
    exp = ref(anti, a, q1, q2, rp1, rm1, rp2, rm2)
    np.testing.assert_allclose(got, exp, rtol=1e-14, atol=1e-15)
    if width > 0:
        g_got = jax.grad(lambda x: jnp.sum(fct_pair_factor(x, a, q1, q2, rp1, rm1, rp2, rm2, width)))(anti)
        g_exp = jax.grad(lambda x: jnp.sum(ref(x, a, q1, q2, rp1, rm1, rp2, rm2)))(anti)
        np.testing.assert_allclose(g_got, g_exp, rtol=1e-13, atol=1e-14)
        assert np.all(np.isfinite(g_got))


@pytest.mark.parametrize("width", [0.0, 1e-4])
def test_fct_in_out_sums_voronoi_and_div_fm_parity(mesh_ico2, adv_coefs_ico2, width):
    mesh = mesh_ico2
    rng = np.random.default_rng(5)
    nC, nE, nlev, ntr = mesh.nCells, mesh.nEdges, 6, 3
    anti = jnp.asarray(rng.standard_normal((nE, nlev, ntr)) * 1e-4, jnp.float64)
    # Include an all-zero cell slice to test top == 0 guard
    anti = anti.at[:10].set(0.0)

    ref_in, ref_out = fct_in_out_sums(fct_cell_outflow(anti, mesh, anti.dtype), width)
    for use_scan in (False, True):
        gi, go = _fct_in_out_sums_voronoi(anti, mesh, anti.dtype, width, use_scan=use_scan)
        np.testing.assert_allclose(gi, ref_in, rtol=1e-13, atol=1e-18)
        np.testing.assert_allclose(go, ref_out, rtol=1e-13, atol=1e-18)
        if width > 0:
            g_ref = jax.grad(lambda x: jnp.sum(fct_in_out_sums(fct_cell_outflow(x, mesh, x.dtype), width)[0] ** 2))(anti)
            g_got = jax.grad(lambda x: jnp.sum(_fct_in_out_sums_voronoi(x, mesh, x.dtype, width, use_scan=use_scan)[0] ** 2))(anti)
            np.testing.assert_allclose(g_got, g_ref, rtol=1e-12, atol=1e-18)

    # div_fm reuse + NumPy array input parity
    q_np = np.abs(rng.standard_normal((nC, nlev, ntr))) * 1e-3
    u = jnp.asarray(rng.standard_normal((nE, nlev)) * 5.0, jnp.float64)
    dp = jnp.asarray(np.full((nC, nlev), 5000.0), jnp.float64)
    dp_e = edge_thickness_3d(dp, mesh)
    div_dp = divergence_cell_3d(u * dp_e, mesh)
    out_none = tracer_horizontal_flux_fct(q_np, u, dp, dp_e, mesh, 180.0, width, 1e-3, adv_coefs_ico2, 1.0)
    out_reuse = tracer_horizontal_flux_fct(q_np, u, dp, dp_e, mesh, 180.0, width, 1e-3, adv_coefs_ico2, 1.0, div_fm=div_dp)
    np.testing.assert_allclose(out_reuse, out_none, rtol=1e-14, atol=1e-18)

    # Mixed-dtype (fp32 tracer dtype + fp64 antidiffusive flux) under jit & grad,
    # plus fp32 flux + strongly-typed np.float64 smoothing width.
    for use_scan in (False, True):
        fn_jit = jax.jit(
            lambda x: _fct_in_out_sums_voronoi(x, mesh, jnp.float32, width, use_scan=use_scan)
        )
        gi_m, go_m = fn_jit(anti)
        assert gi_m.dtype == jnp.float64 and go_m.dtype == jnp.float64
        np.testing.assert_allclose(gi_m, ref_in, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(go_m, ref_out, rtol=1e-6, atol=1e-12)
        if width > 0:
            gm = jax.jit(jax.grad(lambda x: jnp.sum(fn_jit(x)[0] ** 2)))(anti)
            assert bool(jnp.all(jnp.isfinite(gm)))
            w64 = np.float64(width)
            anti32 = anti.astype(jnp.float32)
            gi_w, go_w = jax.jit(
                lambda x: _fct_in_out_sums_voronoi(x, mesh, jnp.float32, w64, use_scan=use_scan)
            )(anti32)
            assert gi_w.dtype == jnp.float64 and go_w.dtype == jnp.float64
            np.testing.assert_allclose(gi_w, ref_in, rtol=5e-6, atol=1e-11)
            np.testing.assert_allclose(go_w, ref_out, rtol=5e-6, atol=1e-11)


# ---------------------------------------------------------------------------
# 4. ssp_rk54_step_scan sparse 4-slot carry: AD parity vs inline ssp_rk54_step
# ---------------------------------------------------------------------------


def test_ssp_rk54_step_scan_ad_matches_inline():
    rng = np.random.default_rng(17)
    x0 = jnp.asarray(rng.standard_normal((8, 4)), jnp.float64)
    y0 = jnp.asarray(rng.standard_normal((8,)), jnp.float64)

    def tend(s):
        return (-(0.1 * s[0] + 0.02 * s[0] ** 3), -0.05 * s[1] + 0.01 * jnp.mean(s[0], axis=-1))

    def loss_inline(x, y):
        xf, yf = ssp_rk54_step((x, y), tend, 0.25)
        return jnp.sum(xf ** 2) + jnp.sum(yf ** 2)

    def loss_scan(x, y):
        xf, yf = ssp_rk54_step_scan((x, y), tend, 0.25)
        return jnp.sum(xf ** 2) + jnp.sum(yf ** 2)

    v_in, g_in = jax.value_and_grad(loss_inline, argnums=(0, 1))(x0, y0)
    v_sc, g_sc = jax.value_and_grad(loss_scan, argnums=(0, 1))(x0, y0)
    np.testing.assert_allclose(v_sc, v_in, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(g_sc[0], g_in[0], rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(g_sc[1], g_in[1], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 5. Full moist PE MPAS & NH MPAS step conservation + AD + K_h_pressure_surfaces
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kh_psurf", [False, True])
def test_pe_mpas_moist_as83_conservation_and_ad(mesh_ico2, kh_psurf):
    mesh = mesh_ico2
    sc = make_cam6_l32_levels()
    nC, nE, nlev = mesh.nCells, mesh.nEdges, sc.n_levels
    rng = np.random.default_rng(101)
    u = jnp.asarray(5.0 * np.cos(np.asarray(mesh.latEdge))[:, None] + 0.2 * rng.standard_normal((nE, nlev)), jnp.float64)
    T = jnp.broadcast_to(
        jnp.asarray(250.0 + 15.0 * np.cos(np.asarray(mesh.latCell))[:, None], jnp.float64),
        (nC, nlev),
    )
    p_s = jnp.asarray(101325.0 + 300.0 * np.cos(np.asarray(mesh.latCell)), jnp.float64)
    phis = jnp.asarray(200.0 * np.sin(np.asarray(mesh.latCell)) ** 2, jnp.float64)
    lat_c = np.asarray(mesh.latCell)
    lon_c = np.asarray(mesh.lonCell)
    lev_prof = np.linspace(0.1, 1.0, nlev)[None, :]
    qv_data = (5e-3 * (0.6 + 0.4 * np.cos(lat_c)[:, None]) * (lev_prof ** 2)
               + 5e-4 * np.sin(2.0 * lon_c)[:, None] * lev_prof)
    qc_data = (2e-4 * (0.5 + 0.5 * np.sin(lat_c + 0.3)[:, None])
               * np.exp(-((np.linspace(0.0, 1.0, nlev)[None, :] - 0.65) / 0.2) ** 2))
    tracers = {
        "q_v": Field(jnp.asarray(qv_data, jnp.float64), "q_v", ("nCells", "nlev"), "kg/kg"),
        "q_c": Field(jnp.asarray(qc_data, jnp.float64), "q_c", ("nCells", "nlev"), "kg/kg"),
    }
    state = MPASHydrostaticState(
        u=Field(u, "u", ("nEdges", "nlev"), "m/s"),
        T=Field(T, "T", ("nCells", "nlev"), "K"),
        p_s=Field(p_s, "p_s", ("nCells",), "Pa"),
        phis=Field(phis, "phis", ("nCells",), "m2/s2"),
        tracers=tracers,
    )
    cfg = MPASPrimitiveEquationConfig(
        nu_del4=1e15, nu_div4=1e15, nu_del4_ps=1e14, K_h=1e4,
        K_h_pressure_surfaces=kh_psurf,
        nu_vert4_T=1e-6, tracer_horizontal_scheme="flux_fct3",
        energy_fixer=True, conserve_momentum=True, fix_mass=True,
        vertical_form="as83", time_integrator="ssp_rk54_scan",
    )
    model = MPASPrimitiveEquationModel(mesh, sc, cfg)
    dt = 120.0

    # Verify batched vertical tracer transport matches per-tracer vmap on
    # nonuniform profiles and is strictly nonzero (planted control).
    q_stack = jnp.stack([tracers["q_v"].data, tracers["q_c"].data], axis=-1)
    mf_test = jnp.asarray(0.05 * rng.standard_normal((nC, nlev + 1)), jnp.float64)
    mf_test = mf_test.at[:, 0].set(0.0).at[:, -1].set(0.0)
    dv_batch = jnp.moveaxis(
        vertical_advection_tracer(
            jnp.moveaxis(q_stack, -1, 0), mf_test[None, :, :], sc, p_s[None, :],
            scheme=cfg.tracer_vertical_scheme,
            smoothing_width=cfg.tracer_van_leer_width,
            flux_smoothing_width=cfg.tracer_van_leer_flux_width,
        ),
        0, -1,
    )
    dv_vmap = jax.vmap(
        lambda qk: vertical_advection_tracer(
            qk, mf_test, sc, p_s, scheme=cfg.tracer_vertical_scheme,
            smoothing_width=cfg.tracer_van_leer_width,
            flux_smoothing_width=cfg.tracer_van_leer_flux_width,
        ),
        in_axes=-1, out_axes=-1,
    )(q_stack)
    np.testing.assert_allclose(dv_batch, dv_vmap, rtol=1e-13, atol=1e-18)
    assert float(jnp.max(jnp.abs(dv_batch[..., 0]))) > 1e-10
    assert float(jnp.max(jnp.abs(dv_batch[..., 1]))) > 1e-12
    # Planted control: dropping the vertical tendency violates parity.
    assert float(jnp.max(jnp.abs(jnp.zeros_like(dv_batch) - dv_vmap))) > 1e-10

    st1 = model.step(state, dt)
    assert bool(jnp.all(jnp.isfinite(st1.T.data)))
    assert bool(jnp.all(jnp.isfinite(st1.u.data)))
    # Nonzero tracer evolution confirms transport actually acted
    assert float(jnp.max(jnp.abs(st1.tracers["q_v"].data - state.tracers["q_v"].data))) > 1e-9

    # Dry-mass conservation
    m0 = float(model.compute_mass(state))
    m1 = float(model.compute_mass(st1))
    assert abs(m1 - m0) / m0 < 1e-13

    # Tracer mass conservation
    dp0 = sc.layer_thickness_dp(state.p_s.data)
    dp1 = sc.layer_thickness_dp(st1.p_s.data)
    for k in ("q_v", "q_c"):
        tm0 = float(jnp.sum(state.tracers[k].data * dp0 * mesh.areaCell[:, None]))
        tm1 = float(jnp.sum(st1.tracers[k].data * dp1 * mesh.areaCell[:, None]))
        assert abs(tm1 - tm0) / tm0 < 1e-12

    if not kh_psurf:
        # Central finite-difference AD check on full step
        def scalar_loss(scale):
            s = state._replace(T=state.T.replace(data=state.T.data * scale))
            sn = model.step(s, dt)
            return jnp.mean(sn.T.data ** 2) + jnp.mean(sn.u.data ** 2)

        g_ad = float(jax.grad(scalar_loss)(jnp.asarray(1.0, jnp.float64)))
        eps = 1e-6
        g_fd = float((scalar_loss(1.0 + eps) - scalar_loss(1.0 - eps)) / (2.0 * eps))
        assert np.isfinite(g_ad)
        np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize("with_terrain", [False, True])
def test_nh_mpas_moist_conservation_and_ad(mesh_ico2, with_terrain):
    mesh = mesh_ico2
    hc = create_height_coordinate(12, 24000.0)
    # Zonally asymmetric mountain so the mountain torque is strictly nonzero.
    lat_c = np.asarray(mesh.latCell)
    lon_c = np.asarray(mesh.lonCell)
    z_s = (jnp.asarray(
        400.0 * np.exp(-((lat_c - 0.3) / 0.4) ** 2) * (1.0 + 0.6 * np.sin(2.0 * lon_c)),
        jnp.float64,
    ) if with_terrain else jnp.zeros(mesh.nCells, jnp.float64))
    tm = compute_terrain_metric(z_s, hc)
    bs = compute_base_state_3d(hc, tm) if with_terrain else None

    rng = np.random.default_rng(202)
    nC, nE, nlev = mesh.nCells, mesh.nEdges, hc.n_levels
    u = jnp.asarray(5.0 * np.cos(np.asarray(mesh.latEdge))[:, None] + 0.1 * rng.standard_normal((nE, nlev)), jnp.float64)
    w = jnp.zeros((nC, nlev + 1), jnp.float64)
    theta_p = jnp.asarray(0.2 * rng.standard_normal((nC, nlev)), jnp.float64)
    rho_p = jnp.asarray(1e-4 * rng.standard_normal((nC, nlev)), jnp.float64)
    tr = np.zeros((nC, nlev, 3), dtype=np.float64)
    tr[..., 0] = 4e-3 * (0.7 + 0.3 * np.cos(np.asarray(mesh.latCell))[:, None])
    tr[..., 1] = 1e-4
    tr[..., 2] = 5e-5
    state = MPASNonHydrostaticState(
        u=Field(u, "u", ("nEdges", "nlev"), "m/s"),
        w=Field(w, "w", ("nCells", "nlev_half"), "m/s"),
        theta_prime=Field(theta_p, "theta_prime", ("nCells", "nlev"), "K"),
        rho_prime=Field(rho_p, "rho_prime", ("nCells", "nlev"), "kg/m3"),
        phis=Field(z_s * constants.g, "phis", ("nCells",), "m2/s2"),
        tracers=Field(jnp.asarray(tr, jnp.float64), "tracers", ("nCells", "nlev", "tracer"), "kg/kg"),
    )
    cfg = MPASCompressibleEulerConfig(
        nu_del4=1e14, K_h=1e4, n_acoustic_substeps=6, sound_damping=0.1,
        conserve_energy=True, conserve_momentum=True,
    )
    model = MPASCompressibleEulerModel(mesh, hc, tm, cfg, base_state=bs)
    dt = 12.0
    st1 = model.step(state, dt)
    assert bool(jnp.all(jnp.isfinite(st1.theta_prime.data)))
    assert bool(jnp.all(jnp.isfinite(st1.u.data)))

    # 1. Dry-mass conservation
    m0 = float(model.compute_dry_mass(state))
    m1 = float(model.compute_dry_mass(st1))
    assert abs(m1 - m0) / m0 < 1e-13

    # 2. Independent total-energy budget closure + planted violation
    hc_dyn = model._hc_dyn
    vol = (tm.jacobian[:, None] * hc_dyn.dz * mesh.areaCell[:, None]).astype(jnp.float64)

    def _total_energy(s):
        phi, load, rho, _, T_m = mpas_nh_energy_terms(
            (s.u.data, s.w.data, s.theta_prime.data, s.rho_prime.data, s.tracers.data),
            hc_dyn, tm, mesh, cfg,
        )
        return float(jnp.sum(vol * rho * (load * phi + constants.c_vd * T_m)))

    E0 = _total_energy(state)
    E1 = _total_energy(st1)
    assert abs(E1 - E0) / abs(E0) < 1e-13
    # Planted control: disabling conserve_energy & energy_fixer breaks exact closure
    model_nocon = MPASCompressibleEulerModel(
        mesh, hc, tm, cfg._replace(conserve_energy=False, energy_fixer=False), base_state=bs,
    )
    E1_nocon = _total_energy(model_nocon.step(state, dt))
    assert abs(E1_nocon - E0) / abs(E0) > 1e-11

    # 3. Independent axial angular-momentum closure (flat: zero torque; terrain:
    # finite-step mountain torque accounted for, planted control without
    # conserve_momentum drifts).
    def _ang_mom(s):
        _, load, rho, _, _ = mpas_nh_energy_terms(
            (s.u.data, s.w.data, s.theta_prime.data, s.rho_prime.data, s.tracers.data),
            hc_dyn, tm, mesh, cfg,
        )
        return float(jnp.sum(voronoi_angular_momentum(vol * rho * load, s.u.data, mesh, model.planet)))

    L0 = _ang_mom(state)
    L1 = _ang_mom(st1)
    if not with_terrain:
        assert abs(L1 - L0) / max(abs(L0), 1.0) < 1e-13
    else:
        # Independently compute the finite-step mountain torque impulse using
        # full 3D mpas_nh_energy_terms (including the zero-perturbation rest
        # reference state) and verify L1 - L0 closes against it.
        depth = tm.jacobian[:, None] * hc_dyn.dz
        turn = voronoi_rotation_wind(mesh, model.planet[0])
        phis_bot = cfg.g * tm.z_half_3d[:, -1]

        def _mountain_push_for(fields):
            _, ld, r, _, Tm = mpas_nh_energy_terms(fields, hc_dyn, tm, mesh, cfg)
            p_bot = constants.R_d * (r * Tm)[:, -1]
            ps_bot = p_bot * jnp.exp(0.5 * cfg.g * (r * ld)[:, -1] * depth[:, -1] / p_bot)
            return float(jnp.sum(voronoi_mountain_push(ps_bot, phis_bot, mesh, turn)))

        # Pre-momentum-return state gives the exact post-RK bottom pressure
        # seen by the torque integral.
        model_nomom = MPASCompressibleEulerModel(
            mesh, hc, tm,
            cfg._replace(conserve_momentum=False, conserve_energy=False, energy_fixer=False),
            base_state=bs,
        )
        st1_pre = model_nomom.step(state, dt)
        f0 = (state.u.data, state.w.data, state.theta_prime.data, state.rho_prime.data, state.tracers.data)
        f1 = (st1_pre.u.data, st1_pre.w.data, st1_pre.theta_prime.data, st1_pre.rho_prime.data, st1_pre.tracers.data)
        f_rest = tuple(jnp.zeros_like(a) for a in f0)
        expected_push = (
            0.5 * dt * (_mountain_push_for(f0) + _mountain_push_for(f1))
            - dt * _mountain_push_for(f_rest)
        )
        assert abs(expected_push) > 1e10
        # L0 ~ 2.57e21 includes planetary rotation (~9 digits larger than push),
        # so 1 ULP of L0 is ~5e5 (~5e-7 of expected_push, ~2e-16 of L0).
        assert abs((L1 - L0) - expected_push) / abs(L0) < 1e-14
        assert abs((L1 - L0) - expected_push) / abs(expected_push) < 1e-5
        # Planted control: omitting or flipping the mountain torque violates closure
        assert abs((L1 - L0) - 0.0) / abs(expected_push) > 0.5
        assert abs((L1 - L0) - (-expected_push)) / abs(expected_push) > 1.5

    # 4. Cached (ke_in, static_geom) vs uncached mpas_stage_energy_outflow parity
    se_cfg = SplitExplicitConfig(n_substeps=6, outer_integrator="ws_rk3", slow_in_acoustic=True)
    slow_t = mpas_compressible_euler_slow_tendencies(
        state, mesh, hc_dyn, tm, cfg, terrain=with_terrain, theta_coefs=model._theta_coefs,
    )
    slow_s = MPASNonHydrostaticState(
        u=state.u.replace(data=slow_t.du_dt.data),
        w=state.w.replace(data=slow_t.dw_dt.data),
        theta_prime=state.theta_prime.replace(data=slow_t.dtheta_prime_dt.data),
        rho_prime=state.rho_prime.replace(data=slow_t.drho_prime_dt.data),
        phis=state.phis.replace(data=jnp.zeros_like(state.phis.data)),
        tracers=state.tracers.replace(data=slow_t.dtracers_dt.data),
    )
    ac_out = mpas_acoustic_substeps(
        state, slow_s, dt / 6.0, 6, se_cfg, hc_dyn, tm, cfg, mesh,
        model._theta_coefs, terrain=with_terrain, return_mass_flux=True,
        return_energy_fluxes=True,
    )
    c1, c2 = mesh.cellsOnEdge[0], mesh.cellsOnEdge[1]
    zh = tm.z_half_3d.astype(jnp.float64)
    exr = jnp.broadcast_to(hc_dyn.exner_ref.astype(jnp.float64), state.theta_prime.data.shape)
    z = 0.5 * (zh[:, :-1] + zh[:, 1:])
    static_geom = (
        0.5 * (exr[c1] + exr[c2]),
        jnp.pad(0.5 * (exr[:, :-1] + exr[:, 1:]), ((0, 0), (1, 1))),
        cfg.g * (0.5 * (z[c1] + z[c2])),
        cfg.g * zh,
    )
    ke0 = kinetic_energy_cell_3d(state.u.data, mesh) + 0.25 * (
        state.w.data[:, :-1] ** 2 + state.w.data[:, 1:] ** 2
    )
    of_uncached = mpas_stage_energy_outflow(state, state, *ac_out, hc_dyn, tm, mesh, cfg)
    of_cached = mpas_stage_energy_outflow(
        state, state, *ac_out, hc_dyn, tm, mesh, cfg, ke_in=ke0, static_geom=static_geom,
    )
    np.testing.assert_allclose(of_cached, of_uncached, rtol=1e-14, atol=1e-14)

    # 5. Central FD AD check
    def scalar_loss(scale):
        s = state._replace(u=state.u.replace(data=state.u.data * scale))
        sn = model.step(s, dt)
        return jnp.mean(sn.theta_prime.data ** 2) + jnp.mean(sn.u.data ** 2)

    g_ad = float(jax.grad(scalar_loss)(jnp.asarray(1.0, jnp.float64)))
    eps = 1e-6
    g_fd = float((scalar_loss(1.0 + eps) - scalar_loss(1.0 - eps)) / (2.0 * eps))
    assert np.isfinite(g_ad)
    np.testing.assert_allclose(g_ad, g_fd, rtol=1e-5, atol=1e-8)
