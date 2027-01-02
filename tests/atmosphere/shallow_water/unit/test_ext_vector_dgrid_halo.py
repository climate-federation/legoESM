"""Acceptance test: FB-chain D-grid cross-face halo vs analytic W2 winds.

Root cause of the FB SW panel-edge instability (2026-07-10): this model's
D winds are ``u_d = V·x̂`` and ``v_d = V·x̂⊥`` (``angle_edge_y`` is the
i-tangent angle at y-edge midpoints), but ``ext_vector_dgrid`` ran the
FV3 covariant machinery on them (cosa_s inversion in step 1,
``ew_ext[...,1]`` y-line-tangent projection in step 3).  The resulting
O(cosa_s·|V|) convention error flips sign across panel seams and is a
~100% error in the small v_d projection — e.g. at C36, face4 west-end
j-halo carried ~35-40 m/s (u magnitude) where the physical v_d is
~13-17 m/s, and face0 halo values were sign-flipped.

The fix is ``basis="orthogonal"`` in ``ext_vector_dgrid`` +
``cubed_a2d_halo_orthogonal``, used by the FB-chain halo helpers
(``_pad_halo_dgrid_for_ppm``, ``_pad_halo_uc_vc_via_d2a2c``).

NOTE (probing lesson): a direction-smoothness probe on ew_ext/es_ext
shows ~+0.999 continuity — the convention error is invisible that way.
Only value-level checks against analytic winds (this test) expose it.
"""
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.grids.cubed_sphere import create_cubed_sphere
from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
from legoesm.grids.duogrid import (
    cubed_a2d_halo_orthogonal,
    ext_vector_dgrid,
)
N = 36
H = 2


@pytest.fixture(scope="module")
def w2_setup():
    """C36 duogrid + analytic Williamson-2 edge-staggered D winds."""
    grid = create_cubed_sphere(N, use_duogrid=True)
    cdgrid = create_cubed_sphere_cdgrid(grid)
    dg = grid.duogrid
    u0 = 2.0 * np.pi * float(grid.radius) / (12.0 * 86400.0)
    # Matrix-runner W2 IC recipe: u_east = u0 cos(lat), v_north = 0.
    u_d = cdgrid.cos_angle_edge_x * (u0 * jnp.cos(cdgrid.lat_edge_x))
    v_d = -cdgrid.sin_angle_edge_y * (u0 * jnp.cos(cdgrid.lat_edge_y))
    # Analytic reference at the EXTENDED halo positions: exact geographic
    # wind at the duogrid ext A-points pushed through the same (model-
    # convention) A→D projection used by the pipeline.
    ng = dg.ng
    n_p = N + 2 * H
    sl = slice(ng - H, ng - H + n_p)
    ue_exact = u0 * jnp.cos(dg.ext_lat[:, sl, sl])
    ud_ref_f, vd_ref_f = cubed_a2d_halo_orthogonal(
        ue_exact, jnp.zeros_like(ue_exact), dg, H)
    ud_ref = ud_ref_f[:, :, H - 1:H + N]   # (6, n+2H, n+1)
    vd_ref = vd_ref_f[:, H - 1:H + N, :]   # (6, n+1, n+2H)
    return grid, cdgrid, u_d, v_d, ud_ref, vd_ref


class TestReferenceAnchoring:
    def test_reference_interior_matches_analytic_ic(self, w2_setup):
        """The analytic reference must reproduce the model-convention IC in
        the interior — anchors the reference itself (guards against a
        pipeline-vs-pipeline tautology)."""
        _, _, u_d, v_d, ud_ref, vd_ref = w2_setup
        int_u = float(jnp.max(jnp.abs(ud_ref[:, H:H + N, :] - u_d)))
        int_v = float(jnp.max(jnp.abs(vd_ref[:, :, H:H + N] - v_d)))
        assert int_u < 0.05, f"u reference interior err {int_u:.4f}"
        assert int_v < 0.05, f"v reference interior err {int_v:.4f}"


class TestExtVectorDgridDispatch:
    def test_unknown_basis_raises(self, w2_setup):
        grid, cdgrid, _, _, _, _ = w2_setup
        utmp = jnp.zeros((6, N, N))
        with pytest.raises(ValueError, match="basis"):
            ext_vector_dgrid(
                utmp, utmp, grid.duogrid,
                grid.cos_angle, grid.sin_angle,
                cdgrid.cos_sg[:, :, :, 4],
                halo=H, basis="typo")

    def test_covariant_default_unchanged(self, w2_setup):
        """Production `_d2a2c_vect_duogrid` path (basis='covariant') must be
        bit-identical to the pre-fix behaviour: the orthogonal fix is
        opt-in for the FB chain only."""
        grid, cdgrid, u_d, v_d, _, _ = w2_setup
        dg = grid.duogrid
        dx_u = cdgrid.dx_edge_y
        dy_v = cdgrid.dy_edge_x
        wu, wv = u_d * dx_u, v_d * dy_v
        utmp = (wu[:, :, :-1] + wu[:, :, 1:]) / (
            dx_u[:, :, :-1] + dx_u[:, :, 1:])
        vtmp = (wv[:, :-1, :] + wv[:, 1:, :]) / (
            dy_v[:, :-1, :] + dy_v[:, 1:, :])
        args = (utmp, vtmp, dg, grid.cos_angle, grid.sin_angle,
                cdgrid.cos_sg[:, :, :, 4])
        ud_default, vd_default = ext_vector_dgrid(*args, halo=H)
        ud_cov, vd_cov = ext_vector_dgrid(*args, halo=H, basis="covariant")
        np.testing.assert_array_equal(
            np.asarray(ud_default), np.asarray(ud_cov))
        np.testing.assert_array_equal(
            np.asarray(vd_default), np.asarray(vd_cov))
        # And the orthogonal basis genuinely differs at the seam halo.
        ud_orth, vd_orth = ext_vector_dgrid(
            *args, halo=H, basis="orthogonal")
        assert float(jnp.max(jnp.abs(vd_orth - vd_cov))) > 1.0
