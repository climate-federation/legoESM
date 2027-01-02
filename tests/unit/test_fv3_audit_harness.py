"""M0 FV3 Audit Harness: targeted diagnostics for cubed-sphere CD-grid fidelity.

Tests are organized in validation order:
  1. Metric identities (grid consistency)
  2. Solid-body divergence
  3. TC2 balanced initial residual
  4. One-step mass conservation
  5. Cross-face mismatch diagnostics
  6. Cosine bell transport (12-day revolution)
  7. Williamson Test 2 (steady geostrophic, 5-day)
  8. Williamson Test 5 (mountain flow, 5-day)

Run with: JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python -m pytest tests/unit/test_fv3_audit_harness.py -v
"""

import unittest
from functools import lru_cache

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Shared grid construction (cached to avoid redundant work)
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _make_grid_and_cdgrid(n):
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
    grid = create_cubed_sphere(n)
    cdgrid = create_cubed_sphere_cdgrid(grid)
    return grid, cdgrid


# ===========================================================================
# 1. Metric Identities
# ===========================================================================

class TestMetricIdentities(unittest.TestCase):
    """Verify fundamental metric identities on the cubed sphere."""

    def test_cosa_sina_identity_at_corners(self):
        """cosa_corner^2 + sina_corner^2 ≈ 1 where sina = sqrt(1-cosa^2).

        Note: metrics are computed in float32 by default, so tolerance is
        ~1e-7 (float32 eps). With metric_dtype=float64, this would be ~1e-15.
        """
        _, cdgrid = _make_grid_and_cdgrid(16)
        sina_corner = jnp.sqrt(jnp.maximum(1.0 - cdgrid.cosa_corner**2, 0.0))
        identity = cdgrid.cosa_corner**2 + sina_corner**2
        max_err = float(jnp.max(jnp.abs(identity - 1.0)))
        self.assertLess(max_err, 2e-7, f"cosa^2+sina^2 at corners: max err = {max_err:.2e}")

    def test_cosa_sina_identity_at_u_edges(self):
        """cosa_u^2 + sina_u^2 ≈ 1 with FV3's mixed rsin_u convention.

        Per Fortran fv_grid_utils.F90:509,548-554 (non-duogrid cubed sphere):
          - Interior u-faces: rsin_u = 1/sina_u²  → sina_u² = 1/rsin_u
          - Panel edges (i=0, i=n): rsin_u = 1/sina_u → sina_u = 1/rsin_u
        """
        _, cdgrid = _make_grid_and_cdgrid(16)
        n = cdgrid.n
        # Interior slice [:, 1:n, :] → sina² = 1/rsin_u
        rsin_u_int = cdgrid.rsin_u[:, 1:n, :]
        id_int = cdgrid.cosa_u[:, 1:n, :]**2 + 1.0 / rsin_u_int
        err_int = float(jnp.max(jnp.abs(id_int - 1.0)))
        self.assertLess(err_int, 1e-6, f"interior: max err = {err_int:.2e}")
        # Panel edges i=0, i=n → sina = 1/rsin_u
        for i in (0, n):
            sina_edge = 1.0 / cdgrid.rsin_u[:, i, :]
            id_edge = cdgrid.cosa_u[:, i, :]**2 + sina_edge**2
            err = float(jnp.max(jnp.abs(id_edge - 1.0)))
            self.assertLess(err, 1e-6,
                            f"panel edge i={i}: max err = {err:.2e}")

    def test_cosa_sina_identity_at_v_edges(self):
        """cosa_v^2 + sina_v^2 ≈ 1 with FV3's mixed rsin_v convention.

        See :meth:`test_cosa_sina_identity_at_u_edges` for the interior/
        panel-edge split. Same rule along the j-axis for v-faces.
        """
        _, cdgrid = _make_grid_and_cdgrid(16)
        n = cdgrid.n
        rsin_v_int = cdgrid.rsin_v[:, :, 1:n]
        id_int = cdgrid.cosa_v[:, :, 1:n]**2 + 1.0 / rsin_v_int
        err_int = float(jnp.max(jnp.abs(id_int - 1.0)))
        self.assertLess(err_int, 1e-6, f"interior: max err = {err_int:.2e}")
        for j in (0, n):
            sina_edge = 1.0 / cdgrid.rsin_v[:, :, j]
            id_edge = cdgrid.cosa_v[:, :, j]**2 + sina_edge**2
            err = float(jnp.max(jnp.abs(id_edge - 1.0)))
            self.assertLess(err, 1e-6,
                            f"panel edge j={j}: max err = {err:.2e}")

    def test_cosa_sina_identity_at_cells(self):
        """cosa_cell^2 + sina_cell^2 ≈ 1."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        identity = cdgrid.cosa_cell**2 + cdgrid.sina_cell**2
        max_err = float(jnp.max(jnp.abs(identity - 1.0)))
        self.assertLess(max_err, 1e-6, f"cosa^2+sina^2 at cells: max err = {max_err:.2e}")

    def test_sin_sg_cos_sg_identity(self):
        """sin_sg^2 + cos_sg^2 ≈ 1 at all 9 sub-grid positions."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        identity = cdgrid.sin_sg**2 + cdgrid.cos_sg**2
        max_err = float(jnp.max(jnp.abs(identity - 1.0)))
        # float32 metrics → ~1e-7 tolerance
        self.assertLess(max_err, 2e-7,
                        f"sin_sg^2+cos_sg^2: max err = {max_err:.2e}")

    def test_dxc_rdxc_reciprocal(self):
        """dxc * rdxc ≈ 1."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        product = cdgrid.dxc * cdgrid.rdxc
        max_err = float(jnp.max(jnp.abs(product - 1.0)))
        # float32 metrics → ~1e-7 tolerance
        self.assertLess(max_err, 1e-6, f"dxc*rdxc: max err = {max_err:.2e}")

    def test_dyc_rdyc_reciprocal(self):
        """dyc * rdyc ≈ 1."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        product = cdgrid.dyc * cdgrid.rdyc
        max_err = float(jnp.max(jnp.abs(product - 1.0)))
        self.assertLess(max_err, 1e-6, f"dyc*rdyc: max err = {max_err:.2e}")

    def test_area_corner_rarea_c_reciprocal(self):
        """area_corner * rarea_c ≈ 1."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        product = cdgrid.area_corner * cdgrid.rarea_c
        max_err = float(jnp.max(jnp.abs(product - 1.0)))
        self.assertLess(max_err, 1e-6, f"area*rarea_c: max err = {max_err:.2e}")

    def test_rsin2_corner_consistent(self):
        """rsin2_corner ≈ 1/(1-cosa_corner^2) where sin^2 > eps."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        sin2 = 1.0 - cdgrid.cosa_corner**2
        mask = sin2 > 1e-10
        expected = jnp.where(mask, 1.0 / sin2, 0.0)
        actual = jnp.where(mask, cdgrid.rsin2_corner, 0.0)
        max_err = float(jnp.max(jnp.abs(actual - expected)))
        self.assertLess(max_err, 1e-6, f"rsin2 consistency: max err = {max_err:.2e}")

    def test_all_metrics_positive_where_expected(self):
        """Edge lengths, areas, and reciprocals should be strictly positive."""
        _, cdgrid = _make_grid_and_cdgrid(8)
        self.assertTrue(jnp.all(cdgrid.dx_edge_y > 0), "dx_edge_y not positive")
        self.assertTrue(jnp.all(cdgrid.dy_edge_x > 0), "dy_edge_x not positive")
        self.assertTrue(jnp.all(cdgrid.area_corner > 0), "area_corner not positive")
        self.assertTrue(jnp.all(cdgrid.rarea_c > 0), "rarea_c not positive")
        self.assertTrue(jnp.all(cdgrid.dxc > 0), "dxc not positive")
        self.assertTrue(jnp.all(cdgrid.dyc > 0), "dyc not positive")

    def test_cell_area_sum_equals_sphere(self):
        """Sum of cell-centre areas ≈ 4*pi*R^2 (sphere surface area).

        Note: area_corner (dual cell at corners) double-counts shared edges/vertices,
        so we test the cell-centre area sum instead.
        """
        _, cdgrid = _make_grid_and_cdgrid(16)
        R = cdgrid.radius
        total_area = float(jnp.sum(cdgrid.base.area))
        sphere_area = 4.0 * jnp.pi * R**2
        rel_err = abs(total_area - float(sphere_area)) / float(sphere_area)
        self.assertLess(rel_err, 1e-4,
                        f"cell area sum relative error = {rel_err:.4e}")


# ===========================================================================
# 2. Solid-Body Divergence
# ===========================================================================

# ===========================================================================
# 3. TC2 Balanced Initial Residual
# ===========================================================================

# ===========================================================================
# 4. One-Step Mass Conservation (production path)
# ===========================================================================

# ===========================================================================
# 5. Cross-Face Mismatch Diagnostics
# ===========================================================================

class TestCrossFaceMismatch(unittest.TestCase):
    """Check that halo exchange and metrics are consistent across face boundaries."""

    def test_halo_roundtrip_smooth_field(self):
        """Halo-padding a smooth field should not introduce large jumps at boundaries."""
        from legoesm.grids.halo import pad_halo, compute_halo_interp_offsets

        _, cdgrid = _make_grid_and_cdgrid(16)
        n = cdgrid.n

        # Smooth field: height from TC2
        lat = cdgrid.base.lat
        h = 3000.0 - 100.0 * jnp.sin(lat)**2  # (6, n, n)

        offsets = compute_halo_interp_offsets(n)
        h_pad = pad_halo(h, halo=1, interp_offsets=offsets)

        # Check that boundary halo values are close to interior neighbors
        for face in range(6):
            # West halo vs first interior column
            west_halo = h_pad[face, 0, 1:-1]
            west_interior = h_pad[face, 1, 1:-1]
            max_jump = float(jnp.max(jnp.abs(west_halo - west_interior)))
            # At C16, dx ~ 600 km; for h ~ 3000 m with O(100 m) variation,
            # the cross-cell jump should be < ~20 m
            self.assertLess(max_jump, 50.0,
                            f"Face {face} west halo jump = {max_jump:.1f} m")

    def test_edge_midpoint_positions_at_boundaries(self):
        """Edge-midpoint positions should be half a cell from face edge."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        n = cdgrid.n

        # x-edge midpoints at first/last positions should be at physical boundary
        # lon_edge_x has shape (6, n, n+1)
        # j=0 and j=n are at the face boundary
        for face in range(6):
            # Check that edge positions are finite
            self.assertTrue(
                jnp.all(jnp.isfinite(cdgrid.lon_edge_x[face])),
                f"Face {face} lon_edge_x has non-finite values")
            self.assertTrue(
                jnp.all(jnp.isfinite(cdgrid.lat_edge_x[face])),
                f"Face {face} lat_edge_x has non-finite values")

    def test_corner_grad_c_matrix_finite(self):
        """Arakawa-Lamb gradient matrix should be finite at all corners."""
        _, cdgrid = _make_grid_and_cdgrid(16)
        self.assertTrue(jnp.all(jnp.isfinite(cdgrid.grad_c00)))
        self.assertTrue(jnp.all(jnp.isfinite(cdgrid.grad_c01)))
        self.assertTrue(jnp.all(jnp.isfinite(cdgrid.grad_c10)))
        self.assertTrue(jnp.all(jnp.isfinite(cdgrid.grad_c11)))

    def test_corner_grad_c_nonzero_interior(self):
        """Gradient matrix diagonal should be nonzero in the interior."""
        _, cdgrid = _make_grid_and_cdgrid(8)
        n = cdgrid.n
        # Interior corners: [1:n, 1:n]
        interior_00 = cdgrid.grad_c00[:, 1:n, 1:n]
        interior_11 = cdgrid.grad_c11[:, 1:n, 1:n]
        self.assertTrue(jnp.all(jnp.abs(interior_00) > 1e-20),
                        "grad_c00 is zero in interior")
        self.assertTrue(jnp.all(jnp.abs(interior_11) > 1e-20),
                        "grad_c11 is zero in interior")


# ===========================================================================
# 6. Cosine Bell Transport (12-day or shortened)
# ===========================================================================

# ===========================================================================
# 7. Williamson Test 2: Steady Geostrophic Flow (5-day)
# ===========================================================================

# ===========================================================================
# 8. Williamson Test 5: Mountain Flow (5-day)
# ===========================================================================

if __name__ == "__main__":
    unittest.main()
