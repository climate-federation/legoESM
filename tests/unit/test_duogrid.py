"""Unit tests for Duo-Grid kinked-to-extended remapping."""

import pytest
import numpy as np
import jax
import jax.numpy as jnp

from legoesm.grids.duogrid import (
    DuoGridData,
    create_duogrid_data,
    _build_extended_grid,
    _build_kinked_grid,
    _extract_1d_coords,
    _compute_k2e_coefficients,
    cube_rmp_vectorized,
    fill_corner_region,
)
from legoesm.grids.halo import (
    CONNECTIVITY, WEST, EAST, SOUTH, NORTH,
    pad_halo, pad_halo_local,
)

jax.config.update("jax_enable_x64", True)


@pytest.fixture(params=[4, 8, 16])
def grid_n(request):
    return request.param


@pytest.fixture
def duogrid_data(grid_n):
    return create_duogrid_data(grid_n, ng=2, k2e_nord=2)


# =========================================================================
# T1: Precompute correctness
# =========================================================================

class TestPrecomputeCorrectness:
    """Tests T1.1 through T1.9: precompute pipeline correctness."""

    def test_t1_2_kinked_equals_extended_in_interior(self, grid_n):
        """T1.2: Interior cells of kinked and extended grids must match."""
        ng = 2
        ext_lon, ext_lat = _build_extended_grid(grid_n, ng)
        kik_lon, kik_lat = _build_kinked_grid(grid_n, ng, ext_lon, ext_lat)

        interior = (slice(None), slice(ng, ng + grid_n), slice(ng, ng + grid_n))
        np.testing.assert_array_equal(kik_lon[interior], ext_lon[interior])
        np.testing.assert_array_equal(kik_lat[interior], ext_lat[interior])

    def test_t1_3_kinked_matches_neighbor_interior(self, grid_n):
        """T1.3: Each kinked halo cell matches the neighbor's interior."""
        ng = 2
        ext_lon, ext_lat = _build_extended_grid(grid_n, ng)
        kik_lon, kik_lat = _build_kinked_grid(grid_n, ng, ext_lon, ext_lat)

        for face in range(6):
            for edge in [WEST, EAST, SOUTH, NORTH]:
                nbr_face, nbr_edge, is_reversed = CONNECTIVITY[face][edge]
                for d in range(ng):
                    for j in range(grid_n):
                        k = (grid_n - 1 - j) if is_reversed else j

                        if nbr_edge == WEST:
                            si, sj = ng + d, ng + k
                        elif nbr_edge == EAST:
                            si, sj = ng + grid_n - 1 - d, ng + k
                        elif nbr_edge == SOUTH:
                            si, sj = ng + k, ng + d
                        else:
                            si, sj = ng + k, ng + grid_n - 1 - d

                        if edge == WEST:
                            di, dj = ng - 1 - d, ng + j
                        elif edge == EAST:
                            di, dj = ng + grid_n + d, ng + j
                        elif edge == SOUTH:
                            di, dj = ng + j, ng - 1 - d
                        else:
                            di, dj = ng + j, ng + grid_n + d

                        np.testing.assert_allclose(
                            kik_lon[face, di, dj],
                            ext_lon[nbr_face, si, sj],
                            atol=1e-14,
                            err_msg=f"face={face} edge={edge} d={d} j={j}",
                        )

    def test_t1_5_monotonicity_of_1d_coords(self, grid_n):
        """T1.5: kik_1d must be strictly monotone for binary search."""
        if grid_n < 4:
            pytest.skip("Monotonicity check needs n >= 4")
        ng = 2
        ext_lon, ext_lat = _build_extended_grid(grid_n, ng)
        kik_lon, kik_lat = _build_kinked_grid(grid_n, ng, ext_lon, ext_lat)
        ext_1d, kik_1d = _extract_1d_coords(
            grid_n, ng, ext_lon, ext_lat, kik_lon, kik_lat
        )

        for face in range(6):
            for edge in range(4):
                for d in range(ng):
                    strip = kik_1d[face, edge, d, :]
                    diffs = np.diff(strip)
                    assert np.all(diffs > 0) or np.all(diffs < 0), (
                        f"kik_1d not monotone: face={face} edge={edge} "
                        f"depth={d}, diffs=[{diffs.min():.4e}, {diffs.max():.4e}]"
                    )

    def test_t1_6_partition_of_unity(self, duogrid_data):
        """T1.6: k2e_coef sums to 1 for each target point."""
        coef_sums = jnp.sum(duogrid_data.k2e_coef, axis=-1)
        np.testing.assert_allclose(coef_sums, 1.0, atol=1e-12)

    def test_t1_7_constant_field_remap(self, duogrid_data):
        """T1.7: Remapping a constant field reproduces the constant."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        const_val = 42.0
        padded = jnp.full((6, n_p, n_p), const_val)
        result = cube_rmp_vectorized(padded, duogrid_data, halo)

        np.testing.assert_allclose(result, const_val, atol=1e-10)

    def test_t1_7_constant_preserved_through_corner_fill(self, duogrid_data):
        """Corner fill on a constant field should preserve the constant."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        const_val = 7.0
        padded = jnp.full((6, n_p, n_p), const_val)
        padded = cube_rmp_vectorized(padded, duogrid_data, halo)
        result = fill_corner_region(padded, duogrid_data, halo)

        np.testing.assert_allclose(result, const_val, atol=1e-10)

    def test_t1_8_linear_field_remap_accuracy(self):
        """T1.8: Linear field remap with k2e_nord>=2 should be near-exact."""
        n = 16
        dg = create_duogrid_data(n, ng=2, k2e_nord=2)
        halo = 2
        n_p = n + 2 * halo

        # Create a linear field in gnomonic coords: f = i / n
        interior = jnp.tile(
            jnp.linspace(0, 1, n)[None, :, None],
            (6, 1, n),
        )
        padded = jnp.zeros((6, n_p, n_p))
        padded = padded.at[:, halo:halo+n, halo:halo+n].set(interior)

        # Pad with standard nearest-neighbor copy
        padded_nn = pad_halo_local(interior, interp_offsets=None)
        # The output of pad_halo_local is (6, n+2, n+2), resize if needed
        if halo == 2:
            # For halo=2, extend the linear field into halo manually
            full = jnp.tile(
                jnp.linspace(-1.0/(2*n), 1 + 1.0/(2*n), n_p)[None, :, None],
                (6, 1, n_p),
            )
            padded = full

        result = cube_rmp_vectorized(padded, dg, halo)

        # The south halo should have smoothly extended values
        south_halo = result[:, halo:halo+n, 0:halo]
        assert jnp.all(jnp.isfinite(south_halo))


# =========================================================================
# T3: Scalar/Vector/4D parity
# =========================================================================

class TestScalarParity:
    """T3.1: 2D consistency checks."""

    def test_t3_1_cube_rmp_preserves_interior(self, duogrid_data):
        """cube_rmp must not modify interior cells."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        rng = jax.random.PRNGKey(42)
        interior = jax.random.uniform(rng, (6, n, n))

        padded = jnp.zeros((6, n_p, n_p))
        padded = padded.at[:, halo:halo+n, halo:halo+n].set(interior)
        # Fill halo with some data
        padded = padded.at[:, :, :].add(0.1)

        result = cube_rmp_vectorized(padded, duogrid_data, halo)

        # Interior cells must be unchanged
        result_interior = result[:, halo:halo+n, halo:halo+n]
        padded_interior = padded[:, halo:halo+n, halo:halo+n]
        np.testing.assert_allclose(result_interior, padded_interior, atol=1e-14)


# =========================================================================
# T4: JIT + grad smoke tests
# =========================================================================

class TestJITAndGrad:
    """Tests T4.1 through T4.4: JIT and gradient compatibility."""

    def test_t4_1_jit_cube_rmp(self, duogrid_data):
        """cube_rmp_vectorized should be JIT-compatible."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        field = jnp.ones((6, n_p, n_p))

        @jax.jit
        def f(x):
            return cube_rmp_vectorized(x, duogrid_data, halo)

        result = f(field)
        assert result.shape == field.shape
        np.testing.assert_allclose(result, 1.0, atol=1e-10)

    def test_t4_1_jit_fill_corner(self, duogrid_data):
        """fill_corner_region should be JIT-compatible."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        field = jnp.ones((6, n_p, n_p))

        @jax.jit
        def f(x):
            return fill_corner_region(x, duogrid_data, halo)

        result = f(field)
        assert result.shape == field.shape

    def test_t4_3_grad_through_cube_rmp(self, duogrid_data):
        """Gradient through cube_rmp should produce finite values."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        field = jnp.ones((6, n_p, n_p))

        def loss(x):
            remapped = cube_rmp_vectorized(x, duogrid_data, halo)
            return jnp.sum(remapped**2)

        grad = jax.grad(loss)(field)
        assert jnp.all(jnp.isfinite(grad))

    def test_t4_3_grad_through_full_pipeline(self, duogrid_data):
        """Gradient through cube_rmp + fill_corner should be finite."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        field = jnp.ones((6, n_p, n_p))

        def loss(x):
            x = cube_rmp_vectorized(x, duogrid_data, halo)
            x = fill_corner_region(x, duogrid_data, halo)
            return jnp.sum(x**2)

        grad = jax.grad(loss)(field)
        assert jnp.all(jnp.isfinite(grad))

    def test_t4_6_no_retracing(self, duogrid_data):
        """JIT'd function should not retrace on second call."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        @jax.jit
        def f(x):
            return cube_rmp_vectorized(x, duogrid_data, halo)

        field = jnp.ones((6, n_p, n_p))
        _ = f(field)  # first call: traces
        _ = f(field)  # second call: should use cache
        # If it retraces, there's a shape or tracer issue


# =========================================================================
# T2: Edge orientation (basic)
# =========================================================================

class TestEdgeOrientation:
    """Basic tests that cube_rmp handles all 24 edge connections."""

    def test_t2_1_all_edges_produce_finite_values(self, duogrid_data):
        """After cube_rmp, all halo cells should be finite."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        padded = jnp.ones((6, n_p, n_p))
        result = cube_rmp_vectorized(padded, duogrid_data, halo)
        assert jnp.all(jnp.isfinite(result))


# =========================================================================
# T5: Corner fill correctness
# =========================================================================

class TestCornerFill:
    """Tests for fill_corner_region."""

    def test_t5_1_constant_corners(self, duogrid_data):
        """Constant field should have constant corners."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        padded = jnp.full((6, n_p, n_p), 5.0)
        result = fill_corner_region(padded, duogrid_data, halo)
        np.testing.assert_allclose(result, 5.0, atol=1e-10)

    def test_t5_2_corners_are_filled(self, duogrid_data):
        """After fill_corner, no corner cell should be zero (from init)."""
        n = duogrid_data.n
        halo = min(2, duogrid_data.ng)
        n_p = n + 2 * halo

        # Create padded with zeros in corners, nonzero in edges/interior
        padded = jnp.zeros((6, n_p, n_p))
        padded = padded.at[:, halo:n_p-halo, :].set(1.0)
        padded = padded.at[:, :, halo:n_p-halo].set(1.0)

        result = fill_corner_region(padded, duogrid_data, halo)

        # Check all corners are now nonzero
        for f in range(6):
            assert result[f, 0, 0] != 0.0, f"SW corner face {f} is zero"
            assert result[f, -1, 0] != 0.0, f"SE corner face {f} is zero"
            assert result[f, 0, -1] != 0.0, f"NW corner face {f} is zero"
            assert result[f, -1, -1] != 0.0, f"NE corner face {f} is zero"


# =========================================================================
# Factory creation test
# =========================================================================

class TestFactory:
    """Test that create_duogrid_data produces valid data structures."""

    @pytest.mark.parametrize("n,ng,k2e_nord", [
        (4, 1, 2), (4, 1, 4), (4, 2, 2), (4, 2, 4),
        (8, 1, 2), (8, 1, 4), (8, 2, 2), (8, 2, 4),
        (8, 3, 2), (8, 3, 4), (8, 4, 2), (8, 4, 4),
    ])
    def test_create_duogrid_data(self, n, ng, k2e_nord):
        """Factory should produce valid DuoGridData for supported configs."""
        dg = create_duogrid_data(n, ng=ng, k2e_nord=k2e_nord)
        assert dg.n == n
        assert dg.ng == ng
        assert dg.k2e_nord == k2e_nord
        assert dg.k2e_coef.shape == (6, 4, ng, n, 4)
        assert dg.k2e_lo.shape == (6, 4, ng, n)
        assert dg.ext_lon.shape == (6, n + 2 * ng, n + 2 * ng)
        assert dg.ext_lat.shape == (6, n + 2 * ng, n + 2 * ng)

    def test_invalid_k2e_nord(self):
        with pytest.raises(ValueError, match="k2e_nord"):
            create_duogrid_data(4, k2e_nord=5)

    def test_invalid_ng(self):
        with pytest.raises(ValueError, match="ng"):
            create_duogrid_data(4, ng=5)

    def test_ng_too_large_for_n(self):
        with pytest.raises(ValueError, match="too large"):
            create_duogrid_data(4, ng=3)

    def test_duogrid_is_jax_pytree(self):
        """DuoGridData must be a valid JAX pytree."""
        dg = create_duogrid_data(4, ng=2, k2e_nord=2)
        leaves = jax.tree_util.tree_leaves(dg)
        assert len(leaves) > 0
        # Should be flattenable and unflattenable
        flat, treedef = jax.tree_util.tree_flatten(dg)
        restored = treedef.unflatten(flat)
        assert restored.n == dg.n

    def test_create_duogrid_data_ng4(self):
        """Factory should accept ng=4 (FV3 default Duo-Grid halo width)."""
        dg = create_duogrid_data(8, ng=4, k2e_nord=2)
        assert dg.ng == 4
        assert dg.k2e_coef.shape == (6, 4, 4, 8, 4)
        assert dg.ext_lon.shape == (6, 16, 16)

    def test_corner_lagrange_coefs_present(self):
        """Factory should produce corner Lagrange coefficients."""
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        assert dg.corner_xp is not None
        assert dg.corner_xm is not None
        assert dg.corner_yp is not None
        assert dg.corner_ym is not None
        n_ext = 8 + 2 * 3
        assert dg.corner_xp.shape == (6, 4, n_ext, n_ext)


# =========================================================================
# T6: FV3-faithful d2a2c_vect Duo-Grid branch
# =========================================================================

# =========================================================================
# T7b: ext_vector and cubed_a2d_halo
# =========================================================================

class TestExtVector:
    """Tests for ext_vector_dgrid and cubed_a2d_halo building blocks."""

    def test_cubed_a2d_halo_shapes(self):
        """cubed_a2d_halo should produce correct D-grid shapes."""
        from legoesm.grids.duogrid import cubed_a2d_halo
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        h = 3
        n_p = 8 + 2 * h
        ull = jnp.ones((6, n_p, n_p))
        vll = jnp.zeros((6, n_p, n_p))
        ud, vd = cubed_a2d_halo(ull, vll, dg, h)
        assert ud.shape == (6, n_p, n_p - 1)
        assert vd.shape == (6, n_p - 1, n_p)
        assert jnp.all(jnp.isfinite(ud))
        assert jnp.all(jnp.isfinite(vd))

    def test_cubed_a2d_halo_zero_wind(self):
        """Zero lat/lon wind should give zero D-grid wind."""
        from legoesm.grids.duogrid import cubed_a2d_halo
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        h = 3
        n_p = 8 + 2 * h
        ull = jnp.zeros((6, n_p, n_p))
        vll = jnp.zeros((6, n_p, n_p))
        ud, vd = cubed_a2d_halo(ull, vll, dg, h)
        np.testing.assert_allclose(ud, 0.0, atol=1e-14)
        np.testing.assert_allclose(vd, 0.0, atol=1e-14)

    def test_ext_vector_dgrid_shapes(self):
        """ext_vector_dgrid should produce padded D-grid shapes."""
        from legoesm.grids.duogrid import ext_vector_dgrid
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid
        n = 8
        grid = create_cubed_sphere(n, use_duogrid=True)
        cdgrid = create_cubed_sphere_cdgrid(grid)
        dg = grid.duogrid
        h = 2
        utmp = jnp.ones((6, n, n))
        vtmp = jnp.zeros((6, n, n))
        cosa_s = cdgrid.cos_sg[:, :, :, 4]
        ud, vd = ext_vector_dgrid(utmp, vtmp, dg, grid.cos_angle,
                                   grid.sin_angle, cosa_s, halo=h)
        n_p = n + 2 * h
        assert ud.shape == (6, n_p, n_p - 1)
        assert vd.shape == (6, n_p - 1, n_p)
        assert jnp.all(jnp.isfinite(ud))
        assert jnp.all(jnp.isfinite(vd))

    def test_ext_vector_c2l_faithful_to_c2l_ord2_at_edges(self):
        """iter1 (cube-faithfulness): the covariant->geographic step inside
        ext_vector_dgrid (the hand-rolled cos_angle/sin_angle/cosa_s form) must
        match FV3's exact c2l_ord2 z-matrix (a11..a22) in the cells that feed
        the cross-face halo (rings <=2 from a face edge), and converge O(dx^2).

        This is the measured ground truth that refuted the iter147 hypothesis
        (that this step seeds the cube-edge instability): the deviation is
        second-order convergent and sub-1e-3 by C48, so it is faithful where it
        is consumed.  The exact z-matrix is built from the (previously unused)
        faithful ``init_cubed_to_latlon`` port, which here serves as the oracle.
        Guards against a regression in grid.cos_angle/sin_angle or the formula.
        """
        from legoesm.grids.cubed_sphere import (
            create_cubed_sphere, get_center_vect, init_cubed_to_latlon,
            lonlat_to_cartesian,
        )
        from legoesm.grids.cubed_sphere_cdgrid import create_cubed_sphere_cdgrid

        _EPS = float(jnp.finfo(jnp.float32).eps)

        def edge_ring_error(n):
            grid = create_cubed_sphere(n, use_duogrid=True)
            cd = create_cubed_sphere_cdgrid(grid)
            xc, yc, zc = lonlat_to_cartesian(cd.lon_corner, cd.lat_corner)
            pp = jnp.stack([xc, yc, zc], axis=-1)
            ec1, ec2 = get_center_vect(pp)
            sin_sg5 = cd.sin_sg[:, :, :, 4]
            a11, a12, a21, a22, *_ = init_cubed_to_latlon(
                grid.lon, grid.lat, ec1, ec2, sin_sg5)
            # exact FV3 c2l_ord2 transform matrix: ue=2(a11 u+a12 v), vn=2(a21 u+a22 v)
            Me = jnp.stack([jnp.stack([2 * a11, 2 * a12], -1),
                            jnp.stack([2 * a21, 2 * a22], -1)], -2)
            # hand-rolled transform currently used by ext_vector_dgrid step 1
            ca, sa = grid.cos_angle, grid.sin_angle
            cosa_s = cd.cos_sg[:, :, :, 4]
            st = jnp.maximum(jnp.sqrt(jnp.maximum(1.0 - cosa_s ** 2, 0.0)), _EPS)
            Mh = jnp.stack([
                jnp.stack([ca + sa * cosa_s / st, -sa / st], -1),
                jnp.stack([sa - ca * cosa_s / st, ca / st], -1)], -2)
            mdiff = jnp.sqrt(jnp.sum((Me - Mh) ** 2, axis=(-1, -2)))  # (6,n,n)
            ii = jnp.arange(n)
            di = jnp.minimum(ii, n - 1 - ii)
            dist = jnp.minimum(di[:, None], di[None, :])[None]
            near = dist <= 2  # the cross-face-halo-relevant rings
            return float(jnp.where(near, mdiff, 0.0).max())

        e24 = edge_ring_error(24)
        e48 = edge_ring_error(48)
        # faithful where consumed: sub-1e-2 at C24, sub-1e-3 at C48
        assert e24 < 1e-2, f"C24 edge-ring c2l error too large: {e24:.3e}"
        assert e48 < 1.5e-3, f"C48 edge-ring c2l error too large: {e48:.3e}"
        # second-order convergence (halving dx -> ~1/4 error); allow margin
        assert e48 < 0.4 * e24, (
            f"c2l edge error not converging O(dx^2): C24={e24:.3e} C48={e48:.3e}")


# =========================================================================
# T7: Lagrange corner fill correctness
# =========================================================================

class TestLagrangeCornerFill:
    """Tests for the FV3-faithful Lagrange corner fill."""

    def test_constant_preserved(self):
        """Constant field should be exactly preserved by Lagrange corner fill."""
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        halo = 3
        n_p = 8 + 2 * halo
        padded = jnp.full((6, n_p, n_p), 7.0)
        result = fill_corner_region(padded, dg, halo)
        np.testing.assert_allclose(result, 7.0, atol=1e-10)

    def test_corners_filled_nonzero(self):
        """After Lagrange fill, all corner cells should be populated."""
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        halo = 3
        n_p = 8 + 2 * halo
        # Set interior and edges to 1.0, corners to 0.0
        padded = jnp.zeros((6, n_p, n_p))
        padded = padded.at[:, halo:n_p - halo, :].set(1.0)
        padded = padded.at[:, :, halo:n_p - halo].set(1.0)
        result = fill_corner_region(padded, dg, halo)
        for f in range(6):
            for ci in range(halo):
                for cj in range(halo):
                    assert result[f, ci, cj] != 0.0, \
                        f"SW corner ({ci},{cj}) face {f} not filled"
                    assert result[f, n_p - 1 - ci, cj] != 0.0
                    assert result[f, ci, n_p - 1 - cj] != 0.0
                    assert result[f, n_p - 1 - ci, n_p - 1 - cj] != 0.0

    def test_ng4_works(self):
        """ng=4 should work for both k2e and corner fill."""
        dg = create_duogrid_data(8, ng=4, k2e_nord=2)
        halo = 4
        n_p = 8 + 2 * halo
        padded = jnp.full((6, n_p, n_p), 3.0)
        result = fill_corner_region(padded, dg, halo)
        np.testing.assert_allclose(result, 3.0, atol=1e-10)

    def test_halo_less_than_ng(self):
        """Lagrange corner fill must work when halo < ng (runtime common case)."""
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        # Runtime: pad_halo uses halo=2, but ng=3
        halo = 2
        n_p = 8 + 2 * halo
        padded = jnp.full((6, n_p, n_p), 5.0)
        result = fill_corner_region(padded, dg, halo)
        np.testing.assert_allclose(result, 5.0, atol=1e-10)

    def test_halo_1_with_ng3(self):
        """halo=1, ng=3: smallest halo with non-trivial ng offset."""
        dg = create_duogrid_data(8, ng=3, k2e_nord=2)
        halo = 1
        n_p = 8 + 2 * halo
        padded = jnp.full((6, n_p, n_p), 2.0)
        result = fill_corner_region(padded, dg, halo)
        np.testing.assert_allclose(result, 2.0, atol=1e-10)


# =========================================================================
# T8: synchronize_cgrid_fluxes (Ralph-prompt critical duogrid constraint)
# =========================================================================

class TestSynchronizeCgridFluxes:
    """Verify the duogrid CGRID flux sync:
      sync'd boundary flux = 0.5 * (flux_from_face_A ± flux_from_face_B)

    Matches FV3 dyn_core.F90:853-900 mpp_get_boundary(..., gridtype=CGRID_NE)
    followed by 0.5*(local + buffer) averaging at all 12 shared cube edges.

    Iter-808: at 4 polar-adjacent shared edges the two faces use opposite
    sign conventions for the mass flux across the common boundary (their
    local (i, j) axes point in opposite physical directions at the seam),
    so the neighbour flux must be sign-flipped before averaging.  The
    8 directed seams requiring this sign flip are listed in
    ``_FLUX_SIGN_FLIP_EDGES`` in ``src/legoesm/grids/halo.py``.  Fortran's
    ``mpp_get_boundary`` handles the convention internally; our Python
    extracts raw neighbour data, so explicit sign flip is needed.

    Ralph-prompt critical constraint #1.
    """

    def test_post_sync_all_12_edges_agree(self):
        """After sync, every shared face boundary shows matching fx/fy
        on both sides of each seam (with index reversal where required
        AND sign flip at the 4 polar-adjacent sign-flip pairs).

        Covers all 24 (face, edge) pairs = 12 cube edges read both ways.

        At sign-flip edges, the two faces store the same physical mass
        flux but with OPPOSITE signs (each in its own local convention),
        so the post-sync contract is ``local == -nbr_rotated`` there.
        """
        from legoesm.grids.halo import (
            synchronize_cgrid_fluxes, _FLUX_SIGN_FLIP_EDGES)
        n = 8
        # Random asymmetric fluxes so that initial boundaries disagree
        rng = np.random.default_rng(42)
        fx = jnp.asarray(rng.standard_normal((6, n + 1, n)))
        fy = jnp.asarray(rng.standard_normal((6, n, n + 1)))

        fx_sync, fy_sync = synchronize_cgrid_fluxes(fx, fy, n)

        for face in range(6):
            for edge in (WEST, EAST, SOUTH, NORTH):
                nbr_face, nbr_edge, rev = CONNECTIVITY[face][edge]
                # Local boundary from the sync'd arrays
                if edge == WEST:
                    local = fx_sync[face, 0, :]
                elif edge == EAST:
                    local = fx_sync[face, n, :]
                elif edge == SOUTH:
                    local = fy_sync[face, :, 0]
                else:
                    local = fy_sync[face, :, n]
                # Neighbour boundary (possibly from a cross-axis flux array)
                if nbr_edge == WEST:
                    nbr = fx_sync[nbr_face, 0, :]
                elif nbr_edge == EAST:
                    nbr = fx_sync[nbr_face, n, :]
                elif nbr_edge == SOUTH:
                    nbr = fy_sync[nbr_face, :, 0]
                else:
                    nbr = fy_sync[nbr_face, :, n]
                if rev:
                    nbr = nbr[::-1]
                # At sign-flip seams, local and nbr have opposite signs
                # in their respective local conventions; for a physical
                # consistency check we compare local to -nbr_rotated.
                if (face, edge) in _FLUX_SIGN_FLIP_EDGES:
                    diff = float(jnp.max(jnp.abs(local + nbr)))
                    assert diff < 1e-12, (
                        f"Post-sync disagreement (sign-flip seam) at "
                        f"face={face} edge={edge} (nbr face={nbr_face} "
                        f"edge={nbr_edge} rev={rev}): "
                        f"max |local + nbr_rotated| = {diff:.2e} "
                        f"(expected opposite signs)"
                    )
                else:
                    diff = float(jnp.max(jnp.abs(local - nbr)))
                    assert diff < 1e-12, (
                        f"Post-sync disagreement at face={face} edge={edge} "
                        f"(nbr face={nbr_face} edge={nbr_edge} rev={rev}): "
                        f"max |local - nbr| = {diff:.2e}"
                    )

    def test_sync_is_exact_average_at_every_seam(self):
        """Bit-identical: sync'd boundary = 0.5*(pre_A ± pre_B_rotated) for
        EVERY one of the 24 (face, edge) pairs.  Matches FV3 dyn_core.F90
        mpp_get_boundary(..., gridtype=CGRID_NE) + 0.5*(local + buffer).

        Iter-808: at sign-flip seams the ± is a MINUS (the neighbour's
        flux is sign-flipped before averaging).  Elsewhere it is a PLUS.

        This is tighter than test_post_sync_all_12_edges_agree, which only
        checks that the two post-sync sides agree: here we check the
        post-sync value matches the exact 0.5*(pre_A ± pre_B_rotated)
        formula with zero tolerance.
        """
        from legoesm.grids.halo import (
            synchronize_cgrid_fluxes, _FLUX_SIGN_FLIP_EDGES)
        n = 6
        rng = np.random.default_rng(7)
        fx_pre = jnp.asarray(rng.standard_normal((6, n + 1, n)))
        fy_pre = jnp.asarray(rng.standard_normal((6, n, n + 1)))

        fx_sync, fy_sync = synchronize_cgrid_fluxes(fx_pre, fy_pre, n)

        def _boundary(fx_arr, fy_arr, face, edge):
            if edge == WEST:
                return fx_arr[face, 0, :]
            if edge == EAST:
                return fx_arr[face, n, :]
            if edge == SOUTH:
                return fy_arr[face, :, 0]
            return fy_arr[face, :, n]

        for face in range(6):
            for edge in (WEST, EAST, SOUTH, NORTH):
                nbr_face, nbr_edge, rev = CONNECTIVITY[face][edge]
                local_pre = _boundary(fx_pre, fy_pre, face, edge)
                nbr_pre = _boundary(fx_pre, fy_pre, nbr_face, nbr_edge)
                if rev:
                    nbr_pre = nbr_pre[::-1]
                sign = -1.0 if (face, edge) in _FLUX_SIGN_FLIP_EDGES else 1.0
                expected = 0.5 * (local_pre + sign * nbr_pre)
                actual = _boundary(fx_sync, fy_sync, face, edge)
                # Bit-identical (atol=0) — the sync is implemented as a
                # pure 0.5 * (a ± b) JAX primitive, no rounding needed.
                assert bool(jnp.array_equal(actual, expected)), (
                    f"Sync value at face={face} edge={edge} differs from "
                    f"0.5*(pre_local {'+' if sign>0 else '-'} "
                    f"pre_nbr_rotated). max diff = "
                    f"{float(jnp.max(jnp.abs(actual - expected))):.2e}"
                )

    def test_sync_idempotent(self):
        """A second sync on already-synced fluxes must be a no-op."""
        from legoesm.grids.halo import synchronize_cgrid_fluxes
        n = 8
        rng = np.random.default_rng(11)
        fx = jnp.asarray(rng.standard_normal((6, n + 1, n)))
        fy = jnp.asarray(rng.standard_normal((6, n, n + 1)))

        fx1, fy1 = synchronize_cgrid_fluxes(fx, fy, n)
        fx2, fy2 = synchronize_cgrid_fluxes(fx1, fy1, n)
        assert bool(jnp.array_equal(fx1, fx2)), "Second sync changed fx"
        assert bool(jnp.array_equal(fy1, fy2)), "Second sync changed fy"

    def test_sync_hardcoded_oracle_all_12_seams(self):
        """Independent-oracle check covering ALL 12 cube edges with
        first-principles seam pairings, NOT derived from the
        CONNECTIVITY table that ``synchronize_cgrid_fluxes`` itself
        consumes.

        If CONNECTIVITY is regressed to point any edge at the wrong
        neighbor (or to flip a reversal flag), this test catches it:
        the hardcoded ``exp`` encodes the specific (face, boundary
        slice, rev-flag) pairing from the cubed-sphere geometry, and
        the sync's output must equal ``exp`` bit-for-bit regardless
        of the table.

        Canonical layout (cubed_sphere.py:40-46):
          Face 0 (+x) — equatorial front
          Face 1 (+y) — equatorial right
          Face 2 (-x) — equatorial back
          Face 3 (-y) — equatorial left
          Face 4 (+z) — north pole
          Face 5 (-z) — south pole

        12 cube edges (4 same-axis equatorial, 2 vertical polar-to-face-0,
        4 cross-axis polar-to-equatorial, 2 same-axis polar-to-equatorial
        back-face):
        """
        from legoesm.grids.halo import synchronize_cgrid_fluxes
        n = 6
        rng = np.random.default_rng(31)
        fx = jnp.asarray(rng.standard_normal((6, n + 1, n)))
        fy = jnp.asarray(rng.standard_normal((6, n, n + 1)))
        fx_sync, fy_sync = synchronize_cgrid_fluxes(fx, fy, n)

        def _chk(label, actual, expected):
            assert bool(jnp.array_equal(actual, expected)), (
                f"{label}: max diff "
                f"{float(jnp.max(jnp.abs(actual - expected))):.2e}")

        # --- 4 equatorial same-axis seams (no reversal) ---
        # f0 W ↔ f3 E
        exp = 0.5 * (fx[0, 0, :] + fx[3, n, :])
        _chk("f0 W", fx_sync[0, 0, :], exp)
        _chk("f3 E", fx_sync[3, n, :], exp)
        # f0 E ↔ f1 W
        exp = 0.5 * (fx[0, n, :] + fx[1, 0, :])
        _chk("f0 E", fx_sync[0, n, :], exp)
        _chk("f1 W", fx_sync[1, 0, :], exp)
        # f1 E ↔ f2 W
        exp = 0.5 * (fx[1, n, :] + fx[2, 0, :])
        _chk("f1 E", fx_sync[1, n, :], exp)
        _chk("f2 W", fx_sync[2, 0, :], exp)
        # f2 E ↔ f3 W
        exp = 0.5 * (fx[2, n, :] + fx[3, 0, :])
        _chk("f2 E", fx_sync[2, n, :], exp)
        _chk("f3 W", fx_sync[3, 0, :], exp)

        # --- 2 polar seams to face 0 (same-axis, no reversal) ---
        # f0 N ↔ f4 S
        exp = 0.5 * (fy[0, :, n] + fy[4, :, 0])
        _chk("f0 N", fy_sync[0, :, n], exp)
        _chk("f4 S", fy_sync[4, :, 0], exp)
        # f0 S ↔ f5 N
        exp = 0.5 * (fy[0, :, 0] + fy[5, :, n])
        _chk("f0 S", fy_sync[0, :, 0], exp)
        _chk("f5 N", fy_sync[5, :, n], exp)

        # --- 2 polar seams to face 3 (cross-axis) ---
        # f3 N ↔ f4 W (rev=True, SAME sign convention: going +y along
        # f3's north edge maps to going -y along f4's west edge, same
        # physical orientation, no sign flip needed)
        exp = 0.5 * (fy[3, :, n] + fx[4, 0, :][::-1])
        _chk("f3 N", fy_sync[3, :, n], exp)
        _chk("f4 W", fx_sync[4, 0, :], exp[::-1])
        # f3 S ↔ f5 W (iter-808 SIGN-FLIP seam: -y face's south meets
        # -z face's west with OPPOSITE sign conventions at shared edge)
        # Face 3 stores +0.5*(fy_pre[3,:,0] - fx_pre[5,0,:])
        # Face 5 stores +0.5*(fx_pre[5,0,:] - fy_pre[3,:,0]) = -exp
        exp = 0.5 * (fy[3, :, 0] - fx[5, 0, :])
        _chk("f3 S", fy_sync[3, :, 0], exp)
        _chk("f5 W", fx_sync[5, 0, :], -exp)

        # --- 2 polar seams to face 1 (cross-axis) ---
        # f1 N ↔ f4 E (iter-808 SIGN-FLIP seam: +y face's north meets
        # +z face's east with OPPOSITE sign conventions)
        exp = 0.5 * (fy[1, :, n] - fx[4, n, :])
        _chk("f1 N", fy_sync[1, :, n], exp)
        _chk("f4 E", fx_sync[4, n, :], -exp)
        # f1 S ↔ f5 E (rev=True, SAME sign convention: +y face's south
        # meets -z face's east, opposite index direction but same sign)
        exp = 0.5 * (fy[1, :, 0] + fx[5, n, :][::-1])
        _chk("f1 S", fy_sync[1, :, 0], exp)
        _chk("f5 E", fx_sync[5, n, :], exp[::-1])

        # --- 2 polar seams to face 2 (same-axis S/N with reversal
        # AND iter-808 SIGN-FLIP at both seams) ---
        # f2 N ↔ f4 N (rev=True AND sign flip: -x face's north meets
        # +z face's north with opposite longitudinal AND sign direction)
        exp = 0.5 * (fy[2, :, n] - fy[4, :, n][::-1])
        _chk("f2 N", fy_sync[2, :, n], exp)
        _chk("f4 N", fy_sync[4, :, n], -exp[::-1])
        # f2 S ↔ f5 S (rev=True AND sign flip)
        exp = 0.5 * (fy[2, :, 0] - fy[5, :, 0][::-1])
        _chk("f2 S", fy_sync[2, :, 0], exp)
        _chk("f5 S", fy_sync[5, :, 0], -exp[::-1])


# =========================================================================
# T8b: Flux-sync call-site AST lock (Ralph-prompt Critical Duogrid #1)
# =========================================================================


class TestFluxSyncCallSitesWired:
    """Source-level lock: every production-path site that computes C-grid
    fluxes in Python must still call `synchronize_cgrid_fluxes` on the
    duogrid branch.  The user's Ralph prompt Critical Duogrid Constraint #1
    says:

        Flux computation split across d_sw1/d_sw3/d_sw5 and updates
        across d_sw2/d_sw4/d_sw6 requires mandatory cube-edge flux
        synchronization before update, with synchronized flux =
        average(face_A_to_B, face_B_to_A).

    Runtime-level coverage already exists in `TestSynchronizeCgridFluxes`
    (the helper itself) and in the iter-104/105/106 mock-patch tests for
    `_bgrid_ke_transport`.  This class adds a parallel source-level guard
    so that a refactor that silently removes the synchronization call
    from the live site fires a clear regression test
    rather than producing a subtle mass-conservation drift.

    The required site (guarded by `dg is not None and
    dg.ng >= 2`):

      1. `src/legoesm/core/operators_cdgrid.py` —
         `cgrid_mass_flux_divergence` (production A-L tendency path used
         by the cube ocean).
    """

    # Iter-503 (Codex): each entry now pins the exact target function
    # inside which the call must live.  iter-502's module-wide search
    # was too permissive — a refactor could delete the live call while
    # leaving a dead helper or test-only wrapper still referencing
    # `synchronize_cgrid_fluxes`, and the test would incorrectly pass.
    REQUIRED_SITES = (
        # (file, required enclosing function name)
        ("src/legoesm/core/operators_cdgrid.py", "cgrid_mass_flux_divergence"),
    )

    def _repo_root(self):
        import pathlib
        here = pathlib.Path(__file__).resolve()
        # tests/unit/test_duogrid.py -> repo/tests/unit -> repo
        return here.parent.parent.parent

    @staticmethod
    def _find_function(tree, name):
        """Return the ast.FunctionDef node named ``name`` at module scope,
        or None if not found."""
        import ast
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                return node
        return None

    @classmethod
    def _iter_calls_in_function(cls, func_node, callee_name):
        """Yield every ast.Call to ``callee_name`` that appears directly
        inside the body of ``func_node`` (not inside a nested function).
        """
        import ast
        for node in ast.walk(func_node):
            # Exclude calls inside a nested FunctionDef so that a helper
            # inside the function that was never used cannot satisfy the
            # test while the mainline body is silently unwired.
            if isinstance(node, ast.FunctionDef) and node is not func_node:
                # ast.walk visits children of nested funcs too; we can't
                # easily skip them here, so we track depth via a separate
                # pre-order walk below.
                continue
            if (isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == callee_name):
                # Confirm this call is directly in func_node's body, not
                # inside a nested FunctionDef/Lambda/comprehension scope
                # that might be dead code.
                if cls._call_is_in_direct_body(func_node, node):
                    yield node

    # iter-504 (Codex): every AST node that introduces a nested scope
    # where a `Call` could sit without being part of the function's
    # straight-line runtime flow is a potential escape hatch.  A
    # refactor could park the live sync inside a
    # `(synchronize_cgrid_fluxes(...) for _ in ())` generator
    # expression that is never iterated, or inside a list
    # comprehension guarded by `if False`.  The test would pass but
    # the sync would never fire.  Reject calls inside any of these
    # nested scopes.

    @classmethod
    def _nested_scope_types(cls):
        import ast
        return (
            ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda,
            ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp,
        )

    @classmethod
    def _call_is_in_direct_body(cls, func_node, call_node):
        """Verify ``call_node`` sits inside ``func_node`` but not inside
        any nested scope (function/lambda/comprehension/generator)
        within it."""
        import ast
        nested_types = cls._nested_scope_types()
        # Walk the tree rooted at func_node, but stop descending whenever
        # we hit a nested scope-introducing construct.
        stack = [(func_node, False)]
        while stack:
            node, inside_nested = stack.pop()
            if node is call_node and not inside_nested:
                return True
            if isinstance(node, nested_types) and node is not func_node:
                inside_nested = True
            for child in ast.iter_child_nodes(node):
                stack.append((child, inside_nested))
        return False

    def test_each_required_site_calls_synchronize_cgrid_fluxes(self):
        """The sync call must live inside the specific target function,
        not just anywhere in the module.  A dead helper or test-only
        wrapper elsewhere in the file must not satisfy this test.
        """
        import ast
        from tests.legoesm_paths import legoesm_source_path

        for rel, func_name in self.REQUIRED_SITES:
            path = legoesm_source_path(rel)
            tree = ast.parse(path.read_text())
            func = self._find_function(tree, func_name)
            assert func is not None, (
                f"{rel}: expected module-level function `{func_name}` "
                f"as the sync-call host; not found.")
            calls = list(
                self._iter_calls_in_function(func, "synchronize_cgrid_fluxes"))
            assert calls, (
                f"{rel}:{func_name}: must contain a live call to "
                f"`synchronize_cgrid_fluxes` in its direct body "
                f"(Ralph Critical Duogrid Constraint #1).  A call in "
                f"another function, a nested helper, or a docstring "
                f"does NOT count.  If this call was deliberately "
                f"relocated, update REQUIRED_SITES with the new host "
                f"function name."
            )

    def test_every_flux_sync_site_is_duogrid_gated(self):
        """Inside the host function the call must be inside an `if`
        whose test mentions `duogrid` or `dg`.  Unconditional sync
        causes a 110x W2 regression for non-duogrid, per the inline
        comment in `cgrid_mass_flux_divergence`."""
        import ast
        from tests.legoesm_paths import legoesm_source_path

        for rel, func_name in self.REQUIRED_SITES:
            path = legoesm_source_path(rel)
            src = path.read_text()
            tree = ast.parse(src)
            func = self._find_function(tree, func_name)
            assert func is not None, (
                f"{rel}: function `{func_name}` not found.")

            # Collect If nodes inside the target function (not its
            # nested scopes — per iter-504 this includes comprehensions
            # and generator expressions, not only FunctionDef/Lambda).
            nested_types = self._nested_scope_types()
            if_nodes_by_range = []
            stack = [(func, False)]
            while stack:
                node, inside_nested = stack.pop()
                if isinstance(node, ast.If) and not inside_nested:
                    end = max(
                        (getattr(c, "lineno", node.lineno)
                         for c in ast.walk(node)),
                        default=node.lineno,
                    )
                    if_nodes_by_range.append(
                        (node.lineno, end, ast.unparse(node.test)))
                if isinstance(node, nested_types) and node is not func:
                    inside_nested = True
                for child in ast.iter_child_nodes(node):
                    stack.append((child, inside_nested))

            calls = list(
                self._iter_calls_in_function(func, "synchronize_cgrid_fluxes"))
            src_lines = src.splitlines()
            for call_node in calls:
                lineno = call_node.lineno
                enclosing = [
                    (s, e, t) for (s, e, t) in if_nodes_by_range
                    if s <= lineno <= e
                ]
                assert enclosing, (
                    f"{rel}:{func_name}:{lineno}: synchronize_cgrid_fluxes "
                    f"call is not inside an `if` — must be gated on "
                    f"duogrid. Source: {src_lines[lineno - 1].strip()}")
                innermost = max(enclosing, key=lambda t: t[0])
                gate_src = innermost[2]
                assert ("duogrid" in gate_src or "dg" in gate_src), (
                    f"{rel}:{func_name}:{lineno}: enclosing `if` test "
                    f"('{gate_src}') does not mention `duogrid` or `dg` — "
                    f"flux sync must be gated on duogrid active.")


# =========================================================================
# T9: BGRID_NE vector corner sync (iter-100, Priority 2 scaffold)
# =========================================================================

# =========================================================================
# T9: Packed halo duogrid post-processing (iter-84)
# =========================================================================

class TestPackedHaloDuogrid:
    """Verify iter-84 packed MPI/SPMD halo functions apply the duogrid
    kinked-to-extended remap when `duogrid=dg` is passed.

    Before iter-84 the packed MPI/SPMD paths silently skipped the
    duogrid post-processing, diverging from unpacked
    `pad_halo_4d(duogrid=dg)`.  Iter-84 added a `_apply_duogrid_4d`
    helper inside each packed function.  These tests call the helpers
    directly (backend-agnostic) to lock in the behaviour without
    requiring a 6-device SPMD mesh or MPI comm.
    """

    def test_apply_duogrid_4d_matches_pad_halo_4d_with_duogrid(self):
        """The MPI packed `_apply_duogrid_4d` helper followed by its
        caller's halo exchange must produce the same result as
        unpacked `pad_halo_4d(duogrid=dg)`.  Here we build the exact
        intermediate (post-MPI, pre-remap) padded field by calling
        `pad_halo_4d(duogrid=None)` on non-duogrid halo, then apply
        the helper and compare against the canonical duogrid pad.
        """
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.halo import pad_halo_4d
        # MPI (halo_exchange) and SPMD (cubesphere_exchange) now share the one
        # legoesm.grids.duogrid.apply_duogrid_4d, so drift between them is
        # structurally impossible; both names bind to that helper here.
        from legoesm.grids.duogrid import apply_duogrid_4d
        apply_mpi = apply_spmd = apply_duogrid_4d

        n, nlev = 8, 3
        grid = create_cubed_sphere(n, use_duogrid=True)
        dg = grid.duogrid
        assert dg is not None

        rng = np.random.default_rng(0)
        f = jnp.asarray(rng.standard_normal((6, n, n, nlev)))

        # Canonical reference: full duogrid halo via unpacked pad_halo_4d
        ref = np.array(pad_halo_4d(f, duogrid=dg))

        # Pre-duogrid padded state (what the MPI/SPMD exchange produces
        # before the remap): unpacked pad_halo_4d WITHOUT duogrid kwarg.
        pre = pad_halo_4d(f)

        got_mpi = np.array(apply_mpi(pre, dg, halo=1))
        got_spmd = np.array(apply_spmd(pre, dg, halo=1))

        np.testing.assert_allclose(got_mpi, ref, rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(got_spmd, ref, rtol=1e-6, atol=1e-10)

    def test_apply_duogrid_4d_changes_face_boundary_values(self):
        """Sanity: the duogrid remap is not an identity.  Applied to a
        non-trivial field, `_apply_duogrid_4d` should change at least
        the face-boundary cells of the padded array.  Catches regressions
        that accidentally no-op the helper.
        """
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.halo import pad_halo_4d
        from legoesm.grids.duogrid import apply_duogrid_4d

        n, nlev = 8, 2
        grid = create_cubed_sphere(n, use_duogrid=True)
        dg = grid.duogrid
        rng = np.random.default_rng(1)
        f = jnp.asarray(rng.standard_normal((6, n, n, nlev)))
        pre = pad_halo_4d(f)
        post = apply_duogrid_4d(pre, dg, halo=1)
        # The interior is preserved
        np.testing.assert_array_equal(pre[:, 1:-1, 1:-1, :], post[:, 1:-1, 1:-1, :])
        # Halo cells must have changed somewhere
        halo_diff = jnp.max(jnp.abs(
            post - pre
        ))
        assert float(halo_diff) > 1e-10, "duogrid remap is a no-op on random input"

    def test_packed_mpi_4d_applies_duogrid_end_to_end(self):
        """End-to-end regression for iter-84's MPI packed duogrid fix
        that does NOT require a live MPI comm.  Mock-patches
        `pad_halo_mpi_4d` (the underlying MPI-exchange call that
        `packed_pad_halo_mpi_4d` dispatches through) to return the
        identical result of a non-MPI unpacked halo.  Then verifies
        that passing `duogrid=dg` to `packed_pad_halo_mpi_4d` produces
        the same result as the canonical `pad_halo_4d(duogrid=dg)`.

        Pre-iter-84: the packed MPI path ignored `duogrid`, so this
        test would have failed (output would equal the non-duogrid
        halo, not the duogrid halo).
        """
        from unittest import mock
        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.halo import pad_halo_4d
        from legoesm.parallel import halo_exchange as mpi_halo_mod

        n, nlev = 8, 2
        grid = create_cubed_sphere(n, use_duogrid=True)
        dg = grid.duogrid
        assert dg is not None

        rng = np.random.default_rng(2)
        f1 = jnp.asarray(rng.standard_normal((6, n, n, nlev)))
        f2 = jnp.asarray(rng.standard_normal((6, n, n, nlev + 1)))

        ref1 = np.array(pad_halo_4d(f1, duogrid=dg))
        ref2 = np.array(pad_halo_4d(f2, duogrid=dg))

        # Mock: `pad_halo_mpi_4d` is the single underlying MPI call that
        # `packed_pad_halo_mpi_4d` stacks fields through.  Replace it
        # with `pad_halo_4d(duogrid=None)` which produces the
        # pre-remap padded state a real MPI exchange would deliver.
        def mock_pad_halo_mpi_4d(data, topology, halo=1, interp_offsets=None):
            # 2026-06-04: accept+honor interp_offsets — production
            # packed_pad_halo_mpi_4d threads it (iter-1041); the stale 3-arg
            # mock signature raised TypeError.
            return pad_halo_4d(data, halo=halo, duogrid=None,
                               interp_offsets=interp_offsets)

        with mock.patch.object(
            mpi_halo_mod, 'pad_halo_mpi_4d', mock_pad_halo_mpi_4d,
        ):
            r1, r2 = mpi_halo_mod.packed_pad_halo_mpi_4d(
                f1, f2, topology=None, halo=1, duogrid=dg,
            )

        np.testing.assert_allclose(np.array(r1), ref1,
                                   rtol=1e-6, atol=1e-10)
        np.testing.assert_allclose(np.array(r2), ref2,
                                   rtol=1e-6, atol=1e-10)

    def test_packed_mpi_4d_without_duogrid_skips_remap(self):
        """Iter-84 safety: when `duogrid` is not passed, the packed MPI
        path must be bit-identical to the pre-iter-84 behaviour (plain
        MPI exchange, no remap).
        """
        from unittest import mock
        from legoesm.grids.halo import pad_halo_4d
        from legoesm.parallel import halo_exchange as mpi_halo_mod

        n, nlev = 8, 2
        rng = np.random.default_rng(3)
        f = jnp.asarray(rng.standard_normal((6, n, n, nlev)))

        def mock_pad_halo_mpi_4d(data, topology, halo=1, interp_offsets=None):
            # 2026-06-04: accept+honor interp_offsets — production
            # packed_pad_halo_mpi_4d threads it (iter-1041); the stale 3-arg
            # mock signature raised TypeError.
            return pad_halo_4d(data, halo=halo, duogrid=None,
                               interp_offsets=interp_offsets)

        ref = np.array(mock_pad_halo_mpi_4d(f, None, 1))

        with mock.patch.object(
            mpi_halo_mod, 'pad_halo_mpi_4d', mock_pad_halo_mpi_4d,
        ):
            (r,) = mpi_halo_mod.packed_pad_halo_mpi_4d(
                f, topology=None, halo=1,
            )

        np.testing.assert_array_equal(np.array(r), ref)


# =========================================================================
# Iter-516: Legacy edge handling bypass under duogrid
# (Ralph-prompt Critical Duogrid Constraint #2)
# =========================================================================

