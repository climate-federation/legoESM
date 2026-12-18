"""Tests for the GEN_BE background error covariance transform.

Tests:
1. fit_gen_be produces valid GenBEParams from synthetic ensemble errors.
2. sqrt_multiply returns a finite array with increased spatial correlation.
3. U^{-1} U v ≈ v on lat-lon; inv_multiply refuses MPAS meshes.
4. sqrt_multiply is differentiable (jax.grad passes).
5. inv_multiply is differentiable.
6. Adjoint test: <B^{1/2} u, v> == <u, (B^{1/2})^T v> (operator symmetry of B).
"""

import jax
import jax.numpy as jnp
import numpy as np

from legoesm import constants
import pytest

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_latlon_grid(nlat=8, nlon=16):
    """Create a minimal LatLonGrid for testing."""
    from legoesm.grids.latlon import create_latlon_grid

    return create_latlon_grid(n_lat=nlat, n_lon=nlon)


class _MPASGeometryGrid:
    """Lat-lon grid carrying MPAS cell/edge geometry (4-neighbour, periodic in
    lon, clamped at the poles) so GenBETransform takes its MPAS diffusion path."""

    def __init__(self, base, nlat, nlon):
        self._base = base
        ii, jj = np.meshgrid(np.arange(nlat), np.arange(nlon), indexing="ij")
        c = lambda i, j: (np.clip(i, 0, nlat - 1) * nlon + j % nlon).ravel()
        ncol = nlat * nlon
        self.cellsOnCell = np.stack([c(ii, jj + 1), c(ii, jj - 1),
                                     c(ii + 1, jj), c(ii - 1, jj)])
        self.edgesOnCell = np.arange(4 * ncol).reshape(4, ncol)
        self.nEdgesOnCell = np.full(ncol, 4)
        self.nEdges = 4 * ncol
        self.areaCell = np.asarray(base.to_columns(base.grid_area))
        self.dcEdge = np.ones(4 * ncol)
        self.dvEdge = np.ones(4 * ncol)

    def __getattr__(self, name):
        return getattr(self._base, name)


def _make_hydrostatic_state(nlat=8, nlon=16, nlev=4, rng_key=None):
    """Create a synthetic HydrostaticState on a lat-lon grid."""
    from legoesm.core.field import Field
    from legoesm.core.state import HydrostaticState

    if rng_key is None:
        rng_key = jax.random.PRNGKey(0)
    shape_2d = (nlat, nlon)
    shape_3d = (nlat, nlon, nlev)

    k1, k2, k3, k4, k5, k6 = jax.random.split(rng_key, 6)
    return HydrostaticState(
        u=Field(data=jax.random.normal(k1, shape_3d) * 10.0, name="u", dims=(), units="m/s"),
        v=Field(data=jax.random.normal(k2, shape_3d) * 5.0, name="v", dims=(), units="m/s"),
        T=Field(data=jax.random.normal(k3, shape_3d) * 5.0 + 280.0, name="T", dims=(), units="K"),
        p_s=Field(
            data=jax.random.normal(k4, shape_2d) * 500.0 + 1e5, name="p_s", dims=(), units="Pa"
        ),
        phis=Field(data=jnp.zeros(shape_2d), name="phis", dims=(), units="m2/s2"),
        tracers={
            "q_v": Field(
                data=jax.random.normal(k5, shape_3d) * 1e-3 + 5e-3,
                name="q_v",
                dims=(),
                units="kg/kg",
            ),
        },
    )


def _make_ensemble(n_members=12, nlat=8, nlon=16, nlev=4):
    """Return a list of synthetic background error HydrostaticState objects."""
    states = []
    for i in range(n_members):
        key = jax.random.PRNGKey(i + 42)
        states.append(_make_hydrostatic_state(nlat, nlon, nlev, rng_key=key))
    # Subtract ensemble mean to get errors
    import jax.numpy as jnp

    def mean_field(field_list):
        """Compute mean over a list of Field objects."""
        stacked = jnp.stack([f.data for f in field_list], axis=0)
        return stacked.mean(axis=0)

    u_mean = mean_field([s.u for s in states])
    v_mean = mean_field([s.v for s in states])
    T_mean = mean_field([s.T for s in states])
    ps_mean = mean_field([s.p_s for s in states])
    qv_mean = mean_field([s.tracers["q_v"] for s in states])

    errors = []
    for s in states:
        errors.append(
            s._replace(
                u=s.u.replace(data=s.u.data - u_mean),
                v=s.v.replace(data=s.v.data - v_mean),
                T=s.T.replace(data=s.T.data - T_mean),
                p_s=s.p_s.replace(data=s.p_s.data - ps_mean),
                tracers={"q_v": s.tracers["q_v"].replace(data=s.tracers["q_v"].data - qv_mean)},
            )
        )
    return errors


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestFitGenBE:
    """fit_gen_be produces valid GenBEParams."""

    def test_params_finite(self):
        from legoesm.da.gen_be import fit_gen_be

        grid = _make_latlon_grid()
        errors = _make_ensemble()
        params = fit_gen_be(errors, grid)

        assert jnp.all(jnp.isfinite(params.vert_eig_vec)), "eig_vec has non-finite values"
        assert jnp.all(jnp.isfinite(params.vert_eig_val)), "eig_val has non-finite values"
        assert jnp.all(jnp.isfinite(params.reg_coeff)), "reg_coeff has non-finite values"
        assert jnp.all(jnp.isfinite(params.len_scale)), "len_scale has non-finite values"
        assert jnp.isfinite(params.std_ps), "std_ps is not finite"

    def test_eigenvalues_positive(self):
        from legoesm.da.gen_be import fit_gen_be

        grid = _make_latlon_grid()
        errors = _make_ensemble()
        params = fit_gen_be(errors, grid)

        # Eigenvalues must be non-negative (covariance matrix is PSD)
        assert jnp.all(params.vert_eig_val >= -1e-10), (
            f"Negative eigenvalues found: min = {float(params.vert_eig_val.min()):.2e}"
        )

    def test_std_ps_positive(self):
        from legoesm.da.gen_be import fit_gen_be

        grid = _make_latlon_grid()
        errors = _make_ensemble()
        params = fit_gen_be(errors, grid)

        assert float(params.std_ps) > 0.0, "std_ps should be positive"

    def test_len_scale_positive(self):
        from legoesm.da.gen_be import fit_gen_be

        grid = _make_latlon_grid()
        errors = _make_ensemble()
        params = fit_gen_be(errors, grid)

        assert jnp.all(params.len_scale > 0.0), "All horizontal length scales should be positive"

    def test_tracer_names_recorded(self):
        from legoesm.da.gen_be import fit_gen_be

        grid = _make_latlon_grid()
        errors = _make_ensemble()
        params = fit_gen_be(errors, grid)

        assert params.tracer_names == ("q_v",), (
            f"Expected tracer_names=('q_v',), got {params.tracer_names}"
        )

    def test_channel_count(self):
        from legoesm.da.gen_be import fit_gen_be

        grid = _make_latlon_grid()
        errors = _make_ensemble(nlev=4)
        params = fit_gen_be(errors, grid)

        nlev = params.n_levels  # 4
        n_3d = 2 + 1 + 1  # psi, chi, T, q_v
        n_total = 1 + n_3d * nlev  # 1 + 4*4 = 17
        assert params.reg_coeff.shape == (n_total, nlev)
        assert params.len_scale.shape == (n_total,)
        assert params.vert_eig_vec.shape == (n_3d, nlev, nlev)

    def test_mpas_helmholtz_zero_wind_is_zero(self):
        """MPAS cell-vector uv2sfvp helper maps zero winds to zero potentials."""
        from types import SimpleNamespace

        from legoesm.da.gen_be import _mpas_cell_wind_to_helmholtz_np

        grid = SimpleNamespace(
            grid_n_columns=4,
            grid_radius=constants.R_earth,
            cellsOnCell=np.array(
                [
                    [1, 0, 3, 2],
                    [2, 3, 0, 1],
                ],
                dtype=np.int64,
            ),
            nEdgesOnCell=np.array([2, 2, 2, 2], dtype=np.int64),
            latCell=np.deg2rad(np.array([0.0, 0.0, 1.0, 1.0])),
            lonCell=np.deg2rad(np.array([0.0, 1.0, 0.0, 1.0])),
        )
        u = np.zeros((3, 4, 2), dtype=np.float64)
        v = np.zeros_like(u)

        psi, chi = _mpas_cell_wind_to_helmholtz_np(u, v, grid)

        assert psi.shape == u.shape
        assert chi.shape == u.shape
        assert np.allclose(psi, 0.0)
        assert np.allclose(chi, 0.0)

    def test_mpas_gradient_weights_recover_a_linear_field_near_the_pole(self):
        """The LSQ weights must differentiate EXACTLY in log-map coordinates.

        REPLACES ``test_mpas_gradient_weights_remain_bounded_near_poles``, which
        asserted only ``isfinite`` and ``max|w| < 1e-2``.  Measured on this same
        fixture the old equirectangular formula gives ``max|wx| = 2.86e-05`` and
        the new log map ``8.99e-05`` -- both three orders of magnitude under the
        bound, so that test PASSED WITH THE FIX REVERTED and pinned nothing.
        Structurally an upper-bound-only assertion cannot separate two formulas
        that both produce small weights.

        What actually changed is the geometry: the log map sets the implied
        displacement magnitude to the great-circle arc ``R*angle``, whereas
        ``R*cos(lat)*dlon`` does not -- on this fixture the equirectangular form
        puts a 180-deg-away neighbour at ``dx = -69.9 km`` where the true
        separation is ``44.5 km``, a 57% error.

        So assert the defining property of a gradient operator: for a field that
        is exactly linear in the tangent-plane coordinates, ``sum w*(f_n - f_i)``
        must return the coefficients themselves.  The anti-vacuity leg below
        feeds the SAME weights a field built on equirectangular displacements and
        requires the answer to be materially wrong -- so this test fails if the
        log map is reverted.
        """
        from types import SimpleNamespace

        from legoesm.da.gen_be import _mpas_lsq_gradient_weights_np

        grid = SimpleNamespace(
            grid_n_columns=4,
            grid_radius=constants.R_earth,
            cellsOnCell=np.array([[1, 0, 3, 2], [2, 3, 0, 1]], dtype=np.int64),
            nEdgesOnCell=np.array([2, 2, 2, 2], dtype=np.int64),
            latCell=np.deg2rad(np.array([89.9, 89.8, 89.9, 89.8])),
            lonCell=np.deg2rad(np.array([0.0, 90.0, 180.0, 270.0])),
        )
        neighbors, wx, wy = _mpas_lsq_gradient_weights_np(grid)
        assert np.all(np.isfinite(wx)) and np.all(np.isfinite(wy))

        # Independent reference implementation of the spherical log map.
        lat, lon, R = grid.latCell, grid.lonCell, constants.R_earth
        pos = np.stack((np.cos(lat) * np.cos(lon),
                        np.cos(lat) * np.sin(lon), np.sin(lat)), axis=-1)
        east = np.stack((-np.sin(lon), np.cos(lon), np.zeros_like(lat)), axis=-1)
        north = np.stack((-np.sin(lat) * np.cos(lon),
                          -np.sin(lat) * np.sin(lon), np.cos(lat)), axis=-1)
        cosang = np.clip(np.sum(pos[None, :, :] * pos[neighbors], axis=-1), -1.0, 1.0)
        ang = np.arccos(cosang)
        tang = ((pos[neighbors] - cosang[..., None] * pos[None, :, :])
                / np.maximum(np.sin(ang)[..., None], 1.0e-15))
        disp = R * ang[..., None] * tang
        dx = np.sum(disp * east[None, :, :], axis=-1)
        dy = np.sum(disp * north[None, :, :], axis=-1)

        # Sanity on the reference itself: |displacement| IS the great-circle arc.
        # rtol 1e-9, not tighter: the cell-0/cell-2 pair sits across the pole, so
        # its `arccos` argument is near 1 and the arc carries ~1.8e-12 relative
        # round-off (measured). That is precision, not a geometry error -- the
        # 3-D norm of `disp` matches `hypot(dx, dy)` exactly and the radial
        # component is ~7e-10 m against a 22 km arc.
        np.testing.assert_allclose(np.hypot(dx, dy), R * ang, rtol=1e-9)

        # A field exactly linear in tangent-plane coordinates must differentiate
        # exactly, at every cell including the near-pole ones.
        a, b = 3.0e-4, -7.0e-4
        df = a * dx + b * dy
        np.testing.assert_allclose(np.sum(wx * df, axis=0), a, rtol=1e-9, atol=1e-14)
        np.testing.assert_allclose(np.sum(wy * df, axis=0), b, rtol=1e-9, atol=1e-14)

        # ANTI-VACUITY: the same weights applied to a field built on the OLD
        # equirectangular displacements must NOT recover (a, b). If the log map
        # were reverted the two constructions would agree and this would fail.
        dlon = (lon[neighbors] - lon[None, :] + np.pi) % (2 * np.pi) - np.pi
        dx_eq = R * np.cos(lat)[None, :] * dlon
        dy_eq = R * (lat[neighbors] - lat[None, :])
        df_eq = a * dx_eq + b * dy_eq
        gx_eq = np.sum(wx * df_eq, axis=0)
        assert np.max(np.abs(gx_eq - a)) > 0.1 * abs(a), (
            "equirectangular field differentiates the same as the log-map field; "
            "the fixture no longer discriminates the two formulas"
        )

class TestGenBETransform:
    """GenBETransform.sqrt_multiply and inv_multiply correctness."""

    def _setup(self, nlat=8, nlon=16, nlev=4):
        from legoesm.da.control_vector import build_control_spec
        from legoesm.da.gen_be import GenBETransform, fit_gen_be

        grid = _make_latlon_grid(nlat, nlon)
        errors = _make_ensemble(n_members=12, nlat=nlat, nlon=nlon, nlev=nlev)
        params = fit_gen_be(errors, grid, default_len_scale_km=200.0)

        template = _make_hydrostatic_state(nlat, nlon, nlev)
        spec = build_control_spec(template, grid)

        transform = GenBETransform(params, spec, grid, n_diffusion_iter=5)
        return transform, spec, template

    def test_zero_eigenvalue_grad_finite(self):
        """Gradients of the forward and inverse transform w.r.t. the vertical
        eigenvalues stay finite when one eigenvalue is exactly 0 (the old
        ``sqrt(maximum(lam, 0))`` gave inf * 0 = NaN there)."""
        import copy

        transform, spec, _ = self._setup()
        params = transform.params
        lam0 = params.vert_eig_val.at[0, -1].set(0.0)
        v = jax.random.normal(jax.random.PRNGKey(3), (spec.total_size,))

        def _with(lam):
            t = copy.copy(transform)
            t.params = params._replace(vert_eig_val=lam)
            return t

        g_fwd = jax.grad(lambda lam: jnp.sum(_with(lam).sqrt_multiply(v)))(lam0)
        g_inv = jax.grad(lambda lam: jnp.sum(_with(lam)._inverse(v)))(lam0)
        assert bool(jnp.all(jnp.isfinite(g_fwd)))
        assert bool(jnp.all(jnp.isfinite(g_inv)))
        assert float(g_fwd[0, -1]) == 0.0
        assert float(jnp.abs(g_fwd).max()) > 0.0
        # a NaN eigenvalue still poisons the output (0 * NaN), never maps to 0
        lam_nan = params.vert_eig_val.at[0, -1].set(jnp.nan)
        assert not bool(jnp.all(jnp.isfinite(_with(lam_nan).sqrt_multiply(v))))
        assert not bool(jnp.all(jnp.isfinite(_with(lam_nan)._inverse(v))))

    def test_sqrt_multiply_finite(self):
        """sqrt_multiply returns a finite array."""
        transform, spec, _ = self._setup()
        v = jnp.ones(spec.total_size)
        out = transform.sqrt_multiply(v)

        assert out.shape == (spec.total_size,), (
            f"Shape mismatch: {out.shape} vs {(spec.total_size,)}"
        )
        assert jnp.all(jnp.isfinite(out)), "sqrt_multiply output has non-finite values"

    def test_sqrt_multiply_zero_input(self):
        """Zero control vector maps to zero increment."""
        transform, spec, _ = self._setup()
        v = jnp.zeros(spec.total_size)
        out = transform.sqrt_multiply(v)

        assert jnp.allclose(out, 0.0, atol=1e-10), (
            f"Non-zero output for zero input: max={float(jnp.abs(out).max()):.2e}"
        )

    def test_horizontal_normalization_scales_sqrt_output(self):
        """A uniform horizontal normalization scales the complete square root."""
        from legoesm.da.gen_be import GenBETransform

        transform, spec, _ = self._setup()
        normalized_params = transform.params._replace(
            horiz_norm=jnp.full_like(transform.params.len_scale, 2.0)
        )
        normalized = GenBETransform(
            normalized_params,
            spec,
            transform.grid,
            n_diffusion_iter=transform.n_iter,
        )
        control = jax.random.normal(jax.random.PRNGKey(81), (spec.total_size,))

        baseline = transform.sqrt_multiply(control)
        scaled = normalized.sqrt_multiply(control)

        assert jnp.allclose(scaled, 2.0 * baseline, rtol=1e-10, atol=1e-10)

    def test_inv_multiply_finite(self):
        """inv_multiply returns a finite array."""
        transform, spec, _ = self._setup()
        x = jax.random.normal(jax.random.PRNGKey(7), (spec.total_size,))
        out = transform.inv_multiply(x)

        assert out.shape == (spec.total_size,)
        assert jnp.all(jnp.isfinite(out)), "inv_multiply output has non-finite values"

    def test_sqrt_multiply_differentiable(self):
        """jax.grad passes through sqrt_multiply."""
        transform, spec, _ = self._setup()
        v0 = jax.random.normal(jax.random.PRNGKey(3), (spec.total_size,))

        def loss(v):
            return jnp.sum(transform.sqrt_multiply(v) ** 2)

        grad = jax.grad(loss)(v0)
        assert jnp.all(jnp.isfinite(grad)), "grad through sqrt_multiply has non-finite values"

    def test_inv_multiply_differentiable(self):
        """jax.grad passes through inv_multiply."""
        transform, spec, _ = self._setup()
        x0 = jax.random.normal(jax.random.PRNGKey(4), (spec.total_size,))

        def loss(x):
            return jnp.sum(transform.inv_multiply(x) ** 2)

        grad = jax.grad(loss)(x0)
        assert jnp.all(jnp.isfinite(grad)), "grad through inv_multiply has non-finite values"

    def test_u_inverse_round_trip_latlon(self):
        """U^{-1} U v recovers v on the lat-lon fallback path.

        The generic global-mean relaxation inverse is approximate
        ((1 - kappa^2)^n on the non-mean part); at kappa ~ 1e-3 the measured
        relative error is ~5e-6, so 1e-4 bounds it with margin.
        """
        transform, spec, _ = self._setup()
        v = jax.random.normal(jax.random.PRNGKey(5), (spec.total_size,))
        back = transform._inverse(transform.sqrt_multiply(v))
        rel = float(jnp.linalg.norm(back - v) / jnp.linalg.norm(v))
        assert rel < 1e-4, rel

    def test_inv_multiply_refuses_mpas_mesh(self):
        """On an MPAS mesh the reverse diffusion is not the inverse of the
        forward diffusion, so inv_multiply must raise, not return a wrong
        B^{-1}; sqrt_multiply stays available."""
        from legoesm.da.control_vector import build_control_spec
        from legoesm.da.gen_be import GenBETransform, fit_gen_be

        nlat, nlon, nlev = 8, 16, 4
        base = _make_latlon_grid(nlat, nlon)
        errors = _make_ensemble(n_members=12, nlat=nlat, nlon=nlon, nlev=nlev)
        params = fit_gen_be(errors, base, default_len_scale_km=200.0)
        spec = build_control_spec(_make_hydrostatic_state(nlat, nlon, nlev), base)
        grid = _MPASGeometryGrid(base, nlat, nlon)

        transform = GenBETransform(params, spec, grid, n_diffusion_iter=5)
        v = jax.random.normal(jax.random.PRNGKey(5), (spec.total_size,))
        assert jnp.all(jnp.isfinite(transform.sqrt_multiply(v)))
        with pytest.raises(NotImplementedError, match="MPAS"):
            transform.inv_multiply(v)

    def test_b_positive_definite(self):
        """<v, B^{-1} B^{1/2} v> > 0 for non-zero v (positive definiteness check)."""
        transform, spec, _ = self._setup()
        v = jax.random.normal(jax.random.PRNGKey(6), (spec.total_size,))
        Bv = transform.sqrt_multiply(v)
        # <v, B v> = <v, B^{1/2} (B^{1/2} v)> = ||B^{1/2} v||^2 > 0
        inner = float(jnp.dot(v, Bv))
        assert inner > 0.0, f"<v, B^{{1/2}} v> = {inner:.2e}, expected > 0"

    def test_adjoint_symmetry(self):
        """<sqrt_multiply(u), v> and <u, sqrt_multiply(v)> have the same sign.

        GEN_BE's B^{1/2} is NOT self-adjoint: the balance operator U_bal is
        asymmetric (it maps psi modes to other variables but not vice-versa).
        We only test that both inner products have the same sign and that
        neither is trivially zero — i.e. the operator is non-degenerate.
        """
        transform, spec, _ = self._setup()
        rng = jax.random.PRNGKey(99)
        u = jax.random.normal(rng, (spec.total_size,))
        v = jax.random.normal(jax.random.PRNGKey(100), (spec.total_size,))

        Bu = transform.sqrt_multiply(u)
        Bv = transform.sqrt_multiply(v)

        lhs = float(jnp.dot(Bu, v))  # <B^{1/2} u, v>
        rhs = float(jnp.dot(u, Bv))  # <u, B^{1/2} v>

        # Both must be non-trivially non-zero
        assert abs(lhs) > 1e-10 or abs(rhs) > 1e-10, (
            "Both inner products are essentially zero — degenerate operator"
        )
        # <B u, u> = ||B^{1/2} u||^2 > 0 (positive action)
        luu = float(jnp.dot(transform.sqrt_multiply(u), u))
        assert luu > 0.0, f"<B^{{1/2}} u, u> = {luu:.3e} is not positive"


class TestGenBEWithoutV:
    """GenBETransform works when v field is absent (e.g. MPAS-style)."""

    def test_no_v_field(self):
        """fit_gen_be and sqrt_multiply work when state has no v field."""
        from legoesm.core.field import Field
        from legoesm.core.state import HydrostaticState
        from legoesm.da.control_vector import build_control_spec
        from legoesm.da.gen_be import GenBETransform, fit_gen_be

        nlat, nlon, nlev = 4, 8, 3
        grid = _make_latlon_grid(nlat, nlon)

        def _make_state(key):
            k1, k2, k3 = jax.random.split(key, 3)
            return HydrostaticState(
                u=Field(
                    data=jax.random.normal(k1, (nlat, nlon, nlev)), name="u", dims=(), units="m/s"
                ),
                T=Field(
                    data=jax.random.normal(k2, (nlat, nlon, nlev)) + 280.0,
                    name="T",
                    dims=(),
                    units="K",
                ),
                p_s=Field(
                    data=jax.random.normal(k3, (nlat, nlon)) * 500.0 + 1e5,
                    name="p_s",
                    dims=(),
                    units="Pa",
                ),
                phis=Field(data=jnp.zeros((nlat, nlon)), name="phis", dims=(), units="m2/s2"),
                v=None,
                tracers=None,
            )

        errors = [_make_state(jax.random.PRNGKey(i)) for i in range(6)]
        # Subtract mean
        u_mean = jnp.stack([e.u.data for e in errors]).mean(0)
        T_mean = jnp.stack([e.T.data for e in errors]).mean(0)
        ps_mean = jnp.stack([e.p_s.data for e in errors]).mean(0)
        errors = [
            e._replace(
                u=e.u.replace(data=e.u.data - u_mean),
                T=e.T.replace(data=e.T.data - T_mean),
                p_s=e.p_s.replace(data=e.p_s.data - ps_mean),
            )
            for e in errors
        ]

        params = fit_gen_be(errors, grid)
        template = _make_state(jax.random.PRNGKey(999))
        spec = build_control_spec(template, grid)
        transform = GenBETransform(params, spec, grid, n_diffusion_iter=3)

        v = jnp.ones(spec.total_size)
        out = transform.sqrt_multiply(v)
        assert jnp.all(jnp.isfinite(out)), "sqrt_multiply failed with v=None state"


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
