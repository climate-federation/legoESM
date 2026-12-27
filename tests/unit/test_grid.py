"""Unit tests for the cubed-sphere grid."""

import jax
import jax.numpy as jnp
import pytest

from legoesm import constants
from legoesm.grids.cubed_sphere import create_cubed_sphere, CubedSphereGrid
from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy


@pytest.fixture(autouse=True)
def _default_fp32_policy():
    """Pin the default fp32 policy: an unpinned grid takes its storage dtype
    from the global policy, which other test files may leave at fp64."""
    prev = get_policy()
    set_policy(PrecisionPolicy.fp32())
    yield
    set_policy(prev)


class TestCubedSphereGrid:
    """Tests for cubed-sphere grid construction and properties."""

    def test_creation(self, small_grid):
        assert small_grid.n == 8
        assert small_grid.shape == (6, 8, 8)
        assert small_grid.n_cells == 6 * 8 * 8

    def test_lon_lat_ranges(self, small_grid):
        """Longitude should be in [0, 2*pi), latitude in [-pi/2, pi/2]."""
        assert jnp.all(small_grid.lon >= -0.01)
        assert jnp.all(small_grid.lon <= 2.0 * jnp.pi + 0.01)
        assert jnp.all(small_grid.lat >= -jnp.pi / 2 - 0.01)
        assert jnp.all(small_grid.lat <= jnp.pi / 2 + 0.01)

    def test_cartesian_unit_sphere(self, small_grid):
        """Cartesian coordinates should lie on the unit sphere."""
        r = jnp.sqrt(
            small_grid.x_cart**2 + small_grid.y_cart**2 + small_grid.z_cart**2
        )
        assert jnp.allclose(r, 1.0, atol=1e-6)

    def test_areas_positive(self, small_grid):
        """All cell areas should be positive."""
        assert jnp.all(small_grid.area > 0)

    def test_total_area_sphere(self, small_grid):
        """Total area should approximate 4*pi*R^2."""
        expected_area = 4.0 * jnp.pi * small_grid.radius**2
        actual_area = small_grid.total_area
        relative_error = jnp.abs(actual_area - expected_area) / expected_area
        assert relative_error < 1e-6, f"Area error: {relative_error:.2e}"

    def test_total_area_multiple_resolutions(self):
        """Exact cell areas should match 4*pi*R^2 at multiple resolutions."""
        for n in (8, 16, 32):
            g = create_cubed_sphere(n)
            expected = 4.0 * jnp.pi * g.radius**2
            rel_err = float(jnp.abs(g.total_area - expected) / expected)
            assert rel_err < 5e-6, f"C{n}: area relative error = {rel_err:.2e}"

    def test_coriolis_parameter(self, small_grid):
        """Coriolis at equator ~ 0, at poles ~ +/- 2*Omega."""
        Omega = constants.Omega
        f_max = jnp.max(jnp.abs(small_grid.f))
        assert f_max <= 2 * Omega * 1.01

    def test_grid_spacing_positive(self, small_grid):
        """Grid spacings should be positive."""
        assert jnp.all(small_grid.dx > 0)
        assert jnp.all(small_grid.dy > 0)

    def test_grid_spacing_reasonable(self, small_grid):
        """Grid spacing should be reasonable for the resolution."""
        # C8 is very coarse; dx is the distance between 2-cell-apart neighbors
        # due to centered difference. Allow wide range for low-res grid.
        mean_dx_km = float(jnp.mean(small_grid.dx)) / 1000
        assert 500 < mean_dx_km < 5000, f"Mean dx = {mean_dx_km:.0f} km"

    def test_different_resolutions(self):
        """Higher resolution should have smaller grid spacing."""
        g16 = create_cubed_sphere(16)
        g32 = create_cubed_sphere(32)
        assert float(jnp.mean(g32.dx)) < float(jnp.mean(g16.dx))

    def test_pytree_compatible(self, small_grid):
        """Grid should work with JAX tree operations."""
        leaves = jax.tree.leaves(small_grid)
        assert len(leaves) > 0



# Fields whose x64-off values must match a float64 build to float32 rounding.
_FP32_GEOMETRY_FIELDS = (
    "area", "dx", "dy", "lon", "lat", "angle", "cos_angle", "sin_angle",
    "cos_angle_padded", "sin_angle_padded", "hx_ext", "hy_ext",
    "hx_ext_h2", "hy_ext_h2", "hx_ext_h3", "hy_ext_h3",
    "angle_padded", "cos_angle_padded_h2", "sin_angle_padded_h2",
    "cos_angle_padded_h3", "sin_angle_padded_h3",
    "halo_interp_offsets", "halo_interp_offsets_h2", "halo_interp_offsets_h3",
    "f", "cos_lat", "sin_lat", "x_cart", "y_cart", "z_cart",
)


def _float64_device() -> bool:
    from legoesm.runtime.backend import supports_float64
    return supports_float64()


# Explicit float64 storage needs a float64-capable default device.
_needs_f64 = pytest.mark.skipif(not _float64_device(),
                                reason="default backend has no float64")


@pytest.mark.parametrize("gnomonic", ["ed", "equiangular"])
def test_geometry_built_in_float64_with_x64_off(gnomonic):
    """With x64 off the grid geometry is computed in float64 then cast.

    Built in float32, the spherical-excess areas lost precision through
    cancellation (C24 max relative area error 6.0e-4 ED, 7.1e-5 equiangular;
    4.7e-2 at C96 ED) and dx/dy/angles/halo weights lost ~1e-5..1e-4.
    """
    import contextlib

    import numpy as np

    n = 24
    # Reference on a float64-capable device; ``got`` on the default backend.
    ref_place = (contextlib.nullcontext() if _float64_device()
                 else jax.default_device(jax.devices("cpu")[0]))
    with ref_place, jax.enable_x64(True):
        ref = create_cubed_sphere(n, gnomonic=gnomonic, dtype=jnp.float64,
                                  use_duogrid=True)
    with jax.enable_x64(False):
        prev = jax.config.jax_explicit_x64_dtypes
        jax.config.update("jax_explicit_x64_dtypes", "warn")
        try:
            got = create_cubed_sphere(n, gnomonic=gnomonic, use_duogrid=True)
        finally:
            jax.config.update("jax_explicit_x64_dtypes", prev)
    leaks = [str(x.dtype) for x in jax.tree.leaves(got)
             if hasattr(x, "dtype") and x.dtype in (jnp.float64, jnp.int64)]
    assert not leaks, leaks
    for k in _FP32_GEOMETRY_FIELDS:
        g = np.asarray(getattr(got, k), np.float64)
        r = np.asarray(getattr(ref, k), np.float64)
        assert getattr(got, k).dtype == jnp.float32, k
        err = np.abs(g - r).max() / np.abs(r).max()
        assert err <= 1e-6, (k, err)
    a_got = np.asarray(got.area, np.float64)
    a_ref = np.asarray(ref.area, np.float64)
    assert np.abs(a_got / a_ref - 1.0).max() <= 1e-6
    assert abs(a_got.sum() / a_ref.sum() - 1.0) <= 1e-6
    assert got.duogrid is not None and jax.tree.leaves(got.duogrid)
    assert (jax.tree.structure(got.duogrid)
            == jax.tree.structure(ref.duogrid))
    for x, r in zip(jax.tree.leaves(got.duogrid), jax.tree.leaves(ref.duogrid)):
        r = np.asarray(r, np.float64)
        scale = max(np.abs(r).max(), 1.0)
        assert np.abs(np.asarray(x, np.float64) - r).max() <= 1e-6 * scale


@_needs_f64
def test_x64_off_explicit_float64_kept_when_session_allows_it():
    """jax_explicit_x64_dtypes=allow keeps an explicit float64 request."""
    with jax.enable_x64(False):
        prev = jax.config.jax_explicit_x64_dtypes
        jax.config.update("jax_explicit_x64_dtypes", "allow")
        try:
            g64 = create_cubed_sphere(8, dtype=jnp.float64, use_duogrid=True)
            g32 = create_cubed_sphere(8)
        finally:
            jax.config.update("jax_explicit_x64_dtypes", prev)
    assert g64.area.dtype == jnp.float64
    assert g32.area.dtype == jnp.float32
    duo = [x.dtype for x in jax.tree.leaves(g64.duogrid)
           if hasattr(x, "dtype") and jnp.issubdtype(x.dtype, jnp.floating)]
    assert duo and all(d == jnp.float64 for d in duo), duo


def test_x64_off_traced_and_jitted_construction():
    """Traced radius/omega keep the float64 geometry; jit matches eager."""
    import numpy as np

    with jax.enable_x64(False):
        prev = jax.config.jax_explicit_x64_dtypes
        jax.config.update("jax_explicit_x64_dtypes", "warn")
        try:
            eager = create_cubed_sphere(24, gnomonic="ed")
            jitted = jax.jit(lambda: create_cubed_sphere(24).area)()
            plain = create_cubed_sphere(24)

            def fields(r, om):
                g = create_cubed_sphere(24, radius=r, omega=om, gnomonic="ed")
                return g.area, g.dx, g.hy_ext_h3, g.f

            R, Om = constants.R_earth, constants.Omega
            prim, tan = jax.jvp(lambda r: fields(r, Om), (R,), (1.0,))
            _, tan_om = jax.jvp(lambda om: fields(R, om), (Om,), (1.0,))
            jit_r = jax.jit(lambda r: create_cubed_sphere(24, radius=r).area)
            area_int_r = jit_r(int(R))
            # A concrete JAX-array radius is kept as given (not re-cast).
            r_arr = jnp.asarray(R)
            g_arr = create_cubed_sphere(24, radius=r_arr)
            # Low-precision storage: traced scaling keeps the storage dtype.
            low = {}
            for dt in (jnp.bfloat16, jnp.float16):
                eager_lo = create_cubed_sphere(24, radius=1e3, dtype=dt)
                jit_lo = jax.jit(lambda om, dt=dt: create_cubed_sphere(
                    24, radius=1e3, omega=om, dtype=dt))(Om)
                low[dt] = (eager_lo, jit_lo)
        finally:
            jax.config.update("jax_explicit_x64_dtypes", prev)
    np.testing.assert_array_equal(np.asarray(jitted), np.asarray(plain.area))
    assert g_arr.radius is r_arr
    for dt, (eager_lo, jit_lo) in low.items():
        for k in ("dx", "dy", "hx_ext", "area", "f"):
            assert getattr(jit_lo, k).dtype == dt, (dt, k)
            assert np.isfinite(np.asarray(getattr(jit_lo, k), np.float32)).all()
            # Scaled in float32, then rounded once to dt: ~1 ulp of dt
            # (atol: one subnormal step, for small Coriolis values).
            np.testing.assert_allclose(
                np.asarray(getattr(jit_lo, k), np.float32),
                np.asarray(getattr(eager_lo, k), np.float32),
                rtol=float(jnp.finfo(dt).eps),
                atol=float(jnp.finfo(dt).smallest_subnormal))
    np.testing.assert_allclose(  # float32 radius: R rounds, area ~ R^2
        np.asarray(g_arr.area, np.float64),
        np.asarray(plain.area, np.float64) * (float(r_arr) / R) ** 2,
        rtol=1e-6)
    np.testing.assert_allclose(
        np.asarray(area_int_r, np.float64),
        np.asarray(plain.area, np.float64) * (int(R) / R) ** 2, rtol=1e-6)
    ref = (eager.area, eager.dx, eager.hy_ext_h3, eager.f)
    for p, t, e, power in zip(prim, tan, ref, (2, 1, 1, 0)):
        p, t, e = (np.asarray(v, np.float64) for v in (p, t, e))
        np.testing.assert_allclose(p, e, rtol=1e-6, atol=0)
        np.testing.assert_allclose(t, power * e / R, rtol=1e-6, atol=0)
    np.testing.assert_allclose(np.asarray(tan_om[3], np.float64),
                               np.asarray(eager.f, np.float64) / Om,
                               rtol=1e-6, atol=0)
