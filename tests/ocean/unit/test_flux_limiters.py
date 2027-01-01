"""Tests for shared TVD flux limiters and the tracer_advection="superbee" wiring.

The Sweby/superbee limiter and the Van Leer limiter are centralized in
``legoesm.ocean.dynamics._flux_limiters``. Veros's default tracer
advection (``enable_superbee_advection=True``) corresponds to legoESM's
``tracer_advection="superbee"``; ``"tvd"`` continues to mean Van Leer.

These tests cover:

1. Mathematical properties of both limiters (TVD region, key values).
2. ``resolve_tvd_limiter`` dispatch + error raising on unknown names.
3. Parameterized TVD reconstruction functions on lat-lon C-grid and MPAS
   yield identical results for ``"tvd"`` (i.e. the refactor is a no-op)
   and *different* (well-defined) results for ``"superbee"``.
4. Model-level dispatch raises ``ValueError`` on unknown literals
   (closes the previous silent-fall-back to upwind / TVD path).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from legoesm.ocean.dynamics._flux_limiters import (
    resolve_tvd_limiter,
    sweby_limiter,
    van_leer_limiter,
)


# ---------------------------------------------------------------------------
# 1. Limiter math
# ---------------------------------------------------------------------------

class TestVanLeerLimiter:
    """Properties of the Van Leer limiter (the existing default for `"tvd"`)."""

    def test_zero_at_non_positive_r(self):
        r = jnp.array([-2.0, -1.0, -0.5, 0.0])
        assert jnp.all(van_leer_limiter(r) == 0.0)

    def test_one_at_r_one(self):
        assert float(van_leer_limiter(jnp.array(1.0))) == 1.0

    def test_asymptote_two(self):
        # Van Leer: psi(r) = 2r / (1 + r) → 2 from below as r → ∞.
        # Asymptote is slow: psi(1e4) ≈ 1.9998, psi(1e6) ≈ 1.999998.
        r = jnp.array([1e4, 1e6, 1e9])
        result = van_leer_limiter(r)
        assert jnp.all(result < 2.0)
        assert jnp.all(result > 2.0 - 1e-3)

    def test_smooth_differentiable(self):
        r = jnp.linspace(0.01, 5.0, 50)
        grad_fn = jax.vmap(jax.grad(lambda r_: van_leer_limiter(r_)))
        g = grad_fn(r)
        assert jnp.all(jnp.isfinite(g))


class TestSwebyLimiterMath:
    """Sweby/superbee mathematical properties (mirroring the existing
    DST-3 test class but pointing at the shared module).
    """

    def test_zero_at_negative_r(self):
        r = jnp.array([-2.0, -1.0, -0.5, -0.01])
        assert jnp.all(sweby_limiter(r) == 0.0)

    def test_one_at_r_one(self):
        assert float(sweby_limiter(jnp.array(1.0))) == 1.0

    def test_two_at_large_r(self):
        r = jnp.array([3.0, 5.0, 100.0])
        assert jnp.allclose(sweby_limiter(r), 2.0)

    def test_known_values(self):
        # r < 0.5: psi = 2r
        assert jnp.isclose(sweby_limiter(jnp.array(0.25)), 0.5)
        # 0.5 <= r <= 1: psi = 1
        assert jnp.isclose(sweby_limiter(jnp.array(0.75)), 1.0)
        # 1 <= r <= 2: psi = r
        assert jnp.isclose(sweby_limiter(jnp.array(1.5)), 1.5)
        # r >= 2: psi = 2
        assert jnp.isclose(sweby_limiter(jnp.array(2.5)), 2.0)

    def test_tvd_region(self):
        r = jnp.linspace(0.0, 4.0, 100)
        result = sweby_limiter(r)
        assert jnp.all(result >= 0.0)
        assert jnp.all(result <= jnp.minimum(2.0 * r, 2.0) + 1e-10)

    def test_aggressive_compared_to_van_leer(self):
        """Sweby >= Van Leer on r in (0, 1), which is why Veros prefers
        it for sharp-front tracer advection."""
        r = jnp.linspace(0.1, 0.9, 20)
        assert jnp.all(sweby_limiter(r) >= van_leer_limiter(r) - 1e-12)


class TestResolveTvdLimiter:
    """``resolve_tvd_limiter`` is the central dispatcher used by the
    lat-lon C-grid and MPAS model dispatch sites."""

    def test_tvd_returns_van_leer(self):
        assert resolve_tvd_limiter("tvd") is van_leer_limiter

    def test_superbee_returns_sweby(self):
        assert resolve_tvd_limiter("superbee") is sweby_limiter

    def test_unknown_raises(self):
        with pytest.raises(ValueError, match="unknown TVD literal"):
            resolve_tvd_limiter("minmod")

    def test_unknown_lists_valid_options(self):
        with pytest.raises(ValueError, match="superbee"):
            resolve_tvd_limiter("typo")


# ---------------------------------------------------------------------------
# 2. Parameterized TVD reconstruction on lat-lon C-grid
# ---------------------------------------------------------------------------

class TestLatLonTvdParameterization:
    """``tvd_to_u_points`` / ``tvd_to_v_points`` take a ``limiter_fn``
    kwarg; default behavior matches the pre-refactor Van Leer path,
    and Sweby produces a different (more aggressive) reconstruction
    in the presence of a sharp gradient."""

    def _smooth_gradient_state(self):
        # (n_lat, n_lon, nlev) with a smooth zonal gradient that lands
        # in r ∈ (0.5, 1) where Sweby psi=1 but Van Leer psi<1 — the
        # interval where the two limiters disagree.
        # Use f(j) = 1 + j (linear in j) → r = 1 + eps from the formula
        # so we add a curvature so r lands in (0.5, 1).
        n_lat, n_lon, nlev = 6, 12, 4
        x = jnp.arange(n_lon, dtype=jnp.float64)
        # f(j) = j^1.4 gives non-uniform deltas with r in roughly (0.5, 1)
        # depending on the cell index.
        f_2d = x ** 1.4
        f = jnp.broadcast_to(f_2d[None, :, None], (n_lat, n_lon, nlev))
        # Eastward mass flux (positive) at every u-face.
        mass_flux_u = jnp.full((n_lat, n_lon + 1, nlev), 0.5)
        return jnp.asarray(f), mass_flux_u

    def test_default_matches_van_leer(self):
        from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
            tvd_to_u_points,
        )
        f, mass_flux_u = self._smooth_gradient_state()
        default = tvd_to_u_points(f, mass_flux_u)
        van_leer = tvd_to_u_points(f, mass_flux_u, limiter_fn=van_leer_limiter)
        assert jnp.allclose(default, van_leer)

    def test_sweby_differs_from_van_leer_on_smooth_gradient(self):
        from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
            tvd_to_u_points,
        )
        f, mass_flux_u = self._smooth_gradient_state()
        van_leer = tvd_to_u_points(f, mass_flux_u, limiter_fn=van_leer_limiter)
        sweby = tvd_to_u_points(f, mass_flux_u, limiter_fn=sweby_limiter)
        # On a smooth gradient with r ∈ (0.5, 1) Sweby gives psi=1 (max
        # anti-diffusion within the TVD region) while Van Leer gives
        # psi < 1 — so Sweby's face values are systematically further
        # from the donor cell value.
        assert float(jnp.max(jnp.abs(sweby - van_leer))) > 1e-3


# ---------------------------------------------------------------------------
# 2b. The same scheme in every flow direction (#3480)
# ---------------------------------------------------------------------------
# The slope ratio of flow to the west and to the south had the wrong sign: plain
# upwind on smooth slopes, and colder water out of a cell warmer than its neighbours.

_LIMITERS = ("tvd", "superbee")


def _faces(name, f, sign, axis):
    """Limited face values for a uniform flow ``sign`` along ``axis`` (0 north, 1 east)."""
    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import tvd_to_u_points, tvd_to_v_points
    n = list(f.shape)
    n[axis] += 1
    fn = tvd_to_u_points if axis else tvd_to_v_points
    return fn(f, sign * jnp.ones(n), limiter_fn=resolve_tvd_limiter(name))


def _random(shape, seed=0):
    return jnp.asarray(np.random.default_rng(seed).uniform(10.0, 15.0, shape))


class TestTvdInEveryFlowDirection:

    @pytest.mark.parametrize("axis", [0, 1])
    @pytest.mark.parametrize("name", _LIMITERS)
    def test_mirrored_field_and_flow_give_the_mirrored_face_value(self, name, axis):
        """Every face, the periodic seam and the rows beside the poles included."""
        f = _random((9, 12, 3))
        ahead = _faces(name, f, 1.0, axis)
        back = jnp.flip(_faces(name, jnp.flip(f, axis), -1.0, axis), axis)
        np.testing.assert_allclose(back, ahead, atol=1e-13)
        assert float(jnp.max(jnp.abs(ahead - _faces(name, f, -1.0, axis)))) > 0.1

    @pytest.mark.parametrize("name", _LIMITERS)
    def test_a_smooth_wave_has_the_same_error_in_all_four_directions(self, name):
        n = 48
        # symmetric about the middle, so all four directions see the same slopes
        wave = lambda x: 10.0 + 3.0 * np.cos(2.0 * np.pi * (x - (n - 1) / 2) / n)
        rms = []
        for axis in (0, 1):
            shape = [1, 1, 1]
            shape[axis] = n
            f = jnp.asarray(np.broadcast_to(wave(np.arange(n)).reshape(shape), (n, n, 2)))
            shape[axis] = n + 1
            exact = wave(np.arange(n + 1) - 0.5).reshape(shape)
            for sign in (1.0, -1.0):
                e = jnp.moveaxis(_faces(name, f, sign, axis) - exact, axis, 0)[6:-6]
                rms.append(float(jnp.sqrt(jnp.mean(e**2))))
        np.testing.assert_allclose(rms, rms[0], rtol=1e-9)
        assert rms[0] < 0.02                                     # upwind: 0.12

    @pytest.mark.parametrize("name", _LIMITERS)
    def test_face_values_lie_between_the_two_cells(self, name):
        from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import tvd_to_u_points, tvd_to_v_points
        f, rng, lim = _random((9, 12, 3)), np.random.default_rng(1), resolve_tvd_limiter(name)
        u = tvd_to_u_points(f, jnp.asarray(rng.normal(size=(9, 13, 3))), limiter_fn=lim)[:, :12]
        v = tvd_to_v_points(f, jnp.asarray(rng.normal(size=(10, 12, 3))), limiter_fn=lim)[1:-1]
        for face, a, b in ((u, jnp.roll(f, 1, 1), f), (v, f[:-1], f[1:])):
            assert bool(jnp.all(face >= jnp.minimum(a, b) - 1e-13))
            assert bool(jnp.all(face <= jnp.maximum(a, b) + 1e-13))

    @pytest.mark.parametrize("name", _LIMITERS)
    def test_flow_from_the_tripolar_fold_sees_the_partner_row(self, name):
        """Southward flow at the last row takes its second neighbour from across the fold,
        where the same water flows north; the fold row repeats its partner's face value."""
        from legoesm.grids.latlon import FoldDescriptor, create_latlon_geometry
        from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import tvd_to_v_points
        rev = jnp.arange(12)[::-1]
        grid = create_latlon_geometry(9, 12)._replace(fold=FoldDescriptor(
            is_active=True, fold_j=8, cap_j=8, perm_T=rev, perm_v=rev, vector_sign_u=-1.0, vector_sign_v=-1.0))
        f, lim = _random((9, 12, 3)), resolve_tvd_limiter(name)
        got = tvd_to_v_points(f, -jnp.ones((10, 12, 3)), grid=grid, limiter_fn=lim)
        unfolded = jnp.concatenate([f, jnp.flip(f[:, rev], 0)], axis=0)
        np.testing.assert_allclose(got[8], _faces(name, unfolded, -1.0, 0)[8], atol=1e-13)
        # the same faces, walked from the other side: north, over the fold
        np.testing.assert_allclose(got[8], _faces(name, unfolded, 1.0, 0)[10][rev], atol=1e-13)
        np.testing.assert_allclose(got[9], got[8][rev], atol=0)

    @pytest.mark.parametrize("name", _LIMITERS)
    def test_a_corner_cell_does_not_get_warmer_than_the_water_it_gets(self, name):
        """#3480: rock in the west and north, water in from the east, out to the south."""
        from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import (
            neumann_fill_cgrid, tvd_to_u_points, tvd_to_v_points)
        lim, wet = resolve_tvd_limiter(name), np.ones((7, 9, 1))
        wet[3:, :3], wet[4:, 3] = 0.0, 0.0                       # the corner cell is (3, 3)
        T = np.full((7, 9, 1), 24.0)
        T[3, 3:], T[2, :] = 26.6, 23.5
        mfu, mfv = jnp.zeros((7, 10, 1)).at[3, 4:].set(-1.0), jnp.zeros((8, 9, 1)).at[3, 3].set(-1.0)
        for _ in range(60):                                      # its neighbours are held
            f = neumann_fill_cgrid(jnp.asarray(T), jnp.asarray(wet))
            came = tvd_to_u_points(f, mfu, limiter_fn=lim)[3, 4, 0]
            left = tvd_to_v_points(f, mfv, limiter_fn=lim)[3, 3, 0]
            T[3, 3, 0] += 0.25 * float(came - left)
        assert T[3, 3, 0] <= 26.6 + 1e-9

    @pytest.mark.parametrize("name", _LIMITERS)
    def test_the_tracer_content_is_kept(self, name):
        """One flux per face: the advective tendency of the model sums to zero over the globe."""
        from legoesm.grids.latlon import create_latlon_geometry
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import _compute_advection_flux_div
        grid, rng, f, h = create_latlon_geometry(9, 12), np.random.default_rng(2), _random((9, 12, 3)), jnp.ones((9, 12, 3))
        u = jnp.asarray(rng.normal(size=(9, 13, 3))).at[:, 12].set(0.0)
        u = u.at[:, 12].set(u[:, 0])
        v = jnp.asarray(rng.normal(size=(10, 12, 3))).at[0].set(0.0).at[-1].set(0.0)
        w = jnp.asarray(rng.normal(size=(9, 12, 4)) * 1e-4).at[..., 0].set(0.0).at[..., -1].set(0.0)
        div, vert = _compute_advection_flux_div(f, name, u, v, w, h, None, None, grid, 100.0)
        area = jnp.broadcast_to(jnp.asarray(grid.area_T).reshape(9, -1, 1), f.shape)
        assert abs(float(jnp.sum(area * (div + vert)))) < 1e-12 * float(jnp.sum(area * jnp.abs(div + vert)))


def _advect(name, f, u, v, w):
    """The model's own advective tendency (horizontal + vertical)."""
    from legoesm.grids.latlon import create_latlon_geometry
    from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import _compute_advection_flux_div
    ones = lambda a: jnp.ones(a.shape)
    grid = create_latlon_geometry(*f.shape[:2])
    div, vert = _compute_advection_flux_div(f, name, u, v, w, ones(f), ones(u), ones(v), grid, 100.0)
    return div + vert


class TestEveryAdvectionSchemeInEveryFlowDirection:
    """Runs over the model's own list, so a new scheme is tested as soon as it is selectable.
    ``none`` does nothing; ``som`` carries its own moments past this dispatch: last test."""

    from legoesm.ocean.dynamics.ocean_pe_latlon_cgrid import VALID_TRACER_ADVECTION
    schemes = pytest.mark.parametrize("name", sorted(VALID_TRACER_ADVECTION - {"none", "som"}))

    @schemes
    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_the_mirrored_ocean_has_the_mirrored_tendency(self, name, axis):
        rng, f = np.random.default_rng(3), _random((10, 12, 5))
        u = jnp.asarray(rng.normal(size=(10, 13, 5)))
        u = u.at[:, 12].set(u[:, 0])
        v = jnp.asarray(rng.normal(size=(11, 12, 5))).at[0].set(0.0).at[-1].set(0.0)
        w = jnp.asarray(rng.normal(size=(10, 12, 6)) * 1e-6).at[..., 0].set(0.0).at[..., -1].set(0.0)
        here = _advect(name, f, u, v, w)
        m = lambda a: jnp.flip(a, axis)
        turned = [m(a) * (-1.0 if axis == turns else 1.0) for a, turns in ((u, 1), (v, 0), (w, 2))]
        there = _advect(name, m(f), *turned)
        np.testing.assert_allclose(m(there), here, atol=1e-11 * float(jnp.max(jnp.abs(here))))

    @schemes
    def test_a_smooth_wave_is_moved_equally_well_in_all_four_directions(self, name):
        from legoesm.grids.latlon import create_latlon_geometry
        n = 48
        grid = create_latlon_geometry(n, n)
        wave = lambda x: 10.0 + 3.0 * np.cos(2.0 * np.pi * (x - (n - 1) / 2) / n)
        step = wave(np.arange(1, n + 1) - 0.5) - wave(np.arange(n) - 0.5)   # out minus in, exact
        rms = {}
        for scheme in (name, "upwind"):
            rms[scheme] = []
            for axis in (0, 1):
                shape = [1, 1, 1]
                shape[axis] = n
                f = jnp.asarray(np.broadcast_to(wave(np.arange(n)).reshape(shape), (n, n, 5)))
                for sign in (1.0, -1.0):
                    # the same volume through every face, so the cell sizes drop out
                    u = sign * axis / jnp.asarray(grid.dy_u)[..., None] * jnp.ones((n, n + 1, 5))
                    v = sign * (1 - axis) / jnp.asarray(grid.dx_v)[..., None] * jnp.ones((n + 1, n, 5))
                    v = v.at[0].set(0.0).at[-1].set(0.0)
                    div = _advect(scheme, f, u, v, jnp.zeros((n, n, 6)))
                    e = div * jnp.asarray(grid.area_T).reshape(n, -1, 1) - sign * step.reshape(shape)
                    rms[scheme].append(float(jnp.sqrt(jnp.mean(jnp.moveaxis(e, axis, 0)[6:-6] ** 2))))
        np.testing.assert_allclose(rms[name], rms[name][0], rtol=1e-6)
        assert name == "upwind" or max(rms[name]) < 0.5 * rms["upwind"][0], rms

    def test_ppm_face_values_lie_between_the_two_cells(self):
        """Random water has an extreme in most cells: there the limiter must flatten."""
        from legoesm.ocean.advection import ppm_to_u_points, ppm_to_v_points
        f, rng = _random((40, 48, 3)), np.random.default_rng(1)
        u = ppm_to_u_points(f, jnp.asarray(rng.normal(size=(40, 49, 3))))[:, :48]
        v = ppm_to_v_points(f, jnp.asarray(rng.normal(size=(41, 48, 3))))[1:-1]
        for face, a, b in ((u, jnp.roll(f, 1, 1), f), (v, f[:-1], f[1:])):
            assert bool(jnp.all(face >= jnp.minimum(a, b) - 1e-13))
            assert bool(jnp.all(face <= jnp.maximum(a, b) + 1e-13))

    @pytest.mark.parametrize("sign", [1.0, -1.0])
    def test_ppm_on_a_ring_of_two_cells_takes_the_donor(self, sign):
        """Shorter than its halo; both cells are extremes, so the scheme is upwind."""
        from legoesm.ocean.advection import ppm_to_u_points
        u = ppm_to_u_points(jnp.asarray([[[0.0], [1.0]]]), sign * jnp.ones((1, 3, 1)))
        np.testing.assert_allclose(u[0, :, 0], [1.0, 0.0, 1.0] if sign > 0 else [0.0, 1.0, 0.0], atol=1e-14)

    @pytest.mark.parametrize("axis", [0, 1])
    def test_second_order_moments_in_the_mirrored_ocean(self, axis):
        from legoesm.grids.latlon import create_latlon_geometry
        from legoesm.grids.operators_latlon_cgrid import divergence_cgrid
        from legoesm.ocean.advection_som import som_advect_tracers
        grid, dt, rng = create_latlon_geometry(10, 12), 1.0e5, np.random.default_rng(3)
        u = jnp.asarray(rng.normal(size=(10, 13, 5)))
        u = u.at[:, 12].set(u[:, 0])
        v = jnp.asarray(rng.normal(size=(11, 12, 5))).at[0].set(0.0).at[-1].set(0.0)

        def run(f, u, v):
            h, moments, w = jnp.ones(f.shape), jnp.zeros((*f.shape, 9)), jnp.zeros((10, 12, 6))
            for _ in range(3):
                new = h - dt * divergence_cgrid(u, v, grid)
                f, moments = som_advect_tracers(f, moments, u, v, w, h, new, grid, dt, jnp.ones((10, 12)))
                h = new
            return f

        f, m = _random((10, 12, 5)), lambda a: jnp.flip(a, axis)
        here = run(f, u, v)
        assert float(jnp.max(jnp.abs(here - f))) > 0.1
        there = run(m(f), m(u) * (-1.0) ** axis, m(v) * (-1.0) ** (1 - axis))
        np.testing.assert_allclose(m(there), here, atol=1e-11)


# ---------------------------------------------------------------------------
# 3. Parameterized TVD reconstruction on MPAS edges
# ---------------------------------------------------------------------------

class TestMpasTvdParameterization:
    """``tvd_tracer_to_edges`` accepts a ``limiter_fn`` kwarg."""

    def _minimal_mesh_state(self):
        # Three cells in a line: 0 -- 1 -- 2.  Two edges, each with one
        # neighbor on either side. Sharp jump between cell 1 and cell 2.
        from types import SimpleNamespace

        nCells, nEdges, nlev = 3, 2, 1
        cellsOnEdge = jnp.asarray([[0, 1], [1, 2]]).T  # shape (2, nEdges)
        # Build a minimal namespace that walks like a VoronoiMesh enough
        # for the function we're calling (which only touches
        # ``mesh.cellsOnEdge``).
        mesh = SimpleNamespace(cellsOnEdge=cellsOnEdge)
        tr = jnp.asarray([[1.0], [1.0], [5.0]])  # (nCells, nlev)
        mass_flux = jnp.asarray([[0.5], [0.5]])  # (nEdges, nlev), positive

        # upup_pos: for positive flow (c1 -> c2), upwind-of-upwind of c1.
        #   edge 0 (c1=0, c2=1): no real upup => point to donor c1=0
        #   edge 1 (c1=1, c2=2): upup is c1=0
        upup_pos = jnp.asarray([0, 0])
        # upup_neg: for negative flow, upup of c2. (No negative flow in
        # this test, but the function still references it.)
        upup_neg = jnp.asarray([1, 2])
        return mesh, tr, mass_flux, upup_pos, upup_neg

    def test_default_matches_van_leer(self):
        from legoesm.ocean.dynamics.advection_mpas import tvd_tracer_to_edges
        mesh, tr, mass_flux, upup_pos, upup_neg = self._minimal_mesh_state()
        default = tvd_tracer_to_edges(tr, mass_flux, mesh, upup_pos, upup_neg)
        van_leer = tvd_tracer_to_edges(
            tr, mass_flux, mesh, upup_pos, upup_neg, limiter_fn=van_leer_limiter
        )
        assert jnp.allclose(default, van_leer)

    def test_sweby_differs_from_van_leer(self):
        from legoesm.ocean.dynamics.advection_mpas import tvd_tracer_to_edges
        mesh, tr, mass_flux, upup_pos, upup_neg = self._minimal_mesh_state()
        van_leer = tvd_tracer_to_edges(
            tr, mass_flux, mesh, upup_pos, upup_neg, limiter_fn=van_leer_limiter
        )
        sweby = tvd_tracer_to_edges(
            tr, mass_flux, mesh, upup_pos, upup_neg, limiter_fn=sweby_limiter
        )
        # Edge 1: r = (tr[1] - tr[0]) / (tr[2] - tr[1]) = (1-1)/(5-1) = 0
        # so the limiter argument is 0 — no anti-diffusion for either
        # limiter at this edge. So we exercise the difference via a
        # smooth-gradient state instead.
        tr_smooth = jnp.asarray([[1.0], [2.0], [3.5]])
        van_leer_s = tvd_tracer_to_edges(
            tr_smooth, mass_flux, mesh, upup_pos, upup_neg,
            limiter_fn=van_leer_limiter,
        )
        sweby_s = tvd_tracer_to_edges(
            tr_smooth, mass_flux, mesh, upup_pos, upup_neg,
            limiter_fn=sweby_limiter,
        )
        # Edge 1: r = (2-1)/(3.5-2) = 0.667, in (0.5, 1] → Sweby psi = 1,
        # Van Leer psi = 0.8 → Sweby reconstruction is more anti-diffusive.
        assert float(jnp.max(jnp.abs(sweby_s - van_leer_s))) > 1e-3


# ---------------------------------------------------------------------------
# 4. Model-level dispatch raises on unknown literal
# ---------------------------------------------------------------------------

class TestDispatchRaisesOnUnknown:
    """Closing the previous silent-fallback to upwind on the lat-lon
    C-grid horizontal-flux dispatch (and to upup=None on MPAS)."""

    def test_latlon_raises_on_unknown(self):
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
            _compute_advection_flux_div,
        )
        # Minimal arrays — values do not matter because the dispatch
        # raises before any computation.
        zero = jnp.zeros((2, 2, 1))
        zero_u = jnp.zeros((2, 3, 1))
        zero_v = jnp.zeros((3, 2, 1))
        zero_w = jnp.zeros((2, 2, 2))

        class _FakeGrid:
            lat = jnp.zeros(2)
            lon = jnp.zeros(2)
            dxT = jnp.ones((2, 2))
            dyT = jnp.ones((2, 2))

        with pytest.raises(ValueError, match="Unknown tracer_advection literal"):
            _compute_advection_flux_div(
                tr=zero,
                mass_flux_u=zero_u,
                mass_flux_v=zero_v,
                w_baro=zero_w,
                h_k_old=zero,
                h_u_old=zero_u,
                h_v_old=zero_v,
                grid=_FakeGrid(),
                dt=300.0,
                tracer_advection="not_a_real_scheme",
            )


def test_fct_sums_near_the_largest_fp32_number():
    from legoesm.core.flux_limiters import fct_in_out_sums
    out = jnp.asarray([2.0 ** 127, 0.0, -1e37, 0.0], jnp.float32)[:, None]
    p_in, p_out = fct_in_out_sums(out, 0.0)
    assert float(p_out[0]) == 2.0 ** 127 and float(p_in[0]) == float(jnp.float32(1e37))


@pytest.mark.parametrize("scale", [1.0, 1e-12, 1e-17, 1e-19, 1e-21, 0.0])
def test_fct_sums_at_trace_amounts_fp32(scale):
    """fp32 sums and gradients stay right when the band's square underflows
    (cells with a norm below 1e-15 gave NaN or wrong gradients)."""
    from legoesm.core.flux_limiters import fct_in_out_sums
    out = jnp.asarray([-2.0, 3e-5, 0.7, 0.0], jnp.float32)[:, None] * jnp.float32(scale)
    p_in, p_out = fct_in_out_sums(out, 1e-4)
    assert p_in.dtype == jnp.float32
    ref_in, ref_out = 2.0 * scale, (0.7 + 3e-5) * scale
    band = 1e-4 * 2.2 * scale
    assert ref_in * (1 - 1e-6) <= float(p_in[0]) <= ref_in * (1 + 1e-6) + band
    assert ref_out * (1 - 1e-6) <= float(p_out[0]) <= ref_out * (1 + 1e-6) + band
    grad = jax.grad(lambda x: fct_in_out_sums(x, 1e-4)[1].sum())(out)
    assert bool(jnp.all(jnp.isfinite(grad)))
    if scale > 0.0:
        assert abs(float(grad[2, 0]) - 1.0) < 1e-3
        # the same derivative at any amount, inside the band too (rows 1 and 3)
        unit = jnp.asarray([-2.0, 3e-5, 0.7, 0.0], jnp.float64)[:, None]
        sums = jax.jit(jax.grad(lambda x: fct_in_out_sums(x, 1e-4)[1].sum()))
        assert jnp.allclose(sums(out), sums(unit), rtol=0.0, atol=1e-5)
        assert abs(float(sums(unit)[3, 0]) - 0.5) < 1e-3
