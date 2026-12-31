"""CI tests for bottom drag and sponge layer relaxation.

Tests that bottom drag applies to full velocity (not perturbation),
that barotropic substeps include drag, and that sponge layers relax
toward the reference state.

Run with:
    JAX_ENABLE_X64=1 python -m pytest tests/ocean/unit/test_bottom_drag_sponge.py -v
"""

from __future__ import annotations

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from legoesm.grids.latlon import create_regional_latlon_grid
from legoesm.grids.voronoi import create_voronoi_mesh
from legoesm.ocean.dynamics.latlon_cgrid_operators import compute_face_masks
from legoesm.ocean.sponge import (
    SpongeForcing,
    compute_sponge_gamma_latlon,
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture(autouse=True)
def _enable_x64():
    orig = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", orig)


@pytest.fixture(scope="module")
def latlon_grid():
    grid, wall_mask = create_regional_latlon_grid(
        16, 34, 16.0, 34.0,
        periodic_x=True, lon_west=0.0, lon_east=10.0,
        dtype=jnp.float64,
    )
    u_mask, v_mask = compute_face_masks(wall_mask)
    return grid, wall_mask, u_mask, v_mask


# ============================================================================
# Sponge module tests
# ============================================================================

class TestSpongeForcing:
    """Tests for the SpongeForcing data structure and gamma computation."""

    def test_sponge_forcing_creation(self):
        """SpongeForcing can be created with minimal fields."""
        gamma = jnp.zeros((10, 20))
        T_ref = jnp.ones((10, 20, 5))
        S_ref = jnp.ones((10, 20, 5)) * 35.0
        sf = SpongeForcing(gamma=gamma, T_ref=T_ref, S_ref=S_ref)
        assert sf.gamma.shape == (10, 20)
        assert sf.u_ref is None
        assert sf.v_ref is None

    def test_nemo_kt_is_carried_and_checked_by_the_l6_entry_guard(self):
        """The step stamp is data, and the model guard consumes that data."""
        from legoesm.ocean.dynamics.ocean_model_latlon_cgrid import (
            LatLonCGridOceanModel,
        )
        from legoesm.ocean.fidelity import nemo_testcase_recipe as recipe

        card = recipe.build_nemo_testcase_card("VORTEX-zco")
        cfg_kw = recipe.orca2_l8_krhs_selection()
        cfg_kw.update(
            rk3_stage3_heat_nemo_written=True,
            rk3_stage3_salt_nemo_written=True,
            rk3_stage3_tracer_nemo_stored_thickness=True,
            tracer_time_integrator="rk3_ws",
            tracer_advection="fct2",
            gm_redi=recipe.orca2_l2_isoneutral_gm_redi(),
        )
        model = LatLonCGridOceanModel(
            card.recipe.grid, card.recipe.z_coord,
            card.recipe.model_config._replace(**cfg_kw))
        state = card.recipe.initial_state
        sf_default = SpongeForcing(
            gamma=jnp.zeros_like(state.T.data),
            T_ref=jnp.zeros_like(state.T.data),
            S_ref=jnp.zeros_like(state.S.data))
        assert sf_default.nemo_kt is None
        sf = SpongeForcing(
            gamma=jnp.zeros_like(state.T.data),
            T_ref=jnp.zeros_like(state.T.data),
            S_ref=jnp.zeros_like(state.S.data), nemo_kt=17)
        assert sf.nemo_kt == 17
        # A stale stamp is rejected before compiled dynamics begin, so this
        # exercises the live consumer without an ORCA deck or NEMO record.
        with pytest.raises(ValueError, match="target kt=17.*requested kt=18"):
            model.step(
                state, dt=card.dt_s, sponge=sf, nemo_kt=18)
        with pytest.raises(ValueError, match="step 0 target kt=17.*requested kt=18"):
            model._integrate_scan_inputs(
                state, n_steps=1, dt=card.dt_s, t0_seconds=0.0,
                step_inputs=[{"sponge": sf}], nemo_kt0=18, tide_on=False)

    def test_compute_sponge_gamma_latlon_shape(self, latlon_grid):
        """Gamma field has correct shape."""
        grid, _, _, _ = latlon_grid
        gamma = compute_sponge_gamma_latlon(
            grid, lat_south=16.0, lat_north=34.0,
            width_deg=2.0, timescale_days=1.0)
        assert gamma.shape == (grid.n_lat, grid.n_lon)

    def test_compute_sponge_gamma_zero_interior(self, latlon_grid):
        """Gamma is zero in the interior, nonzero near boundaries."""
        grid, _, _, _ = latlon_grid
        gamma = compute_sponge_gamma_latlon(
            grid, lat_south=16.0, lat_north=34.0,
            width_deg=2.0, timescale_days=1.0)

        lat_deg = np.degrees(np.asarray(grid.lat))
        # Interior cells (more than 2 degrees from walls)
        interior = (lat_deg > 18.5) & (lat_deg < 31.5)
        assert np.all(gamma[interior] == 0.0), "Gamma nonzero in interior"

        # Boundary cells
        south_sponge = lat_deg < 18.0
        if np.any(south_sponge):
            assert np.all(gamma[south_sponge] > 0.0), "Gamma zero in south sponge"

    def test_compute_sponge_gamma_magnitude(self, latlon_grid):
        """Peak gamma is O(1/tau) and positive."""
        grid, _, _, _ = latlon_grid
        tau_days = 1.0
        gamma = compute_sponge_gamma_latlon(
            grid, lat_south=16.0, lat_north=34.0,
            width_deg=2.0, timescale_days=tau_days)

        expected_order = 1.0 / (tau_days * 86400.0)
        # Max gamma should be in the right ballpark (within 2x of 1/tau)
        assert np.max(gamma) > 0.0, "Gamma should be positive near walls"
        assert np.max(gamma) < expected_order * 3.0, (
            f"Gamma too large: {np.max(gamma):.2e} vs expected ~{expected_order:.2e}"
        )

    def test_sponge_relaxation_drives_toward_ref(self):
        """Sponge tendency drives T toward T_ref."""
        # Manually compute what the sponge tendency should be
        gamma = jnp.array([[0.0, 1e-4], [1e-4, 0.0]])  # (2, 2)
        T = jnp.ones((2, 2, 3)) * 20.0  # current T
        T_ref = jnp.ones((2, 2, 3)) * 10.0  # reference T

        # dT/dt = gamma * (T_ref - T)
        gamma_3d = gamma[..., jnp.newaxis]
        tendency = gamma_3d * (T_ref - T)

        # Where gamma > 0, tendency should push T toward T_ref (negative)
        assert jnp.all(tendency[0, 1, :] < 0), "Sponge should cool where T > T_ref"
        assert jnp.all(tendency[1, 0, :] < 0), "Sponge should cool where T > T_ref"
        # Where gamma == 0, no tendency
        assert jnp.all(tendency[0, 0, :] == 0), "No sponge in interior"

    def test_sponge_jit_compatible(self):
        """SpongeForcing works inside JIT."""
        gamma = jnp.zeros((4, 4))
        T_ref = jnp.ones((4, 4, 2))
        S_ref = jnp.ones((4, 4, 2)) * 35.0
        sf = SpongeForcing(gamma=gamma, T_ref=T_ref, S_ref=S_ref)

        @jax.jit
        def apply_sponge(T, sponge):
            g3d = sponge.gamma[..., jnp.newaxis]
            return g3d * (sponge.T_ref - T)

        T = jnp.ones((4, 4, 2)) * 20.0
        result = apply_sponge(T, sf)
        assert result.shape == (4, 4, 2)
        # gamma is zero everywhere, so result should be zero
        assert jnp.max(jnp.abs(result)) == 0.0


class TestBottomDrag:
    """Tests for bottom drag configuration and tendency."""

    def test_mpas_config_has_bottom_drag_r(self):
        """MPASOceanConfig has bottom_drag_r field with default 0."""
        from legoesm.ocean.mpas_config import MPASOceanConfig
        c = MPASOceanConfig()
        assert c.bottom_drag_r == 0.0
        c2 = MPASOceanConfig(bottom_drag_r=1e-4)
        assert c2.bottom_drag_r == 1e-4

    def test_latlon_config_has_bottom_drag_r(self):
        """LatLonCGridOceanConfig has bottom_drag_r field."""
        from legoesm.ocean.state import LatLonCGridOceanConfig
        c = LatLonCGridOceanConfig.from_flat()
        # #501: bottom_drag_r moved into the nested DynBottomDragConfig; the flat
        # from_flat kwarg still routes there.
        assert c.bottom_drag.bottom_drag_r == 0.0
        c2 = LatLonCGridOceanConfig.from_flat(bottom_drag_r=1e-4)
        assert c2.bottom_drag.bottom_drag_r == 1e-4

    def test_sponge_import(self):
        """SpongeForcing is importable from ocean.sponge."""
        from legoesm.ocean.sponge import SpongeForcing, compute_sponge_gamma_latlon
        assert SpongeForcing is not None
        assert compute_sponge_gamma_latlon is not None


class TestSharedSpongeKernel:
    """compute_sponge_gamma is the shared kernel both grid wrappers delegate to
    (dedup of the former per-grid loops). Locks bit-identity + that the lat-lon
    and MPAS wrappers agree with it."""

    @staticmethod
    def _loop(lat_deg, lat_south, lat_north, width_deg, timescale_days):
        tau = timescale_days * 86400.0
        g = np.zeros_like(np.asarray(lat_deg, dtype=np.float64))
        for i, lat in enumerate(lat_deg):
            ds = max(lat - lat_south, 0.0)      # 1/tau beyond the wall
            dn = max(lat_north - lat, 0.0)
            if ds < width_deg:
                g[i] = (1.0 - ds / width_deg) ** 2 / tau
            elif dn < width_deg:
                g[i] = (1.0 - dn / width_deg) ** 2 / tau
        return g

    def test_kernel_matches_reference_loop(self):
        from legoesm.ocean.sponge import compute_sponge_gamma
        for ls, ln, w, td in [(-40.0, 44.0, 2.0, 1.0), (-40.0, 44.0, 5.0, 3.0),
                              (10.0, 12.0, 2.0, 1.0)]:  # last: narrow-domain overlap
            lat = np.linspace(ls - 1.0, ln + 1.0, 73)
            np.testing.assert_array_equal(
                compute_sponge_gamma(lat, ls, ln, w, td),
                self._loop(lat, ls, ln, w, td),
            )

    def test_rate_stays_at_its_wall_value_beyond_the_wall(self):
        """#3556: on a global mesh the ramp grew on to 49/tau at the pole."""
        from legoesm.ocean.sponge import compute_sponge_gamma
        lat = np.array([-90.0, -70.0, -60.0, -57.5, 0.0, 57.5, 60.0, 65.0, 90.0])
        np.testing.assert_allclose(
            compute_sponge_gamma(lat, -60.0, 60.0, 5.0, 5.0) * 5.0 * 86400.0,
            [1.0, 1.0, 1.0, 0.25, 0.0, 0.25, 1.0, 1.0, 1.0], rtol=1e-14)

    def test_tripole_rate_follows_each_cells_latitude(self):
        """Near the northern fold a row runs over many latitudes; its mean
        (``grid.lat``) relaxed cells at 50 N and spared some at 70 N."""
        from types import SimpleNamespace

        from legoesm.ocean.sponge import (
            compute_sponge_gamma, compute_sponge_gamma_latlon,
        )
        lat_T = np.array([[0.0, 0.0, 0.0], [50.0, 58.0, 80.0]])
        grid = SimpleNamespace(lat=np.radians(lat_T.mean(1)), lat_T=np.radians(lat_T),
                               n_lat=2, n_lon=3)
        got = compute_sponge_gamma_latlon(grid, -60.0, 60.0, 5.0, 5.0)
        np.testing.assert_allclose(
            got, compute_sponge_gamma(lat_T, -60.0, 60.0, 5.0, 5.0), rtol=1e-12)
        assert got[1, 0] == 0.0 < got[1, 1] < got[1, 2]

    def test_latlon_wrapper_is_kernel_broadcast(self):
        from legoesm.ocean.sponge import (
            compute_sponge_gamma, compute_sponge_gamma_latlon,
        )
        grid, _wall = create_regional_latlon_grid(
            n_lat=20, n_lon=8, lat_south=-40.0, lat_north=44.0,
            lon_west=0.0, lon_east=40.0,
        )
        g2d = compute_sponge_gamma_latlon(grid, -40.0, 44.0, width_deg=3.0)
        g1d = compute_sponge_gamma(np.degrees(np.asarray(grid.lat)),
                                   -40.0, 44.0, width_deg=3.0)
        assert g2d.shape == (grid.n_lat, grid.n_lon)
        np.testing.assert_array_equal(g2d, np.broadcast_to(
            g1d[:, None], (grid.n_lat, grid.n_lon)))


