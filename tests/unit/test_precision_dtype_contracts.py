"""Regression tests for precision dtype contracts.

Verifies that state constructors, forcing builders, physics helpers,
and checkpoint round-trips produce arrays in the dtype specified by the
active PrecisionPolicy — under fp32, fp64, mixed, and mixed_fp64_storage.

These tests catch the class of bug where bare ``jnp.zeros()`` (no dtype)
silently inherits the JAX default instead of honoring the precision policy.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

from legoesm.core.precision import (
    PrecisionPolicy, set_policy, get_policy,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _restore_policy():
    """Save and restore the global precision policy around each test."""
    saved = get_policy()
    yield
    set_policy(saved)


MODES = [
    ("fp32", PrecisionPolicy.fp32()),
    ("fp64", PrecisionPolicy.fp64()),
    ("mixed", PrecisionPolicy.mixed()),
    ("mixed_fp64_storage", PrecisionPolicy.mixed_fp64_storage()),
]


def _enable_x64_if_needed(policy):
    """Enable JAX x64 if the policy requires it."""
    needs_x64 = jnp.float64 in (
        policy.storage, policy.compute, policy.accumulate, policy.control,
    )
    if needs_x64 and not jax.config.jax_enable_x64:
        jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# PrecisionPolicy modes
# ---------------------------------------------------------------------------

class TestPolicyModes:
    def test_mixed_fp64_storage_roles(self):
        p = PrecisionPolicy.mixed_fp64_storage()
        assert p.storage == jnp.float64
        assert p.compute == jnp.float32
        assert p.accumulate == jnp.float64
        assert p.control == jnp.float64


class TestRuntimeResolve:
    def test_resolve_mixed_fp64_storage(self):
        from legoesm.runtime.precision import resolve_precision
        p = resolve_precision("mixed_fp64_storage")
        assert p.storage == jnp.float64
        assert p.compute == jnp.float32


# ---------------------------------------------------------------------------
# Field helpers
# ---------------------------------------------------------------------------

class TestFieldHelpers:
    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_zeros_field_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)
        from legoesm.core.field import zeros_field
        f = zeros_field((4, 8), name="test", dims=("y", "x"), units="m")
        assert f.data.dtype == policy.storage, (
            f"zeros_field under {mode_name}: expected {policy.storage}, got {f.data.dtype}"
        )

    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_ones_field_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)
        from legoesm.core.field import ones_field
        f = ones_field((4, 8), name="test", dims=("y", "x"), units="m")
        assert f.data.dtype == policy.storage, (
            f"ones_field under {mode_name}: expected {policy.storage}, got {f.data.dtype}"
        )


# ---------------------------------------------------------------------------
# Held-Suarez init
# ---------------------------------------------------------------------------

class TestHeldSuarezInit:
    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_held_suarez_init_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.grids.cubed_sphere import create_cubed_sphere
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init

        grid = create_cubed_sphere(4)
        sigma = create_sigma_coordinate(5)
        state = held_suarez_init(grid, sigma)

        expected = policy.storage
        assert state.T.data.dtype == expected, (
            f"held_suarez_init T under {mode_name}: {state.T.data.dtype} != {expected}"
        )
        assert state.u.data.dtype == expected
        assert state.v.data.dtype == expected
        assert state.p_s.data.dtype == expected

    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_held_suarez_latlon_init_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.forcing.idealized.held_suarez import (
            held_suarez_init_latlon,
        )

        grid = create_latlon_grid(8)
        sigma = create_sigma_coordinate(5)
        state = held_suarez_init_latlon(grid, sigma)

        expected = policy.storage
        assert state.T.data.dtype == expected
        assert state.u.data.dtype == expected
        assert state.p_s.data.dtype == expected


# ---------------------------------------------------------------------------
# Forcing builders
# ---------------------------------------------------------------------------

class TestForcing:
    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_analytical_sst_sic_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.forcing.analytical import analytical_sst_sic

        lat_deg = np.linspace(-90, 90, 32)
        sst, sic = analytical_sst_sic(lat_deg, day=0.0)

        expected = policy.storage
        assert sst.dtype == expected, (
            f"analytical sst under {mode_name}: {sst.dtype} != {expected}"
        )
        assert sic.dtype == expected


# ---------------------------------------------------------------------------
# Physics pipeline zeros
# ---------------------------------------------------------------------------

class TestPhysicsZeros:
    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_noop_convection_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.driver.physics_pipeline import _noop_convection

        T = jnp.ones((10, 5), dtype=policy.storage)
        q_v = jnp.ones_like(T)
        p_full = jnp.ones_like(T) * 5e4
        p_half = jnp.ones((10, 6), dtype=policy.storage) * 5e4

        out = _noop_convection(T, q_v, p_full, p_half, dt=600.0, config=None)
        assert out.dT_dt.dtype == policy.storage
        # Post-Option-C: ``ConvectionOutput.precipitation`` was replaced
        # by the 3D ``dq_c_conv_dt`` field (cloud-water source rate);
        # microphysics owns the surface precipitation diagnostic. The
        # dtype contract still applies — the no-op stub must produce
        # the policy storage dtype.
        assert out.dq_c_conv_dt.dtype == policy.storage

    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_gwd_zero_output_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.atmosphere.physics.gravity_wave_drag.output import (
            make_zero_output,
        )

        out = make_zero_output(10, 5)
        assert out.du_dt.dtype == policy.storage
        assert out.eps_gwd.dtype == policy.storage


# ---------------------------------------------------------------------------
# Tracer init
# ---------------------------------------------------------------------------

class TestTracerInit:
    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_tracer_zeros_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.core.tracers import TracerRegistry, TracerInfo, init_tracers

        reg = TracerRegistry(
            tracers=(TracerInfo(name="q_v", long_name="water vapor", units="kg/kg"),),
        )
        fields = init_tracers(reg, (6, 4, 4, 5))
        assert fields["q_v"].dtype == policy.storage


# ---------------------------------------------------------------------------
# Multilayer land init
# ---------------------------------------------------------------------------

class TestMultilayerLandInit:
    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_init_multilayer_land_state_explicit_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.land.canopy.interception import (
            CanopySnowConfig, InterceptionConfig,
        )
        from legoesm.land.config import MultiLayerLandConfig, TwoLeafCanopyConfig
        from legoesm.land.multilayer_land import init_multilayer_land_state
        from legoesm.land.snow_bands import ElevationSnowBandConfig
        from legoesm.land.soil_thermal import SoilThermalConfig

        ncol = 6
        cfg = MultiLayerLandConfig(
            surface_scheme=TwoLeafCanopyConfig(),
            interception=InterceptionConfig(),
            canopy_snow=CanopySnowConfig(),
            elev_bands=ElevationSnowBandConfig(band_dz=jnp.zeros((ncol, 3))),
            snow_scheme="layered",
            thermal=SoilThermalConfig(snow_insulation=True),
        )
        state = init_multilayer_land_state(
            ncol, cfg, T_init=285.0, TgC_init=12.0, dtype=policy.storage,
        )
        checked = 0
        for path, leaf in jax.tree_util.tree_leaves_with_path(state):
            if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
                assert leaf.dtype == policy.storage, (
                    f"{jax.tree_util.keystr(path)} under {mode_name}: "
                    f"{leaf.dtype} != {policy.storage}"
                )
                assert leaf.aval.weak_type is False, (
                    f"{jax.tree_util.keystr(path)} under {mode_name} is weak-typed"
                )
                checked += 1
        assert checked >= 18

    def test_init_multilayer_land_state_default_dtype_matches_inputs(self):
        if not jax.config.jax_enable_x64:
            pytest.skip("requires JAX_ENABLE_X64=1")
        set_policy(PrecisionPolicy.fp32())

        from legoesm.land.config import MultiLayerLandConfig
        from legoesm.land.multilayer_land import init_multilayer_land_state

        cfg = MultiLayerLandConfig()
        # Scalar float default without explicit dtype stays float64 under x64
        # (preserves backward compatibility for standalone offline tests).
        st64 = init_multilayer_land_state(4, cfg, T_init=280.0)
        assert st64.T_soil.dtype == jnp.float64
        assert st64.snow_depth.dtype == jnp.float64

        # Float32 array inputs without explicit dtype keep auxiliary leaves fp32.
        st32 = init_multilayer_land_state(
            4, cfg,
            T_init=jnp.full(4, 285.0, dtype=jnp.float32),
            theta_init=jnp.full((4, 1), 0.25, dtype=jnp.float32),
        )
        for path, leaf in jax.tree_util.tree_leaves_with_path(st32):
            if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
                assert leaf.dtype == jnp.float32, (
                    f"{jax.tree_util.keystr(path)}: {leaf.dtype} != float32"
                )

    @pytest.mark.parametrize("mode_name,policy", MODES)
    def test_init_surface_state_multilayer_land_dtype(self, mode_name, policy):
        _enable_x64_if_needed(policy)
        set_policy(policy)

        from legoesm.coupler.coupler import init_surface_state
        from legoesm.land.config import MultiLayerLandConfig

        sfc = init_surface_state((6, 2, 2), land_config=MultiLayerLandConfig())
        checked = 0
        for path, leaf in jax.tree_util.tree_leaves_with_path(sfc.land):
            if hasattr(leaf, "dtype") and jnp.issubdtype(leaf.dtype, jnp.floating):
                assert leaf.dtype == policy.storage, (
                    f"sfc.land{jax.tree_util.keystr(path)} under {mode_name}: "
                    f"{leaf.dtype} != {policy.storage}"
                )
                assert leaf.aval.weak_type is False, (
                    f"sfc.land{jax.tree_util.keystr(path)} under {mode_name} "
                    f"is weak-typed"
                )
                checked += 1
        assert checked >= 8

    def test_init_multilayer_land_state_integer_inputs_promote_to_float(self):
        """Integer Kelvin T_init (e.g. T_init=280 or LandColumnModel.create)
        must promote to float so TgC, surface_water, snow_depth, and runoff
        never become integer leaves and silently truncate fractional updates."""
        from legoesm.land.config import MultiLayerLandConfig, SimpleSEBConfig
        from legoesm.land.multilayer_land import (
            init_multilayer_land_state, step_multilayer_land,
        )
        from legoesm.land.scm import LandColumnModel, constant_land_forcing

        default_cfg = MultiLayerLandConfig()
        cfg = MultiLayerLandConfig(surface_scheme=SimpleSEBConfig())
        expected_dt = jnp.asarray(0.0).dtype

        # 1. Explicit non-floating dtype is refused.
        for bad_dt in (int, jnp.int32, bool):
            with pytest.raises(ValueError, match="floating-point"):
                init_multilayer_land_state(
                    2, default_cfg, T_init=280.0, dtype=bad_dt)

        # 2. Integer theta_init=0 is still refused by the Richards dry floor.
        with pytest.raises(ValueError, match="dry floor"):
            init_multilayer_land_state(2, default_cfg, T_init=280, theta_init=0)

        # 3. Default config + public LandColumnModel.create with integer T_init:
        #    all leaves are floating and fractional TgC_init=16.5 is preserved.
        rain = constant_land_forcing(1, precip_total=0.01)
        scm_int = LandColumnModel.create(
            forcing=rain, config=default_cfg, ncol=1, T_soil_init=280)
        for path, leaf in jax.tree_util.tree_leaves_with_path(scm_int.state):
            if hasattr(leaf, "dtype"):
                assert leaf.dtype == expected_dt, (
                    f"scm{jax.tree_util.keystr(path)}: {leaf.dtype} != {expected_dt}"
                )
        st_arr = init_multilayer_land_state(
            2, default_cfg, T_init=jnp.array([280, 282], dtype=jnp.int32))
        assert st_arr.T_soil.dtype == expected_dt
        assert st_arr.surface_water.dtype == expected_dt
        st_int = init_multilayer_land_state(
            1, cfg, T_init=280, theta_init=0.25, TgC_init=16.5)
        st_flt = init_multilayer_land_state(
            1, cfg, T_init=280.0, theta_init=0.25, TgC_init=16.5)
        for path, leaf in jax.tree_util.tree_leaves_with_path(st_int):
            if hasattr(leaf, "dtype"):
                assert leaf.dtype == expected_dt, (
                    f"{jax.tree_util.keystr(path)}: {leaf.dtype} != {expected_dt}"
                )
        np.testing.assert_allclose(np.asarray(st_int.TgC), 16.5, rtol=0.0, atol=0.0)

        # 4. 1-step heavy rain: ponded surface_water must stay positive and
        #    bit-identical between integer and float T_init.
        step_jit = jax.jit(
            lambda s, f: step_multilayer_land(s, f, cfg, 1.0, 3600.0)
        )
        out_int, _, _ = step_jit(st_int, rain)
        out_flt, _, _ = step_jit(st_flt, rain)
        assert float(out_int.surface_water[0]) > 0.0
        np.testing.assert_array_equal(
            np.asarray(out_int.surface_water),
            np.asarray(out_flt.surface_water),
        )

        # 5. 1-step cold snowfall: fractional snow_depth must not truncate.
        st_cold_int = init_multilayer_land_state(1, cfg, T_init=265, TgC_init=-8.15)
        st_cold_flt = init_multilayer_land_state(1, cfg, T_init=265.0, TgC_init=-8.15)
        snow_f = constant_land_forcing(
            1, T_lowest=265.0, precip_total=3.0e-4, sw_down=0.0, lw_down=200.0
        )._replace(precip_snow=jnp.full((1,), 3.0e-4))
        out_ci, _, _ = step_jit(st_cold_int, snow_f)
        out_cf, _, _ = step_jit(st_cold_flt, snow_f)
        swe = float(out_ci.snow_depth[0])
        assert swe > 0.0 and swe != float(int(swe))
        np.testing.assert_array_equal(
            np.asarray(out_ci.snow_depth),
            np.asarray(out_cf.snow_depth),
        )
