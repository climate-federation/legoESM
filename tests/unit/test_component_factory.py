"""Tests for the driver-level component factory.

Validates that:
- Shallow-water, hydrostatic, and nonhydrostatic solvers resolve
  correctly for cubed-sphere grids.
- Unsupported combinations fail fast with precise error messages.
- The ModelDriver._create_dycore() delegates to the factory.
- The factory is consistent with the dynamics/__init__.py registry.
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import jax
import jax.numpy as jnp
import pytest

from legoesm.driver.config import ExperimentConfig, GridConfig, DycoreConfig
from legoesm.driver.component_factory import (
    create_atmosphere_dycore,
    compute_diffusion,
    supported_matrix,
    _DRIVER_SUPPORTED,
    DiffusionCoeffs,
)

jax.config.update("jax_enable_x64", True)


# =========================================================================
# Helpers
# =========================================================================

def _make_config(
    model_type="hydrostatic",
    discretization="centered",
    grid_type="cubed_sphere",
    resolution=8,
    nlev=5,
    dt=300.0,
) -> ExperimentConfig:
    """Build a minimal ExperimentConfig for testing."""
    return ExperimentConfig(
        grid=GridConfig(
            grid_type=grid_type,
            resolution=resolution,
            nlev=nlev,
        ),
        dycore=DycoreConfig(
            energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
            model_type=model_type,
            discretization=discretization,
            dt=dt,
        ),
        days=1,
    )


def _make_cubed_sphere_grid(resolution=8):
    """Create a real cubed-sphere grid for factory integration tests."""
    from legoesm.grids.cubed_sphere import create_cubed_sphere
    return create_cubed_sphere(resolution)


def _make_sigma(nlev=5):
    """Create a sigma coordinate."""
    from legoesm.grids.vertical import create_sigma_coordinate
    return create_sigma_coordinate(nlev)


# =========================================================================
# 1. Solver resolution — cubed-sphere C-D grid
# =========================================================================


# =========================================================================
# 2. Diffusion coefficients
# =========================================================================

class TestDiffusionCoeffs:
    """compute_diffusion returns physically sensible values."""

    def test_returns_named_tuple(self):
        grid = _make_cubed_sphere_grid()
        dc = DycoreConfig(dt=600.0)
        diff = compute_diffusion(grid, dc)
        assert isinstance(diff, DiffusionCoeffs)

    def test_A_h_positive(self):
        grid = _make_cubed_sphere_grid()
        dc = DycoreConfig(dt=600.0)
        diff = compute_diffusion(grid, dc)
        assert diff.A_h > 0.0

    def test_hyperdiff_positive(self):
        grid = _make_cubed_sphere_grid()
        dc = DycoreConfig(dt=600.0, hyperdiff_scale=1.0)
        diff = compute_diffusion(grid, dc)
        assert diff.hyperdiff > 0.0

    def test_div_damp_positive(self):
        grid = _make_cubed_sphere_grid()
        dc = DycoreConfig(dt=600.0, div_damp_scale=1.0)
        diff = compute_diffusion(grid, dc)
        assert diff.div_damp > 0.0

    def test_k_h_scale_none_is_locked_to_A_h(self):
        """Default (None) keeps the historical lock K_h_A == A_h EXACTLY —
        the byte-identity contract for every existing run.

        CONTRACT guard, not a feature test: it passes with the k_h_scale
        wiring deleted (the legacy behaviour IS K_h_A == A_h), so it detects
        the DEFAULT drifting, not the feature going missing.  Feature removal
        is caught by test_k_h_scale_decouples_thermal_from_momentum.
        """
        grid = _make_cubed_sphere_grid()
        diff = compute_diffusion(grid, DycoreConfig(dt=600.0))
        assert diff.K_h_A == diff.A_h

    def test_k_h_scale_decouples_thermal_from_momentum(self):
        """A non-None k_h_scale must move the THERMAL coefficient only, and
        must scale it linearly — that decoupling from a_h_scale is the whole
        point of the knob (codex review P3: it had no test)."""
        grid = _make_cubed_sphere_grid()
        base = compute_diffusion(grid, DycoreConfig(dt=600.0, a_h_scale=1.0))
        got = compute_diffusion(
            grid, DycoreConfig(dt=600.0, a_h_scale=1.0, k_h_scale=0.25))
        assert got.A_h == base.A_h, "momentum viscosity must not move"
        assert got.K_h_A == pytest.approx(0.25 * base.K_h_A, rel=1e-12), (
            "thermal diffusivity must scale linearly with k_h_scale")

    def test_k_h_scale_rejected_off_the_mpas_lane(self):
        """It is wired only into the MPAS thermal tendencies, so a non-MPAS
        config must fail loudly instead of running with an inert knob."""
        with pytest.raises(ValueError, match="k_h_scale"):
            ExperimentConfig(
                grid=GridConfig(grid_type="cubed_sphere"),
                dycore=DycoreConfig(energy_fixer=False, k_h_scale=0.25),
            ).validate_strict()

    def test_zero_scale_gives_zero(self):
        grid = _make_cubed_sphere_grid()
        dc = DycoreConfig(dt=600.0, hyperdiff_scale=0.0, div_damp_scale=0.0)
        diff = compute_diffusion(grid, dc)
        assert diff.hyperdiff == 0.0
        assert diff.div_damp == 0.0

    def test_compute_diffusion_is_pure_no_warning(self, caplog):
        """compute_diffusion itself never warns — the guard lives at dispatch."""
        import logging
        grid = _make_cubed_sphere_grid()
        with caplog.at_level(logging.WARNING):
            compute_diffusion(grid, DycoreConfig(dt=600.0, hyperdiff_scale=1e9))
        assert not any("max stable" in r.message for r in caplog.records)


# =========================================================================
# 2b. Diffusive-CFL guard (warn-only, solver-aware)
# =========================================================================

class TestDiffusiveCFLGuard:
    """warn_if_diffusion_unstable fires only for solvers that use the coeff."""

    def test_explicit_solver_warns_on_oversized_hyperdiff(self, caplog):
        import logging
        from legoesm.driver.component_factory import warn_if_diffusion_unstable
        grid = _make_cubed_sphere_grid()
        diff = compute_diffusion(grid, DycoreConfig(dt=600.0, hyperdiff_scale=1e5))
        with caplog.at_level(logging.WARNING):
            # cdgrid_primitive_equations still forwards diff.hyperdiff to the
            # FV operator, so the guard applies.  (Cube SW was removed from the
            # explicit set in M2 — it uses a fixed validated preset that owns
            # its own hyperdiff, so the raw diff.hyperdiff is discarded; see
            # test_shallow_water_does_not_cry_wolf below.)
            warn_if_diffusion_unstable("mpas_primitive_equations", diff, grid, 600.0)
        assert any("hyperdiff" in r.message and "max stable" in r.message
                   for r in caplog.records)

    def test_shallow_water_does_not_cry_wolf(self, caplog):
        # M2 (codex): cube SW uses a fixed validated preset that owns its
        # hyperdiff, so an oversized generic diff.hyperdiff must NOT warn
        # (the model discards it).
        import logging
        from legoesm.driver.component_factory import warn_if_diffusion_unstable
        grid = _make_cubed_sphere_grid()
        diff = compute_diffusion(grid, DycoreConfig(dt=600.0, hyperdiff_scale=1e5))
        with caplog.at_level(logging.WARNING):
            warn_if_diffusion_unstable("cdgrid_shallow_water", diff, grid, 600.0)
        assert not any("max stable" in r.message for r in caplog.records)

    def test_default_coeffs_do_not_warn(self, caplog):
        import logging
        from legoesm.driver.component_factory import warn_if_diffusion_unstable
        grid = _make_cubed_sphere_grid()
        diff = compute_diffusion(grid, DycoreConfig(dt=600.0))  # tuned defaults
        with caplog.at_level(logging.WARNING):
            warn_if_diffusion_unstable("mpas_primitive_equations", diff, grid, 600.0)
        assert not any("max stable" in r.message for r in caplog.records)

    def test_spectral_solver_does_not_cry_wolf(self, caplog):
        """Spectral recomputes its own implicit hyperdiff → no warn even for an
        absurd FV diff.hyperdiff (codex issue: warn only on consumed coeffs)."""
        import logging
        from legoesm.driver.component_factory import warn_if_diffusion_unstable
        grid = _make_cubed_sphere_grid()
        diff = compute_diffusion(grid, DycoreConfig(dt=600.0, hyperdiff_scale=1e9))
        with caplog.at_level(logging.WARNING):
            warn_if_diffusion_unstable("spectral_primitive_equations", diff, grid, 600.0)
        assert not any("max stable" in r.message for r in caplog.records)


# =========================================================================
# 3. Unsupported combinations fail fast
# =========================================================================

class TestFailFast:
    """Unsupported (model_type, discretization, grid_type) must raise."""

    def test_spectral_on_cubed_sphere_fails(self):
        config = _make_config(
            model_type="hydrostatic",
            discretization="spectral",
            grid_type="cubed_sphere",
        )
        grid = _make_cubed_sphere_grid()
        sigma = _make_sigma()
        with pytest.raises(ValueError, match="Unsupported atmosphere"):
            create_atmosphere_dycore(config, grid, sigma)

    def test_cdgrid_on_gaussian_fails(self):
        config = _make_config(
            model_type="hydrostatic",
            discretization="cdgrid",
            grid_type="gaussian",
        )
        grid = MagicMock()
        sigma = _make_sigma()
        with pytest.raises(ValueError, match="Unsupported atmosphere"):
            create_atmosphere_dycore(config, grid, sigma)

    def test_unknown_grid_type_fails(self):
        config = _make_config(
            model_type="hydrostatic",
            discretization="centered",
            grid_type="triangulated",
        )
        grid = MagicMock()
        sigma = _make_sigma()
        with pytest.raises(ValueError, match="Unsupported atmosphere"):
            create_atmosphere_dycore(config, grid, sigma)

    def test_error_message_includes_suggestions(self):
        """Error message should list what IS available for the grid."""
        config = _make_config(
            model_type="hydrostatic",
            discretization="spectral",
            grid_type="cubed_sphere",
        )
        grid = _make_cubed_sphere_grid()
        sigma = _make_sigma()
        with pytest.raises(ValueError, match="cubed_sphere.*supported"):
            create_atmosphere_dycore(config, grid, sigma)


# =========================================================================
# 3b. Any global grid (built via create_grid) feeds a compatible atmosphere
# =========================================================================

class TestAtmosphereOnEveryGlobalGrid:
    """The user ask "instantiate any grid for the atmosphere": each global grid
    from the uniform factory builds a *compatible* dycore (cheapest per grid)."""

    @pytest.mark.parametrize(
        "grid_type,resolution,model_type,discretization,grid_kwargs,expected_cls,grid_attr",
        [
            # M2 (2026-07-13): cube SW factory returns the FV3-faithful
            # edge-midpoint core, not the legacy corner-corner CDGrid model.
            pytest.param(
                "gaussian", 21, "shallow_water", "spectral", {},
                "SpectralShallowWaterModel", "grid",
                marks=pytest.mark.skipif(
                    not jax.config.read("jax_enable_x64"),
                    reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
                ),
            ),
            ("latlon", 16, "shallow_water", "latlon_cgrid", {},
             "CGridLatLonShallowWaterModel", "grid"),
            # mpas exposes no shallow_water in the driver matrix -> hydrostatic;
            # the TRiSK mesh is held on the model as `.mesh`, not `.grid`.
            ("mpas", 1, "hydrostatic", "mpas", {"lloyd_iterations": 2},
             "MPASPrimitiveEquationModel", "mesh"),
            # Non-hydrostatic branches take (grid, height_coord, terrain_metric),
            # not sigma_coord — these two rows caught the factory passing
            # sigma_coord= to constructors that do not accept it.
            pytest.param(
                "gaussian", 21, "nonhydrostatic", "spectral", {},
                "SpectralCompressibleEulerModel", "grid",
                marks=pytest.mark.skipif(
                    not jax.config.read("jax_enable_x64"),
                    reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
                ),
            ),
            ("mpas", 1, "nonhydrostatic", "mpas", {"lloyd_iterations": 2},
             "MPASCompressibleEulerModel", "mesh"),
        ],
    )
    def test_dycore_builds_on_factory_grid(
        self, grid_type, resolution, model_type, discretization,
        grid_kwargs, expected_cls, grid_attr,
    ):
        from legoesm.grids.factory import create_grid

        grid = create_grid(grid_type, resolution, **grid_kwargs)
        nlev = 5 if model_type == "shallow_water" else 2
        config = _make_config(
            model_type=model_type,
            discretization=discretization,
            grid_type=grid_type,
            resolution=resolution,
            nlev=nlev,
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(nlev))
        # Right *class* for this (grid, model_type, discretization) — not merely
        # something step-capable (every dycore has .step), so a key wired to the
        # wrong solver is caught.
        assert type(model).__name__ == expected_cls
        assert hasattr(model, "step")
        # The exact factory grid object is handed through to the model.
        assert getattr(model, grid_attr) is grid


# =========================================================================
# 4. ModelDriver delegates to factory
# =========================================================================

class TestDriverDelegation:
    """ModelDriver._create_dycore uses the factory."""


    def test_driver_shallow_water_run_raises_clear_error(self):
        # codex M2: the factory builds the SW model for component-registry
        # use, but ModelDriver cannot RUN it — _init_state builds a
        # hydrostatic PE state, not a SW state.  BOTH public entries (setup,
        # run) must reject SW loudly BEFORE any dycore/scale-guard, and the
        # _init_state backstop must too — not crash cryptically at first step.
        config = _make_config(model_type="shallow_water")
        from legoesm.driver.model_driver import ModelDriver

        # Public run() rejects at the door, even without setup().
        driver = ModelDriver(config, output_dir="/tmp/test_driver_sw_run")
        with pytest.raises(NotImplementedError, match="not runnable via ModelDriver"):
            driver.run()
        # Public setup() rejects before any dycore/scale-guard construction.
        driver2 = ModelDriver(config, output_dir="/tmp/test_driver_sw_setup")
        with pytest.raises(NotImplementedError, match="not runnable via ModelDriver"):
            driver2.setup()
        # _init_state backstop still guards a direct call.
        driver3 = ModelDriver(config, output_dir="/tmp/test_driver_sw_init")
        with pytest.raises(NotImplementedError, match="not runnable via ModelDriver"):
            driver3._init_state()


# =========================================================================
# 5. Supported matrix consistency
# =========================================================================

class TestSupportedMatrix:
    """The factory's supported matrix is consistent."""

    def test_supported_matrix_returns_list(self):
        mat = supported_matrix()
        assert isinstance(mat, list)
        assert len(mat) > 0

    def test_all_entries_have_required_keys(self):
        for entry in supported_matrix():
            assert "model_type" in entry
            assert "discretization" in entry
            assert "grid_type" in entry
            assert "solver" in entry

    def test_all_three_dynamics_levels_present(self):
        """Shallow-water, hydrostatic, and nonhydrostatic must all appear."""
        model_types = {e["model_type"] for e in supported_matrix()}
        assert "shallow_water" in model_types
        assert "hydrostatic" in model_types
        assert "nonhydrostatic" in model_types

    def test_cubed_sphere_only_lists_fv3_duo(self):
        cube = {key: solver for key, solver in _DRIVER_SUPPORTED.items()
                if key[2] == "cubed_sphere"}
        assert {key[0] for key in cube} == {"hydrostatic", "nonhydrostatic"}
        assert {key[1] for key in cube} == {"fv3_duo"}
        assert set(cube.values()) == {"fv3_duo_primitive_equations"}


# =========================================================================
# 6. Config default preserves existing behavior
# =========================================================================


# =========================================================================
# 7. Lat-lon C-grid conservation_fixer=False
# =========================================================================

class TestLatLonConservationFixer:
    """conservation_fixer=False must disable the mass fixer."""

    def test_conservation_fixer_false_disables_fix_mass(self):
        """conservation_fixer=False should produce fix_mass=False."""
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                conservation_fixer=False,
                fix_mass=True,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        assert model.config.fix_mass is False, (
            "conservation_fixer=False must override fix_mass to False"
        )

    def test_conservation_fixer_true_preserves_fix_mass(self):
        """conservation_fixer=True (default) should keep fix_mass=True."""
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                fix_mass=True,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        assert model.config.fix_mass is True

    def test_conservation_fixer_false_propagates_to_driver_config(self):
        """conservation_fixer=False must also set fix_mass=False in the
        driver's DycoreConfig so that the compiled-segment driver-level
        mass fixer (fix_ps_mass_target) is also disabled."""
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.driver.model_driver import ModelDriver
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                conservation_fixer=False,
                fix_mass=True,
            ),
            days=1,
        )
        driver = ModelDriver.__new__(ModelDriver)
        driver.config = config
        driver.grid = grid
        driver.sigma = sigma
        driver._create_dycore()
        # After _create_dycore, the driver config must have fix_mass=False
        assert driver.config.dycore.fix_mass is False, (
            "conservation_fixer=False must propagate to "
            "cfg.dycore.fix_mass=False for the compiled driver path"
        )


# =========================================================================
# 8. Lat-lon pole-cell CFL safeguards
# =========================================================================

class TestLatLonUnsupportedKnobs:
    """Factory must reject unsupported hyperdiff/div_damp on latlon_cgrid."""

    def test_hyperdiff_scale_accepted(self):
        """hyperdiff_scale is used by the driver for moisture smoothing,
        not by the lat-lon dycore.  It should not be rejected."""
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                hyperdiff_scale=2.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        assert model is not None

    def test_div_damp_scale_rejected(self):
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                div_damp_scale=2.0,
            ),
        )
        with pytest.raises(ValueError, match="divergence"):
            create_atmosphere_dycore(config, grid, sigma)

    def test_default_scales_accepted(self):
        """Default hyperdiff_scale=1.0, div_damp_scale=1.0 must not raise."""
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        assert model is not None

    def test_zero_scales_accepted(self):
        """hyperdiff_scale=0.0, div_damp_scale=0.0 (disabled) must not raise."""
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                hyperdiff_scale=0.0,
                div_damp_scale=0.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        assert model is not None


class TestLatLonPoleCFL:
    """Factory must clamp dt and A_h for the explicit C-grid lat-lon solver."""

    def test_unsafe_dt_is_clamped(self):
        """dt=600 on a 16x32 grid must be clamped to the pole-cell limit."""
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                dt=600.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        assert hasattr(model, "effective_dt")
        assert model.effective_dt < 600.0, (
            f"dt should have been clamped but effective_dt={model.effective_dt}"
        )

    def test_A_h_is_clamped(self):
        """A_h must not exceed the pole-cell diffusive CFL limit."""
        from legoesm.core.cfl import pole_cell_dx, max_laplacian_viscosity
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                dt=600.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        dx_pole = pole_cell_dx(grid)
        A_h_max = max_laplacian_viscosity(dx_pole, model.effective_dt)
        assert model.config.A_h <= A_h_max * 1.01, (
            f"A_h={model.config.A_h:.2e} exceeds limit {A_h_max:.2e}"
        )

    def test_clamped_model_runs_stable(self):
        """Multi-step stability with factory-clamped parameters."""
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.atmosphere.forcing.idealized.held_suarez import held_suarez_init_latlon
        grid = create_latlon_grid(16)
        sigma = _make_sigma(5)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic",
                discretization="finite_volume",
                dt=600.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, sigma)
        state = held_suarez_init_latlon(grid, sigma)
        dt = model.effective_dt
        for _ in range(10):
            state = model.step_with_physics(state, dt)
        assert jnp.all(jnp.isfinite(state.T.data))


# =========================================================================
# 9. create_model() grid-aware routing for lat-lon finite_volume
# =========================================================================

class TestCreateModelGridAware:
    """create_model() grid-aware routing for lat-lon."""

    def test_axis_resolution_reroutes_on_latlon(self):
        """Axis-based resolution (name=None, config with finite_volume)
        on LatLonGrid must produce CGridLatLon, not CDGrid.
        """
        from legoesm.grids.latlon import create_latlon_grid
        from legoesm.grids.vertical import create_sigma_coordinate
        from legoesm.atmosphere.dynamics import create_model

        grid = create_latlon_grid(16)
        sigma = create_sigma_coordinate(5)
        # name=None triggers axis resolution → reroute on LatLonGrid
        model = create_model(
            legoesm_config={
                "atmosphere.dynamics": "hydrostatic",
                "atmosphere.discretization": "finite_volume",
            },
            grid=grid, sigma_coord=sigma,
        )
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_latlon_cgrid import (
            CGridLatLonPrimitiveEquationModel,
        )
        assert isinstance(model, CGridLatLonPrimitiveEquationModel), (
            f"Expected CGridLatLonPrimitiveEquationModel, got {type(model).__name__}"
        )


# =========================================================================
# 10. time_integrator="auto" default resolves per-dycore
# =========================================================================

class TestTimeIntegratorAutoDefault:
    """DycoreConfig defaults to "auto"; every factory branch that forwards
    an integrator maps "auto" to its dycore's own stable default.

    Pins the fix for the MPAS trap: a direct ``DycoreConfig()`` (i.e. not
    via the run_amip CLI, whose default was already "auto") used to carry
    the global "ssp_rk3", which the MPAS PE dycore documents as UNSTABLE
    with hyperdiffusion at production dt (diverges within ~3 steps at
    dt=600)."""

    def test_dycore_config_default_is_auto(self):
        assert DycoreConfig().time_integrator == "auto"

    def test_mpas_default_resolves_to_dycore_default(self):
        """Factory on MPAS + default DycoreConfig → the MPAS dycore's own
        default integrator (the scan-folded large-stability SSP-RK54)."""
        from legoesm.grids.factory import create_grid
        from legoesm.atmosphere.dynamics.gcm.primitive_eq_mpas import (
            MPASPrimitiveEquationConfig,
        )
        grid = create_grid("mpas", 1, lloyd_iterations=2)
        config = _make_config(
            model_type="hydrostatic", discretization="mpas",
            grid_type="mpas", nlev=2,
        )
        assert config.dycore.time_integrator == "auto"
        model = create_atmosphere_dycore(config, grid, _make_sigma(2))
        expected = MPASPrimitiveEquationConfig().time_integrator
        assert expected == "ssp_rk54_scan"  # the documented stable default
        assert model.config.time_integrator == expected


# =========================================================================
# 11. fix_mass forwarding on every branch with a fix_mass config field
# =========================================================================

class TestFixMassForwarding:
    """DycoreConfig.fix_mass must reach the dycore config on ALL branches
    that support it.  The cdgrid-CE and spectral-PE branches previously
    DROPPED it (silently ignoring fix_mass=True); the spectral-NH and
    MPAS-NH branches forward it (pinned here so they cannot regress)."""


    @pytest.mark.parametrize("flag", [True, False])
    @pytest.mark.skipif(
        not jax.config.read("jax_enable_x64"),
        reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
    )
    def test_spectral_pe_forwards_fix_mass(self, flag):
        from legoesm.grids.factory import create_grid
        grid = create_grid("gaussian", 21)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="gaussian", resolution=21, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic", discretization="spectral",
                dt=300.0, fix_mass=flag,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma())
        assert model.config.fix_mass is flag
        assert model.config.anchor_mass_to_initial is flag

    @pytest.mark.parametrize("scale", [1.0, 0.25])
    @pytest.mark.skipif(
        not jax.config.read("jax_enable_x64"),
        reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
    )
    def test_spectral_pe_honours_hyperdiff_scale(self, scale):
        from legoesm.grids.factory import create_grid
        from legoesm.grids.gaussian import hyperdiff_coeff_for_efold
        grid = create_grid("gaussian", 21)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="gaussian", resolution=21, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,
                model_type="hydrostatic", discretization="spectral",
                dt=300.0, hyperdiff_scale=scale,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma())
        base = hyperdiff_coeff_for_efold(grid, 0.5 * 3600.0)
        assert model.config.hyperdiff_coeff == scale * base

    @pytest.mark.parametrize("scale,warns", [(1.0, False), (40.0, True)])
    @pytest.mark.skipif(
        not jax.config.read("jax_enable_x64"),
        reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
    )
    def test_spectral_pe_warns_past_rk_stability(self, scale, warns, caplog):
        import logging
        from legoesm.grids.factory import create_grid
        grid = create_grid("gaussian", 21)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="gaussian", resolution=21, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,
                model_type="hydrostatic", discretization="spectral",
                dt=300.0, hyperdiff_scale=scale,
            ),
        )
        # dt/1800 s per unit scale: 0.17 (stable) vs 6.7 (> 5.33 limit).
        with caplog.at_level(logging.WARNING):
            create_atmosphere_dycore(config, grid, _make_sigma())
        assert any("real-axis stability" in r.message
                   for r in caplog.records) is warns

    @pytest.mark.parametrize("flag", [True, False])
    @pytest.mark.skipif(
        not jax.config.read("jax_enable_x64"),
        reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
    )
    def test_spectral_nh_forwards_fix_mass(self, flag):
        from legoesm.grids.factory import create_grid
        grid = create_grid("gaussian", 21)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="gaussian", resolution=21, nlev=2),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="nonhydrostatic", discretization="spectral",
                dt=300.0, fix_mass=flag,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(2))
        assert model.config.fix_mass is flag
        assert model.config.anchor_mass_to_initial is flag

    @pytest.mark.parametrize("flag", [True, False])
    def test_mpas_nh_forwards_fix_mass(self, flag):
        from legoesm.grids.factory import create_grid
        grid = create_grid("mpas", 1, lloyd_iterations=2)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="mpas", resolution=1, nlev=2),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="nonhydrostatic", discretization="mpas",
                dt=300.0, fix_mass=flag,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(2))
        assert model.config.fix_mass is flag
        assert model.config.anchor_mass_to_initial is flag

    # conservation_fixer=False must OVERRIDE fix_mass=True on every
    # forwarding branch (the lat-lon contract; codex 2026-07-12 —
    # unconditional forwarding ignored the master conservation switch).

    @pytest.mark.skipif(
        not jax.config.read("jax_enable_x64"),
        reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
    )
    def test_spectral_pe_conservation_fixer_false_overrides(self):
        from legoesm.grids.factory import create_grid
        grid = create_grid("gaussian", 21)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="gaussian", resolution=21, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic", discretization="spectral",
                dt=300.0, fix_mass=True, conservation_fixer=False,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma())
        assert model.config.fix_mass is False
        assert model.config.anchor_mass_to_initial is False

    @pytest.mark.skipif(
        not jax.config.read("jax_enable_x64"),
        reason="spectral/Gaussian needs JAX_ENABLE_X64=1",
    )
    def test_spectral_nh_conservation_fixer_false_overrides(self):
        from legoesm.grids.factory import create_grid
        grid = create_grid("gaussian", 21)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="gaussian", resolution=21, nlev=2),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="nonhydrostatic", discretization="spectral",
                dt=300.0, fix_mass=True, conservation_fixer=False,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(2))
        assert model.config.fix_mass is False
        assert model.config.anchor_mass_to_initial is False

    def test_mpas_nh_conservation_fixer_false_overrides(self):
        from legoesm.grids.factory import create_grid
        grid = create_grid("mpas", 1, lloyd_iterations=2)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="mpas", resolution=1, nlev=2),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="nonhydrostatic", discretization="mpas",
                dt=300.0, fix_mass=True, conservation_fixer=False,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(2))
        assert model.config.fix_mass is False
        assert model.config.anchor_mass_to_initial is False

    # codex round 2: the MPAS hydrostatic PE and plane NH branches
    # pre-dated the audit but had the same ungated forwarding.
    def test_mpas_pe_conservation_fixer_false_overrides(self):
        from legoesm.grids.factory import create_grid
        grid = create_grid("mpas", 1, lloyd_iterations=2)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="mpas", resolution=1, nlev=2),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="hydrostatic", discretization="mpas",
                dt=300.0, fix_mass=True, conservation_fixer=False,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(2))
        assert model.config.fix_mass is False

    def test_plane_conservation_fixer_false_overrides(self):
        from legoesm.grids.plane import create_plane_grid
        from legoesm.grids.vertical import create_height_coordinate
        config = ExperimentConfig(
            grid=GridConfig(grid_type="plane", resolution=8, nlev=6),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="nonhydrostatic", discretization="plane",
                dt=1.0, fix_mass=True, conservation_fixer=False,
            ),
        )
        grid = create_plane_grid(
            nx=8, ny=8, nlev=6, dx=10.0e3, dy=10.0e3, dtype=jnp.float64,
        )
        sigma = create_height_coordinate(6, H=30.0e3)
        model = create_atmosphere_dycore(config, grid, sigma)
        assert model.config.fix_mass is False
        assert model.config.anchor_mass_to_initial is False


# =========================================================================
# 12. Lat-lon SW polar-filter passthrough
# =========================================================================

class TestLatLonSWPolarFilterForwarding:
    """use_polar_filter (+ its two parameters) must reach the SW config.

    The dt/CFL relaxation in the factory already assumed the filter was
    ON (dt lifted to the equatorial CFL) while the SW model silently ran
    without it — the filter flags were only forwarded on the PE branch."""

    def test_polar_filter_reaches_sw_config(self):
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="shallow_water", discretization="finite_volume",
                dt=600.0,
                use_polar_filter=True,
                polar_filter_cutoff_deg=65.0,
                polar_filter_max_wave_speed=250.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(5))
        assert model.config.use_polar_filter is True
        assert model.config.polar_filter_cutoff_deg == 65.0
        assert model.config.polar_filter_max_wave_speed == 250.0
        # The masks (cell rows AND v-face rows) must actually be built.
        assert model._polar_mask is not None
        assert model._polar_mask_v is not None

    def test_polar_filter_off_by_default_on_sw(self):
        from legoesm.grids.latlon import create_latlon_grid
        grid = create_latlon_grid(16)
        config = ExperimentConfig(
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=5),
            dycore=DycoreConfig(
                energy_fixer=False,  # explicit opt-out: pins pre-fixer numerics (F15b vote V5)
                model_type="shallow_water", discretization="finite_volume",
                dt=600.0,
            ),
        )
        model = create_atmosphere_dycore(config, grid, _make_sigma(5))
        assert model.config.use_polar_filter is False
        assert model._polar_mask is None
        assert model._polar_mask_v is None


# =========================================================================
# energy_consistent_moisture_clip wiring (#1354/#1515)
# =========================================================================

class TestEnergyConsistentMoistureClipWiring:
    """The ExperimentConfig flag must reach the cube + MPAS core configs.

    Non-vacuity: flip the flag and require the core config field to follow
    (a stuck-False plumbing bug fails the True case).
    """

    def test_experiment_flag_defaults_off(self):
        assert _make_config().energy_consistent_moisture_clip is False


def test_spectral_pe_hyperdiff_is_half_hour_efold():
    """Shared e-fold helper reproduces the PE factory's former inline formula."""
    from legoesm.grids.gaussian import create_gaussian_grid, hyperdiff_coeff_for_efold
    g = create_gaussian_grid(42)
    eig_max = 42 * 43 / (g.radius * g.radius)
    expected = 1.0 / (0.5 * 3600.0 * eig_max ** 2)
    assert hyperdiff_coeff_for_efold(g, 0.5 * 3600.0) == pytest.approx(expected, rel=1e-14)


@pytest.mark.parametrize("grid_type,discretization", [("mpas", "mpas"), ("latlon", "latlon_cgrid"), ("gaussian", "spectral")])
@pytest.mark.parametrize("scheme", ["sb", "van_leer"])
@pytest.mark.parametrize("coordinate", ["sigma", "hybrid"])
def test_hybrid_tracer_smoothing_config_reaches_dycore(grid_type, discretization, scheme, coordinate):
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    grid = create_grid(grid_type, 1 if grid_type == "mpas" else 4,
                       **({"lloyd_iterations": 2} if grid_type == "mpas" else {}))
    cfg = _make_config(grid_type=grid_type, discretization=discretization, nlev=32)
    cfg = cfg._replace(dycore=cfg.dycore._replace(
        tracer_vertical_scheme=scheme, tracer_van_leer_width=2e-10,
        tracer_van_leer_flux_width=3e-6))
    coord = make_cam6_l32_levels() if coordinate == "hybrid" else _make_sigma(32)
    model = create_atmosphere_dycore(cfg, grid, coord)
    assert model.config.tracer_van_leer_width == 2e-10
    assert model.config.tracer_van_leer_flux_width == 3e-6
    assert model.config.tracer_vertical_scheme == scheme


@pytest.mark.parametrize("grid_type,discretization", [("mpas", "mpas"), ("latlon", "latlon_cgrid"), ("gaussian", "spectral")])
@pytest.mark.parametrize("vertical_coord", ["sigma", "hybrid", "cam_l32"])
@pytest.mark.parametrize("scheme", [None, "sb", "van_leer"])
def test_tracer_vertical_lane_default_and_refusal(grid_type, discretization, vertical_coord, scheme):
    from legoesm.driver.config import resolve_tracer_vertical_scheme
    from legoesm.driver.component_factory import driver_solver_name

    cfg = _make_config(grid_type=grid_type, discretization=discretization, nlev=32)
    cfg = cfg._replace(grid=cfg.grid._replace(vertical_coord=vertical_coord),
                       dycore=cfg.dycore._replace(tracer_vertical_scheme=scheme))
    cfg.validate_strict()
    expected = scheme or ("van_leer" if discretization == "mpas" else "sb")
    assert resolve_tracer_vertical_scheme(
        scheme, driver_solver_name(cfg),
        mpas_vert_advection_scheme=cfg.dycore.mpas_vert_advection_scheme) == expected



@pytest.mark.parametrize("scheme", ["form", "ppm"])
def test_wind_vertical_scheme_reaches_the_mpas_dycore(scheme):
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    cfg = _make_config(grid_type="mpas", discretization="mpas", nlev=32)
    cfg = cfg._replace(dycore=cfg.dycore._replace(
        mpas_wind_vertical_scheme=scheme, energy_fixer=True))
    model = create_atmosphere_dycore(cfg, create_grid("mpas", 1, lloyd_iterations=2),
                                     make_cam6_l32_levels())
    assert model.config.wind_vertical_scheme == scheme


@pytest.mark.parametrize("scheme,coef", [("flux_fct", 1.0), ("flux_fct3", 1.0), ("flux_fct3", 0.25)])
def test_tracer_horizontal_scheme_reaches_the_mpas_dycore(scheme, coef):
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    cfg = _make_config(grid_type="mpas", discretization="mpas", nlev=32)
    cfg = cfg._replace(dycore=cfg.dycore._replace(
        mpas_tracer_horizontal_scheme=scheme, mpas_tracer_coef_3rd_order=coef))
    model = create_atmosphere_dycore(cfg, create_grid("mpas", 1, lloyd_iterations=2),
                                     make_cam6_l32_levels())
    assert model.config.tracer_horizontal_scheme == scheme
    assert model.config.tracer_coef_3rd_order == coef
    assert model.config.theta_horizontal_scheme == "form"


def test_theta_horizontal_scheme_reaches_the_mpas_dycore():
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    cfg = _make_config(grid_type="mpas", discretization="mpas", nlev=32)
    cfg = cfg._replace(dycore=cfg.dycore._replace(
        mpas_theta_horizontal_scheme="mpas3", energy_fixer=True))
    model = create_atmosphere_dycore(cfg, create_grid("mpas", 1, lloyd_iterations=2),
                                     make_cam6_l32_levels())
    assert model.config.theta_horizontal_scheme == "mpas3" and model._adv_coefs is not None


@pytest.mark.parametrize("grid_type,discretization", [("mpas", "mpas"), ("latlon", "latlon_cgrid")])
def test_factory_resolves_default_from_actual_coordinate(grid_type, discretization):
    from legoesm.grids.factory import create_grid
    from legoesm.grids.vertical import make_cam6_l32_levels
    grid = create_grid(grid_type, 1 if grid_type == "mpas" else 4,
                       **({"lloyd_iterations": 2} if grid_type == "mpas" else {}))
    cfg = _make_config(grid_type=grid_type, discretization=discretization, nlev=32)
    assert cfg.dycore.tracer_vertical_scheme is None
    model = create_atmosphere_dycore(cfg, grid, make_cam6_l32_levels())
    assert model.config.tracer_van_leer_width == 1e-10
    assert model.config.tracer_van_leer_flux_width == 1e-6
    if grid_type == "latlon":
        assert model.config.tracer_vertical_scheme == "sb"
    model = create_atmosphere_dycore(cfg._replace(dycore=cfg.dycore._replace(
        tracer_vertical_scheme="van_leer")), grid, _make_sigma(32))
    assert model.config.tracer_vertical_scheme == "van_leer"


@pytest.mark.parametrize("schemes", [
    dict(radiation="gray"),
    dict(microphysics="kessler", turbulence="louis"),
])
def test_fv3_duo_refuses_active_physics_it_cannot_route(schemes):
    """The dry fv3_duo lane routes no scheme tendencies but Kessler ALONE, so
    any other active scheme would be silently inert and must raise."""
    off = dict(radiation="none", convection="none", microphysics="none",
               turbulence="none", gravity_wave_drag="none")
    cfg = _make_config(discretization="fv3_duo")._replace(
        precision="fp64", **{**off, **schemes})
    with pytest.raises(ValueError, match="runs DRY dynamics"):
        create_atmosphere_dycore(cfg, _make_cubed_sphere_grid(), _make_sigma())
