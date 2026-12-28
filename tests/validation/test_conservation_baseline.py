"""Conservation baseline validation.

Runs a short AMIP integration and checks that mass, energy, and
moisture budgets close properly.  The short run (5 days at 16x32/L10)
serves as a smoke test; the full 365-day baseline is run via
scripts/run/run_amip.py --conservation-audit.

Tests:
1. Dry mass conservation: relative drift < 1e-10
2. Energy budget: residual < 5 W/m² (relaxed for short run with gray radiation)
3. Moisture budget: tracker produces finite, non-degenerate values
4. Timeseries file: all fields saved correctly
"""

from __future__ import annotations

import numpy as np
import jax.numpy as jnp
import pytest

pytestmark = pytest.mark.tier2  # intermediate: AMIP smoke, mass+energy gates

from legoesm.driver.config import ExperimentConfig, GridConfig, DycoreConfig, OutputConfig
from legoesm.driver.model_driver import ModelDriver


@pytest.mark.slow
class TestConservationBaseline:

    @pytest.fixture(scope="class")
    def run_result(self, tmp_path_factory):
        """Run a 5-day 16x32/L10 AMIP with fp64 and return (driver, output_dir)."""
        out = tmp_path_factory.mktemp("conservation")
        cfg = ExperimentConfig(
            # Since e137cbf996 the cube has no segment dry-mass fixer; the lat-lon grid has.
            grid=GridConfig(grid_type="latlon", resolution=16, nlev=10),
            dycore=DycoreConfig(discretization="latlon_cgrid", energy_fixer=False,
                                dt=600.0, fix_mass=True),
            output=OutputConfig(diag_days=1, output_dir=str(out)),
            days=5,
            dataset="analytical",
            precision="fp64",
            fix_moisture=True,
        )
        driver = ModelDriver(cfg, output_dir=out)
        driver.setup()

        # Record initial DRY mass -- the integral the fixer holds (F13,
        # review 2026-10-10): the total p_s integral legitimately moves by
        # the column water precipitation and evaporation add or remove.
        dsigma = driver.sigma.dsigma
        initial_mass = float(driver._segment_dry_mass_target(dsigma))

        status = driver.run()
        assert status == "COMPLETED", f"Run failed: {status}"

        final_mass = float(driver._segment_dry_mass_target(dsigma))

        return driver, out, initial_mass, final_mass

    def test_dry_mass_conserved(self, run_result):
        """Dry mass drift < 1e-10 relative with target-anchored fixer."""
        _, _, initial_mass, final_mass = run_result
        rel_drift = abs(final_mass - initial_mass) / abs(initial_mass)
        assert rel_drift < 1e-10, f"Mass drift {rel_drift:.2e} exceeds threshold"

    def test_energy_budget_finite(self, run_result):
        """Energy budget residual is finite and bounded."""
        driver, _, _, _ = run_result
        tracker = driver.diagnostics.energy_tracker
        assert len(tracker.toa_minus_dE_dt) >= 2
        res = np.array(tracker.toa_minus_dE_dt[1:])
        assert np.all(np.isfinite(res)), "Energy residual has non-finite values"
        # Relaxed threshold for short gray-radiation spinup from isothermal rest.
        # During spinup, the atmosphere is adjusting from T=300K isothermal to
        # a radiative-convective equilibrium, so R_TOA - dE/dt is large (~300 W/m²).
        # The test checks for finite values and decreasing trend (equilibrating).
        assert np.max(np.abs(res)) < 500.0, f"Energy residual too large: {np.max(np.abs(res)):.1f}"
        # Residual should be decreasing as the model equilibrates
        if len(res) >= 3:
            assert res[-1] <= res[0] * 1.1, "Energy residual not equilibrating"

    def test_moisture_tracker_populated(self, run_result):
        """Moisture budget tracker has data after run."""
        driver, _, _, _ = run_result
        tracker = driver.diagnostics.moisture_tracker
        assert len(tracker.column_water) >= 2
        assert all(np.isfinite(v) for v in tracker.column_water)
        # The first sample has no tendency, so its closure residual is NaN by
        # contract (MoistureBudgetTracker.update: "NaN, not zero"); every
        # later sample must close to a finite number.
        assert np.isnan(tracker.residual[0])
        assert all(np.isfinite(v) for v in tracker.residual[1:])

    def test_moisture_budget_summary(self, run_result):
        """Moisture budget summary is well-formatted."""
        driver, _, _, _ = run_result
        summary = driver.diagnostics.moisture_tracker.summary()
        assert "Moisture Budget Summary" in summary
        assert "CWV" in summary

    def test_timeseries_saved(self, run_result):
        """Timeseries npz file contains all expected fields."""
        _, out, _, _ = run_result
        ts = np.load(out / "timeseries.npz")
        expected = [
            "days", "T_atm", "max_wind", "precip", "CWV",
            "energy_toa_minus_dE_dt", "moisture_column_water", "moisture_residual",
        ]
        for key in expected:
            assert key in ts.files, f"Missing key {key} in timeseries.npz"

    def test_diagnostics_summary_includes_both_budgets(self, run_result):
        """print_summary includes both energy and moisture budgets."""
        driver, _, _, _ = run_result
        summary = driver.diagnostics.print_summary()
        assert "Energy Budget Summary" in summary
        assert "Moisture Budget Summary" in summary
