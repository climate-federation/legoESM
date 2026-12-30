"""Tests for the moisture budget tracker.

Validates:
- Column water computation is physically correct
- The CLOSURE residual E − P − dW/dt is ~0 for a conserving system
- Precipitation is correctly converted to mm/day
- Evaporation (from lhflx) is correctly converted to mm/day
- A synthetic vapor sink is DETECTED (positive residual) — the
  non-vacuous tripwire self-test; the pre-2026-07-22 residual
  (dW/dt + P, no E) provably could not see it
- Flush/clear works for long-run memory management
"""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from legoesm import constants
from legoesm.diagnostics.energy_budget import MoistureBudgetTracker


def _evap_for_mm_day(shape, evap_mm_day):
    """Surface water flux [kg/m²/s] for an evaporation of evap_mm_day."""
    return jnp.full(shape, evap_mm_day / 86400.0)


class TestMoistureBudgetTracker:

    def _make_tracker_with_data(self):
        """Create tracker and feed it 3 time steps of synthetic data.

        Drying step balanced by precip with E = 0 — a closed sequence.
        """
        tracker = MoistureBudgetTracker()
        nlev = 5
        dsigma = jnp.full(nlev, 0.2)
        no_evap = jnp.zeros((6, 4, 4))

        # Step 1: t=0s
        q_v_1 = jnp.full((6, 4, 4, nlev), 0.01)   # 10 g/kg
        p_s_1 = jnp.full((6, 4, 4), 100000.0)       # 1000 hPa
        precip_1 = jnp.zeros((6, 4, 4))              # no precip
        tracker.update(q_v_1, p_s_1, dsigma, precip_1, evap=no_evap,
                       elapsed_seconds=0.0)

        # Step 2: t=86400s (1 day), slightly drier
        q_v_2 = jnp.full((6, 4, 4, nlev), 0.009)   # 9 g/kg
        p_s_2 = jnp.full((6, 4, 4), 100000.0)
        # Precip rate that accounts for the moisture loss
        # dW = (0.009 - 0.01) * 100000 * 1.0 / 9.81 = -101.94 kg/m²
        # over 86400s → loss rate = -1.18e-3 kg/m²/s
        precip_2 = jnp.full((6, 4, 4), 1.18e-3)     # matching precip
        tracker.update(q_v_2, p_s_2, dsigma, precip_2, evap=no_evap,
                       elapsed_seconds=86400.0)

        # Step 3: t=172800s (2 days)
        q_v_3 = jnp.full((6, 4, 4, nlev), 0.009)
        precip_3 = jnp.zeros((6, 4, 4))
        tracker.update(q_v_3, p_s_2, dsigma, precip_3, evap=no_evap,
                       elapsed_seconds=172800.0)

        return tracker

    def test_column_water_physical(self):
        """Column water = (1/g) * sum(q * p_s * dsigma)."""
        tracker = MoistureBudgetTracker()
        nlev = 5
        dsigma = jnp.full(nlev, 0.2)
        q_v = jnp.full((6, 4, 4, nlev), 0.01)
        p_s = jnp.full((6, 4, 4), 100000.0)
        precip = jnp.zeros((6, 4, 4))

        budget = tracker.update(q_v, p_s, dsigma, precip,
                                evap=jnp.zeros((6, 4, 4)), elapsed_seconds=0.0)

        # Expected: W = q * p_s * sum(dsigma) / g = 0.01 * 100000 * 1.0 / g
        expected_W = 0.01 * 100000.0 / constants.g
        np.testing.assert_allclose(budget.column_water, expected_W, rtol=1e-4)

    def test_precip_in_mm_per_day(self):
        """Precipitation rate is correctly converted to mm/day."""
        tracker = MoistureBudgetTracker()
        nlev = 3
        dsigma = jnp.full(nlev, 1.0/nlev)
        q_v = jnp.full((2, 2, nlev), 0.01)
        p_s = jnp.full((2, 2), 100000.0)

        # 1 mm/day = 1 kg/m²/day = 1/86400 kg/m²/s ≈ 1.157e-5
        precip = jnp.full((2, 2), 1.0 / 86400.0)  # 1 mm/day

        budget = tracker.update(q_v, p_s, dsigma, precip,
                                evap=jnp.zeros((2, 2)), elapsed_seconds=0.0)
        np.testing.assert_allclose(budget.precip_rate, 1.0, rtol=1e-4)

    def test_evap_in_mm_per_day(self):
        """The water flux [kg/m²/s] is reported as evaporation in mm/day."""
        tracker = MoistureBudgetTracker()
        nlev = 3
        dsigma = jnp.full(nlev, 1.0/nlev)
        q_v = jnp.full((2, 2, nlev), 0.01)
        p_s = jnp.full((2, 2), 100000.0)
        precip = jnp.zeros((2, 2))

        budget = tracker.update(q_v, p_s, dsigma, precip,
                                evap=_evap_for_mm_day((2, 2), 2.5), elapsed_seconds=0.0)
        np.testing.assert_allclose(budget.evap_rate, 2.5, rtol=1e-6)

    def test_tendency_computed(self):
        """dW/dt is computed from successive column water values."""
        tracker = self._make_tracker_with_data()

        # After 3 updates, we should have 3 entries
        assert len(tracker.times) == 3
        assert len(tracker.dW_dt) == 3
        # First dW/dt is NaN (no previous sample: no tendency is measured, and
        # a 0.0 would read as a closed budget), second negative (drying)
        assert np.isnan(tracker.dW_dt[0])
        assert np.isnan(tracker.residual[0])
        assert tracker.dW_dt[1] < 0.0  # q decreased

    def test_repeated_timestamp_is_nan_not_closed(self):
        """Two samples at the same time give no interval: NaN, not a 0.0 tendency."""
        tracker = MoistureBudgetTracker()
        dsigma = jnp.full(3, 1.0 / 3)
        p_s = jnp.full((2, 2), 100000.0)
        zero = jnp.zeros((2, 2))
        tracker.update(jnp.full((2, 2, 3), 0.01), p_s, dsigma, zero,
                       evap=zero, elapsed_seconds=3600.0)
        tracker.update(jnp.full((2, 2, 3), 0.009), p_s, dsigma, zero,
                       evap=zero, elapsed_seconds=3600.0)
        assert np.isnan(tracker.dW_dt[1])
        assert np.isnan(tracker.residual[1])
        # backward timestamp: same branch, same NaN
        tracker.update(jnp.full((2, 2, 3), 0.008), p_s, dsigma, zero,
                       evap=zero, elapsed_seconds=1800.0)
        assert np.isnan(tracker.dW_dt[2])
        assert np.isnan(tracker.residual[2])
        # a real interval afterwards measures a finite (drying) tendency again
        tracker.update(jnp.full((2, 2, 3), 0.007), p_s, dsigma, zero,
                       evap=zero, elapsed_seconds=5400.0)
        assert np.isfinite(tracker.dW_dt[3]) and tracker.dW_dt[3] < 0.0
        # the NaN branch still advances the stored sample: dt = 5400 - 1800
        np.testing.assert_allclose(
            tracker.dW_dt[3],
            (tracker.column_water[3] - tracker.column_water[2]) / 3600.0,
            rtol=1e-12)
        assert np.isfinite(tracker.residual[3])

    def test_summary_format(self):
        """Summary produces readable output."""
        tracker = self._make_tracker_with_data()
        s = tracker.summary()
        assert "Moisture Budget Summary" in s
        assert "CWV" in s
        assert "Precip" in s
        assert "Evap" in s
        assert "PASS" in s or "CHECK" in s

    def test_flush_clears_lists(self):
        """flush_to_lists returns data (incl. evap_rate) and clears state."""
        tracker = self._make_tracker_with_data()
        assert len(tracker.times) == 3

        data = tracker.flush_to_lists()
        assert len(data["times"]) == 3
        assert len(data["evap_rate"]) == 3
        assert len(tracker.times) == 0  # cleared

    def test_conserving_system_small_residual(self):
        """A closed system (E = P = dW/dt = 0) has ~0 residual."""
        tracker = MoistureBudgetTracker()
        nlev = 5
        dsigma = jnp.full(nlev, 0.2)
        p_s = jnp.full((4, 4), 100000.0)

        q_v = jnp.full((4, 4, nlev), 0.01)
        precip = jnp.zeros((4, 4))
        no_evap = jnp.zeros((4, 4))

        for i in range(5):
            tracker.update(q_v, p_s, dsigma, precip, evap=no_evap,
                           elapsed_seconds=float(i * 86400))

        res = np.array(tracker.residual[1:])
        np.testing.assert_allclose(res, 0.0, atol=1e-6)

    def test_evap_balances_precip_zero_residual(self):
        """Steady state with E = P = 2 mm/day closes: residual ~0."""
        tracker = MoistureBudgetTracker()
        nlev = 5
        dsigma = jnp.full(nlev, 0.2)
        p_s = jnp.full((4, 4), 100000.0)
        q_v = jnp.full((4, 4, nlev), 0.01)          # constant → dW/dt = 0
        precip = jnp.full((4, 4), 2.0 / 86400.0)    # 2 mm/day sink
        evap = _evap_for_mm_day((4, 4), 2.0)          # 2 mm/day source

        for i in range(4):
            tracker.update(q_v, p_s, dsigma, precip, evap=evap,
                           elapsed_seconds=float(i * 86400))

        res = np.array(tracker.residual[1:])
        np.testing.assert_allclose(res, 0.0, atol=1e-4)

    def test_synthetic_vapor_sink_detected(self):
        """Non-vacuous tripwire: a 1.4 mm/day hidden vapor sink shows as
        residual ≈ +1.4 (E enters, storage flat, no precip — the 2-yr AMIP
        pilot signature).  The pre-fix residual (dW/dt + P) is 0 on this
        exact sequence, i.e. provably blind to it."""
        tracker = MoistureBudgetTracker()
        nlev = 5
        dsigma = jnp.full(nlev, 0.2)
        p_s = jnp.full((4, 4), 100000.0)
        q_v = jnp.full((4, 4, nlev), 0.01)          # storage FLAT
        precip = jnp.zeros((4, 4))                   # no precip
        evap = _evap_for_mm_day((4, 4), 1.4)          # E = 1.4 mm/day in

        for i in range(4):
            tracker.update(q_v, p_s, dsigma, precip, evap=evap,
                           elapsed_seconds=float(i * 86400))

        res = np.array(tracker.residual[1:])
        np.testing.assert_allclose(res, 1.4, rtol=1e-4)
        # The OLD definition (dW/dt + P) evaluates to exactly 0 here —
        # assert that fact so the reason for the redefinition stays
        # machine-documented.
        old_style = np.array(tracker.dW_dt[1:]) * 86400.0 + np.array(
            tracker.precip_rate[1:])
        np.testing.assert_allclose(old_style, 0.0, atol=1e-6)


def test_a_dropped_baseline_reports_nan_not_a_gap_spanning_closure():
    """After a window that was not recorded, the next closure must not
    difference water across the gap against fluxes of the last window only."""
    dsigma = jnp.full(3, 1.0 / 3)
    p_s = jnp.full((2, 2), 100000.0)
    zero = jnp.zeros((2, 2))

    def run(drop):
        t = MoistureBudgetTracker()
        t.update(jnp.full((2, 2, 3), 0.010), p_s, dsigma, zero, evap=zero,
                 elapsed_seconds=0.0)
        # day 1 window skipped; water fell by 1 g/kg meanwhile
        if drop:
            t.drop_baseline()
        t.update(jnp.full((2, 2, 3), 0.009), p_s, dsigma, zero, evap=zero,
                 elapsed_seconds=2 * 86400.0)
        return t.residual[-1]

    assert np.isfinite(run(drop=False))   # the spurious gap-spanning number
    assert np.isnan(run(drop=True))


def test_vapour_that_becomes_cloud_is_no_leak():
    """1 g/kg of vapour condenses and stays in the air: no evaporation, no rain,
    and with all water counted no residual.  Vapour alone reports the cloud's
    mass as created or lost water, which is what this guards against."""
    dsigma, p_s, zero = jnp.full(3, 1.0 / 3), jnp.full((2, 2), 1.0e5), jnp.zeros((2, 2))
    q = lambda x: jnp.full((2, 2, 3), x)

    def run(*condensate):
        t = MoistureBudgetTracker()
        for day, (qv, qc) in enumerate(zip((0.010, 0.009), condensate)):
            t.update(q(qv), p_s, dsigma, zero, evap=zero,
                     elapsed_seconds=day * 86400.0, condensate=qc)
        return t

    t = run(q(0.002), q(0.003))
    assert abs(t.residual[-1]) < 1e-3                 # fp32 store of 100 kg/m2
    assert run(None, None).residual[-1] == pytest.approx(
        0.001 * 1.0e5 / constants.g, rel=1e-3)        # vapour alone: 10 mm/day
    # the reported column water stays the vapour
    assert t.column_water[-1] == pytest.approx(0.009 * 1.0e5 / constants.g, rel=1e-6)
