"""scripts/validate/tracer_dt_accel_smoke.py: per-level slope and heat sums."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "_accel_smoke", REPO / "scripts/validate/tracer_dt_accel_smoke.py")
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)


def test_level_stats_recovers_ratio_and_heat():
    rng = np.random.default_rng(0)
    n, nlev = 40, 4
    r = np.array([1.0, 2.0, 5.0, 20.0])
    T0 = rng.normal(5.0, 1.0, (n, nlev))
    d = rng.normal(0.0, 1e-3, (n, nlev))
    h0 = rng.uniform(10.0, 300.0, (n, nlev))
    area = rng.uniform(1.0, 3.0, n)
    wet = (rng.uniform(size=n) > 0.2).astype(float)
    on = T0 + r * d
    on[wet == 0] += 7.0                        # land cells must not count
    slope, dH_off, dH_on, tot_off, tot_on, pred = probe.level_stats(
        T0, T0 + d, on, h0, area, wet, r, 2.0)
    np.testing.assert_allclose(slope, r, rtol=1e-12)
    want_off = 2.0 * np.sum(area[:, None] * h0 * wet[:, None] * d, axis=0)
    np.testing.assert_allclose(dH_off, want_off, rtol=1e-12)
    np.testing.assert_allclose(dH_on, r * want_off, rtol=1e-12)
    np.testing.assert_allclose([tot_off, tot_on, pred],
                               [want_off.sum(), (r * want_off).sum(), (r * want_off).sum()],
                               rtol=1e-12)
