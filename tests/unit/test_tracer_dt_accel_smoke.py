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
    h_off, h_on = h0 * 1.01, h0 * 0.98         # the free surface moved
    slope, dH_off, dH_on, tot_off, tot_on = probe.level_stats(
        T0, T0 + d, on, h0, h_off, h_on, area, wet, 2.0)
    np.testing.assert_allclose(slope, r, rtol=1e-12)
    a = area[:, None] * wet[:, None]
    want_off = 2.0 * np.sum(a * (h_off * (T0 + d) - h0 * T0), axis=0)
    want_on = 2.0 * np.sum(a * (h_on * on - h0 * T0), axis=0)
    np.testing.assert_allclose(dH_off, want_off, rtol=1e-12)
    np.testing.assert_allclose(dH_on, want_on, rtol=1e-12)
    np.testing.assert_allclose([tot_off, tot_on], [want_off.sum(), want_on.sum()],
                               rtol=1e-12)


def test_config_diff_ignores_ratio_and_arm_paths_only():
    def man(r, out, dt):
        return {"config": {"resolved_config": {"cli_args": {"output": out,
                                                            "ocean_tracer_dt_level_ratio": r},
                                               "coupled": {"ocean_dt_s": dt}},
                           "resolved_physics": {"ocean": {"tracer_dt_level_ratio": r}}}}
    off, on = man([1.0, 1.0], "/x/smoke_off", 300.0), man([1.0, 2.0], "/x/smoke_on", 300.0)
    assert probe.config_diff(off, on, "/x/smoke_off", "/x/smoke_on") == []
    on2 = man([1.0, 2.0], "/x/smoke_on", 600.0)
    assert probe.config_diff(off, on2, "/x/smoke_off", "/x/smoke_on") == ["resolved_config.coupled.ocean_dt_s"]
    # a non-output path under the arm directory is a real difference
    on3, off3 = man([1.0, 2.0], "/x/smoke_on", 300.0), man([1.0, 1.0], "/x/smoke_off", 300.0)
    on3["config"]["resolved_config"]["cli_args"]["forcing"] = "/x/smoke_on/f.nc"
    off3["config"]["resolved_config"]["cli_args"]["forcing"] = "/x/smoke_off/f.nc"
    assert probe.config_diff(off3, on3, "/x/smoke_off", "/x/smoke_on") == [
        "resolved_config.cli_args.forcing"]


def test_max_vertical_courant_uses_the_level_below_and_skips_empty_layers():
    w = np.array([[0.0, 1e-3, -2e-3, 0.0], [0.0, 5e-3, 5e-3, 0.0]])
    h = np.array([[10.0, 20.0, 40.0], [10.0, 20.0, 0.0]])
    wet = np.array([1.0, 0.0])
    c = probe.max_vertical_courant(w, h, wet, np.array([100.0, 200.0, 400.0]))
    np.testing.assert_allclose(c, [1e-3 * 200 / 10, 2e-3 * 400 / 20], rtol=1e-12)
    c2 = probe.max_vertical_courant(w, h, np.array([0.0, 1.0]), np.array([1.0, 1.0, 1.0]))
    np.testing.assert_allclose(c2, [5e-3 / 10, 0.0], rtol=1e-12)
