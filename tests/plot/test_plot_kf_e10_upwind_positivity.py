"""Direct test of the KF-Eta E10 positivity plot's numbers (no rendering)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts/plot/plot_kf_e10_upwind_positivity.py"
_SPEC = importlib.util.spec_from_file_location("plot_kf_e10_upwind_positivity", _SCRIPT)
assert _SPEC is not None and _SPEC.loader is not None
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


def test_old_blend_goes_negative_and_split_stays_nonnegative_and_conservative():
    omgs, r, P, M, w = mod.compute(n_omg=21)
    assert r["min_old"].min() < 0.0
    assert r["min_new"].min() >= 0.0 and r["min_hard"].min() >= 0.0
    assert r["below_new"][len(omgs) // 2] > 0.0 == r["below_hard"][len(omgs) // 2]  # OMG = 0
    assert np.all(P >= 0.0) and np.all(M >= 0.0)
    np.testing.assert_allclose(P - M, omgs, atol=1e-15)
    pulse_mass = mod._DP_PA * mod._DX_M ** 2 / mod.constants.g  # kg in the unit pulse layer
    assert np.abs(r["net_new"]).max() <= 1e-12 * pulse_mass
