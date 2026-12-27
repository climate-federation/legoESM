"""ICON-NH gate probe: the FULL frozen deck (fp64, steps the model class,
every prognostic moves), judged against its frozen budget: mass to round-off
(1e-12) and energy within the registered pending-improvement budget 1.8e-6.
The gate's 1e-8 target for new cores is NOT met (measured 1.381e-6,
docs/icon_nh.md); the probe reports the target verdict truthfully."""

import importlib.util
import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)   # gate probes are fp64 (repo idiom)

_P = Path(__file__).resolve().parents[2] / "scripts" / "matrix" / "icon_nh_conservation_probe.py"


def _probe():
    spec = importlib.util.spec_from_file_location("_icon_probe", _P)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_icon_probe"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_probe_full_deck_within_frozen_budget():
    mod = _probe()
    r = mod.probe_nh_icon()
    assert r["budget_judged"] and r["n_steps"] == mod.PROBE_STEPS == 12
    assert r["solver"] == "legoesm.atmosphere.dynamics.gcm.icon_nh.ICONNonhydrostaticModel"
    assert r["state_changed"] and r["status"] == "OK", r
    assert r["mass_rel_max"] <= 1e-12
    assert r["energy_rel_max"] <= mod.PROBE_BUDGET["energy_rel_max"] == 1.8e-6
    # the target verdict is reported truthfully (measured 1.381e-6 on
    # 2026-12-02, target 1e-8: unmet, recorded in docs/icon_nh.md); an
    # improvement must lower PROBE_BUDGET in the same change
    assert r["energy_target_met"] == (r["energy_rel_max"] <= mod.ENERGY_TARGET == 1e-8)
    print("nh_icon energy_rel_max", r["energy_rel_max"], "target met:",
          r["energy_target_met"])


def test_probe_fails_above_the_budget(monkeypatch):
    """The probe's verdict can fail: the same deck against a budget below the
    measured drift is FAIL (and main() exits non-zero)."""
    mod = _probe()
    monkeypatch.setitem(mod.PROBE_BUDGET, "energy_rel_max", 1e-7)
    r = mod.probe_nh_icon()
    assert r["status"] == "FAIL" and not r["within_budget"]
