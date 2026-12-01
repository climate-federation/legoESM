"""ICON-NH gate probe: fp64, steps the model class, every prognostic moves,
mass to round-off (target budget 1e-12)."""

import importlib.util
import sys
from pathlib import Path

import jax
import pytest

pytestmark = pytest.mark.skipif(not jax.config.read("jax_enable_x64"),
                                reason="gate probes are fp64 (JAX_ENABLE_X64=1)")

_P = Path(__file__).resolve().parents[2] / "scripts" / "matrix" / "icon_nh_conservation_probe.py"


def test_probe_contract_short_run():
    spec = importlib.util.spec_from_file_location("_icon_probe", _P)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_icon_probe"] = mod
    spec.loader.exec_module(mod)
    r = mod.probe_nh_icon(n_steps=2)
    assert r["status"] == "OK" and r["state_changed"]
    assert r["solver"] == "legoesm.atmosphere.dynamics.gcm.icon_nh.ICONNonhydrostaticModel"
    assert r["mass_rel_max"] <= 1e-12
    assert 0.0 < r["energy_rel_max"] < 1e-5
