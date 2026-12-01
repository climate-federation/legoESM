"""The tier-2 identity shim records what is actually stepped."""
from __future__ import annotations

import importlib
import sys

from scripts.matrix import _gate_matrix_shim as shim


def test_instrument_records_class_and_function_cores(tmp_path, monkeypatch):
    pkg = tmp_path / "gate_fake_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "cores.py").write_text(
        "class Registered:\n    def step(self, s, dt):\n        return s + 1\n"
        "class Unregistered:\n    def step(self, s, dt):\n        return s * 2\n"
        "def stepper(s, dt):\n    return s - 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(shim, "FUNCTION_CORES", ("gate_fake_pkg.cores.stepper",))
    shim.STEPPED.clear()
    found = shim.all_step_classes(("gate_fake_pkg",))
    assert found == {"gate_fake_pkg.cores.Registered",
                     "gate_fake_pkg.cores.Unregistered"}
    shim.instrument(sorted(found) + ["gate_fake_pkg.cores.stepper"])
    cores = importlib.import_module("gate_fake_pkg.cores")
    # a consumer binding the function AFTER instrumentation sees the wrapper
    from gate_fake_pkg.cores import stepper
    assert cores.Registered().step(1, 1.0) == 2
    assert cores.Unregistered().step(1, 1.0) == 2
    assert cores.Unregistered().step(1, 1.0) == 2
    assert stepper(1, 1.0) == 0
    assert dict(shim.STEPPED) == {"gate_fake_pkg.cores.Registered|": 1,
                                  "gate_fake_pkg.cores.Unregistered|": 2,
                                  "gate_fake_pkg.cores.stepper|": 1}
    shim.STEPPED.clear()
    sys.modules.pop("gate_fake_pkg.cores", None)
    sys.modules.pop("gate_fake_pkg", None)


def test_discovery_failure_is_fatal(tmp_path, monkeypatch):
    import pytest
    pkg = tmp_path / "gate_broken_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "bad.py").write_text("raise ImportError('optional dep missing')\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ImportError):
        shim.all_step_classes(("gate_broken_pkg",))
    sys.modules.pop("gate_broken_pkg", None)


def test_real_packages_discover_every_gated_class():
    from tests.dycore_gate.registry import GATED, REGISTRY
    found = shim.all_step_classes()
    gated = {k for k, e in REGISTRY.items()
             if e.status == GATED and k not in shim.FUNCTION_CORES}
    assert gated <= found, sorted(gated - found)
