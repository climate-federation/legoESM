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


def test_instrument_is_idempotent(tmp_path, monkeypatch):
    """The shim's two passes (function cores first, then the registry, which
    lists them again) wrap once: one increment per call whatever the
    consumer bound."""
    pkg = tmp_path / "gate_twice_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "def stepper(s, dt):\n    return s\n"
        "class Core:\n    def step(self, s, dt):\n        return s\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(shim, "FUNCTION_CORES", ("gate_twice_pkg.m.stepper",))
    shim.STEPPED.clear()
    shim.instrument(["gate_twice_pkg.m.stepper"])
    from gate_twice_pkg.m import stepper as first  # bound between passes
    shim.instrument(["gate_twice_pkg.m.stepper", "gate_twice_pkg.m.Core"])
    shim.instrument(["gate_twice_pkg.m.Core"])
    from gate_twice_pkg.m import Core
    from gate_twice_pkg.m import stepper as second
    first(0, 1.0)
    second(0, 1.0)
    Core().step(0, 1.0)
    assert dict(shim.STEPPED) == {"gate_twice_pkg.m.stepper|": 2,
                                  "gate_twice_pkg.m.Core|": 1}
    shim.STEPPED.clear()
    sys.modules.pop("gate_twice_pkg.m", None)
    sys.modules.pop("gate_twice_pkg", None)


def test_broken_subpackage_init_is_fatal(tmp_path, monkeypatch):
    import pytest
    pkg = tmp_path / "gate_subpkg_root"
    (pkg / "sub").mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "sub" / "__init__.py").write_text("raise ImportError('boom')\n")
    (pkg / "sub" / "leaf.py").write_text("class C:\n    def step(self):\n"
                                         "        pass\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(ImportError):
        shim.all_step_classes(("gate_subpkg_root",))
    from tests.dycore_gate.checks import discover_dycores
    with pytest.raises(ImportError):
        discover_dycores(("gate_subpkg_root",))
    sys.modules.pop("gate_subpkg_root", None)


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


def test_alias_binding_records_the_canonical_class(tmp_path, monkeypatch):
    pkg = tmp_path / "gate_alias_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text("class ZCore:\n    def step(self, s, dt):\n"
                              "        return s\nAlias = ZCore\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    found = shim.all_step_classes(("gate_alias_pkg",))
    assert found == {"gate_alias_pkg.m.ZCore"}
    shim.STEPPED.clear()
    shim.instrument(sorted(found))
    from gate_alias_pkg.m import Alias, ZCore
    Alias().step(0, 1.0)
    ZCore().step(0, 1.0)
    assert dict(shim.STEPPED) == {"gate_alias_pkg.m.ZCore|": 2}
    shim.STEPPED.clear()
    sys.modules.pop("gate_alias_pkg.m", None)
    sys.modules.pop("gate_alias_pkg", None)


def test_nested_alias_class_is_wrapped_through_its_object(tmp_path,
                                                         monkeypatch):
    """A nested class exposed only through a module alias is discovered as
    `mod.Outer.Core`; it must be wrapped via the class object (the dotted
    path `mod.Outer` is not importable)."""
    pkg = tmp_path / "gate_nested_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Outer:\n    class Core:\n        def step(self, s, dt):\n"
        "            return s\nCore = Outer.Core\ndel Outer\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    found = shim.all_step_classes(("gate_nested_pkg",))
    assert found == {"gate_nested_pkg.m.Outer.Core"}
    shim.STEPPED.clear()
    shim.instrument(sorted(found))
    from gate_nested_pkg.m import Core
    Core().step(0, 1.0)
    assert dict(shim.STEPPED) == {"gate_nested_pkg.m.Outer.Core|": 1}
    shim.STEPPED.clear()
    sys.modules.pop("gate_nested_pkg.m", None)
    sys.modules.pop("gate_nested_pkg", None)


def test_unresolvable_key_is_an_error():
    import pytest
    with pytest.raises(RuntimeError, match="cannot instrument"):
        shim.instrument(["legoesm.nowhere.Missing"])
    shim.instrument(["legoesm.nowhere.Missing"],
                    missing_ok={"legoesm.nowhere.Missing"})


def test_nested_class_without_alias_is_discovered(tmp_path, monkeypatch):
    pkg = tmp_path / "gate_nested2_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Outer:\n    class Core:\n        def step(self, s, dt):\n"
        "            return s\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert shim.all_step_classes(("gate_nested2_pkg",)) == {
        "gate_nested2_pkg.m.Outer.Core"}
    from tests.dycore_gate.checks import discover_dycores
    assert discover_dycores(("gate_nested2_pkg",)) == {
        "gate_nested2_pkg.m.Outer.Core"}
    sys.modules.pop("gate_nested2_pkg.m", None)
    sys.modules.pop("gate_nested2_pkg", None)


def test_retired_base_reached_through_super_is_recorded(tmp_path,
                                                        monkeypatch):
    """A registered subclass delegating to a RETIRED base's step via super()
    records the retired implementation, and the validator rejects it."""
    pkg = tmp_path / "gate_super_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class OldCore:\n    def step(self, s, dt):\n        return s\n"
        "class NewCore(OldCore):\n    def step(self, s, dt):\n"
        "        return super().step(s, dt)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    shim.STEPPED.clear()
    found = shim.all_step_classes(("gate_super_pkg",))
    shim.instrument(sorted(found), always_record={"gate_super_pkg.m.OldCore"})
    from gate_super_pkg.m import NewCore
    NewCore().step(0, 1.0)
    assert dict(shim.STEPPED) == {"gate_super_pkg.m.NewCore|": 1,
                                  "gate_super_pkg.m.OldCore|": 1}
    from scripts.matrix import dycore_gate as dg
    from tests.dycore_gate.registry import RETIRED, Entry
    reg = {"gate_super_pkg.m.NewCore": Entry("GATED", {"": ("x",)}, "latlon"),
           "gate_super_pkg.m.OldCore": Entry(RETIRED, reason="r")}
    rec = {"test": "williamson2", "grid": "latlon",
           "equation_set": "shallow_water", "resolution": "x",
           "vertical_coord": "none", "status": "PASS",
           "solvers": sorted(shim.STEPPED),
           "solver_steps": dict(shim.STEPPED)}
    errs = dg.identity_failures([rec], "latlon", reg)
    assert any("RETIRED atmosphere solver gate_super_pkg.m.OldCore" in e
               for e in errs), errs
    shim.STEPPED.clear()
    sys.modules.pop("gate_super_pkg.m", None)
    sys.modules.pop("gate_super_pkg", None)


def test_nested_class_resolves_for_registry_and_instrument(tmp_path,
                                                           monkeypatch):
    pkg = tmp_path / "gate_nested3_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Outer:\n    class Core:\n        def step(self, s, dt):\n"
        "            return s\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    from tests.dycore_gate.registry import resolve
    key = "gate_nested3_pkg.m.Outer.Core"
    cls = resolve(key)
    assert cls.__qualname__ == "Outer.Core"
    shim.CLASS_OBJECTS.pop(key, None)            # force the resolver path
    shim.STEPPED.clear()
    shim.instrument([key])
    cls().step(0, 1.0)
    assert dict(shim.STEPPED) == {key + "|": 1}
    shim.STEPPED.clear()
    sys.modules.pop("gate_nested3_pkg.m", None)
    sys.modules.pop("gate_nested3_pkg", None)


def test_borrowed_retired_implementation_is_recorded(tmp_path, monkeypatch):
    """``Approved.step = Retired.step`` at import: the Approved wrapper also
    records the class that defined the code it runs."""
    pkg = tmp_path / "gate_borrow_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Retired:\n    def step(self, s, dt):\n        return s\n"
        "class Approved:\n    pass\nApproved.step = Retired.step\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    shim.STEPPED.clear()
    found = shim.all_step_classes(("gate_borrow_pkg",))
    shim.instrument(sorted(found))
    from gate_borrow_pkg.m import Approved
    Approved().step(0, 1.0)
    assert "gate_borrow_pkg.m.Retired|" in shim.STEPPED
    shim.STEPPED.clear()
    sys.modules.pop("gate_borrow_pkg.m", None)
    sys.modules.pop("gate_borrow_pkg", None)


def test_retired_code_borrowed_by_a_bridge_and_reached_via_super(tmp_path,
                                                                 monkeypatch):
    pkg = tmp_path / "gate_bridge_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Retired:\n    def step(self, s, dt):\n        return s\n"
        "class Bridge:\n    pass\nBridge.step = Retired.step\n"
        "class Approved(Bridge):\n    def step(self, s, dt):\n"
        "        return super().step(s, dt)\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    shim.STEPPED.clear()
    found = shim.all_step_classes(("gate_bridge_pkg",))
    shim.instrument(sorted(found),
                    always_record={"gate_bridge_pkg.m.Retired"})
    from gate_bridge_pkg.m import Approved
    Approved().step(0, 1.0)
    assert "gate_bridge_pkg.m.Retired|" in shim.STEPPED, dict(shim.STEPPED)
    shim.STEPPED.clear()
    sys.modules.pop("gate_bridge_pkg.m", None)
    sys.modules.pop("gate_bridge_pkg", None)


def test_uninstrumented_subclass_inheriting_a_step_is_recorded(tmp_path,
                                                              monkeypatch):
    pkg = tmp_path / "gate_sub_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Approved:\n    def step(self, s, dt):\n"
        "        return self._tendency(s)\n"
        "    def _tendency(self, s):\n        return s\n")
    (tmp_path / "gate_outside.py").write_text(
        "from gate_sub_pkg.m import Approved\n"
        "class New(Approved):\n    def _tendency(self, s):\n"
        "        return s + 1\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    shim.STEPPED.clear()
    shim.instrument(sorted(shim.all_step_classes(("gate_sub_pkg",))))
    from gate_outside import New
    New().step(0, 1.0)
    assert "gate_outside.New|" in shim.STEPPED, dict(shim.STEPPED)
    shim.STEPPED.clear()
    for m in ("gate_outside", "gate_sub_pkg.m", "gate_sub_pkg"):
        sys.modules.pop(m, None)


def test_instance_installed_step_is_recorded(tmp_path, monkeypatch):
    pkg = tmp_path / "gate_inst_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "m.py").write_text(
        "class Approved:\n    def __init__(self):\n"
        "        cls_step = self.step\n"
        "        self.step = lambda s, dt: cls_step(s, dt) + 1\n"
        "    def step(self, s, dt):\n        return s\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    shim.STEPPED.clear()
    shim.instrument(sorted(shim.all_step_classes(("gate_inst_pkg",))))
    from gate_inst_pkg.m import Approved
    Approved().step(0, 1.0)
    assert any("#instance-step" in k for k in shim.STEPPED), dict(shim.STEPPED)
    shim.STEPPED.clear()
    for m in ("gate_inst_pkg.m", "gate_inst_pkg"):
        sys.modules.pop(m, None)


def test_pinned_centres_make_the_mesh_independent_of_one_ulp(monkeypatch):
    """The matrix mesh comes from the committed centres, whatever the seed's
    last bit, stays the production mesh, and any other mesh is refused."""
    import numpy as np
    import pytest
    from legoesm.core.precision import PrecisionPolicy, get_policy, set_policy
    from legoesm.grids import voronoi

    before = get_policy()
    build = voronoi._build_mesh_from_generators
    monkeypatch.setattr(voronoi, "_build_mesh_from_generators", build)
    monkeypatch.setattr(voronoi, "_lloyd_relaxation", voronoi._lloyd_relaxation)
    monkeypatch.setenv("LEGOESM_MESH_CACHE_DISABLE", "0")
    shim.pin_mesh_centres()
    set_policy(PrecisionPolicy.fp64())
    try:
        centres = np.load(shim.MESH_CENTRES)
        mesh = voronoi.create_voronoi_mesh(5)
        built = np.stack([mesh.xCell, mesh.yCell, mesh.zCell], 1) / mesh.radius
        np.testing.assert_allclose(built, centres, rtol=0, atol=1e-15)
        up = build(
            np.nextafter(centres, 2.0), mesh.radius, host_float64=True)
        area = np.asarray(mesh.areaCell)
        assert np.max(np.abs(np.asarray(up.areaCell) - area)) < 1e-11 * area.max()
        for level, steps in ((3, 50), (0, 50), (5, 0), (5, 10)):
            with pytest.raises(ValueError, match="no pinned mesh"):
                voronoi.create_voronoi_mesh(level, lloyd_iterations=steps)
    finally:
        set_policy(before)
