"""Tier 1 (a): every dycore class is registered; registry is exhaustive
against the discovery backstop AND the production driver/factories."""
from __future__ import annotations

import ast
import importlib
from pathlib import Path

import pytest

from scripts.matrix.conservation_probes import PROBES
from tests.dycore_gate.checks import check_registry, discover_dycores
from tests.dycore_gate.registry import (
    DISCOVERY_ROOTS,
    DRIVER_ROWS,
    GATED,
    REGISTRY,
    RETIRED,
    Entry,
    resolve,
    short_names,
)

REPO = Path(__file__).resolve().parents[2]
#: production construction sites scanned for ``<Name>Model(`` calls
DRIVER_SOURCES = sorted((REPO / "packages/coupler/legoesm").rglob("*.py")) \
    + [REPO / "src/legoesm/dycore_factory.py"]


def test_registry_covers_discovered_dycores():
    found = discover_dycores(DISCOVERY_ROOTS)
    assert len(found) >= 24, sorted(found)   # backstop found 24 on 2026-12-01
    errs = check_registry(found, REGISTRY, set(PROBES), DISCOVERY_ROOTS)
    assert not errs, "\n".join(errs)


def test_every_registry_key_imports():
    for key, e in REGISTRY.items():
        if e.status == RETIRED:
            continue                    # may be deleted

        resolve(key)                    # raises LookupError if unresolvable


def test_every_probe_is_owned_by_one_gated_entry():
    owners = {}
    for key, e in REGISTRY.items():
        for names in e.probes.values():
            for p in names:
                owners.setdefault(p, []).append(key)
    assert set(owners) == set(PROBES), set(owners) ^ set(PROBES)
    assert all(len(v) == 1 for v in owners.values()), owners


def test_driver_rows_are_exhaustive_and_variant_exact():
    """Every driver-supported (model_type, discretization, grid) row maps to
    the registry entry AND variant the factory builds for it."""
    from legoesm.driver.component_factory import supported_matrix
    rows = {(r["model_type"], r["discretization"], r["grid_type"])
            for r in supported_matrix()}
    assert rows == set(DRIVER_ROWS), (
        f"driver rows without a registry mapping (or stale): "
        f"{sorted(rows ^ set(DRIVER_ROWS))}")
    for row, (key, variant) in DRIVER_ROWS.items():
        e = REGISTRY[key]
        if e.status == GATED:
            assert variant in e.probes, (row, key, variant)
            if variant == "":
                assert set(e.probes) == {""}, (
                    f"{row}: {key} has variants {sorted(e.probes)}; the row "
                    f"must name the one the factory builds")


def test_supported_matrix_is_registered():
    """``legoesm.supported_matrix`` (the solver catalogue) maps into the
    registry, class for class."""
    from legoesm.supported_matrix import SUPPORTED_MATRIX
    missing = sorted({f"{e.module}.{e.class_name}" for e in SUPPORTED_MATRIX}
                     - set(REGISTRY))
    assert not missing, f"catalogue solvers without a registry entry: {missing}"


def _constructed_model_names(paths) -> set[str]:
    names = set()
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call):
                f = node.func
                n = f.id if isinstance(f, ast.Name) else (
                    f.attr if isinstance(f, ast.Attribute) else None)
                if n and n[0].isupper() and n.endswith("Model"):
                    names.add(n)
    return names


#: ``*Model(`` constructions in the driver that are not dycores
NON_DYCORE_CONSTRUCTIONS: dict[str, str] = {}


def test_driver_constructions_are_registered():
    """Fail-closed: any ``SomethingModel(`` the driver/coupler builds must be
    a registry class (or an explicitly listed non-dycore)."""
    shorts = short_names()
    built = _constructed_model_names(DRIVER_SOURCES)
    assert "FV3DuoDynamicsModel" in built       # the scan sees the factory
    missing = sorted(n for n in built
                     if n not in shorts and n not in NON_DYCORE_CONSTRUCTIONS)
    assert not missing, f"driver builds unregistered models: {missing}"


MATRIX_SOURCES = (REPO / "scripts/matrix/run_atmosphere_test_matrix.py",
                  REPO / "scripts/matrix/_cube_duo_adapters.py")


def test_gated_cores_have_matrix_coverage_or_a_frozen_exception():
    """Each GATED variant is run by the atmosphere matrix on its grid (the
    matrix runners construct/call it by name and the manifest has PASS
    cases on that grid) or is a reviewed, frozen exception."""
    import json
    manifest = json.loads(
        (REPO / "tests/dycore_gate/matrix_manifest.json").read_text())
    src = "\n".join(p.read_text() for p in MATRIX_SOURCES)
    for key, e in REGISTRY.items():
        if e.status != GATED:
            continue
        uncovered = [v for v in e.probes if v not in e.no_matrix]
        assert all(v in e.probes or v == "" for v in e.no_matrix), key
        if e.matrix_grid is None:
            assert "" in e.no_matrix or not uncovered, (
                f"{key}: no matrix grid and no reviewed exception")
            continue
        if not uncovered:
            continue
        short = key.rsplit(".", 1)[1]
        assert f"{short}(" in src or f"{short}," in src or \
            f"import {short}" in src, (
            f"{key}: the {e.matrix_grid} matrix never references {short}")
        cases = manifest["grids"][e.matrix_grid]["cases"]
        assert any("allowed_skip" not in c for c in cases.values()), key


#: sha256[:16] over each wrapper class's own methods: a wrapper that adds
#: its own dynamics update next to the delegated core call is a reviewed
#: change, not a silent expansion of the exemption
FROZEN_WRAPPER_SOURCE = {
    # Spectral, lat-lon and ICON re-bound 2026-12-22, diffs reviewed since
    # 50963910df: #2949 turbulence kinematics handed to physics, #3014
    # convective surface diagnostics, #3012 option-tracer units and optional
    # omega handed to physics, and (ICON) heights on the physics coordinate.
    # All on the physics side; the step still delegates to the same core.
    # 2026-12-28: main hands the core's pressure velocity to Thompson
    # microphysics too (needs_host_omega), here and in the FV3 wrapper.
    "legoesm.atmosphere.dynamics.gcm.spectral_column.SpectralColumnModel":
        "67d9cafee58a9666",
    "legoesm.atmosphere.dynamics.gcm.latlon_cgrid_column."
    "LatLonCGridColumnModel": "8acf2feef7e6e50e",
    # re-bound 2026-12-13 (#2756): the wrapper only gained the
    # water_mass_slots declaration forwarded to its physics coupling; the
    # dynamics is still delegated to its core. Re-bound 2026-12-19 (#2975):
    # the phase-timer switch is read through phase_timers_enabled()
    # Round 3: #2949/#3012/#3014 option microphysics/kinematics/diagnostics;
    # dry core delegation and dry arithmetic unchanged (reviewed source diff).
    # Main merge: separate cache entries for step and bundle calls sharing a callback.
    "legoesm.atmosphere.dynamics.gcm.fv3_duo_column.FV3DuoColumnModel":
        "13e163217b1bd822",
    # ICON-NH column lane (main #2754), reviewed 2026-12-14: step = the
    # core's step, then one column-physics evaluation applied through the
    # ICON water / energy coupling (docs/icon_nh.md); no dynamics of its own
    # Main 9d3f5f8039 (2026-12-18) adds only the default-IC placeholder
    # warning in setup; the step's delegation is unchanged.
    # Main dd80ec00fe (2026-12-19, #2806): ERA5 initial state and terrain only;
    # the step's delegation is unchanged.
    # Main bb64ca2248 (2026-12-19, #2975): one source comment only.
    # Main 1f9b8c0ce9 (2026-12-26): a log line with the ERA5 start inventory
    # and icon_tmx turbulence after the column physics; delegation unchanged.
    # Main 89a069005e (2026-12-28): icon_tmx is told how much of the surface's
    # water left ice; delegation unchanged.
    # 2027-01-02: fp32 and mixed: the state is rounded around the one call of
    # the core, physics' water is added in fp64; delegation unchanged.
    "legoesm.atmosphere.dynamics.gcm.icon_nh_column.ICONColumnModel":
        "f33aebd6b04c1996",
    # Reviewed 2026-12-19: step = icon_nh_step on each device's owned + halo
    # rows with halo fills; no dynamics of its own.
    "legoesm.atmosphere.dynamics.gcm.icon_nh_spmd.ICONShardedStep":
        "78fb0c9278e4cee7",
    "legoesm.da.control_vector.ParamModel": "12bdabea0aa2409a",
}


def wrapper_source_hash(cls) -> str:
    import hashlib
    import inspect
    fns = [v for v in vars(cls).values() if inspect.isfunction(v)]
    src = "".join(sorted(f"{g.__qualname__}\n{inspect.getsource(g)}"
                         for g in fns))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


def exempt_step_path_hash(cls) -> str:
    """sha256[:16] over an exempt class's own methods and every function
    its step reaches in the class's own module (the step path)."""
    import hashlib
    import inspect

    from scripts.matrix.conservation_probes import reachable_functions
    fns = {id(v): v for v in vars(cls).values() if inspect.isfunction(v)}
    for g in reachable_functions(cls.step, cls):
        if inspect.isfunction(g) and g.__module__ == cls.__module__:
            fns[id(g)] = g
    src = "".join(sorted(f"{g.__qualname__}\n{inspect.getsource(g)}"
                         for g in fns.values()))
    return hashlib.sha256(src.encode()).hexdigest()[:16]


#: tracer_only exemptions are bound to the reviewed prescribed-wind code:
#: a change on the step path (e.g. adding flow feedback) needs re-review
#: (and, if the flow now evolves, a GATED entry)
FROZEN_TRACER_SOURCE: dict[str, str] = {
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_spectral.SpectralTracerTransportModel":
        "03c6650de5d842d9",
    "legoesm.atmosphere.dynamics.shared.tracer_transport.TracerTransportModel":
        "b8220d32ece60f9d",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_latlon.TracerTransportLatLonModel":
        "2ef2543607a0d77f",
    "legoesm.atmosphere.dynamics.gcm.tracer_transport_mpas.TracerTransportMPASModel":
        "cbb052f292ac769b",
}


def test_tracer_only_code_is_the_reviewed_one():
    keys = {k for k, e in REGISTRY.items() if e.category == "tracer_only"}
    assert keys == set(FROZEN_TRACER_SOURCE), sorted(
        keys ^ set(FROZEN_TRACER_SOURCE))
    for key in sorted(keys):
        mod, name = key.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod), name)
        got = exempt_step_path_hash(cls)
        assert got == FROZEN_TRACER_SOURCE[key], (
            f"{key}: tracer-only step path changed ({got}); confirm it still "
            f"only transports tracers in a prescribed wind, then update the "
            f"freeze")


def test_planted_tracer_flow_feedback_changes_the_hash():
    class T:
        def step(self, s, dt):
            return self._advect(s, dt)

        def _advect(self, s, dt):
            return s

    class T2:
        def step(self, s, dt):
            return self._advect(s, dt)

        def _advect(self, s, dt):
            return s + self._wind_feedback(s)

        def _wind_feedback(self, s):
            return s
    for c in (T2,):
        c.__qualname__ = T.__qualname__
        for n in ("step", "_advect"):
            getattr(c, n).__qualname__ = getattr(T, n).__qualname__
    assert exempt_step_path_hash(T) != exempt_step_path_hash(T2)


def test_wrapper_code_is_the_reviewed_one():
    keys = {k for k, e in REGISTRY.items() if e.category == "wrapper"}
    assert keys == set(FROZEN_WRAPPER_SOURCE)
    for key in sorted(keys):
        mod, name = key.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod), name)
        assert wrapper_source_hash(cls) == FROZEN_WRAPPER_SOURCE[key], (
            f"{key}: wrapper code changed; confirm it still only delegates "
            f"the dynamics to its core, then update the freeze")


def test_planted_wrapper_adding_dynamics_changes_the_hash():
    class W:
        def step(self, s, dt):
            return self.dyn.step(s, dt)

    class W2:
        def step(self, s, dt):
            s = self.dyn.step(s, dt)
            return self._horizontal_update(s, dt)
    W2.step.__qualname__ = W.step.__qualname__
    assert wrapper_source_hash(W) != wrapper_source_hash(W2)


def test_wrappers_delegate_to_their_core():
    """A wrapper's ``__init__`` takes the wrapped core and its ``step``
    goes through ``self.dyn`` (static tripwire; lane conservation of the
    wrapper itself is an open item)."""
    import inspect
    for key, e in REGISTRY.items():
        if e.category != "wrapper":
            continue
        mod, name = key.rsplit(".", 1)
        cls = getattr(importlib.import_module(mod), name)
        if name == "ICONShardedStep":   # delegates to the core's step function
            assert "icon_nh_step(" in inspect.getsource(cls), key
            continue
        inner = e.wraps.rsplit(".", 1)[1]
        if name == "ParamModel":        # steps a copy of any ocean model with other config values
            assert "copy.copy(self.model)" in (src := inspect.getsource(cls.step)) \
                and "model.step(state, dt)" in src, key
            continue
        params = list(inspect.signature(cls.__init__).parameters.values())
        assert inner in str(params[1].annotation), (key, params[1])
        assert "self.dyn." in inspect.getsource(cls.step), key


def _driver_imported_dycores(paths) -> set[str]:
    """``module.Class`` of every class with a callable ``step`` that the
    driver sources import from legoesm.atmosphere / legoesm.ocean (aliases
    and indirect factories resolve to the defining class)."""
    import inspect
    found = set()
    roots = ("legoesm.atmosphere", "legoesm.ocean")

    def add(obj):
        if inspect.isclass(obj) and callable(getattr(obj, "step", None)):
            found.add(f"{obj.__module__}.{obj.__qualname__}")

    for path in paths:
        tree = ast.parse(path.read_text())
        mod_alias: dict[str, str] = {}      # `import a.b as m` -> m: a.b
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and \
                    node.module.startswith(roots):
                mod = importlib.import_module(node.module)
                for alias in node.names:
                    obj = getattr(mod, alias.name, None)
                    if inspect.ismodule(obj):
                        mod_alias[alias.asname or alias.name] = obj.__name__
                    add(obj)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.startswith(roots) and alias.asname:
                        mod_alias[alias.asname] = alias.name
        for node in ast.walk(tree):       # m.SomeClass(...) via a module alias
            if isinstance(node, ast.Attribute) and \
                    isinstance(node.value, ast.Name) and \
                    node.value.id in mod_alias:
                mod = importlib.import_module(mod_alias[node.value.id])
                add(getattr(mod, node.attr, None))
    return found


def test_driver_imported_dycores_are_registered():
    found = _driver_imported_dycores(DRIVER_SOURCES)
    assert any(k.endswith("FV3DuoDynamicsModel") for k in found)
    missing = sorted(found - set(REGISTRY))
    assert not missing, f"driver imports unregistered dycores: {missing}"


# ---- planted failures (checker functions driven directly) ---------------

def test_planted_unregistered_class_fails():
    fake = "legoesm.atmosphere.dynamics.gcm.fake_core.FakeNewDycore"
    found = set(REGISTRY) | {fake}
    errs = check_registry(found, REGISTRY, set(PROBES), DISCOVERY_ROOTS)
    assert any("unregistered dycore class " + fake in e for e in errs), errs


def test_planted_stale_and_bad_exemption_fail():
    reg = dict(REGISTRY)
    stale = "legoesm.ocean.dynamics.gone.GoneModel"
    reg[stale] = Entry(GATED, {"": ("ocean_mpas",)})
    reg["legoesm.ocean.dynamics.x.Sneaky"] = Entry(
        "EXEMPT", category="too_slow", reason="takes too long")
    reg["legoesm.ocean.dynamics.x.Wrap"] = Entry(
        "EXEMPT", category="wrapper", wraps="legoesm.nope.Core", reason="w")
    found = set(REGISTRY) | {"legoesm.ocean.dynamics.x.Sneaky",
                             "legoesm.ocean.dynamics.x.Wrap"}
    errs = "\n".join(check_registry(found, reg, set(PROBES), DISCOVERY_ROOTS))
    assert "stale registry entry " + stale in errs
    assert "'too_slow' is not one of" in errs
    assert "not a GATED registry entry" in errs


def test_planted_gated_without_probe_fails():
    reg = {"legoesm.x.Core": Entry(GATED, {})}
    errs = check_registry({"legoesm.x.Core"}, reg, set(PROBES), ("legoesm.x",))
    assert any("GATED without conservation probes" in e for e in errs)


@pytest.mark.parametrize("src,expect", [
    ("m = BrandNewDycoreModel(grid)", {"BrandNewDycoreModel"}),
    ("m = pkg.OtherModel(grid)", {"OtherModel"}),
])
def test_planted_driver_construction_is_seen(tmp_path, src, expect):
    p = tmp_path / "f.py"
    p.write_text(src)
    assert _constructed_model_names([p]) == expect


def test_planted_aliased_driver_import_is_seen(tmp_path):
    p = tmp_path / "f.py"
    p.write_text("from legoesm.atmosphere.dynamics.gcm.spectral_pe import "
                 "SpectralPrimitiveEquationModel as Renamed\n"
                 "m = Renamed(grid)\n")
    assert _driver_imported_dycores([p]) == {
        "legoesm.atmosphere.dynamics.gcm.spectral_pe."
        "SpectralPrimitiveEquationModel"}


def test_planted_module_alias_construction_is_seen(tmp_path):
    p = tmp_path / "f.py"
    p.write_text("import legoesm.ocean.dynamics.ocean_model_mpas as om\n"
                 "m = om.MPASOceanModel(mesh, z, cfg)\n")
    assert _driver_imported_dycores([p]) == {
        "legoesm.ocean.dynamics.ocean_model_mpas.MPASOceanModel"}
